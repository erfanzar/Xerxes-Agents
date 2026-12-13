// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { AgentMemory, memoryIndexBodyIssue, normalizeScope } from '../memory/agentMemory.js'
import { AgentSelfMemory, getAgentSelfMemory, type AgentSelfMemoryLearningCategory } from '../memory/agentSelfMemory.js'
import { findCredentialPatterns } from '../security/promptScanner.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, requiredString } from './inputs.js'
import { sBool, sEnum, sInt, sStr, toolDef } from './schemaKit.js'

export interface AgentMemoryToolsOptions {
  readonly memory?: AgentMemory
  readonly resolveMemory?: (context: ToolExecutionContext) => AgentMemory | undefined | Promise<AgentMemory | undefined>
  readonly selfMemory?: AgentSelfMemory
  readonly resolveSelfMemory?: (context: ToolExecutionContext) => AgentSelfMemory | undefined | Promise<AgentSelfMemory | undefined>
}

const scopeSchema = () => sEnum(['global', 'project'])
const pathSchema = () => sStr('Relative path inside the selected memory scope.')

export const AGENT_MEMORY_READ_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_read',
  'Read one persistent memory file verbatim from the global scope (follows the agent everywhere) or the project scope (this repository only, and unavailable when no project root is configured — agent_memory_status says which). `path` is relative to the chosen scope root; absolute paths, paths escaping the root, and symlinks leading out of it are all refused. This is the way to reach content the prompt only showed you as one index line: MEMORY.md lists topics, topics/<name>.md holds the body, and long canonical files are clipped on the way into the prompt. Nothing throws — a missing file returns {ok:false, error}, so confirm the path with agent_memory_list rather than retrying the same read.',
  { scope: scopeSchema(), path: pathSchema() },
  ['scope', 'path'],
)

export const AGENT_MEMORY_WRITE_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_write',
  'Atomically replace one memory file with `body` in full. This is a whole-file write, never a patch: everything not repeated in `body` is gone, so read the file first unless you are creating it, and use agent_memory_append for anything accumulative. Two classes of write are refused before disk is touched, and come back as {ok:false, error} rather than throwing. First, any body matching a credential pattern — memory is durable and re-injected every turn, so a secret written once is disclosed to every later provider call; record where the secret lives (env var name, vault path) and never its value. Second, prose in MEMORY.md, which is an index of headings and one-line entries only: put the body in topics/<name>.md with name/description/type frontmatter and link it from the index. That frontmatter is what makes a topic discoverable, because only canonical files are injected in full and every topic shows up as a single manifest line built from its description.',
  { scope: scopeSchema(), path: pathSchema(), body: sStr('Complete UTF-8 text to persist. Never a credential value.') },
  ['scope', 'path', 'body'],
)

export const AGENT_MEMORY_APPEND_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_append',
  "Add an entry to a memory file without reading or rewriting it. The write goes through O_APPEND, so two writers sharing the directory — daemon and CLI, or parallel agents — cannot silently lose each other's entries the way a read-modify-write does; prefer this over agent_memory_write for anything that accumulates. The body is trimmed, prefixed with an ISO timestamp comment unless timestamp=false, optionally preceded by a fresh \"## <section>\" heading (a new heading each call — it is never merged into an existing section of the same name), and separated from existing content by a blank line. An empty or whitespace-only body is an error; the file and its parent directories are created when missing. The same credential refusal as agent_memory_write applies, and failures return {ok:false, error} instead of throwing.",
  { scope: scopeSchema(), path: pathSchema(), body: sStr('Non-empty entry body.'), section: sStr('Optional Markdown section heading.'), timestamp: sBool('Prepend a UTC timestamp comment.', { default: true }) },
  ['scope', 'path', 'body'],
)

export const AGENT_MEMORY_LIST_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_list',
  "Enumerate memory files recursively in one scope, or in both when `scope` is omitted (global alone if no project root is configured). Symlinked entries are skipped entirely. Each row carries the byte size plus the name, description, and type parsed from the file's frontmatter — an empty description is the signal that a topic file is not yet discoverable from the index, since the prompt manifest is built from exactly that field. count:0 means the scope directory exists but is empty, which is different from memory being unconfigured; agent_memory_status separates those two. Cheaper than guessing: list before reading.",
  { scope: scopeSchema() },
)

export const AGENT_MEMORY_SEARCH_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_search',
  'Case-insensitive literal substring search across every memory file in scope. No regex, no stemming, no ranking: the query is matched as one contiguous string, so a multi-word query only hits where those words appear together in that order. Each hit is a roughly 120-character snippet around the match with newlines flattened to " / ", and at most three hits are taken from any single file, so a common term returns three per file rather than every occurrence. Hits arrive in file order and stop at `limit`. A blank query returns zero hits rather than everything. count:0 means the literal string is absent — try a shorter fragment before concluding nothing was recorded — and use agent_memory_read when a snippet needs its surrounding context.',
  { query: sStr(), scope: scopeSchema(), limit: sInt(undefined, { minimum: 1, maximum: 1000000, default: 20 }) },
  ['query'],
)

export const AGENT_MEMORY_JOURNAL_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_journal',
  'Append one bullet to journal/<today-in-UTC>.md in the chosen scope, creating that day file on first use. The date and the HH:MM:SS prefix come from the clock, so do not repeat them inside `note`. This is the running log of what happened, not durable knowledge: journal files are never injected into the prompt and are only reachable afterwards through agent_memory_search or agent_memory_read, so anything that should change future behaviour belongs in a topic file via agent_memory_write instead. The same credential refusal applies, and failures return {ok:false, error}.',
  { scope: scopeSchema(), note: sStr() },
  ['scope', 'note'],
)

export const AGENT_MEMORY_STATUS_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_status',
  'Report whether persistent memory is wired up at all, plus the resolved global and project directories and the file count per scope. available:false means every other agent_memory_* tool in this session will answer "agent memory not configured" — a configuration fact, not a transient error, so stop calling them instead of retrying. project_dir:null means only the global scope exists and any call with scope="project" will fail. Takes no arguments.',
  {},
)

export const AGENT_MEMORY_LEARN_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_learn',
  "Record one durable observation in the agent's self-knowledge store, which is a separate store from the scope files the other agent_memory_* tools read and write. The category decides where the observation lands and the categories are not interchangeable: user_taste updates the user-preference note, tool_pattern and self_reflection each append a bullet to their own file, and skill_proposal files a proposed skill whose name is taken from the first sentence of the observation — so for that category, lead with a short name-like sentence. `importance` is accepted and currently ignored: it affects neither storage nor ordering nor retrieval, so do not try to encode urgency through it. Returns a one-line confirmation naming what was recorded.",
  { observation: sStr('The durable observation to record.'), category: sEnum(['user_taste', 'tool_pattern', 'skill_proposal', 'self_reflection'], 'The category of durable learning.'), importance: sEnum(['low', 'medium', 'high'], undefined, { default: 'medium' }) },
  ['observation', 'category'],
)

export const AGENT_MEMORY_SYNC_CONTEXT_DEFINITION: ToolDefinition = toolDef(
  'agent_memory_sync_context',
  'Refresh the stored project brief: reads AGENTS.md, XERXES.md, USER.md, and SOUL.md from the project root only — not from any subdirectory, and no other filename — clips each to its first 2000 characters, and overwrites the project-context note in self-knowledge with the result. Missing files are skipped in silence, so a successful call is not evidence that anything was found. It replaces the previous snapshot wholesale rather than merging, which makes it worth re-running only after those files actually change. Takes no arguments and returns a fixed confirmation string.',
  {},
)

export const AGENT_MEMORY_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  AGENT_MEMORY_READ_DEFINITION, AGENT_MEMORY_WRITE_DEFINITION, AGENT_MEMORY_APPEND_DEFINITION,
  AGENT_MEMORY_LIST_DEFINITION, AGENT_MEMORY_SEARCH_DEFINITION, AGENT_MEMORY_JOURNAL_DEFINITION,
  AGENT_MEMORY_STATUS_DEFINITION, AGENT_MEMORY_LEARN_DEFINITION, AGENT_MEMORY_SYNC_CONTEXT_DEFINITION,
]

export const MEMORY_READ_CAPABILITIES = Object.freeze({ concurrencySafe: true, destructive: false, openWorld: false, readOnly: true })

export function registerAgentMemoryTools(registry: ToolRegistry, options: AgentMemoryToolsOptions): void {
  const reg = (def: ToolDefinition, fn: (i: JsonObject, c: ToolExecutionContext, o: AgentMemoryToolsOptions) => Promise<unknown>, readOnly = false): void => {
    if (readOnly) registry.register(def, (i, c) => fn(i, c, options), 'default', MEMORY_READ_CAPABILITIES)
    else registry.register(def, (i, c) => fn(i, c, options))
  }
  reg(AGENT_MEMORY_READ_DEFINITION, agentMemoryRead, true)
  reg(AGENT_MEMORY_WRITE_DEFINITION, agentMemoryWrite)
  reg(AGENT_MEMORY_APPEND_DEFINITION, agentMemoryAppend)
  reg(AGENT_MEMORY_LIST_DEFINITION, agentMemoryList, true)
  reg(AGENT_MEMORY_SEARCH_DEFINITION, agentMemorySearch, true)
  reg(AGENT_MEMORY_JOURNAL_DEFINITION, agentMemoryJournal)
  reg(AGENT_MEMORY_STATUS_DEFINITION, agentMemoryStatus, true)
  reg(AGENT_MEMORY_LEARN_DEFINITION, agentMemoryLearn)
  reg(AGENT_MEMORY_SYNC_CONTEXT_DEFINITION, agentMemorySyncContext)
}

export const agentMemoryRead = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const scope = normalizeScope(requiredString(inputs, 'scope')), path = requiredString(inputs, 'path'), body = await memory.read(scope, path)
    return { ok: true, scope, path, body, bytes: Buffer.byteLength(body) }
  })

export const agentMemoryWrite = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const path = requiredString(inputs, 'path'), body = requiredString(inputs, 'body'), rejection = memoryWriteRejection(path, body)
    if (rejection) return rejection
    const result = await memory.write(normalizeScope(requiredString(inputs, 'scope')), path, body)
    return { ok: true, scope: result.scope, path: result.path, bytes: result.bytes }
  })

function memoryWriteRejection(path: string, body: string): JsonObject | undefined {
  const credentials = findCredentialPatterns(body)
  if (credentials.length > 0) return { ok: false, error: `refusing to persist credentials to memory: ${credentials.join(', ')} detected. Record where the secret lives (env var, vault path), never its value.`, credential_patterns: credentials }
  const indexIssue = memoryIndexBodyIssue(path, body)
  return indexIssue === undefined ? undefined : { ok: false, error: indexIssue }
}

export const agentMemoryAppend = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const section = optionalString(inputs, 'section'), path = requiredString(inputs, 'path'), body = requiredString(inputs, 'body')
    const rejection = memoryWriteRejection(path, body)
    if (rejection) return rejection
    const result = await memory.append(normalizeScope(requiredString(inputs, 'scope')), path, body, { timestamp: optionalBoolean(inputs, 'timestamp', true), ...(section === undefined ? {} : { section }) })
    return { ok: true, scope: result.scope, path: result.path, appended_bytes: result.appendedBytes }
  })

export const agentMemoryList = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const selected = optionalString(inputs, 'scope'), scope = selected === undefined ? undefined : normalizeScope(selected), files = await memory.listFiles(scope)
    return { ok: true, scope: scope ?? 'all', count: files.length, files: files.map(f => ({ scope: f.scope, relative: f.path, bytes: f.bytes, description: f.description, type: f.type })) }
  })

export const agentMemorySearch = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const selected = optionalString(inputs, 'scope'), scope = selected === undefined ? undefined : normalizeScope(selected), query = requiredString(inputs, 'query')
    const hits = await memory.search(query, { limit: optionalInteger(inputs, 'limit', 20), ...(scope === undefined ? {} : { scope }) })
    return { ok: true, query, count: hits.length, hits }
  })

export const agentMemoryJournal = (inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> =>
  withMemory(context, options, async memory => {
    const note = requiredString(inputs, 'note'), rejection = memoryWriteRejection('journal', note)
    if (rejection) return rejection
    const result = await memory.journal(normalizeScope(requiredString(inputs, 'scope')), note)
    return { ok: true, scope: result.scope, path: result.path, appended_bytes: result.appendedBytes }
  })

export async function agentMemoryStatus(_inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<JsonObject> {
  const memory = await resolveMemory(context, options)
  if (!memory) return { ok: true, available: false }
  try {
    const s = await memory.status()
    return { ok: true, available: true, global_dir: s.globalDirectory, project_dir: s.projectDirectory ?? null, files_by_scope: s.filesByScope, total_files: s.totalFiles }
  } catch (error) { return { ok: false, error: errorMessage(error) } }
}

export async function agentMemoryLearn(inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<string> {
  return (await resolveSelfMemory(context, options)).learn(requiredString(inputs, 'observation'), requiredString(inputs, 'category') as AgentSelfMemoryLearningCategory, optionalString(inputs, 'importance') ?? 'medium')
}

export async function agentMemorySyncContext(_inputs: JsonObject, context: ToolExecutionContext, options: AgentMemoryToolsOptions): Promise<string> {
  await (await resolveSelfMemory(context, options)).syncProjectContext(typeof context.metadata.project_root === 'string' ? context.metadata.project_root : process.cwd())
  return 'Project context synced to agent memory.'
}

async function withMemory(context: ToolExecutionContext, options: AgentMemoryToolsOptions, op: (m: AgentMemory) => Promise<JsonObject>): Promise<JsonObject> {
  const memory = await resolveMemory(context, options)
  if (!memory) return { ok: false, error: 'agent memory not configured for this session' }
  try { return await op(memory) } catch (error) { return { ok: false, error: errorMessage(error) } }
}

const resolveMemory = async (ctx: ToolExecutionContext, opt: AgentMemoryToolsOptions): Promise<AgentMemory | undefined> =>
  opt.memory ?? (opt.resolveMemory ? await opt.resolveMemory(ctx) : undefined)

async function resolveSelfMemory(ctx: ToolExecutionContext, opt: AgentMemoryToolsOptions): Promise<AgentSelfMemory> {
  const resolved = opt.selfMemory ?? (opt.resolveSelfMemory ? await opt.resolveSelfMemory(ctx) : undefined)
  return resolved ?? getAgentSelfMemory(ctx.agentId ?? 'default', typeof ctx.metadata.project_root === 'string' ? ctx.metadata.project_root : undefined)
}
