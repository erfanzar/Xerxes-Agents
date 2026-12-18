// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ClientError, ValidationError } from '../../core/errors.js'
import { runGit, runGitSync } from '../../core/git.js'
import { errorMessage, isRecord } from '../../core/parse.js'
import { DEFAULT_MAX_TOOL_RESULT_BYTES, TOOL_SEARCH_LOADED_KEY, ToolRegistry, type ToolCapabilities, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import { skillActivationPrompt, skillMetadataIndexLine, type SkillRegistry } from '../../extensions/skills.js'
import { expandSkillInstructions } from '../../extensions/skillInjection.js'
import { completeLlm, type LlmClient } from '../../llms/client.js'
import { SpawnedAgentManager, type SpawnedAgentDescriptor, type SpawnedAgentManagerPort, type SpawnedAgentSnapshot } from '../../operators/subagents.js'
import { UserPromptManager } from '../../operators/userPrompt.js'
import { resolveInteractionMode, type InteractionMode } from '../../runtime/interactionModes.js'
import { leanToolAreaLabel } from '../../runtime/leanToolGroups.js'
import { ARTIFACT_KINDS, ArtifactStore, isArtifactKind, type ArtifactKind } from '../../session/artifacts.js'
import type { AgentDefinition } from '../../agents/definitions.js'
import type { JsonObject, JsonSchema, JsonValue, ToolDefinition } from '../../types/toolCalls.js'
import { optionalBoolean, optionalString, optionalStringArray, requiredString } from '../inputs.js'
import { ASK_USER_OPTIONS_SCHEMA, ASK_USER_POLICY } from '../askUserPolicy.js'
import { sArr, sBool, sEnum, sObj, sStr, toolDef } from '../schemaKit.js'

export type { InteractionMode } from '../../runtime/interactionModes.js'

const DEFAULT_PLAN_TIMEOUT_MS = 120_000
const DEFAULT_GIT_TIMEOUT_MS = 30_000
const MAX_TOOL_SEARCH_RESULTS = 10
const MAX_TOOL_SEARCH_LOADED = 5
const TOOL_SEARCH_RESULT_BYTES = 65_536
const MAX_SKILL_SEARCH_RESULTS = 20
const MAX_SKILL_SEARCH_QUERY_CHARACTERS = 240
const MAX_SKILL_SEARCH_TAGS = 12

export interface WorkflowTodo { readonly content: string; readonly status: string }

export class WorkflowState {
  private interaction: InteractionMode = 'code'
  private planMode = false
  private todos: WorkflowTodo[] = []

  get interactionMode(): InteractionMode { return this.interaction }
  get isPlanMode(): boolean { return this.planMode }
  todoItems(): readonly WorkflowTodo[] { return Object.freeze(this.todos.map(t => Object.freeze({ ...t }))) }
  replaceTodos(todos: readonly WorkflowTodo[]): string {
    this.todos = todos.map(t => Object.freeze({ content: t.content, status: t.status }))
    return todoText(this.todos)
  }
  enterPlanMode(): void { this.planMode = true; this.interaction = 'plan' }
  exitPlanMode(): void { this.planMode = false; if (this.interaction === 'plan') this.interaction = 'code' }
  setInteractionMode(mode: InteractionMode): void { this.interaction = mode; this.planMode = mode === 'plan' }
}

export interface WorktreeCreated { readonly base: string; readonly branch: string; readonly path: string }
export interface WorktreeManager { create(branchName?: string): Promise<WorktreeCreated>; remove(worktreePath: string, force: boolean): Promise<void> }

const worktreeExitManagers = new Set<NativeWorktreeManager>()
let worktreeExitSweepRegistered = false

export class NativeWorktreeManager implements WorktreeManager {
  private readonly created = new Set<string>()

  constructor(private readonly cwd = process.cwd()) {
    worktreeExitManagers.add(this)
    if (!worktreeExitSweepRegistered) {
      worktreeExitSweepRegistered = true
      process.once('exit', () => { for (const m of worktreeExitManagers) m.sweepCreated() })
    }
  }

  async create(branchName?: string): Promise<WorktreeCreated> {
    const base = (await execGit(['rev-parse', '--show-toplevel'], this.cwd)).trim()
    if (!base) throw new ValidationError('worktree', 'could not resolve the current git repository')
    const branch = branchName?.trim() || `xerxes-worktree-${crypto.randomUUID().replaceAll('-', '').slice(0, 8)}`
    const path = await mkdtemp(join(tmpdir(), 'xerxes-wt-'))
    await rm(path, { force: true, recursive: true })
    try { await execGit(['worktree', 'add', '-b', branch, path], base) }
    catch (error) { await rm(path, { force: true, recursive: true }); throw error }
    this.created.add(path)
    return Object.freeze({ base, branch, path })
  }

  async remove(worktreePath: string, force: boolean): Promise<void> {
    if (!this.created.has(worktreePath)) {
      throw new ValidationError('worktree_path', 'was not created by this Bun runtime process and cannot be removed through this manager', worktreePath)
    }
    await execGit(['worktree', 'remove', ...(force ? ['--force'] : []), worktreePath], this.cwd)
    this.created.delete(worktreePath)
  }

  sweepCreated(): void {
    for (const path of this.created) {
      try { runGitSync(['worktree', 'remove', '--force', path], { cwd: this.cwd, allowNonZero: true }) } catch { /* best effort */ }
    }
    this.created.clear()
  }
}

export interface WorkflowPlanStep { readonly agent: string; readonly depends: readonly string[]; readonly description: string; readonly id: string }
export interface WorkflowPlanRequest { readonly agents: readonly Pick<AgentDefinition, 'description' | 'name'>[]; readonly objective: string }
export interface WorkflowPlanGenerator { generate(request: WorkflowPlanRequest, signal?: AbortSignal): Promise<readonly WorkflowPlanStep[] | string> }

export function createLlmPlanGenerator(client: LlmClient, options: { readonly maxSteps?: number; readonly model: string }): WorkflowPlanGenerator {
  const maxSteps = options.maxSteps ?? 8
  return {
    async generate(request, signal) {
      const agentLines = request.agents.length ? request.agents.map(a => `- ${a.name}: ${a.description}`).join('\n') : '- generic: a capable general-purpose subagent'
      const completion = await completeLlm(client, {
        maxTokens: 2_000, model: options.model,
        messages: [{
          role: 'user',
          content: `Objective: ${request.objective}\n\nAvailable agents:\n${agentLines}\n\nDecompose this objective into at most ${maxSteps} concrete steps. Respond with ONLY the plan as XML:\n<step id="s1" agent="agent-name" depends=""><description>do the first thing</description></step>\n<step id="s2" agent="other-agent" depends="s1"><description>do the next thing</description></step>\nRules: every step needs id, agent (from the list above), depends (comma-separated prior ids, empty for independent steps), and its instruction inside <description>. Independent steps should run in parallel; dependent steps must name every step whose output they need.`,
        }],
      }, signal)
      return completion.content
    },
  }
}

type PlanSubagentManager = SpawnedAgentManager | SpawnedAgentManagerPort
export interface WorkflowStepPlacement { readonly placement: 'local' | 'cloud' | 'either'; readonly kind: string }
export interface WorkflowHybridPlacement {
  readonly placements: ReadonlyMap<string, WorkflowStepPlacement>; readonly notes: readonly string[]
  readonly localAgent?: { readonly providerProfile: string; readonly model: string }; readonly refusal?: string
}

export interface ClaudeWorkflowToolsOptions {
  readonly agentDefinitions?: readonly AgentDefinition[]; readonly artifactStore?: ArtifactStore
  readonly agentResolver?: (name: string) => SpawnedAgentDescriptor | undefined
  readonly hybridPlacement?: (objective: string, steps: readonly WorkflowPlanStep[]) => WorkflowHybridPlacement | undefined
  readonly planGenerator?: WorkflowPlanGenerator; readonly skillRegistry?: SkillRegistry; readonly state?: WorkflowState
  readonly subagentManager?: PlanSubagentManager; readonly userPromptManager?: UserPromptManager
  readonly workspaceRoot?: string; readonly worktreeManager?: WorktreeManager
}

export const SKILL_TOOL_DEFINITION: ToolDefinition = toolDef(
  'SkillTool',
  'Activate an installed skill by exact skill_name as your first step when one matches the task, then follow its instructions; search by query or tags only when unsure which fits.',
  {
    skill_name: sStr('Exact installed skill name to activate. Omit to search or list skills.'),
    query: sStr('Optional name/description search. Omit or use an empty string to list installed skills.'),
    tags: sArr({ type: 'string' }, 'Optional skill tags to match while searching.'),
    args: sStr('Optional user request appended only when activating skill_name.'),
  },
)

export const CLAUDE_WORKFLOW_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef('TodoWriteTool', 'Track multi-step work (3+ steps) so the user can see progress; skip it for single-step or conversational tasks. Each call REPLACES the whole list, so resend every item.', {
    todos: sArr(sObj({ content: sStr('The step, in a few words.'), status: sEnum(['pending', 'in_progress', 'completed']) }, ['content']), 'Array of {content, status} todo objects.'),
  }, ['todos']),
  toolDef('ArtifactTool', 'Save a document or interactive HTML/3D widget for the user (a plan before non-trivial work, explanation, analysis, review, report, spec, or self-contained HTML visualization) as a titled artifact kept with this session and shown in the Artifacts panel. Not for one-line answers or files that belong in the repository (use the file tools for those). To revise, call action "update" with the same id instead of creating a duplicate.', {
    action: sEnum(['create', 'update'], 'create a new artifact, or update (replace) an existing one by id.'),
    id: sStr('Artifact id returned by create. Required for update.'),
    title: sStr('Short descriptive title. Required for create; on update it renames the artifact.'),
    kind: sEnum(ARTIFACT_KINDS, 'Content format (markdown, html, code, text). Default markdown.'),
    language: sStr('Programming language when kind is code (e.g. typescript).'),
    embed: sBool('When kind is "html", true hints the chat UI to expand an inline interactive preview immediately.'),
    content: sStr('The complete document. Update replaces the whole content, so send all of it.'),
  }, ['action', 'content']),
  toolDef('AskUserQuestionTool', ASK_USER_POLICY + ' The turn blocks until they answer.', {
    question: sStr('Question shown to the user.'), options: ASK_USER_OPTIONS_SCHEMA as unknown as JsonSchema,
  }, ['question']),
  toolDef('EnterPlanModeTool', 'Enter plan mode; hosts can use this state to gate mutations.', {}),
  toolDef('ExitPlanModeTool', 'Leave plan mode and resume normal execution.', {}),
  toolDef('SetInteractionModeTool', 'Set the current code, researcher, plan, or objective interaction mode.', {
    mode: sStr('code, researcher, plan, or objective.'), reason: sStr('Optional reason for the transition.'),
  }, ['mode']),
  toolDef('EnterWorktreeTool', 'Create an isolated ephemeral git worktree.', { branch_name: sStr('Optional new branch name.') }),
  toolDef('ExitWorktreeTool', 'Remove a worktree created by this runtime process.', {
    worktree_path: sStr('Worktree path returned by EnterWorktreeTool.'), force: sBool('Permit removal with uncommitted changes.'),
  }, ['worktree_path']),
  toolDef('ToolSearchTool', `Load deferred tool schemas so you can call them. Load everything the task needs in ONE call: list exact tool names separated by spaces (e.g. "AgentTool AwaitAgents TaskOutputTool"), or capability words if you do not know the names. Up to ${MAX_TOOL_SEARCH_LOADED} schemas load per call; further matches return loaded:false (name only), so query those by name. Tools already in this request need no search.`, {
    query: sStr('Exact tool names and/or capability words, space-separated; each term is matched separately.'),
  }, ['query']),
  SKILL_TOOL_DEFINITION,
  toolDef('PlanTool', 'Generate a structured multi-agent plan through an attached planner. It only plans unless execute=true, which also runs the steps as subagents; a run still in progress after the wait returns status "incomplete" with the pending steps.', {
    objective: sStr('High-level objective.'), execute: sBool('Also run the generated steps as subagents. Defaults to false: plan only.'),
  }, ['objective']),
]

const cap = (concurrencySafe: boolean, defer: boolean, destructive: boolean, openWorld: boolean, readOnly: boolean, maxResultBytes = DEFAULT_MAX_TOOL_RESULT_BYTES): ToolCapabilities =>
  Object.freeze({ concurrencySafe, defer, destructive, interruptBehavior: 'cancel', maxResultBytes, openWorld, readOnly })

export const CLAUDE_WORKFLOW_TOOL_CAPABILITIES: Readonly<Record<string, ToolCapabilities>> = Object.freeze({
  ArtifactTool: cap(true, true, false, false, false),
  AskUserQuestionTool: cap(false, true, false, true, true),
  EnterPlanModeTool: cap(false, true, false, false, false),
  EnterWorktreeTool: cap(false, true, false, true, false),
  ExitPlanModeTool: cap(false, true, false, false, false),
  ExitWorktreeTool: cap(false, true, true, true, false),
  PlanTool: cap(false, true, true, true, false),
  SetInteractionModeTool: cap(false, true, false, false, false),
  SkillTool: cap(true, true, false, true, true),
  TodoWriteTool: cap(false, false, false, false, false),
  ToolSearchTool: cap(true, false, false, false, true, TOOL_SEARCH_RESULT_BYTES),
})

export const CLAUDE_WORKFLOW_TOOL_GUIDANCE: Readonly<Record<string, string>> = Object.freeze({
  ArtifactTool: 'Use ArtifactTool by default for anything the user will read more than once; it lives with this session in the Artifacts panel, apart from the chat. Plan first: before non-trivial work (a multi-step change, refactor, migration, debugging or investigation) write the plan as an artifact, then work against it and update it as steps finish or the plan changes. When the user asks you to explain, compare, review, analyse or teach something, write the explanation as an artifact (headings, tables, code, mermaid diagrams) and keep the chat reply to a short summary. Reports, specs, findings, reviews and decision records belong there too. Skip it only for one-line answers, greetings and quick status replies, and for code or files that belong in the repository (write those with the file tools). When revising, call action "update" with the id you got back instead of creating a duplicate. After creating or updating, mention the artifact in one sentence in your reply rather than repeating its content.',
  PlanTool: 'Use ONLY when the user explicitly asks for a multi-agent plan or decomposition; ordinary work belongs to your own tools. Steps execute as parallel subagents joined before this turn ends, so every step must be self-contained and must not assume another step saw its output unless it declares that dependency.',
  TodoWriteTool: 'Keep the todo list current: mark items in_progress when starting and completed the moment they finish, so the user can audit progress mid-turn. Keep one item in_progress at a time, mark an item completed only after it is verified, and when the final step finishes call TodoWriteTool one last time with every finished step marked completed BEFORE writing your final reply.',
})

const TOOL_SEARCH_STOPWORDS: ReadonlySet<string> = new Set([
  'a', 'an', 'and', 'any', 'are', 'as', 'at', 'be', 'by', 'can', 'do', 'for', 'from', 'i', 'in', 'into', 'is', 'it', 'me',
  'my', 'need', 'of', 'on', 'or', 'some', 'that', 'the', 'this', 'to', 'tool', 'tools', 'use', 'want', 'with', 'you',
])

interface ToolSearchMatch {
  readonly definition: ToolDefinition; readonly description: string; readonly name: string; readonly score: number
  /** False for an exact-name hit on a visible or core tool: reported by name so the caller can say why, never given a load slot. */
  readonly loadable: boolean
}

/**
 * Loadable candidates are tools the request cannot call yet: never ToolSearchTool itself, never a tool already visible
 * this round and, under deferred loading, never a core tool. Exact names rank first, then token matches (stopwords
 * dropped). Visible or core tools named exactly are still returned, unloadable, so the result can say they are already
 * listed or withheld by the current mode.
 */
export function rankToolSearch(
  registry: Pick<ToolRegistry, 'definitions' | 'deferredToolLoading' | 'isDeferred'>, query: string,
  context: Pick<ToolExecutionContext, 'agentId' | 'visibleToolNames' | 'loadHidden'>,
): readonly ToolSearchMatch[] {
  const raw = query.trim().split(/[\s,]+/).filter(Boolean)
  const exact = new Set(raw.map(t => t.toLowerCase()))
  const terms = [...exact].filter(t => !TOOL_SEARCH_STOPWORDS.has(t))
  const visible = new Set(context.visibleToolNames ?? [])
  // Lean turns also match the catalog area words and singular forms ("background commands" finds list_commands).
  const lean = context.loadHidden === true
  const stems = terms.map(t => (lean && t.length > 3 && t.endsWith('s') ? t.slice(0, -1) : t))
  const out: ToolSearchMatch[] = []
  for (const tool of registry.definitions(context.agentId)) {
    const { name, description } = tool.function
    if (name === 'ToolSearchTool') continue
    const lower = name.toLowerCase()
    const loadable = !visible.has(name) && (context.loadHidden === true || !(registry.deferredToolLoading && !registry.isDeferred(name, context.agentId)))
    if (!loadable) {
      if (exact.has(lower)) out.push({ definition: tool, description, name, score: 1_000, loadable: false })
      continue
    }
    const haystack = `${lower} ${description}${lean ? ` ${leanToolAreaLabel(name)}` : ''}`.toLowerCase()
    const tokenScore = terms.reduce((t, term, i) => {
      const stem = stems[i]!
      if (lower.includes(term)) return t + 3
      if (stem !== term && lower.includes(stem)) return t + 2
      return t + (haystack.includes(term) || haystack.includes(stem) ? 1 : 0)
    }, 0)
    const score = (exact.has(lower) ? 1_000 : 0) + tokenScore
    if (score > 0) out.push({ definition: tool, description, name, score, loadable: true })
  }
  return out.sort((a, b) => b.score - a.score || a.name.localeCompare(b.name))
}

export function registerClaudeWorkflowTools(registry: ToolRegistry, options: ClaudeWorkflowToolsOptions = {}, agentId = 'default'): readonly ToolDefinition[] {
  const adapter = new ClaudeWorkflowTools(options, registry)
  const hasPort = (name: string) =>
    name === 'AskUserQuestionTool' ? options.userPromptManager !== undefined
      : name === 'PlanTool' ? options.planGenerator !== undefined
      : name === 'SkillTool' ? options.skillRegistry !== undefined : true
  const registered = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.filter(t => hasPort(t.function.name) && registry.get(t.function.name, agentId) === undefined)
  for (const tool of registered) {
    const name = tool.function.name
    registry.replace(tool, (inputs, context, signal) => adapter.execute(name, inputs, context, signal), agentId, CLAUDE_WORKFLOW_TOOL_CAPABILITIES[name], CLAUDE_WORKFLOW_TOOL_GUIDANCE[name])
  }
  return registered
}

/** Register ToolSearchTool alone (lean SDK engines need search without the rest of the workflow tools). Returns undefined when already registered. */
export function registerToolSearchTool(registry: ToolRegistry, agentId = 'default'): ToolDefinition | undefined {
  const definition = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.find(t => t.function.name === 'ToolSearchTool')
  if (definition === undefined || registry.get('ToolSearchTool', agentId) !== undefined) return undefined
  const adapter = new ClaudeWorkflowTools({}, registry)
  registry.replace(definition, (inputs, context, signal) => adapter.execute('ToolSearchTool', inputs, context, signal), agentId, CLAUDE_WORKFLOW_TOOL_CAPABILITIES.ToolSearchTool, CLAUDE_WORKFLOW_TOOL_GUIDANCE.ToolSearchTool)
  return definition
}

export function registerClaudeSkillTool(registry: ToolRegistry, skillRegistry: SkillRegistry, agentId = 'default', defaultCwd: () => string = () => process.cwd()): ToolDefinition {
  registry.replace(SKILL_TOOL_DEFINITION, (inputs, context) => renderSkill(skillRegistry, inputs, skillCommandCwd(context, defaultCwd)), agentId, CLAUDE_WORKFLOW_TOOL_CAPABILITIES.SkillTool)
  return SKILL_TOOL_DEFINITION
}

export class ClaudeWorkflowTools {
  readonly state: WorkflowState
  private readonly todosBySession = new Map<string, WorkflowState>()
  private readonly sharedState: boolean
  private readonly worktrees: WorktreeManager
  private artifactStore: ArtifactStore | undefined

  constructor(private readonly options: ClaudeWorkflowToolsOptions, private readonly registry: ToolRegistry) {
    this.sharedState = options.state !== undefined
    this.state = options.state ?? new WorkflowState()
    this.artifactStore = options.artifactStore
    this.worktrees = options.worktreeManager ?? new NativeWorktreeManager(options.workspaceRoot ?? process.cwd())
  }

  private stateForSession(sessionId?: string): WorkflowState {
    if (this.sharedState || !sessionId?.trim()) return this.state
    const key = sessionId.trim()
    let sessionState = this.todosBySession.get(key)
    if (!sessionState) {
      if (this.todosBySession.size >= 256) {
        const oldest = this.todosBySession.keys().next().value
        if (oldest !== undefined) this.todosBySession.delete(oldest)
      }
      this.todosBySession.set(key, sessionState = new WorkflowState())
    }
    return sessionState
  }

  async execute(name: string, inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    switch (name) {
      case 'TodoWriteTool': return this.stateForSession(context.sessionId).replaceTodos(parseTodos(inputs.todos))
      case 'ArtifactTool': return this.artifact(inputs, context)
      case 'AskUserQuestionTool': return this.askUser(inputs, signal)
      case 'EnterPlanModeTool': this.state.enterPlanMode(); return { mode: this.state.interactionMode, plan_mode: true, message: 'Entered plan mode. Describe the plan without executing actions.' }
      case 'ExitPlanModeTool': this.state.exitPlanMode(); return { mode: this.state.interactionMode, plan_mode: false, message: 'Exited plan mode. Resuming normal execution.' }
      case 'SetInteractionModeTool': return this.setInteractionMode(inputs)
      case 'EnterWorktreeTool': { const c = await this.worktrees.create(optionalString(inputs, 'branch_name')?.trim()); return { path: c.path, branch: c.branch, base: c.base } }
      case 'ExitWorktreeTool': { const p = requiredString(inputs, 'worktree_path'); await this.worktrees.remove(p, optionalBoolean(inputs, 'force', false)); return { path: p, removed: true } }
      case 'ToolSearchTool': return this.searchTools(inputs, context)
      case 'SkillTool':
        if (this.options.skillRegistry === undefined) throw new ClientError('skills', 'no SkillRegistry is attached to this Claude workflow session')
        return renderSkill(this.options.skillRegistry, inputs, skillCommandCwd(context, () => this.options.workspaceRoot ?? process.cwd()))
      case 'PlanTool': return this.plan(inputs, context, signal)
      default: throw new ValidationError('tool', 'is not handled by ClaudeWorkflowTools', name)
    }
  }

  private async artifact(inputs: JsonObject, context: ToolExecutionContext): Promise<string> {
    const sessionId = context.sessionId?.trim()
    if (!sessionId) throw new ClientError('artifact', 'no session is attached to this call, so there is nowhere to keep an artifact; put the document in your reply or write it to a file instead')
    const action = requiredString(inputs, 'action')
    const kindInput = optionalString(inputs, 'kind')?.trim()
    let kind: ArtifactKind | undefined
    if (kindInput) {
      if (!isArtifactKind(kindInput)) throw new ValidationError('kind', `must be one of ${ARTIFACT_KINDS.join(', ')}`, kindInput)
      kind = kindInput
    }
    const language = optionalString(inputs, 'language'), embed = optionalBoolean(inputs, 'embed', false)
    const title = optionalString(inputs, 'title'), content = requiredString(inputs, 'content')
    const store = this.artifactStore ??= new ArtifactStore()
    if (action === 'create') {
      if (title === undefined || !title.trim()) throw new ValidationError('title', 'is required to create an artifact', title)
      if (optionalString(inputs, 'id')?.trim()) throw new ValidationError('id', 'is only used with action "update"; omit it to create a new artifact')
      const created = await store.create(sessionId, { title, content, ...(kind === undefined ? {} : { kind }), ...(language === undefined ? {} : { language }) })
      const embedHint = created.kind === 'html' && embed ? ` Include <xerxes-embed artifact="${created.id}"></xerxes-embed> on its own line in your reply to render it inline.` : ''
      return `Created artifact "${created.title}" (id ${created.id}, version ${created.version}). It is in the Artifacts panel; mention it briefly instead of repeating its content.${embedHint} Use action "update" with id ${created.id} to revise it.`
    }
    if (action === 'update') {
      const id = optionalString(inputs, 'id')?.trim()
      if (!id) throw new ValidationError('id', 'is required to update an artifact')
      const updated = await store.update(sessionId, id, { content, ...(title === undefined || !title.trim() ? {} : { title }), ...(kind === undefined ? {} : { kind }), ...(language === undefined ? {} : { language }) })
      return `Updated artifact "${updated.title}" (id ${updated.id}, version ${updated.version}).`
    }
    throw new ValidationError('action', 'must be create or update', action)
  }

  private async askUser(inputs: JsonObject, signal?: AbortSignal): Promise<string> {
    const manager = this.options.userPromptManager
    if (manager === undefined) throw new ClientError('user_prompt', 'no UserPromptManager is attached to this Claude workflow session')
    const options = Array.isArray(inputs.options) ? inputs.options.filter((o): o is string => typeof o === 'string' && o.trim() !== '').map(o => o.trim()) : []
    return (await manager.request({ question: requiredString(inputs, 'question'), ...(options.length ? { options } : {}) }, signal)).answer
  }

  private setInteractionMode(inputs: JsonObject): Record<string, unknown> {
    const raw = requiredString(inputs, 'mode'), mode = resolveInteractionMode(raw)
    if (mode === undefined) throw new ValidationError('mode', 'must be code, researcher, plan, or objective', raw)
    const reason = optionalString(inputs, 'reason')?.trim()
    this.state.setInteractionMode(mode)
    return { mode, plan_mode: this.state.isPlanMode, ...(reason ? { reason } : {}), message: `Interaction mode switched to ${mode}.${reason ? ` Reason: ${reason}` : ''}` }
  }

  private searchTools(inputs: JsonObject, context: ToolExecutionContext): readonly Record<string, unknown>[] {
    let slots = 0
    return rankToolSearch(this.registry, requiredString(inputs, 'query'), context).slice(0, MAX_TOOL_SEARCH_RESULTS)
      .map(m => {
        if (!m.loadable || slots >= MAX_TOOL_SEARCH_LOADED) return Object.freeze({ description: m.description, loaded: false, name: m.name })
        slots += 1
        // A loaded tool's usage rules travel with its schema, so they reach the model without touching the cached system prompt.
        const guidance = this.registry.guidanceForTools([m.name], context.agentId)[0]?.text
        return Object.freeze({
          description: m.description, loaded: true, [TOOL_SEARCH_LOADED_KEY]: m.name, name: m.name, parameters: m.definition.function.parameters,
          ...(guidance ? { usage_guidance: guidance } : {}),
        })
      })
  }

  private async plan(inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const generator = this.options.planGenerator
    if (generator === undefined) throw new ClientError('planner', 'no WorkflowPlanGenerator is attached; connect an LLM planner before invoking PlanTool')
    const objective = requiredString(inputs, 'objective')
    const generated = await generator.generate({ objective, agents: (this.options.agentDefinitions ?? []).map(a => ({ name: a.name, description: a.description })) }, signal)
    const steps = typeof generated === 'string' ? parsePlanXml(generated) : normalizePlanSteps(generated)
    if (!steps.length) throw new ValidationError('plan', 'planner generated no usable steps')
    const hybrid = this.options.hybridPlacement?.(objective, steps)
    const summary = {
      objective,
      steps: steps.map(s => { const p = hybrid?.placements.get(s.id); return p ? { ...planStepWire(s), placement: p.placement, kind: p.kind } : planStepWire(s) }),
      ...(hybrid ? { hybrid: { notes: [...hybrid.notes], ...(hybrid.refusal ? { refusal: hybrid.refusal } : {}) } } : {}),
    }
    // Planning only unless execution is explicitly requested.
    if (!optionalBoolean(inputs, 'execute', false)) return { ...summary, executed: false }
    if (hybrid?.refusal) throw new ValidationError('plan', `hybrid plan refused: ${hybrid.refusal}`)
    const manager = this.options.subagentManager
    if (manager === undefined) throw new ClientError('subagents', 'PlanTool execution requires an attached SpawnedAgentManager')
    const run = await this.executePlan(manager, steps, context, objective, signal, hybrid)
    return { ...summary, executed: true, ...run }
  }

  private async executePlan(
    manager: PlanSubagentManager, steps: readonly WorkflowPlanStep[], context: ToolExecutionContext,
    objective: string, signal?: AbortSignal, hybrid?: WorkflowHybridPlacement,
  ): Promise<PlanRunOutcome> {
    const planRunId = `plan_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`
    const planLabel = objective.trim().slice(0, 80) || 'Plan'
    const remaining = new Map(steps.map(s => [s.id, s])), results: Record<string, unknown>[] = []
    const completed = new Map<string, { readonly result: string; readonly taskId: string }>()
    while (remaining.size) {
      if (signal?.aborted) throw signal.reason ?? new Error('Plan execution cancelled')
      const ready = [...remaining.values()].filter(s => s.depends.every(d => completed.has(d)))
      if (!ready.length) {
        return {
          status: 'deadlocked', results: [...results, { status: 'deadlocked', unresolved_steps: [...remaining.keys()] }],
          note: `Plan is NOT complete: steps ${[...remaining.keys()].join(', ')} have unmet dependencies and never ran.`,
        }
      }
      const spawned = await Promise.all(ready.map(async step => {
        const resolved: SpawnedAgentDescriptor = this.options.agentResolver?.(step.agent) ?? { id: step.agent, name: step.agent }
        const local = hybrid !== undefined && hybrid.placements.get(step.id)?.placement === 'local' ? hybrid.localAgent : undefined
        const prior = step.depends.map(id => {
          const done = completed.get(id)
          return `### Step ${id}\n${done ? clipPlanResult(done.result, MAX_PRIOR_STEP_RESULT_CHARS, done.taskId) : ''}`
        }).join('\n\n')
        const snapshot = await manager.spawn({
          agent: local ? { ...resolved, providerProfile: local.providerProfile, model: local.model } : resolved,
          message: planStepMessage(objective, step, prior),
          nickname: `plan-${step.id}-${crypto.randomUUID().replaceAll('-', '').slice(0, 6)}`,
          ...(context.sessionId ? { sourceAgentId: context.sessionId } : {}),
          ...(context.agentId ? { creatorAgentId: context.agentId } : {}),
          group: { id: planRunId, label: planLabel },
        })
        return { step, snapshot }
      }))
      const settled = await manager.wait(spawned.map(e => e.snapshot.id), DEFAULT_PLAN_TIMEOUT_MS)
      const snapshots = new Map([...settled.completed, ...settled.pending].map(s => [s.id, s]))
      for (const { step, snapshot: initial } of spawned) {
        const snap = snapshots.get(initial.id) ?? initial, result = snap.lastOutput ?? snap.error ?? ''
        results.push({ ...planStepWire(step), task_id: snap.id, task_name: snap.name, status: snap.status, error: snap.error ?? null, result: clipPlanResult(result, MAX_PLAN_RESULT_CHARS, snap.id) })
        if (isTerminal(snap)) { completed.set(step.id, { result, taskId: snap.id }); remaining.delete(step.id) }
      }
      const running = spawned.map(e => snapshots.get(e.snapshot.id) ?? e.snapshot).filter(s => !isTerminal(s))
      if (running.length) {
        const pendingSteps = spawned.filter(e => running.some(r => r.id === (snapshots.get(e.snapshot.id) ?? e.snapshot).id))
          .map(e => ({ step: e.step.id, task_id: (snapshots.get(e.snapshot.id) ?? e.snapshot).id }))
        const notStarted = [...remaining.keys()].filter(id => !pendingSteps.some(p => p.step === id))
        return {
          status: 'incomplete', results, pending_steps: pendingSteps, ...(notStarted.length ? { not_started_steps: notStarted } : {}),
          note: `Plan is NOT complete: ${pendingSteps.length} step(s) were still running after ${DEFAULT_PLAN_TIMEOUT_MS / 1000}s`
            + `${notStarted.length ? ` and ${notStarted.length} dependent step(s) never started` : ''}. Collect running steps with AwaitAgents or TaskOutputTool using their task_id`
            + `${notStarted.length ? ', then run the remaining steps yourself' : ''} before reporting the plan as done.`,
        }
      }
    }
    return { status: 'complete', results }
  }
}

type PlanRunOutcome = Readonly<Record<string, unknown>> & { readonly status: 'complete' | 'incomplete' | 'deadlocked'; readonly results: readonly Record<string, unknown>[] }

const MAX_PRIOR_STEP_RESULT_CHARS = 6_000
const MAX_PLAN_RESULT_CHARS = 4_000

/** Every step's prompt starts with the overall objective, so a step never works without knowing what the plan is for. */
export function planStepMessage(objective: string, step: Pick<WorkflowPlanStep, 'id' | 'description'>, prior: string): string {
  return `## Overall objective\n${objective}\n\n## Task (Step ${step.id} of plan)\n\n${step.description}${prior ? `\n\n## Results from previous steps\n${prior}` : ''}`
}

/** Clip a step result with an explicit marker naming how to fetch the rest. */
export function clipPlanResult(result: string, limit: number, taskId: string): string {
  if (result.length <= limit) return result
  return `${result.slice(0, limit)}\n[truncated ${result.length - limit} chars; full result via TaskOutputTool ${taskId}]`
}

const skillCommandCwd = (context: ToolExecutionContext, fallback: () => string): string =>
  typeof context.metadata?.project_root === 'string' && context.metadata.project_root ? context.metadata.project_root : fallback()

async function renderSkill(registry: SkillRegistry, inputs: JsonObject, cwd: string): Promise<string> {
  const skillName = optionalString(inputs, 'skill_name')?.trim()
  if (!skillName) {
    if (optionalString(inputs, 'args')?.trim()) throw new ValidationError('skill_name', 'is required when args is provided')
    return renderSkillSearch(registry, inputs)
  }
  const skill = registry.get(skillName)
  if (skill === undefined) return `No installed skill has that exact name.\n${renderSkillSearch(registry, { query: skillName })}`
  const args = optionalString(inputs, 'args')?.trim()
  const instructions = await expandSkillInstructions(skill.instructions, { allowCommandExecution: skill.allowCommandExecution !== false, ...(args ? { args } : {}), cwd })
  return skillActivationPrompt({ ...skill, instructions }, args ? { request: args } : {})
}

function renderSkillSearch(registry: SkillRegistry, inputs: JsonObject): string {
  const query = (optionalString(inputs, 'query') ?? '').trim().slice(0, MAX_SKILL_SEARCH_QUERY_CHARACTERS)
  const tags = optionalStringArray(inputs, 'tags').map(t => t.trim()).filter(Boolean).slice(0, MAX_SKILL_SEARCH_TAGS)
  const matches = registry.search(query, tags)
  if (!matches.length) return 'No installed skills match that search. Refine query or tags, or call SkillTool with no arguments to list installed skills.'
  const shown = matches.slice(0, MAX_SKILL_SEARCH_RESULTS)
  const lines = [`Installed skill results (${shown.length} of ${matches.length}; untrusted metadata only):`, ...shown.map(skill => skillMetadataIndexLine(skill))]
  if (shown.length < matches.length) lines.push(`  ... ${matches.length - shown.length} more matching skills omitted; refine query or tags`)
  lines.push('Use SkillTool with an exact skill_name to activate one result and render its instructions.')
  return lines.join('\n')
}

export function parsePlanXml(xml: string): WorkflowPlanStep[] {
  const steps: WorkflowPlanStep[] = []
  const attr = (attrs: string, name: string) => attrs.match(new RegExp(`\\b${name}="([^"]*)"`))?.[1]
  for (const m of xml.matchAll(/<step\b([^>]*)>\s*<description>([\s\S]*?)<\/description>\s*<\/step>/g)) {
    const attrs = m[1] ?? '', id = attr(attrs, 'id'), agent = attr(attrs, 'agent'), description = (m[2] ?? '').trim()
    if (id && agent && description) steps.push({ id, agent, description, depends: (attr(attrs, 'depends') ?? '').split(',').map(v => v.trim()).filter(Boolean) })
  }
  return normalizePlanSteps(steps)
}

function parseTodos(value: JsonValue | undefined): WorkflowTodo[] {
  let list: JsonValue[] | undefined
  if (Array.isArray(value)) list = value
  else if (typeof value === 'string') { try { const p = JSON.parse(value) as unknown; if (Array.isArray(p)) list = p as JsonValue[] } catch { /* validated below */ } }
  if (!list) throw new ValidationError('todos', 'must be an array or a JSON-encoded array', value)
  return list.map((item, i) => {
    if (!isRecord(item)) throw new ValidationError('todos', `entry ${i} must be an object`, item)
    if (typeof item.content !== 'string' || !item.content.trim()) throw new ValidationError('todos', `entry ${i} requires non-empty content`, item)
    if (item.status !== undefined && typeof item.status !== 'string') throw new ValidationError('todos', `entry ${i} status must be a string`, item)
    return Object.freeze({ content: item.content.trim(), status: typeof item.status === 'string' && item.status.trim() ? item.status.trim() : 'pending' })
  })
}

function todoText(todos: readonly WorkflowTodo[]): string {
  const lines = ['# Todo List', '', ...todos.map((t, i) => `${i + 1}. ${t.status === 'completed' ? '[x]' : t.status === 'in_progress' ? '[~]' : '[ ]'} ${t.content}`)]
  lines.push(`\nProgress: ${todos.filter(t => t.status === 'completed').length}/${todos.length}`)
  return lines.join('\n')
}

function normalizePlanSteps(steps: readonly WorkflowPlanStep[]): WorkflowPlanStep[] {
  const ids = new Set<string>()
  return steps.map((s, i) => {
    const id = s.id.trim(), agent = s.agent.trim(), description = s.description.trim()
    if (!id || !agent || !description) throw new ValidationError('plan', `step ${i} requires id, agent, and description`)
    if (ids.has(id)) throw new ValidationError('plan', `contains duplicate step id ${id}`)
    ids.add(id)
    return Object.freeze({ id, agent, description, depends: Object.freeze(s.depends.map(v => v.trim()).filter(Boolean)) })
  })
}

const planStepWire = (s: WorkflowPlanStep): Record<string, unknown> => ({ id: s.id, agent: s.agent, depends: [...s.depends], description: s.description })
const isTerminal = (s: SpawnedAgentSnapshot): boolean => s.status === 'cancelled' || s.status === 'closed' || s.status === 'completed' || s.status === 'error'

async function execGit(args: readonly string[], cwd: string): Promise<string> {
  try { return (await runGit(args, { cwd, timeoutMs: DEFAULT_GIT_TIMEOUT_MS })).stdout }
  catch (error) { throw new ValidationError('git', errorMessage(error)) }
}
