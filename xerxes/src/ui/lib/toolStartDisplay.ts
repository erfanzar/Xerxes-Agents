// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const MAX_INLINE_AGENTS = 8
const MAX_FALLBACK_CHARS = 96
// Must stay <= formatToolCall's 64-char clamp so compactPath keeps the tail
// filename (`…/parent/SKILL.md`) instead of getting sliced mid-filename.
const MAX_PATH_PREVIEW_CHARS = 60

export interface ToolStartDisplay {
  context: string
}

export function summarizeToolStartDisplay(name: string, context: string, verboseArgs?: string): ToolStartDisplay {
  const toolName = normalToolName(name)

  if (toolName === 'spawnagents') {
    return summarizeSpawnAgents(context, verboseArgs)
  }

  if (toolName === 'workflow') {
    // Never the script: only the run's name, which the roster keys on.
    const parsed = parseObject(verboseArgs || context) ?? parseObject(context)
    const label = typeof parsed?.name === 'string' && parsed.name.trim() ? parsed.name.trim().slice(0, 80) : 'Workflow'
    return { context: `run: ${label}` }
  }

  const swarmSummary = summarizeSwarmTool(toolName, context, verboseArgs)
  if (swarmSummary !== null) {
    return { context: swarmSummary }
  }

  const domainSummary = summarizeDomainTool(toolName, context, verboseArgs)
  if (domainSummary !== null) {
    return { context: domainSummary }
  }

  const fileOperation = summarizeFileOperation(toolName, context, verboseArgs)
  if (fileOperation) {
    return fileOperation
  }

  const raw = verboseArgs || context
  const parsed = parseObject(raw) ?? parseObject(context)

  if (parsed) {
    return { context: summarizeStructuredArgs(toolName, parsed, context) }
  }

  // OpenTUI keeps tool calls as Grok-style one-line rows. A non-JSON
  // context can already be a useful daemon-provided label; raw argument
  // blobs are never carried into the persistent transcript.
  if (/^\s*[{[]/.test(context || raw)) {
    // Older daemons bounded arguments before summarizing. Recover only complete
    // JSON string fields; never echo a broken payload or its content fields.
    const fields: Record<string, unknown> = {}
    for (const match of (context || raw).matchAll(/"(cmd|command|file_path|path|task_id)"\s*:\s*("(?:[^"\\]|\\.)*")/g)) {
      try { fields[match[1]!] = JSON.parse(match[2]!) } catch { /* Incomplete escaped value. */ }
    }
    return { context: Object.keys(fields).length ? summarizeStructuredArgs(toolName, fields, '') : 'arguments truncated' }
  }
  return { context: compact(context || raw) }
}

function summarizeStructuredArgs(toolName: string, parsed: Record<string, unknown>, fallbackContext: string): string {
  const command = commandPreview(parsed)
  if (command) {
    return command
  }

  const path = firstString(parsed, ['file_path', 'filePath', 'path', 'target_path', 'targetPath', 'directory', 'cwd'])
  const query = firstString(parsed, ['query', 'pattern', 'search', 'needle', 'url'])

  if (path && query) {
    return `${compact(query)} in ${compactPath(path)}`
  }
  if (path) {
    return compactPath(path)
  }
  if (query) {
    return compact(query)
  }

  // Many tools are addressed by an identifier rather than a path or a query.
  // Without this they fell through to the raw-blob fallback below and the
  // transcript rendered rows like `Task Output Tool {"task_id":"r9-timeout"}`
  // — the JSON syntax being pure noise around the one word that mattered.
  const identifier = firstString(parsed, IDENTIFIER_KEYS)
  if (identifier) {
    return compact(identifier)
  }

  // Patch/content/prompt payloads can be enormous or secret-bearing. Extract
  // target file names from patches so the row says which file changed instead
  // of repeating "Apply Patch apply patch".
  const patchText = firstString(parsed, ['patch', 'diff'])
  if (patchText) {
    return summarizePatchFiles(patchText)
  }
  if (firstString(parsed, ['content', 'body', 'text', 'prompt'])) {
    return toolName.includes('write') ? 'write content' : ''
  }

  // Last resort for a shape nothing above recognized: render the scalar
  // entries as `key=value`, which stays readable at a glance. Echoing the
  // serialized object here is what produced the JSON-in-the-transcript rows,
  // so `fallbackContext` is only used when it is not itself a blob.
  const entries = describeEntries(parsed)
  if (entries) {
    return entries
  }

  return parseObject(fallbackContext) ? '' : compact(fallbackContext)
}

/** Keys that name *what* a call addresses when there is no path or query. */
const IDENTIFIER_KEYS = [
  'task_id',
  'taskId',
  'agent_id',
  'agentId',
  'session_id',
  'sessionId',
  'terminal_id',
  'skill',
  'tool',
  'name',
  'id',
  'key'
]

const MAX_DESCRIBED_ENTRIES = 3
const UUID_LIKE_RE = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i
const INTERNAL_ID_KEYS = new Set(['criterion_id', 'evidence_tool_call_id', 'goal_id', 'proc_id', 'run_id', 'tool_call_id'])

/** `key=value` for the scalar fields of an otherwise unrecognized payload. */
function describeEntries(parsed: Record<string, unknown>): string {
  const parts: string[] = []

  for (const [key, value] of Object.entries(parsed)) {
    if (value === null || typeof value === 'object') {
      continue
    }
    const text = String(value)
    if (INTERNAL_ID_KEYS.has(key) || UUID_LIKE_RE.test(text)) {
      continue
    }

    parts.push(`${key}=${text}`)

    if (parts.length === MAX_DESCRIBED_ENTRIES) {
      break
    }
  }

  return compact(parts.join(' · '))
}

function commandPreview(parsed: Record<string, unknown>): string {
  const commandValue = parsed.command ?? parsed.cmd
  const argsValue = parsed.args ?? parsed.arguments
  const command = Array.isArray(commandValue)
    ? commandValue.map(String).filter(Boolean)
    : typeof commandValue === 'string'
      ? [commandValue]
      : []
  const args = Array.isArray(argsValue)
    ? argsValue.map(String).filter(Boolean)
    : typeof argsValue === 'string' && argsValue.trim()
      ? [argsValue.trim()]
      : []

  return compact([...command, ...args].join(' '))
}

/**
 * Parse the roster back out of a SpawnAgents summary line ("8 agents: a, b, +2
 * more"). The transcript row is a rendered string by the time ToolStep sees
 * it; this recovers the displayable names and the overflow count for the live
 * status roster beneath the row.
 */
export function spawnRosterFromSummary(args: string): { extra: number; names: string[] } | null {
  const match = args.match(/^(\d+) agents?: (.+)$/u)
  if (!match) return null
  // `wait` is call metadata, not part of the final agent's identity.
  const roster = match[2]!.replace(/\s+·\s+wait=(?:true|false)$/u, '')
  const extraMatch = roster.match(/, \+(\d+) more$/u)
  const extra = extraMatch ? Number(extraMatch[1]) : 0
  const body = extraMatch ? roster.slice(0, -extraMatch[0].length) : roster
  let names: string[]
  if (body.startsWith('["')) {
    try {
      const decoded: unknown = JSON.parse(body)
      if (!Array.isArray(decoded) || !decoded.every(name => typeof name === 'string')) return null
      names = decoded
    } catch {
      return null
    }
  } else {
    names = body.split(',').map(name => name.trim()).filter(Boolean)
  }
  return names.length || extra ? { extra, names } : null
}

/** Recover comma-containing titles in legacy transcripts using known identities. */
export function reconcileSpawnRoster(names: readonly string[], aliases: ReadonlyMap<string, unknown>): string[] {
  const result: string[] = []
  for (let start = 0; start < names.length;) {
    let end = names.length
    while (end > start + 1 && !aliases.has(names.slice(start, end).join(', ').trim().toLowerCase())) end--
    result.push(names.slice(start, end).join(', '))
    start = end
  }
  return result
}

function serializeSpawnNames(names: readonly string[]): string {
  // Simple historical summaries stay readable. JSON preserves ambiguous title
  // boundaries, quotes and escapes without changing the persisted wire shape.
  return names.some(name => /[,"\\\n\r]/u.test(name) || name.startsWith('['))
    ? JSON.stringify(names)
    : names.join(', ')
}

/**
 * Recover the roster from a whole Spawn Agents transcript line, quoted-context
 * and all: `Spawn Agents("3 agents: a, b, +1 more") ✓`. The generic trail
 * parser splits legacy ': ' inside the quoted context, so spawn rows need
 * their own extraction. Matches in-flight lines (no ✓/✗) too.
 */
export function spawnRosterFromLine(line: string): { extra: number; names: string[] } | null {
  const body = line.replace(/ [✓✗]$/u, '')
  const match = body.match(/^Spawn Agents\("(\d+ agents?: .*)"\)/u)
  return match ? spawnRosterFromSummary(match[1]!) : null
}

/** The run name out of a Workflow transcript line: `Workflow("run: Review vnext") ✓`. */
export function workflowRunFromLine(line: string): string | null {
  const match = line.replace(/ [✓✗]$/u, '').match(/^Workflow\("run: (.*)"\)/u)
  return match ? match[1]! : null
}

function summarizeSpawnAgents(context: string, verboseArgs?: string): ToolStartDisplay {
  const raw = verboseArgs || context
  // Reattach snapshots intentionally bound raw arguments. When truncation
  // breaks JSON, prefer the daemon's already-safe semantic context instead of
  // echoing the broken blob into the transcript.
  const parsed = parseObject(raw) ?? parseObject(context)
  const fallback = parsed || !context ? raw : context
  const agents = Array.isArray(parsed?.agents) ? parsed.agents : []
  const names = agents.map(agentName).filter(Boolean)
  const count = agents.length || names.length
  if (count > 0) {
    const shown = names.slice(0, MAX_INLINE_AGENTS)
    const suffix = names.length > MAX_INLINE_AGENTS ? `, +${names.length - MAX_INLINE_AGENTS} more` : ''
    const roster = shown.length ? `: ${serializeSpawnNames(shown)}${suffix}` : ''
    const wait = typeof parsed?.wait === 'boolean' ? ` · wait=${parsed.wait}` : ''

    return { context: `${count} agent${count === 1 ? '' : 's'}${roster}${wait}` }
  }

  const fallbackNames = Array.from(
    fallback.matchAll(/["'](?:name|agent_name|title)["']\s*:\s*["']([^"']+)["']/g),
    m => m[1]
  ).filter((name): name is string => Boolean(name))
  if (fallbackNames.length) {
    const shown = fallbackNames.slice(0, MAX_INLINE_AGENTS)
    const suffix = fallbackNames.length > MAX_INLINE_AGENTS ? `, +${fallbackNames.length - MAX_INLINE_AGENTS} more` : ''

    return { context: `${fallbackNames.length} agents: ${serializeSpawnNames(shown)}${suffix}` }
  }

  return { context: spawnRosterFromSummary(fallback) ? fallback : compact(fallback) }
}

function summarizeFileOperation(toolName: string, context: string, verboseArgs?: string): ToolStartDisplay | null {
  const raw = verboseArgs || context
  const parsed = parseObject(raw)
  if (!parsed) {
    return null
  }

  if (isWriteTool(toolName, parsed)) {
    const filePath = firstString(parsed, ['file_path', 'path', 'target_path', 'target'])
    const content = firstString(parsed, ['content', 'body', 'text', 'new_string'])
    const overwrite = typeof parsed.overwrite === 'boolean' ? ` · overwrite=${parsed.overwrite}` : ''
    const size = content ? ` · ${fmtChars(content.length)}` : ''
    const prefix = filePath ? compactPath(filePath) : compact(context || 'file')

    return { context: `write ${prefix}${size}${overwrite}` }
  }

  if (isMoveTool(toolName, parsed)) {
    const source = firstString(parsed, ['source', 'source_path', 'src', 'old_path', 'from', 'path'])
    const destination = firstString(parsed, ['destination', 'destination_path', 'dest', 'new_path', 'to'])
    if (source || destination) {
      return { context: `${compactPath(source || 'source')} -> ${compactPath(destination || 'destination')}` }
    }
  }

  return null
}

function isWriteTool(toolName: string, parsed: Record<string, unknown>): boolean {
  if (toolName === 'writefile' || toolName === 'writefiletool' || toolName === 'writefilefn') {
    return true
  }

  return (
    (toolName === 'filesystemtools' || toolName === 'filesystemtool') &&
    firstString(parsed, ['operation', 'op']).toLowerCase() === 'write'
  )
}

function isMoveTool(toolName: string, parsed: Record<string, unknown>): boolean {
  if (toolName === 'movefile') {
    return true
  }

  return (
    (toolName === 'movefiletool' ||
      toolName === 'filesystemtools' ||
      toolName === 'filesystemtool' ||
      toolName === 'movefilefn' ||
      toolName === 'movefile') &&
    (toolName.includes('move') || firstString(parsed, ['operation', 'op']).toLowerCase() === 'move')
  )
}

function firstString(record: Record<string, unknown>, keys: string[]): string {
  for (const key of keys) {
    const value = record[key]
    if (typeof value === 'string' && value.trim()) {
      return value.trim()
    }
  }

  return ''
}

function compactPath(path: string): string {
  if (path.length <= MAX_PATH_PREVIEW_CHARS) {
    return path
  }

  const parts = path.split('/')
  const file = parts.at(-1) || path
  if (file.length + 2 >= MAX_PATH_PREVIEW_CHARS) {
    return `…${file.slice(-(MAX_PATH_PREVIEW_CHARS - 1))}`
  }

  const parent = parts.at(-2)
  const suffix = parent ? `${parent}/${file}` : file

  return suffix.length + 2 > MAX_PATH_PREVIEW_CHARS ? `…${suffix.slice(-(MAX_PATH_PREVIEW_CHARS - 1))}` : `…/${suffix}`
}

function fmtChars(count: number): string {
  if (count < 1000) {
    return `${count} chars`
  }

  return `${(count / 1000).toFixed(count < 10_000 ? 1 : 0)}k chars`
}

const normalToolName = (name: string) => name.replace(/[^a-z0-9]+/gi, '').toLowerCase()

function parseObject(raw: string): Record<string, unknown> | null {
  try {
    const value = JSON.parse(raw)

    return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
  } catch {
    return null
  }
}

function agentName(value: unknown): string {
  if (!value || typeof value !== 'object') {
    return ''
  }
  const record = value as Record<string, unknown>
  const name = record.name ?? record.agent_name ?? record.title ?? record.id

  return typeof name === 'string' ? name.trim() : ''
}

function compact(raw: string): string {
  const oneLine = raw.replace(/\s+/g, ' ').trim()

  return oneLine.length > MAX_FALLBACK_CHARS ? `${oneLine.slice(0, MAX_FALLBACK_CHARS - 1)}…` : oneLine
}

function summarizePatchFiles(patch: string): string {
  const files: string[] = []
  const seen = new Set<string>()
  const push = (rawPath: string) => {
    const cleaned = rawPath.trim().replace(/^["']|["']$/g, '')
    if (!cleaned || cleaned === '/dev/null' || seen.has(cleaned)) return
    seen.add(cleaned)
    files.push(cleaned)
  }

  for (const match of patch.matchAll(/^\*\*\* (?:Add|Update|Delete) File:\s*(.+)$/gm)) {
    push(match[1]!)
  }
  for (const match of patch.matchAll(/^\*\*\* Move to:\s*(.+)$/gm)) {
    push(match[1]!)
  }
  if (files.length === 0) {
    for (const match of patch.matchAll(/^\+\+\+ (?:b\/)?([^\t\n]+)$/gm)) {
      push(match[1]!)
    }
  }
  if (files.length === 0) {
    for (const match of patch.matchAll(/^diff --git a\/(.+?) b\/(.+?)$/gm)) {
      push(match[2]!)
    }
  }

  if (files.length === 0) return ''
  if (files.length === 1) return compactPath(files[0]!)
  if (files.length === 2) return compact(`${compactPath(files[0]!)}, ${compactPath(files[1]!)}`)
  return compact(`${compactPath(files[0]!)} (+${files.length - 1} files)`)
}

function summarizeDomainTool(toolName: string, context: string, verboseArgs?: string): string | null {
  const parsed = parseObject(verboseArgs || context) ?? parseObject(context)

  if (toolName === 'agentmemoryjournal' || toolName === 'memoryjournal') {
    if (!parsed) return null
    const note = firstString(parsed, ['note', 'entry', 'content', 'summary', 'query'])
    if (note) return compact(note)
    const scope = firstString(parsed, ['scope'])
    return scope ? compact(scope) : ''
  }

  if (toolName === 'checkcommand' || toolName === 'checkcommandtool') {
    if (!parsed) return 'checking shell'
    const waitMs = typeof parsed.wait_ms === 'number' && Number.isFinite(parsed.wait_ms) ? parsed.wait_ms : 0
    if (waitMs >= 1000) return `waiting ${Math.round(waitMs / 1000)}s`
    if (waitMs > 0) return `waiting ${Math.round(waitMs)}ms`
    return 'checking shell'
  }

  if (toolName === 'getgoal') {
    return ''
  }

  if (toolName === 'creategoal') {
    if (!parsed) return null
    const objective = firstString(parsed, ['objective', 'current_milestone'])
    return objective ? compact(objective) : ''
  }

  if (toolName === 'updategoal') {
    if (!parsed) return null
    const action = firstString(parsed, ['action'])
    const rev = typeof parsed.revision === 'number' && Number.isFinite(parsed.revision) ? `rev ${Math.trunc(parsed.revision)}` : ''
    if (action === 'milestone') {
      const milestone = firstString(parsed, ['current_milestone'])
      return milestone ? compact(`milestone: ${milestone}`) : 'clear milestone'
    }
    if (action === 'record_evidence') {
      const summary = firstString(parsed, ['evidence_summary', 'evidence_tool'])
      return summary ? compact(`evidence: ${summary}`) : rev ? `record evidence (${rev})` : 'record evidence'
    }
    if (action === 'blocked') {
      const reason = firstString(parsed, ['blocked_reason'])
      return reason ? compact(`blocked: ${reason}`) : 'blocked'
    }
    if (action === 'edit') {
      const detail = firstString(parsed, ['objective', 'current_milestone'])
      return detail ? compact(`edit: ${detail}`) : rev ? `edit (${rev})` : 'edit'
    }
    if (action) {
      return rev ? `${action} (${rev})` : action
    }
    return rev
  }

  if (toolName === 'todowrite' || toolName === 'todowritetool') {
    if (!parsed || !Array.isArray(parsed.todos)) return null
    const todos = parsed.todos.filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    if (todos.length === 0) return '0 items'
    const done = todos.filter(item => item.status === 'completed').length
    const active = todos.find(item => item.status === 'in_progress')
    const activeText = active && typeof active.content === 'string' ? active.content.trim() : ''
    if (activeText) {
      return compact(`${activeText} (${done}/${todos.length})`)
    }
    return `${todos.length} item${todos.length === 1 ? '' : 's'} (${done} done)`
  }

  if (toolName === 'artifact' || toolName === 'artifacttool' || toolName === 'createartifact' || toolName === 'updateartifact') {
    if (!parsed) return null
    const action = firstString(parsed, ['action'])
    const title = firstString(parsed, ['title', 'kind'])
    return compact([action, title].filter(Boolean).join(' '))
  }

  if (toolName === 'skill' || toolName === 'skilltool' || toolName === 'activateskill' || toolName === 'useskill') {
    if (!parsed) return null
    const skillName = firstString(parsed, ['skill_name', 'name', 'query'])
    if (skillName) return compact(skillName)
    if (Array.isArray(parsed.tags) && parsed.tags.length > 0) {
      return compact(parsed.tags.map(String).filter(Boolean).join(', '))
    }
    return 'list'
  }

  if (toolName === 'lessonrecord' || toolName === 'lessonrecall') {
    if (!parsed) return null
    const cue = firstString(parsed, ['cue', 'lesson'])
    return cue ? compact(cue) : ''
  }

  if (toolName === 'lessonlist') {
    if (!parsed) return ''
    const status = firstString(parsed, ['status'])
    return status && status !== 'all' ? status : ''
  }

  if (toolName === 'lessonreview') {
    if (!parsed) return null
    const action = firstString(parsed, ['action'])
    const reason = firstString(parsed, ['reason'])
    return compact([action, reason].filter(Boolean).join(': '))
  }

  if (toolName === 'agent' || toolName === 'agenttool') {
    if (!parsed) return null
    const role = firstString(parsed, ['subagent_type', 'agent_type', 'role'])
    const title = firstString(parsed, ['description', 'title', 'name'])
    if (role && title) return compact(`${role}: ${title}`)
    return compact(title || role)
  }

  if (toolName === 'webextract' || toolName === 'webfetch' || toolName === 'webfetchtool') {
    if (!parsed) return null
    const url = firstString(parsed, ['url'])
    if (url) return compact(url)
    if (Array.isArray(parsed.urls) && parsed.urls.length > 0) {
      const first = String(parsed.urls[0] ?? '').trim()
      return parsed.urls.length === 1 ? compact(first) : compact(`${first} (+${parsed.urls.length - 1} more)`)
    }
    return null
  }

  if (toolName === 'askuserquestion' || toolName === 'askuserquestiontool') {
    if (!parsed) return null
    const question = firstString(parsed, ['question'])
    return question ? compact(question) : ''
  }

  if (toolName === 'setinteractionmode' || toolName === 'setinteractionmodetool') {
    if (!parsed) return null
    return firstString(parsed, ['mode'])
  }

  return null
}

function summarizeSwarmTool(toolName: string, context: string, verboseArgs?: string): string | null {
  const parsed = parseObject(verboseArgs || context) ?? parseObject(context)
  if (toolName === 'swarm') {
    if (!parsed) return null
    const action = typeof parsed.action === 'string' ? parsed.action.trim() : ''
    const name = typeof parsed.name === 'string' ? parsed.name.trim() : ''
    if (action === 'add' && name) {
      const count = Array.isArray(parsed.tasks)
        ? parsed.tasks.length
        : typeof parsed.n === 'number' && parsed.n > 1
          ? Math.trunc(parsed.n)
          : 1
      return count > 1 ? `add @${name}-1..${count}` : `add @${name}`
    }
    if (action === 'kill' && name) return name === 'all' ? 'kill all' : `kill @${name}`
    if (action === 'title' && typeof parsed.title === 'string') return compact(`title: ${parsed.title}`)
    if (action === 'model') {
      const target = name ? `@${name}` : 'self'
      const model = typeof parsed.model === 'string' && parsed.model.trim() ? ` → ${parsed.model.trim()}` : ''
      return compact(`model ${target}${model}`)
    }
    if (action === 'channel') {
      const op = typeof parsed.op === 'string' ? parsed.op.trim() : 'list'
      const ch = typeof parsed.channel === 'string' && parsed.channel.trim() ? ` #${parsed.channel.trim()}` : ''
      return compact(`channel ${op}${ch}`)
    }
    return action || null
  }
  if (toolName === 'postmessage') {
    if (!parsed) return null
    const ch = typeof parsed.channel === 'string' && parsed.channel.trim() ? `#${parsed.channel.trim()}: ` : ''
    const text = typeof parsed.text === 'string' ? parsed.text : ''
    return compact(`${ch}${text}`)
  }
  if (toolName === 'readboard') {
    if (!parsed) return null
    if (parsed.status === true) return 'roster status'
    if (Array.isArray(parsed.seqs) && parsed.seqs.length > 0) return `seqs ${parsed.seqs.slice(0, 5).map(s => `#${String(s)}`).join(', ')}`
    if (typeof parsed.since === 'number') return `since #${Math.trunc(parsed.since)}`
    if (typeof parsed.channel === 'string' && parsed.channel.trim()) return `#${parsed.channel.trim()}`
    return 'recent'
  }
  if (toolName === 'swarmwait') {
    if (!parsed) return null
    const since = typeof parsed.since === 'number' ? `since #${Math.trunc(parsed.since)}` : 'board'
    return parsed.mentions_only === false ? `${since} · all posts` : since
  }
  if (toolName === 'swarmoverview') {
    if (!parsed) return 'update overview'
    return typeof parsed.summary === 'string' && parsed.summary.trim()
      ? compact(parsed.summary)
      : 'update overview'
  }
  return null
}
