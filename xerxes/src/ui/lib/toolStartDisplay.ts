// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { normalizeToolName } from '../../client/toolFormat.js'
import { clip, isPlainObject, num, trimStr } from '../../client/wireSchema.js'

const MAX_INLINE_AGENTS = 8
const MAX_FALLBACK_CHARS = 96
const MAX_PATH_PREVIEW_CHARS = 60
const IDENTIFIER_KEYS = ['task_id', 'taskId', 'agent_id', 'agentId', 'session_id', 'sessionId', 'terminal_id', 'skill', 'tool', 'name', 'id', 'key']
const UUID_LIKE_RE = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i
const INTERNAL_ID_KEYS = new Set(['criterion_id', 'evidence_tool_call_id', 'goal_id', 'proc_id', 'run_id', 'tool_call_id'])

export interface ToolStartDisplay { context: string }

const compact = (raw: string): string => clip(raw.replace(/\s+/g, ' ').trim(), MAX_FALLBACK_CHARS)
const firstString = (rec: Record<string, unknown>, keys: readonly string[]): string => {
  for (const k of keys) { const v = trimStr(rec[k]); if (v) return v }
  return ''
}
const parseObject = (raw: string): Record<string, unknown> | null => {
  try { const v = JSON.parse(raw) as unknown; return isPlainObject(v) ? v : null } catch { return null }
}
const fmtChars = (n: number): string => n < 1000 ? `${n} chars` : `${(n / 1000).toFixed(n < 10_000 ? 1 : 0)}k chars`

function compactPath(path: string): string {
  if (path.length <= MAX_PATH_PREVIEW_CHARS) return path
  const parts = path.split('/'), file = parts.at(-1) || path
  if (file.length + 2 >= MAX_PATH_PREVIEW_CHARS) return `…${file.slice(-(MAX_PATH_PREVIEW_CHARS - 1))}`
  const parent = parts.at(-2), suffix = parent ? `${parent}/${file}` : file
  return suffix.length + 2 > MAX_PATH_PREVIEW_CHARS ? `…${suffix.slice(-(MAX_PATH_PREVIEW_CHARS - 1))}` : `…/${suffix}`
}

function summarizePatchFiles(patch: string): string {
  const files: string[] = [], seen = new Set<string>()
  const push = (raw: string) => { const c = raw.trim().replace(/^["']|["']$/g, ''); if (c && c !== '/dev/null' && !seen.has(c)) { seen.add(c); files.push(c) } }
  for (const m of patch.matchAll(/^\*\*\* (?:Add|Update|Delete) File:\s*(.+)$/gm)) push(m[1]!)
  for (const m of patch.matchAll(/^\*\*\* Move to:\s*(.+)$/gm)) push(m[1]!)
  if (!files.length) for (const m of patch.matchAll(/^\+\+\+ (?:b\/)?([^\t\n]+)$/gm)) push(m[1]!)
  if (!files.length) for (const m of patch.matchAll(/^diff --git a\/(.+?) b\/(.+?)$/gm)) push(m[2]!)
  if (!files.length) return ''
  if (files.length === 1) return compactPath(files[0]!)
  return files.length === 2 ? compact(`${compactPath(files[0]!)}, ${compactPath(files[1]!)}`) : compact(`${compactPath(files[0]!)} (+${files.length - 1} files)`)
}

function commandPreview(parsed: Record<string, unknown>): string {
  const toList = (v: unknown, trimSingle: boolean) => Array.isArray(v) ? v.map(String).filter(Boolean) : typeof v === 'string' && (!trimSingle || v.trim()) ? [trimSingle ? v.trim() : v] : []
  return compact([...toList(parsed.command ?? parsed.cmd, false), ...toList(parsed.args ?? parsed.arguments, true)].join(' '))
}

function describeEntries(parsed: Record<string, unknown>): string {
  const parts: string[] = []
  for (const [k, v] of Object.entries(parsed)) {
    if (v === null || typeof v === 'object') continue
    const t = String(v)
    if (INTERNAL_ID_KEYS.has(k) || UUID_LIKE_RE.test(t)) continue
    parts.push(`${k}=${t}`)
    if (parts.length === 3) break
  }
  return compact(parts.join(' · '))
}

function summarizeStructuredArgs(toolName: string, parsed: Record<string, unknown>, fallbackContext: string): string {
  const cmd = commandPreview(parsed)
  if (cmd) return cmd
  const path = firstString(parsed, ['file_path', 'filePath', 'path', 'target_path', 'targetPath', 'directory', 'cwd'])
  const query = firstString(parsed, ['query', 'pattern', 'search', 'needle', 'url'])
  if (path && query) return `${compact(query)} in ${compactPath(path)}`
  if (path) return compactPath(path)
  if (query) return compact(query)
  const id = firstString(parsed, IDENTIFIER_KEYS)
  if (id) return compact(id)
  const patch = firstString(parsed, ['patch', 'diff'])
  if (patch) return summarizePatchFiles(patch)
  if (firstString(parsed, ['content', 'body', 'text', 'prompt'])) return toolName.includes('write') ? 'write content' : ''
  return describeEntries(parsed) || (parseObject(fallbackContext) ? '' : compact(fallbackContext))
}

export function spawnRosterFromSummary(args: string): { extra: number; names: string[] } | null {
  const m = args.match(/^(\d+) agents?: (.+)$/u)
  if (!m) return null
  const roster = m[2]!.replace(/\s+·\s+wait=(?:true|false)$/u, '')
  const extraMatch = roster.match(/, \+(\d+) more$/u)
  const extra = extraMatch ? Number(extraMatch[1]) : 0
  const body = extraMatch ? roster.slice(0, -extraMatch[0].length) : roster
  let names: string[]
  if (body.startsWith('["')) {
    try {
      const dec: unknown = JSON.parse(body)
      if (!Array.isArray(dec) || !dec.every(n => typeof n === 'string')) return null
      names = dec
    } catch { return null }
  } else {
    names = body.split(',').map(n => n.trim()).filter(Boolean)
  }
  return names.length || extra ? { extra, names } : null
}

export function reconcileSpawnRoster(names: readonly string[], aliases: ReadonlyMap<string, unknown>): string[] {
  const out: string[] = []
  for (let start = 0; start < names.length;) {
    let end = names.length
    while (end > start + 1 && !aliases.has(names.slice(start, end).join(', ').trim().toLowerCase())) end--
    out.push(names.slice(start, end).join(', '))
    start = end
  }
  return out
}

const serializeSpawnNames = (names: readonly string[]): string =>
  names.some(n => /[,"\\\n\r]/u.test(n) || n.startsWith('[')) ? JSON.stringify(names) : names.join(', ')

export function spawnRosterFromLine(line: string): { extra: number; names: string[] } | null {
  const m = line.replace(/ [✓✗]$/u, '').match(/^Spawn Agents\("(\d+ agents?: .*)"\)/u)
  return m ? spawnRosterFromSummary(m[1]!) : null
}

export function workflowRunFromLine(line: string): string | null {
  return line.replace(/ [✓✗]$/u, '').match(/^Workflow\("run: (.*)"\)/u)?.[1] ?? null
}

function summarizeSpawnAgents(context: string, verboseArgs?: string): ToolStartDisplay {
  const raw = verboseArgs || context, parsed = parseObject(raw) ?? parseObject(context), fallback = parsed || !context ? raw : context
  const agents = Array.isArray(parsed?.agents) ? parsed.agents : []
  const names = agents.map(v => isPlainObject(v) ? firstString(v, ['name', 'agent_name', 'title', 'id']) : '').filter(Boolean)
  const count = agents.length || names.length
  if (count > 0) {
    const shown = names.slice(0, MAX_INLINE_AGENTS), suffix = names.length > MAX_INLINE_AGENTS ? `, +${names.length - MAX_INLINE_AGENTS} more` : ''
    const roster = shown.length ? `: ${serializeSpawnNames(shown)}${suffix}` : ''
    const wait = typeof parsed?.wait === 'boolean' ? ` · wait=${parsed.wait}` : ''
    return { context: `${count} agent${count === 1 ? '' : 's'}${roster}${wait}` }
  }
  const fb = [...fallback.matchAll(/["'](?:name|agent_name|title)["']\s*:\s*["']([^"']+)["']/g)].map(m => m[1]!).filter(Boolean)
  if (fb.length) {
    const suffix = fb.length > MAX_INLINE_AGENTS ? `, +${fb.length - MAX_INLINE_AGENTS} more` : ''
    return { context: `${fb.length} agents: ${serializeSpawnNames(fb.slice(0, MAX_INLINE_AGENTS))}${suffix}` }
  }
  return { context: spawnRosterFromSummary(fallback) ? fallback : compact(fallback) }
}

function summarizeSpecialTool(toolName: string, parsed: Record<string, unknown> | null, context: string): string | null {
  switch (toolName) {
    case 'swarm': {
      if (!parsed) return null
      const action = trimStr(parsed.action) ?? '', name = trimStr(parsed.name) ?? ''
      if (action === 'add' && name) {
        const n = Array.isArray(parsed.tasks) ? parsed.tasks.length : typeof parsed.n === 'number' && parsed.n > 1 ? Math.trunc(parsed.n) : 1
        return n > 1 ? `add @${name}-1..${n}` : `add @${name}`
      }
      if (action === 'kill' && name) return name === 'all' ? 'kill all' : `kill @${name}`
      if (action === 'title' && typeof parsed.title === 'string') return compact(`title: ${parsed.title}`)
      if (action === 'model') return compact(`model ${name ? `@${name}` : 'self'}${trimStr(parsed.model) ? ` → ${trimStr(parsed.model)}` : ''}`)
      if (action === 'channel') return compact(`channel ${trimStr(parsed.op) ?? 'list'}${trimStr(parsed.channel) ? ` #${trimStr(parsed.channel)}` : ''}`)
      return action || null
    }
    case 'postmessage': return parsed ? compact(`${trimStr(parsed.channel) ? `#${trimStr(parsed.channel)}: ` : ''}${typeof parsed.text === 'string' ? parsed.text : ''}`) : null
    case 'readboard':
      if (!parsed) return null
      if (parsed.status === true) return 'roster status'
      if (Array.isArray(parsed.seqs) && parsed.seqs.length) return `seqs ${parsed.seqs.slice(0, 5).map(s => `#${String(s)}`).join(', ')}`
      if (typeof parsed.since === 'number') return `since #${Math.trunc(parsed.since)}`
      return trimStr(parsed.channel) ? `#${trimStr(parsed.channel)}` : 'recent'
    case 'swarmwait': {
      if (!parsed) return null
      const since = typeof parsed.since === 'number' ? `since #${Math.trunc(parsed.since)}` : 'board'
      return parsed.mentions_only === false ? `${since} · all posts` : since
    }
    case 'swarmoverview': return parsed && trimStr(parsed.summary) ? compact(trimStr(parsed.summary)!) : 'update overview'
    case 'agentmemoryjournal': case 'memoryjournal': {
      if (!parsed) return null
      const note = firstString(parsed, ['note', 'entry', 'content', 'summary', 'query']) || firstString(parsed, ['scope'])
      return note ? compact(note) : ''
    }
    case 'checkcommand': case 'checkcommandtool': {
      const ms = parsed ? num(parsed.wait_ms) ?? 0 : 0
      return ms >= 1000 ? `waiting ${Math.round(ms / 1000)}s` : ms > 0 ? `waiting ${Math.round(ms)}ms` : 'checking shell'
    }
    case 'getgoal': return ''
    case 'creategoal': return parsed ? compact(firstString(parsed, ['objective', 'current_milestone'])) : null
    case 'updategoal': {
      if (!parsed) return null
      const action = firstString(parsed, ['action']), r = num(parsed.revision), rev = r !== undefined ? `rev ${Math.trunc(r)}` : ''
      if (action === 'milestone') { const m = firstString(parsed, ['current_milestone']); return m ? compact(`milestone: ${m}`) : 'clear milestone' }
      if (action === 'record_evidence') { const s = firstString(parsed, ['evidence_summary', 'evidence_tool']); return s ? compact(`evidence: ${s}`) : rev ? `record evidence (${rev})` : 'record evidence' }
      if (action === 'blocked') { const b = firstString(parsed, ['blocked_reason']); return b ? compact(`blocked: ${b}`) : 'blocked' }
      if (action === 'edit') { const d = firstString(parsed, ['objective', 'current_milestone']); return d ? compact(`edit: ${d}`) : rev ? `edit (${rev})` : 'edit' }
      return action ? (rev ? `${action} (${rev})` : action) : rev
    }
    case 'todowrite': case 'todowritetool': {
      if (!parsed || !Array.isArray(parsed.todos)) return null
      const todos = parsed.todos.filter(isPlainObject)
      if (!todos.length) return '0 items'
      const done = todos.filter(t => t.status === 'completed').length
      const active = todos.find(t => t.status === 'in_progress')
      const activeText = active && trimStr(active.content)
      return activeText ? compact(`${activeText} (${done}/${todos.length})`) : `${todos.length} item${todos.length === 1 ? '' : 's'} (${done} done)`
    }
    case 'artifact': case 'artifacttool': case 'createartifact': case 'updateartifact':
      return parsed ? compact([firstString(parsed, ['action']), firstString(parsed, ['title', 'kind'])].filter(Boolean).join(' ')) : null
    case 'skill': case 'skilltool': case 'activateskill': case 'useskill': {
      if (!parsed) return null
      const sk = firstString(parsed, ['skill_name', 'name', 'query'])
      if (sk) return compact(sk)
      return Array.isArray(parsed.tags) && parsed.tags.length ? compact(parsed.tags.map(String).filter(Boolean).join(', ')) : 'list'
    }
    case 'lessonrecord': case 'lessonrecall': return parsed ? compact(firstString(parsed, ['cue', 'lesson'])) : null
    case 'lessonlist': { const s = parsed ? firstString(parsed, ['status']) : ''; return s && s !== 'all' ? s : '' }
    case 'lessonreview': return parsed ? compact([firstString(parsed, ['action']), firstString(parsed, ['reason'])].filter(Boolean).join(': ')) : null
    case 'agent': case 'agenttool': {
      if (!parsed) return null
      const role = firstString(parsed, ['subagent_type', 'agent_type', 'role']), title = firstString(parsed, ['description', 'title', 'name'])
      return role && title ? compact(`${role}: ${title}`) : compact(title || role)
    }
    case 'webextract': case 'webfetch': case 'webfetchtool': {
      if (!parsed) return null
      const url = firstString(parsed, ['url'])
      if (url) return compact(url)
      if (Array.isArray(parsed.urls) && parsed.urls.length) {
        const first = String(parsed.urls[0] ?? '').trim()
        return parsed.urls.length === 1 ? compact(first) : compact(`${first} (+${parsed.urls.length - 1} more)`)
      }
      return null
    }
    case 'askuserquestion': case 'askuserquestiontool': return parsed ? compact(firstString(parsed, ['question'])) : null
    case 'setinteractionmode': case 'setinteractionmodetool': return parsed ? firstString(parsed, ['mode']) : null
    default: {
      if (!parsed) return null
      const op = firstString(parsed, ['operation', 'op']).toLowerCase()
      const isFs = toolName === 'filesystemtools' || toolName === 'filesystemtool'
      if (toolName === 'writefile' || toolName === 'writefiletool' || toolName === 'writefilefn' || (isFs && op === 'write')) {
        const filePath = firstString(parsed, ['file_path', 'path', 'target_path', 'target'])
        const content = firstString(parsed, ['content', 'body', 'text', 'new_string'])
        const overwrite = typeof parsed.overwrite === 'boolean' ? ` · overwrite=${parsed.overwrite}` : ''
        return `write ${filePath ? compactPath(filePath) : compact(context || 'file')}${content ? ` · ${fmtChars(content.length)}` : ''}${overwrite}`
      }
      if (toolName === 'movefile' || toolName === 'movefiletool' || toolName === 'movefilefn' || (isFs && op === 'move')) {
        const src = firstString(parsed, ['source', 'source_path', 'src', 'old_path', 'from', 'path'])
        const dst = firstString(parsed, ['destination', 'destination_path', 'dest', 'new_path', 'to'])
        if (src || dst) return `${compactPath(src || 'source')} -> ${compactPath(dst || 'destination')}`
      }
      return null
    }
  }
}

export function summarizeToolStartDisplay(name: string, context: string, verboseArgs?: string): ToolStartDisplay {
  const toolName = normalizeToolName(name).replace(/[^a-z0-9]+/gi, '')
  if (toolName === 'spawnagents') return summarizeSpawnAgents(context, verboseArgs)
  const raw = verboseArgs || context, parsed = parseObject(raw) ?? parseObject(context)
  if (toolName === 'workflow') {
    const label = parsed && trimStr(parsed.name) ? trimStr(parsed.name)!.slice(0, 80) : 'Workflow'
    return { context: `run: ${label}` }
  }
  const special = summarizeSpecialTool(toolName, parsed, context)
  if (special !== null) return { context: special }
  if (parsed) return { context: summarizeStructuredArgs(toolName, parsed, context) }
  if (/^\s*[{[]/.test(context || raw)) {
    const fields: Record<string, unknown> = {}
    for (const m of (context || raw).matchAll(/"(cmd|command|file_path|path|task_id)"\s*:\s*("(?:[^"\\]|\\.)*")/g)) {
      try { fields[m[1]!] = JSON.parse(m[2]!) } catch { /* incomplete escaped value */ }
    }
    return { context: Object.keys(fields).length ? summarizeStructuredArgs(toolName, fields, '') : 'arguments truncated' }
  }
  return { context: compact(context || raw) }
}
