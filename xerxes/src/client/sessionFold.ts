// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, type HubActor } from '../hub/protocol.js'
import { NO_ACTIVITY, activityAfter, taskStatusOf, toolBaseName, toolFamily, type TaskActivity, type TaskStatus, type TodoItem } from './taskTypes.js'
import { formatInternalWakeNotice, userMessageKind, withoutTurnContext } from './transcriptCore.js'
import { arr, clip, compactObj, mapFiltered, num, oneOf, rec, str } from './wireSchema.js'

/** Pure immutable reducer folding daemon-vocabulary events into bounded session display blocks. Browser-safe. */

export const TAIL_BLOCK_LIMIT = 40
export const OLDER_BLOCK_LIMIT = 400
export const TEXT_LIMIT = 8_000
export const TOOL_ARGS_LIMIT = 8_000
export const TOOL_OUTPUT_LIMIT = 16_000
export const TOOL_DIFF_LIMIT = 8_000
const TODO_LIMIT = 100
const RESOLVED_LIMIT = 50

interface HistoryIdentity { readonly historyActionId?: string }

export interface ToolDiff { readonly path: string; readonly before: string; readonly after: string }

export type Block = HistoryIdentity & (
  | { readonly kind: 'user'; readonly id: string; readonly text: string; readonly images: number; readonly imageUrls?: readonly string[]; readonly author?: string; readonly steer: boolean }
  | { readonly kind: 'assistant'; readonly id: string; readonly text: string; readonly streaming: boolean }
  | { readonly kind: 'thinking'; readonly id: string; readonly text: string; readonly streaming: boolean }
  | {
    readonly kind: 'tool'; readonly id: string; readonly callId: string; readonly name: string; readonly summary: string; readonly state: 'working' | 'done' | 'error'
    readonly output?: string; readonly args?: string; readonly diff?: ToolDiff; readonly durationMs?: number
  }
  | { readonly kind: 'notice'; readonly id: string; readonly text: string; readonly error: boolean }
)

export interface QuestionItem { readonly id: string; readonly question: string; readonly options: readonly string[]; readonly allowFreeForm: boolean }

export interface PendingInteraction {
  readonly id: string
  readonly kind: 'permission' | 'question'
  readonly toolName: string
  readonly title: string
  readonly description: string
  readonly command?: string
  readonly inputs: readonly (readonly [string, string])[]
  readonly workspace?: string
  readonly detailsHidden: boolean
  /** The request is longer than this client shows, so what is on screen is not all of it. */
  readonly cut?: true
  /** Must be asked every time, so it can never be allowed for a whole session. */
  readonly onceOnly?: true
  /** The plan a "Plan ready" request asks to start. */
  readonly plan?: { readonly title: string; readonly text: string }
  readonly questions: readonly QuestionItem[]
  readonly requestedBy?: string
}

export interface Resolution { readonly id: string; readonly decision?: string; readonly by?: string }

export interface AcpStatus {
  readonly agentId: string
  readonly name: string
  readonly connected: boolean
  readonly currentModel?: string
  readonly currentMode?: string
  readonly thoughtLevel?: string
}

export interface SessionTail {
  readonly blocks: readonly Block[]
  readonly truncated: boolean
  readonly pending: readonly PendingInteraction[]
  readonly resolved: Readonly<Record<string, Resolution>>
  readonly activity: TaskActivity
  readonly status?: TaskStatus
  readonly title?: string
  readonly queuedSteers: number
  readonly effective: { readonly model?: string; readonly effort?: string; readonly goal?: string; readonly mode?: string }
  readonly acp?: AcpStatus
  readonly todos?: readonly TodoItem[]
  readonly todosCallId?: string
}

export const EMPTY_TAIL: SessionTail = Object.freeze({
  blocks: [], truncated: false, pending: [], resolved: {}, activity: NO_ACTIVITY, queuedSteers: 0, effective: {},
})

export interface FoldInput {
  readonly id: string
  readonly type: string
  readonly payload: Readonly<Record<string, unknown>>
  readonly actor?: HubActor
}

export { withoutTurnContext }

const SAFE_IMAGE_DATA_URL = /^data:image\/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$/
const IMAGE_OMITTED_PLACEHOLDER = /^\[image omitted:\s*\d+(?:\.\d+)?\s*(?:B|KB|MB)\]$/i
const ARG_KEYS = ['command', 'cmd', 'path', 'file_path', 'pattern', 'query', 'url', 'text'] as const
const DIFF_FIELDS: Readonly<Record<string, readonly string[]>> = {
  edit: ['old_string', 'new_string'], file_edit: ['old_string', 'new_string'], multi_edit: ['edits'], write: ['content'], write_file: ['content'],
}
const TODO_STATUSES: ReadonlySet<string> = new Set(['pending', 'in_progress', 'completed'])
const PERMISSION_REQUESTS: ReadonlySet<string> = new Set(['approval_request', 'permission_request'])
export const RESOLUTIONS: ReadonlySet<string> = new Set([
  'approval_response', 'permission_response', 'permission_resolved', 'question_response', 'question_resolved', 'interaction_resolved',
])

const actorName = (actor: HubActor | undefined): string | undefined =>
  !actor ? undefined : actor.principal_kind === 'agent' && actor.requested_by ? `${actor.display_name} for ${actor.requested_by}` : actor.display_name

export function isImageOmittedPlaceholder(text: string): boolean { return IMAGE_OMITTED_PLACEHOLDER.test(text.trim()) }

export function safeImageDataUrls(value: unknown): readonly string[] {
  return arr(value).filter((item): item is string => typeof item === 'string' && SAFE_IMAGE_DATA_URL.test(item))
}

export function userInputOf(value: unknown): { readonly text: string; readonly images: number; readonly imageUrls: readonly string[] } {
  if (typeof value === 'string') return { text: clip(withoutTurnContext(value), TEXT_LIMIT), images: 0, imageUrls: [] }
  let images = 0
  const parts: string[] = [], imageUrls: string[] = []
  for (const part of arr(value)) {
    const item = rec(part)
    if (item.type === 'text' && typeof item.text === 'string') {
      if (IMAGE_OMITTED_PLACEHOLDER.test(item.text.trim())) images += 1
      else parts.push(item.text)
    } else if (item.type === 'image_url') {
      images += 1
      const url = str(rec(item.image_url).url)
      if (url && SAFE_IMAGE_DATA_URL.test(url)) imageUrls.push(url)
    }
  }
  return { text: clip(withoutTurnContext(parts.join('\n')), TEXT_LIMIT), images, imageUrls }
}

export function toolSummary(rawArguments: unknown): string {
  let args: Readonly<Record<string, unknown>> = {}
  if (typeof rawArguments === 'string') {
    try { args = rec(JSON.parse(rawArguments) as unknown) } catch { return clip(rawArguments.replace(/\s+/g, ' ').trim(), 120) }
  } else args = rec(rawArguments)
  for (const key of ARG_KEYS) {
    const value = args[key]
    if (typeof value === 'string' && value.trim()) return clip(value.replace(/\s+/g, ' ').trim(), 120)
  }
  return ''
}

function argumentsOf(raw: unknown): { readonly record?: Readonly<Record<string, unknown>>; readonly text?: string } {
  if (typeof raw === 'string') {
    if (!raw.trim()) return {}
    try { const parsed = JSON.parse(raw) as unknown; return isRecord(parsed) ? { record: parsed } : { text: raw } } catch { return { text: raw } }
  }
  if (isRecord(raw)) return { record: raw }
  return raw === undefined || raw === null ? {} : { text: JSON.stringify(raw) ?? '' }
}

const shellWord = (word: string): string => (/^[\w@%+=:,./-]+$/.test(word) ? word : `'${word.replace(/'/g, `'\\''`)}'`)

function commandLine(args: Readonly<Record<string, unknown>>): string | undefined {
  if (typeof args.command === 'string' && args.command.trim()) return args.command
  if (typeof args.cmd === 'string' && args.cmd.trim()) {
    const argv = arr(args.args).filter((item): item is string => typeof item === 'string')
    return [args.cmd, ...argv.map(shellWord)].join(' ')
  }
  const list = Array.isArray(args.command) ? args.command : Array.isArray(args.cmd) ? args.cmd : undefined
  return list && list.length > 0 && list.every(item => typeof item === 'string') ? (list as string[]).map(shellWord).join(' ') : undefined
}

function diffOf(base: string, args: Readonly<Record<string, unknown>>): ToolDiff | undefined {
  const path = str(args.file_path) ?? str(args.path) ?? str(args.notebook_path)
  if (!path) return undefined
  const asStr = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined)
  if (base === 'write' || base === 'write_file') {
    const content = asStr(args.content)
    return content === undefined ? undefined : { path, before: '', after: clip(content, TOOL_DIFF_LIMIT) }
  }
  if (base === 'multi_edit') {
    const edits = arr(args.edits).map(rec).filter(e => asStr(e.old_string) !== undefined || asStr(e.new_string) !== undefined)
    return edits.length === 0 ? undefined : {
      path,
      before: clip(edits.map(e => asStr(e.old_string) ?? '').join('\n⋯\n'), TOOL_DIFF_LIMIT),
      after: clip(edits.map(e => asStr(e.new_string) ?? '').join('\n⋯\n'), TOOL_DIFF_LIMIT),
    }
  }
  const before = asStr(args.old_string), after = asStr(args.new_string)
  return before === undefined && after === undefined ? undefined : { path, before: clip(before ?? '', TOOL_DIFF_LIMIT), after: clip(after ?? '', TOOL_DIFF_LIMIT) }
}

export interface ToolDetails { readonly args?: string; readonly diff?: ToolDiff }

export function toolDetails(name: string, rawArguments: unknown): ToolDetails {
  const { record, text } = argumentsOf(rawArguments)
  if (record === undefined) return text === undefined ? {} : { args: clip(text, TOOL_ARGS_LIMIT) }
  if (toolFamily(name) === 'command') {
    const command = commandLine(record)
    if (command !== undefined) return { args: clip(command, TOOL_ARGS_LIMIT) }
  }
  const base = toolBaseName(name)
  const fields = DIFF_FIELDS[base]
  const diff = fields ? diffOf(base, record) : undefined
  const shown = diff && fields ? Object.fromEntries(Object.entries(record).filter(([k]) => !fields.includes(k))) : record
  const json = Object.keys(shown).length === 0 ? undefined : JSON.stringify(shown, null, 2)
  return compactObj({ args: json ? clip(json, TOOL_ARGS_LIMIT) : undefined, diff })
}

export function todosOf(name: string, rawArguments: unknown): readonly TodoItem[] | undefined {
  if (!/^todo_?write$/.test(toolBaseName(name))) return undefined
  const { record } = argumentsOf(rawArguments)
  if (!record || !Array.isArray(record.todos)) return undefined
  return mapFiltered(record.todos, raw => {
    const item = rec(raw), content = str(item.content) ?? str(item.text) ?? str(item.title)
    return content ? { content: clip(content, 500), status: oneOf<TodoItem['status']>(item.status, TODO_STATUSES, 'pending') } : undefined
  }, TODO_LIMIT)
}

export function toolOutput(raw: unknown): string | undefined {
  if (raw === undefined || raw === null) return undefined
  return clip(typeof raw === 'string' ? raw : JSON.stringify(raw) ?? '', TOOL_OUTPUT_LIMIT)
}

const COMMAND_LIMIT = 8_000
const INPUT_LIMIT = 4_000
const INPUT_ROWS = 12
const PLAN_LIMIT = 16_384
const PLAN_TOOL = 'ExitPlanModeTool'

/** The command a request would run, and the argument keys it already shows in full. Every other key stays visible as an input row. */
function requestedCommand(payloadCommand: string | undefined, args: Readonly<Record<string, unknown>>): { readonly command?: string; readonly covers: readonly string[] } {
  if (payloadCommand !== undefined) return { command: payloadCommand, covers: args.command === payloadCommand ? ['command'] : [] }
  if (typeof args.command === 'string' && args.command.trim()) return { command: args.command, covers: ['command'] }
  const wholeArgv = args.args === undefined || (Array.isArray(args.args) && args.args.every(item => typeof item === 'string'))
  const command = wholeArgv ? commandLine(args) : undefined
  if (command === undefined) return { covers: [] }
  return { command, covers: typeof args.cmd === 'string' && args.cmd.trim() ? ['cmd', 'args'] : Array.isArray(args.command) ? ['command'] : ['cmd'] }
}

function inputRows(args: Readonly<Record<string, unknown>>, covers: readonly string[]): { readonly rows: (readonly [string, string])[]; readonly cut: boolean } {
  const all: (readonly [string, string])[] = []
  for (const [key, value] of Object.entries(args)) {
    const text = typeof value === 'string' ? value : JSON.stringify(value)
    if (text !== undefined && !covers.includes(key)) all.push([key, text])
  }
  return {
    rows: all.slice(0, INPUT_ROWS).map(([key, text]) => [key, clip(text, INPUT_LIMIT)] as const),
    cut: all.length > INPUT_ROWS || all.some(([, text]) => text.length > INPUT_LIMIT),
  }
}

function permissionOf(input: FoldInput): PendingInteraction | undefined {
  const p = input.payload, id = str(p.request_id) ?? str(p.id)
  if (!id) return undefined
  const parsed = argumentsOf(p.arguments ?? p.inputs ?? p.input)
  const args = parsed.record ?? (parsed.text === undefined ? {} : { arguments: parsed.text })
  const { command, covers } = requestedCommand(str(p.command), args)
  const description = str(p.description) ?? '', inputs = inputRows(args, covers)
  const planText = p.tool_name === PLAN_TOOL && p.redacted !== true && typeof p.plan_text === 'string' && p.plan_text.trim() ? p.plan_text : undefined
  const cut = inputs.cut || description.length > INPUT_LIMIT || (command?.length ?? 0) > COMMAND_LIMIT
    || (planText !== undefined && (p.plan_truncated === true || planText.length > PLAN_LIMIT))
  return {
    id, kind: 'permission',
    toolName: str(p.tool_name) ?? str(p.tool) ?? str(p.action) ?? str(p.name) ?? 'tool',
    title: str(p.title) ?? 'Allow this action?',
    description: clip(description, INPUT_LIMIT),
    inputs: inputs.rows,
    detailsHidden: p.redacted === true || p.details_hidden === true,
    questions: [],
    ...compactObj({
      command: command ? clip(command, COMMAND_LIMIT) : undefined,
      cut: cut ? (true as const) : undefined,
      onceOnly: p.allow_permanent === false ? (true as const) : undefined,
      plan: planText === undefined ? undefined : { title: clip(str(p.plan_title) ?? 'Plan', 200), text: clip(planText, PLAN_LIMIT) },
      workspace: str(p.cwd) ?? str(p.workspace) ?? str(p.project_dir),
      requestedBy: actorName(input.actor),
    }),
  }
}

function questionOf(input: FoldInput): PendingInteraction | undefined {
  const p = input.payload, id = str(p.request_id) ?? str(p.id)
  if (!id) return undefined
  const questions = mapFiltered<QuestionItem>(p.questions, raw => {
    const q = rec(raw), qid = str(q.id), question = str(q.question)
    if (!qid || !question) return undefined
    return { id: qid, question: clip(question, 1000), options: arr(q.options).filter((o): o is string => typeof o === 'string').slice(0, 12), allowFreeForm: q.allow_free_form === true }
  })
  return {
    id, kind: 'question', toolName: 'question', title: 'Xerxes has a question', description: '',
    inputs: [], detailsHidden: false, questions, ...compactObj({ requestedBy: actorName(input.actor) }),
  }
}

function pushBlock(blocks: readonly Block[], block: Block): { readonly blocks: readonly Block[]; readonly dropped: boolean } {
  const next = [...blocks, block]
  return next.length <= TAIL_BLOCK_LIMIT ? { blocks: next, dropped: false } : { blocks: next.slice(next.length - TAIL_BLOCK_LIMIT), dropped: true }
}

function settleStreaming(blocks: readonly Block[]): readonly Block[] {
  if (!blocks.some(b => (b.kind === 'assistant' || b.kind === 'thinking') && b.streaming)) return blocks
  return blocks.map(b => ((b.kind === 'assistant' || b.kind === 'thinking') && b.streaming ? { ...b, streaming: false } : b))
}

function appendStreaming(tail: SessionTail, kind: 'assistant' | 'thinking', id: string, delta: string): SessionTail {
  const last = tail.blocks.at(-1)
  if (last && last.kind === kind && last.streaming) {
    return { ...tail, blocks: [...tail.blocks.slice(0, -1), { ...last, text: clip(last.text + delta, TEXT_LIMIT) }] }
  }
  const added = pushBlock(settleStreaming(tail.blocks), { kind, id, text: clip(delta, TEXT_LIMIT), streaming: true })
  return { ...tail, blocks: added.blocks, truncated: tail.truncated || added.dropped }
}

function resolve(tail: SessionTail, id: string, decision: string | undefined, by: string | undefined): SessionTail {
  const resolved: Record<string, Resolution> = { ...tail.resolved, [id]: { id, ...compactObj({ decision, by }) } }
  const keys = Object.keys(resolved)
  for (const key of keys.slice(0, Math.max(0, keys.length - RESOLVED_LIMIT))) delete resolved[key]
  return { ...tail, pending: tail.pending.filter(item => item.id !== id), resolved }
}

export function foldSessionEvent(tail: SessionTail, input: FoldInput): SessionTail {
  const { type, payload } = input
  const activity = activityAfter(type, payload, tail.activity)
  const base: SessionTail = activity === tail.activity ? tail : { ...tail, activity }
  switch (type) {
    case 'turn_begin': {
      const parsed = userInputOf(payload.user_input ?? payload.text)
      const imageUrls = parsed.imageUrls.length > 0 ? parsed.imageUrls : safeImageDataUrls(payload.images)
      const count = Math.max(parsed.images, imageUrls.length, num(payload.image_count) ?? 0)
      const kind = userMessageKind(payload.origin, parsed.text), blank = !parsed.text.trim() && count === 0
      if (kind === 'hidden' || blank) return { ...base, blocks: settleStreaming(base.blocks), status: 'working' }
      const added = pushBlock(settleStreaming(base.blocks), kind === 'note' ? { kind: 'notice', id: input.id, text: formatInternalWakeNotice(parsed.text), error: false } : {
        kind: 'user', id: input.id, text: parsed.text, images: count, steer: false,
        ...compactObj({ imageUrls: imageUrls.length > 0 ? imageUrls : undefined, author: actorName(input.actor) }),
      })
      return { ...base, blocks: added.blocks, truncated: base.truncated || added.dropped, status: 'working' }
    }
    case 'steer_input': {
      const imageUrls = safeImageDataUrls(payload.images)
      const added = pushBlock(base.blocks, {
        kind: 'user', id: input.id, text: clip(str(payload.content) ?? '', TEXT_LIMIT),
        images: Math.max(imageUrls.length, num(payload.image_count) ?? 0), steer: true,
        ...compactObj({ imageUrls: imageUrls.length > 0 ? imageUrls : undefined, author: actorName(input.actor) }),
      })
      return { ...base, blocks: added.blocks, truncated: base.truncated || added.dropped, queuedSteers: base.queuedSteers + 1 }
    }
    case 'steer_applied': return { ...base, queuedSteers: 0 }
    case 'text_part': return typeof payload.text === 'string' && payload.text ? appendStreaming(base, 'assistant', input.id, payload.text) : base
    case 'think_part': return typeof payload.think === 'string' && payload.think ? appendStreaming(base, 'thinking', input.id, payload.think) : base
    case 'tool_call': {
      const callId = str(payload.tool_call_id) ?? str(payload.id) ?? input.id
      if (base.blocks.some(b => b.kind === 'tool' && b.callId === callId)) return base
      const name = str(payload.name) ?? 'tool'
      const rawArgs = payload.arguments ?? payload.inputs ?? payload.input
      const added = pushBlock(settleStreaming(base.blocks), { kind: 'tool', id: input.id, callId, name, summary: toolSummary(rawArgs), state: 'working', ...toolDetails(name, rawArgs) })
      const todos = todosOf(name, rawArgs)
      return { ...base, blocks: added.blocks, truncated: base.truncated || added.dropped, ...compactObj({ todos, todosCallId: todos ? callId : undefined }) }
    }
    case 'tool_result': {
      const callId = str(payload.tool_call_id)
      const raw = payload.return_value ?? payload.result ?? payload.output ?? payload.error
      const failed = payload.is_error === true || payload.error != null || payload.permitted === false || (typeof raw === 'string' && raw.startsWith('Tool execution failed:'))
      const patch = compactObj({ output: toolOutput(raw), durationMs: num(payload.duration_ms) })
      let changed = false
      const blocks = base.blocks.map(b => {
        if (changed || b.kind !== 'tool' || b.callId !== callId || b.state !== 'working') return b
        changed = true
        return { ...b, state: failed ? ('error' as const) : ('done' as const), ...patch }
      })
      return changed ? { ...base, blocks } : base
    }
    case 'turn_end': {
      const failed = payload.error !== undefined && payload.error !== null && payload.error !== false
      return { ...base, blocks: settleStreaming(base.blocks), pending: [], status: failed ? 'failed' : 'idle', queuedSteers: 0 }
    }
    case 'turn_error': case 'error': {
      const added = pushBlock(settleStreaming(base.blocks), { kind: 'notice', id: input.id, text: clip(str(payload.message) ?? str(payload.error) ?? 'Something went wrong.', 600), error: true })
      return { ...base, blocks: added.blocks, truncated: base.truncated || added.dropped, status: 'failed' }
    }
    case 'acp_status': {
      const binding = payload.binding
      if (binding === null) { const { acp: _cleared, ...rest } = base; return rest }
      if (isRecord(binding)) {
        const agentId = str(binding.agent_id)
        if (agentId && agentId !== 'xerxes' && str(binding.transport) !== 'native') {
          const currentModel = str(binding.current_model), currentMode = str(binding.current_mode), thoughtLevel = str(binding.thought_level)
          return {
            ...base,
            acp: { agentId, name: str(binding.name) ?? agentId, connected: binding.connected === true, ...compactObj({ currentModel, currentMode, thoughtLevel }) },
            effective: { ...base.effective, ...compactObj({ model: currentModel, effort: thoughtLevel, mode: currentMode }) },
          }
        }
      }
      return base
    }
    case 'notification': {
      const text = str(payload.message) ?? str(payload.body) ?? str(payload.title)
      if (!text) return base
      const added = pushBlock(base.blocks, { kind: 'notice', id: input.id, text: clip(text, 600), error: payload.level === 'error' || payload.severity === 'error' })
      const m = base.acp === undefined ? /^(.+?) is disconnected for this session\b/i.exec(text.trim()) : null
      const acp: AcpStatus | undefined = m ? { agentId: m[1]!.toLowerCase().replace(/\s+/g, '-'), name: m[1]!, connected: false } : undefined
      return { ...base, blocks: added.blocks, truncated: base.truncated || added.dropped, ...compactObj({ acp }) }
    }
    case 'session_title': return str(payload.title) ? { ...base, title: str(payload.title)! } : base
    case 'status_update': case 'session_updated': case 'session_summary': case 'init_done': {
      const s = type === 'status_update' || type === 'init_done' ? payload : rec(payload.session ?? payload)
      const g = rec(s.goal)
      return {
        ...base,
        effective: {
          ...base.effective,
          ...compactObj({
            model: str(s.model),
            effort: str(s.reasoning_effort) ?? str(s.effort),
            goal: str(g.objective) ?? str(g.summary) ?? (typeof s.goal === 'string' ? s.goal : undefined),
            mode: s.plan_mode === true ? 'plan' : str(s.mode),
          }),
        },
        ...compactObj({
          title: str(s.title),
          status: s.status !== undefined && type !== 'status_update' ? taskStatusOf(s.status) : undefined,
        }),
      }
    }
    default: break
  }
  if (PERMISSION_REQUESTS.has(type) || type === 'question_request') {
    const item = type === 'question_request' ? questionOf(input) : permissionOf(input)
    if (!item || base.pending.some(e => e.id === item.id) || base.resolved[item.id]) return base
    return { ...base, pending: [...base.pending, item], ...(type === 'question_request' ? {} : { status: 'working' as const }) }
  }
  if (RESOLUTIONS.has(type)) {
    const id = str(payload.request_id) ?? str(payload.id)
    if (!id) return base
    const by = actorName(input.actor) ?? str(rec(payload.resolved_by).display_name) ?? (typeof payload.resolved_by === 'string' ? payload.resolved_by : undefined)
    const next = resolve(base, id, str(payload.response) ?? str(payload.decision), by)
    return next.pending.length === 0 && next.status === 'needs_you' ? { ...next, status: 'working' } : next
  }
  return base
}

export function foldAll(tail: SessionTail, inputs: readonly FoldInput[]): SessionTail {
  let current = tail
  for (const input of inputs) current = foldSessionEvent(current, input)
  return current
}

export function blocksFromHistory(inputs: readonly FoldInput[]): readonly Block[] {
  return foldAll(EMPTY_TAIL, inputs).blocks
}
