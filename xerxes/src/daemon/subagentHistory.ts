// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import type { DaemonSession } from './runtime.js'

type Message = DaemonSession['messages'][number]

export const SUBAGENT_HISTORY_PAGE_BYTES = 512 * 1024
export const SUBAGENT_HISTORY_TEXT_CHARS = 32_000
const PARTIAL_REASONING_PLACEHOLDER = '[interrupted while reasoning]'

export interface SubagentHistoryRequest {
  readonly directory: string; readonly projectDirectory: string; readonly parentSessionId: string
  readonly task: string; readonly saved: Readonly<Record<string, unknown>>
  readonly limit: number; readonly before?: unknown; readonly project?: (messages: Message[]) => Message[]
}

const unavailable = (note: string, id?: string): JsonRpcPayload => ({ history: null, history_note: note, ...(id ? { history_session_id: id } : {}) })
const isRec = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)

export async function subagentHistoryPayload(request: SubagentHistoryRequest): Promise<JsonRpcPayload> {
  const [{ DaemonTranscriptStore, looksLikeSessionId }, { RESUME_REPLAY_SENTINEL }, { sessionHistoryPage }] = await Promise.all([
    import('../session/daemonTranscript.js'), import('../session/resumeRepair.js'), import('./historyPage.js'),
  ])
  const id = typeof request.saved.history_session_id === 'string' ? request.saved.history_session_id.trim() : ''
  if (!id || !looksLikeSessionId(id)) return unavailable('This agent did not save its own conversation.')
  const store = new DaemonTranscriptStore({ directory: request.directory, currentProjectDirectory: request.projectDirectory })
  let transcript: Awaited<ReturnType<typeof store.load>>
  try { transcript = await store.load(id) }
  catch (e) { return unavailable(`This agent's saved conversation could not be read: ${e instanceof Error ? e.message : String(e)}`, id) }
  if (!transcript) return unavailable('This agent has not saved its conversation yet.', id)
  const { metadata } = transcript
  const owner = typeof metadata.subagent_handle_id === 'string' ? metadata.subagent_handle_id : metadata.subagent_id
  const parent = metadata.parent_session_id
  if (owner !== request.task || (typeof parent === 'string' && parent && parent !== request.parentSessionId)) {
    return unavailable('The saved conversation does not belong to this agent.', id)
  }
  let end = transcript.messages.length
  while (end > 0 && transcript.messages[end - 1]!.role === 'tool' && transcript.messages[end - 1]!.content === RESUME_REPLAY_SENTINEL) end -= 1
  const messages = transcript.messages.slice(0, end).flatMap((m): Message[] =>
    typeof m.role !== 'string' ? [] : m.role === 'assistant' && m.checkpoint_partial === true && m.content === PARTIAL_REASONING_PLACEHOLDER
      ? [{ ...m, role: m.role, content: '' }] : [{ ...m, role: m.role }])
  const assistants = messages.filter(m => m.role === 'assistant').length
  const session = {
    id, messages, toolExecutions: [...transcript.toolExecutions],
    thinkingContent: transcript.thinkingContent.length === assistants ? [...transcript.thinkingContent] : [],
  }
  for (let limit = request.limit; ; limit = Math.max(1, Math.floor(limit / 2))) {
    const page = sessionHistoryPage(session, limit, request.before)
    let clipped = false
    const clip = (v: string): string => {
      if (v.length <= SUBAGENT_HISTORY_TEXT_CHARS) return v
      clipped = true
      return `${v.slice(0, SUBAGENT_HISTORY_TEXT_CHARS)}\n… [${v.length - SUBAGENT_HISTORY_TEXT_CHARS} more characters not shown]`
    }
    const flat = page.actions.flatMap(a => a.messages.map(m => clipMessage(m, clip)))
    const projected = request.project ? request.project(flat) : flat
    let offset = 0
    const actions = page.actions.map(action => {
      const slice = projected.slice(offset, offset + action.messages.length)
      offset += action.messages.length
      return {
        ...action, messages: slice,
        executions: action.executions.map(e => { if (!isRec(e)) return e; const { result: _, ...rest } = e; return rest }),
        thinking: action.thinking.map(v => typeof v === 'string' ? clip(v) : v),
      }
    })
    const history = { ...page, actions, ...(clipped ? { clipped: true } : {}) }
    if (limit <= 1 || Buffer.byteLength(JSON.stringify(history), 'utf8') <= SUBAGENT_HISTORY_PAGE_BYTES) return { history_session_id: id, history }
  }
}

function clipMessage(m: Message, clip: (v: string) => string): Message {
  const content = typeof m.content === 'string' ? clip(m.content)
    : Array.isArray(m.content) ? m.content.map(p => {
      if (!isRec(p)) return p
      const next: Record<string, unknown> = { ...p }
      for (const k of ['text', 'thinking', 'think', 'content'] as const) if (typeof next[k] === 'string') next[k] = clip(next[k])
      return next
    }) : m.content
  const calls = Array.isArray(m.tool_calls)
    ? m.tool_calls.map(c => isRec(c) && isRec(c.function) && typeof c.function.arguments === 'string' ? { ...c, function: { ...c.function, arguments: clip(c.function.arguments) } } : c)
    : undefined
  return { ...m, content, ...(calls ? { tool_calls: calls } : {}), ...(typeof m.thinking === 'string' ? { thinking: clip(m.thinking) } : {}) }
}
