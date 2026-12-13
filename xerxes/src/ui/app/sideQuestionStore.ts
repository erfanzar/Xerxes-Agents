// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'

import { mergeSideQuestionTool, parseSideQuestionToolPayload } from '../../client/sideQuestionCore.js'
import { compactObj, isPlainObject, str, trimStr } from '../../client/wireSchema.js'
import { normalizeBtwEventPayload } from '../gatewayAdapter.js'
import type { BtwEventPayload, BtwEventToolInfo, SideQuestionHistoryTurn, SideQuestionResponse } from '../gatewayTypes.js'
import { rpcErrorMessage } from '../lib/rpc.js'

import type { GatewayRpc } from './interfaces.js'
import { $uiSessionId, getUiState } from './uiStore.js'

const MAX_SIDE_QUESTION_ENTRIES = 60
const UNSCOPED_SESSION_KEY = '__unscoped__'

export type SideQuestionStatus = 'streaming' | 'done' | 'error'
export type SideQuestionToolActivity = BtwEventToolInfo

export interface SideQuestionEntry {
  readonly requestId: string; readonly question: string; readonly answer: string
  readonly model?: string; readonly tools?: readonly SideQuestionToolActivity[]
  readonly status: SideQuestionStatus; readonly error?: string; readonly createdAt: number
}

export interface SideQuestionSessionSlice {
  readonly entries: readonly SideQuestionEntry[]; readonly activeRequestId: string | null
  readonly selectedModel?: string; readonly generation: number
}

export const EMPTY_SIDE_QUESTION_SLICE: SideQuestionSessionSlice = { entries: [], activeRequestId: null, generation: 0 }
export const $sideQuestionStore = atom<Record<string, SideQuestionSessionSlice>>({})

let nextClientRequestSeq = 0
export const createSideQuestionRequestId = (): string => `btw-${Date.now().toString(36)}-${++nextClientRequestSeq}`

/** Parse optional leading `--model <id>` or `-m <id>` flag from side question input. */
export function parseSideQuestionInput(raw: string): { readonly model?: string; readonly question: string } {
  const trimmed = raw.trim()
  if (!trimmed) return { question: '' }
  const match = /^(?:--model|-m)(?:=|\s+)("[^"]+"|'[^']+'|\S+)(?:\s+([\s\S]*))?$/.exec(trimmed)
  if (!match) return { question: trimmed }
  const model = match[1]!.replace(/^["']|["']$/g, '').trim()
  return { ...(model ? { model } : {}), question: (match[2] ?? '').trim() }
}

const resolveTargetKey = (sessionId?: string | null): string =>
  trimStr(sessionId) ?? trimStr(getUiState().sid) ?? UNSCOPED_SESSION_KEY

export function getSideQuestionSliceForSession(
  store: Readonly<Record<string, SideQuestionSessionSlice>>,
  sessionId?: string | null
): SideQuestionSessionSlice {
  const sid = trimStr(sessionId)
  if (sid) return store[sid] ?? store[UNSCOPED_SESSION_KEY] ?? EMPTY_SIDE_QUESTION_SLICE
  return store[UNSCOPED_SESSION_KEY] ?? Object.values(store).at(-1) ?? EMPTY_SIDE_QUESTION_SLICE
}

export const $activeSideQuestionSlice = computed([$sideQuestionStore, $uiSessionId], (store, sid) =>
  getSideQuestionSliceForSession(store, sid)
)
export const getActiveSideQuestionSlice = (): SideQuestionSessionSlice => $activeSideQuestionSlice.get()

const setSlice = (key: string, slice: SideQuestionSessionSlice) =>
  $sideQuestionStore.set({ ...$sideQuestionStore.get(), [key]: slice })

const capEntries = (entries: readonly SideQuestionEntry[]): readonly SideQuestionEntry[] =>
  entries.length > MAX_SIDE_QUESTION_ENTRIES ? entries.slice(entries.length - MAX_SIDE_QUESTION_ENTRIES) : entries

export function setSideQuestionModel(model: string | undefined, sessionId?: string | null): void {
  const key = resolveTargetKey(sessionId)
  const prev = $sideQuestionStore.get()[key] ?? EMPTY_SIDE_QUESTION_SLICE
  const cleaned = trimStr(model)
  setSlice(key, { entries: prev.entries, activeRequestId: prev.activeRequestId, ...(cleaned ? { selectedModel: cleaned } : {}), generation: prev.generation })
}

export function buildSideQuestionHistory(entries: readonly SideQuestionEntry[]): SideQuestionHistoryTurn[] {
  const history: SideQuestionHistoryTurn[] = []
  for (const e of entries) {
    if (e.status !== 'done') continue
    const q = e.question.trim(), a = e.answer.trim()
    if (q && a) history.push({ role: 'user', content: q }, { role: 'assistant', content: a })
  }
  return history
}

function parseBtwEventPayload(rawEvent: unknown): BtwEventPayload {
  if (isPlainObject(rawEvent) && rawEvent.kind === 'tool') {
    const rawTool = isPlainObject(rawEvent.tool) ? rawEvent.tool : null
    const parsed = rawTool ? parseSideQuestionToolPayload(rawEvent) : null
    const status: 'running' | 'done' | 'error' = rawTool?.status === 'running' || rawTool?.status === 'error' ? rawTool.status : 'done'
    return {
      session_id: str(rawEvent.session_id) ?? '', request_id: str(rawEvent.request_id) ?? '', kind: 'tool',
      ...compactObj({ model: trimStr(rawEvent.model), tool: parsed ? { ...parsed, status } : undefined })
    }
  }
  return normalizeBtwEventPayload(rawEvent)
}

export function applyBtwEvent(rawEvent: unknown, fallbackSessionId?: string | null): BtwEventPayload {
  const event = parseBtwEventPayload(rawEvent)
  const key = resolveTargetKey(event.session_id || fallbackSessionId)
  const requestId = event.request_id.trim()
  if (!requestId) return event

  const prev = $sideQuestionStore.get()[key] ?? EMPTY_SIDE_QUESTION_SLICE
  const existingIdx = prev.entries.findIndex(item => item.requestId === requestId)
  const existing = existingIdx >= 0 ? prev.entries[existingIdx] : undefined
  if (!existing && event.kind !== 'begin' && !event.question) return event

  const base: SideQuestionEntry = existing ?? {
    requestId, question: event.question ?? '', answer: '', ...compactObj({ model: event.model }), status: 'streaming', createdAt: Date.now()
  }
  const nextModel = event.model ?? base.model, nextQuestion = event.question || base.question
  let updated: SideQuestionEntry = base

  if (event.kind === 'begin') {
    updated = { ...base, question: nextQuestion, ...compactObj({ model: nextModel }), status: base.status === 'done' ? 'done' : 'streaming' }
  } else if (event.kind === 'tool' && event.tool) {
    updated = { ...base, question: nextQuestion, ...compactObj({ model: nextModel }), tools: mergeSideQuestionTool(base.tools, event.tool), status: base.status === 'done' ? 'done' : 'streaming' }
  } else if (event.kind === 'delta') {
    updated = { ...base, question: nextQuestion, answer: `${base.answer}${event.delta ?? ''}`, ...compactObj({ model: nextModel }), status: 'streaming' }
  } else if (event.kind === 'end') {
    updated = {
      requestId: base.requestId, question: nextQuestion, answer: event.answer ? event.answer : base.answer,
      ...compactObj({ model: nextModel, tools: base.tools?.length ? base.tools : undefined }), status: 'done', createdAt: base.createdAt
    }
  } else if (event.kind === 'error') {
    updated = {
      requestId: base.requestId, question: nextQuestion, answer: base.answer,
      ...compactObj({ model: nextModel, tools: base.tools?.length ? base.tools : undefined }),
      status: 'error', error: event.error || 'Side question failed.', createdAt: base.createdAt
    }
  }

  const nextEntries = existingIdx >= 0 ? prev.entries.map((item, i) => (i === existingIdx ? updated : item)) : capEntries([...prev.entries, updated])
  const activeRequestId = updated.status === 'streaming' ? requestId : prev.activeRequestId === requestId ? null : prev.activeRequestId
  setSlice(key, { entries: nextEntries, activeRequestId, ...compactObj({ selectedModel: prev.selectedModel }), generation: prev.generation })
  return event
}

function settleSideQuestionEntry(
  key: string, expectedGeneration: number, requestId: string,
  patch: { status: 'done'; answer?: string; model?: string } | { status: 'error'; error: string }
): void {
  const prev = $sideQuestionStore.get()[key]
  if (!prev || prev.generation !== expectedGeneration) return
  const idx = prev.entries.findIndex(entry => entry.requestId === requestId)
  if (idx < 0) return
  const base = prev.entries[idx]!
  const updated: SideQuestionEntry = patch.status === 'done'
    ? {
        requestId: base.requestId, question: base.question, answer: patch.answer || base.answer,
        ...compactObj({ model: patch.model || base.model, tools: base.tools?.length ? base.tools : undefined }),
        status: 'done', createdAt: base.createdAt
      }
    : {
        requestId: base.requestId, question: base.question, answer: base.answer,
        ...compactObj({ model: base.model, tools: base.tools?.length ? base.tools : undefined }),
        status: 'error', error: patch.error, createdAt: base.createdAt
      }
  setSlice(key, {
    entries: prev.entries.map((entry, i) => (i === idx ? updated : entry)),
    activeRequestId: prev.activeRequestId === requestId ? null : prev.activeRequestId,
    ...compactObj({ selectedModel: prev.selectedModel }), generation: prev.generation
  })
}

export async function askSideQuestion(
  rpc: GatewayRpc,
  params: { sessionId?: string | null; question: string; requestId?: string; model?: string }
): Promise<SideQuestionResponse | null> {
  const sid = trimStr(params.sessionId) ?? trimStr(getUiState().sid) ?? ''
  const parsed = parseSideQuestionInput(params.question)
  if (!parsed.question) { if (parsed.model) setSideQuestionModel(parsed.model, sid); return null }

  const key = resolveTargetKey(sid), requestId = params.requestId?.trim() || createSideQuestionRequestId()
  const prev = $sideQuestionStore.get()[key] ?? EMPTY_SIDE_QUESTION_SLICE
  const generation = prev.generation, history = buildSideQuestionHistory(prev.entries)
  const effectiveModel = params.model?.trim() || parsed.model || prev.selectedModel || ''
  const pendingEntry: SideQuestionEntry = {
    requestId, question: parsed.question, answer: '', ...(effectiveModel ? { model: effectiveModel } : {}), status: 'streaming', createdAt: Date.now()
  }
  setSlice(key, {
    entries: capEntries([...prev.entries.filter(item => item.requestId !== requestId), pendingEntry]),
    activeRequestId: requestId, ...compactObj({ selectedModel: prev.selectedModel }), generation
  })

  try {
    const res = await rpc<SideQuestionResponse>(
      'session.side_question',
      { ...(sid ? { session_id: sid } : {}), request_id: requestId, question: parsed.question, ...(effectiveModel ? { model: effectiveModel } : {}), ...(history.length ? { history } : {}) },
      { reportError: false }
    )
    if (!res) { settleSideQuestionEntry(key, generation, requestId, { status: 'error', error: 'Could not reach daemon for side question.' }); return null }
    if (res.ok === false) { settleSideQuestionEntry(key, generation, requestId, { status: 'error', error: res.error || 'Side question request was refused.' }); return res }
    settleSideQuestionEntry(key, generation, requestId, { status: 'done', ...compactObj({ answer: str(res.answer), model: str(res.model) }) })
    return res
  } catch (cause) {
    settleSideQuestionEntry(key, generation, requestId, { status: 'error', error: rpcErrorMessage(cause) })
    return null
  }
}

export function clearSideQuestions(sessionId?: string | null): void {
  const key = resolveTargetKey(sessionId)
  const prev = $sideQuestionStore.get()[key] ?? EMPTY_SIDE_QUESTION_SLICE
  setSlice(key, { entries: [], activeRequestId: null, ...compactObj({ selectedModel: prev.selectedModel }), generation: prev.generation + 1 })
}

export const resetSideQuestionStore = (): void => { $sideQuestionStore.set({}) }
