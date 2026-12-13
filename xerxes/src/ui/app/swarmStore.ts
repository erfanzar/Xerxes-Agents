// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'

import { mergeSwarmMessages } from '../../client/swarmCore.js'
import { trimStr } from '../../client/wireSchema.js'
import type {
  SwarmBoardMessage, SwarmBoardResponse, SwarmEventPayload, SwarmMemberActivitySnapshot, SwarmStatusSnapshot
} from '../gatewayTypes.js'
import { normalizeSwarmBoardResponse, normalizeSwarmEventPayload, normalizeSwarmStatus } from '../lib/swarmFormat.js'

import type { GatewayRpc } from './interfaces.js'
import { $uiSessionId, getUiState } from './uiStore.js'

const UNSCOPED_SESSION_KEY = '__unscoped__'

export interface SwarmSessionSlice {
  readonly status: SwarmStatusSnapshot | null
  readonly messages: readonly SwarmBoardMessage[]
  readonly activities: Readonly<Record<string, SwarmMemberActivitySnapshot>>
  readonly head: number
  readonly updatedAt: number
}

export const EMPTY_SWARM_SLICE: SwarmSessionSlice = { status: null, messages: [], activities: {}, head: 0, updatedAt: 0 }
export const $swarmStore = atom<Record<string, SwarmSessionSlice>>({})

const resolveTargetKey = (sessionId?: string | null): string =>
  trimStr(sessionId) ?? trimStr(getUiState().sid) ?? UNSCOPED_SESSION_KEY

const setSlice = (key: string, slice: SwarmSessionSlice) => $swarmStore.set({ ...$swarmStore.get(), [key]: slice })
const mergeBoard = (a: readonly SwarmBoardMessage[], b: readonly SwarmBoardMessage[]): SwarmBoardMessage[] =>
  [...(mergeSwarmMessages(a, b) as readonly SwarmBoardMessage[])]

export function getSwarmSliceForSession(
  store: Readonly<Record<string, SwarmSessionSlice>>,
  sessionId?: string | null
): SwarmSessionSlice {
  const sid = trimStr(sessionId)
  if (sid) {
    if (store[sid]) return store[sid]!
    const unscoped = store[UNSCOPED_SESSION_KEY]
    return unscoped && (!unscoped.status?.session_id || unscoped.status.session_id === sid) ? unscoped : EMPTY_SWARM_SLICE
  }
  return store[UNSCOPED_SESSION_KEY] ?? Object.values(store).at(-1) ?? EMPTY_SWARM_SLICE
}

export const $activeSwarmSlice = computed([$swarmStore, $uiSessionId], (store, sid) => getSwarmSliceForSession(store, sid))
export const $activeSwarmStatus = computed($activeSwarmSlice, slice => slice.status)
export const getActiveSwarmSlice = (): SwarmSessionSlice => $activeSwarmSlice.get()

export const hasPersistedSwarmContent = (status: SwarmStatusSnapshot | null | undefined): boolean =>
  Boolean(status && (status.active || status.head > 0 || status.members.length > 1 || status.title.trim() || status.overview))

export function applySwarmStatus(rawStatus: unknown, fallbackSessionId?: string | null): SwarmStatusSnapshot {
  const fallback = trimStr(fallbackSessionId) ?? trimStr(getUiState().sid) ?? ''
  const status = normalizeSwarmStatus(rawStatus, fallback)
  const key = resolveTargetKey(status.session_id || fallback)
  const prev = $swarmStore.get()[key] ?? EMPTY_SWARM_SLICE
  const emptyUnstarted = !hasPersistedSwarmContent(status)
  const messages = emptyUnstarted ? [] : prev.messages
  const head = Math.max(status.head, messages.at(-1)?.seq ?? 0)
  const nextStatus = head !== status.head ? { ...status, head } : status
  setSlice(key, { status: nextStatus, messages, activities: emptyUnstarted ? {} : prev.activities, head, updatedAt: Date.now() })
  return nextStatus
}

export function applySwarmBoard(
  sessionId: string | null | undefined,
  rawBoard: unknown,
  options: { resetIfEmptyHead?: boolean } = {}
): SwarmBoardResponse {
  const board = normalizeSwarmBoardResponse(rawBoard)
  const key = resolveTargetKey(sessionId)
  const prev = $swarmStore.get()[key] ?? EMPTY_SWARM_SLICE
  const messages = options.resetIfEmptyHead && board.head === 0 && board.messages.length === 0
    ? []
    : mergeBoard(prev.messages, board.messages)
  const head = Math.max(prev.head, board.head, messages.at(-1)?.seq ?? 0)
  const status = prev.status ? { ...prev.status, head: Math.max(prev.status.head, head) } : null
  setSlice(key, { status, messages, activities: prev.activities, head, updatedAt: Date.now() })
  return { head, messages }
}

export function applySwarmEvent(rawEvent: unknown, fallbackSessionId?: string | null): SwarmEventPayload {
  const event = normalizeSwarmEventPayload(rawEvent)
  const key = resolveTargetKey(event.session_id || event.status?.session_id || fallbackSessionId)
  const prev = $swarmStore.get()[key] ?? EMPTY_SWARM_SLICE
  const messages = event.message ? mergeBoard(prev.messages, [event.message]) : prev.messages
  const head = Math.max(prev.head, event.head, event.status?.head ?? 0, messages.at(-1)?.seq ?? 0)
  const targetMemberName = event.member_name ?? event.member?.name
  const activities = targetMemberName && event.activity ? { ...prev.activities, [targetMemberName]: event.activity } : prev.activities

  let status: SwarmStatusSnapshot | null = event.status ?? prev.status
  if (status) {
    let members = status.members
    if (!event.status && targetMemberName && (event.member || event.activity)) {
      members = members.map(existing => {
        if (existing.name !== targetMemberName) return existing
        const merged = event.member ? { ...existing, ...event.member } : existing
        if (!event.activity) return merged
        const label = merged.state === 'working'
          ? event.activity.summary ?? (event.activity.phase === 'thinking' ? 'Thinking…' : event.activity.phase === 'responding' ? 'Responding…' : undefined)
          : undefined
        const { current_activity: _prev, ...withoutAct } = merged
        return label ? { ...withoutAct, current_activity: label } : withoutAct
      })
    }
    status = { ...status, members, head: Math.max(status.head, head), active: event.status ? event.status.active : status.active || Boolean(event.message) }
  } else if (event.message || event.kind === 'member_added' || event.kind === 'titled') {
    const fb = typeof fallbackSessionId === 'string' ? fallbackSessionId : ''
    status = normalizeSwarmStatus({ active: true, session_id: event.session_id || fb, head }, fb)
  }

  setSlice(key, { status, messages, activities, head, updatedAt: Date.now() })
  return event
}

export async function refreshSwarmSession(
  rpc: GatewayRpc,
  sessionId?: string | null,
  options: { reportError?: boolean; channel?: string; limit?: number } = {}
): Promise<{ status: SwarmStatusSnapshot | null; board: SwarmBoardResponse | null }> {
  const sid = trimStr(sessionId) ?? trimStr(getUiState().sid)
  const sessionParam = sid ? { session_id: sid } : {}
  const boardParams: Record<string, unknown> = {
    ...sessionParam, limit: options.limit ?? 100,
    ...(options.channel && options.channel !== '*' ? { channel: options.channel } : {})
  }
  const rpcOpts = options.reportError === undefined ? undefined : { reportError: options.reportError }
  const [rawStatus, rawBoard] = await Promise.all([
    rpc<Record<string, unknown>>('swarm.status', sessionParam, rpcOpts),
    rpc<Record<string, unknown>>('swarm.board', boardParams, rpcOpts)
  ])
  const status = rawStatus && rawStatus.ok !== false ? applySwarmStatus(rawStatus, sid) : null
  const board = rawBoard && rawBoard.ok !== false
    ? applySwarmBoard(status?.session_id ?? sid, rawBoard, { resetIfEmptyHead: !options.channel || options.channel === '*' })
    : null
  return { status, board }
}

export const resetSwarmStore = (): void => { $swarmStore.set({}) }
