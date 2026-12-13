// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseRelayPairFragment } from '../client/relayProtocol.js'
import { isPlainObject, num, str } from '../client/wireSchema.js'
import type { HubHttp } from './api.js'
import { urlBase64ToBytes } from './pwa/push.js'

export interface PairFragment { readonly pairingId: string; readonly code: string; readonly comparison?: string; readonly relay?: { readonly roomId: string; readonly roomKey: string } }
export type PairingRead = { readonly kind: 'found'; readonly fragment: PairFragment } | { readonly kind: 'invalid' } | { readonly kind: 'missing' } | { readonly kind: 'resume'; readonly comparison?: string }
export interface PairStorage { getItem(key: string): string | null; setItem(key: string, value: string): void; removeItem(key: string): void }
export interface PairWindow {
  readonly location: { readonly hash: string; readonly pathname: string; readonly search: string }
  readonly history: { replaceState(data: unknown, unused: string, url?: string | null): void }
}
export type PairState =
  | { readonly phase: 'missing' | 'invalid' | 'paired' }
  | { readonly phase: 'submitting' | 'waiting' | 'timeout'; readonly comparison?: string }
  | { readonly phase: 'rejected'; readonly message: string }
  | { readonly phase: 'unavailable'; readonly message: string; readonly comparison?: string }
export type PairAction =
  | { readonly type: 'accepted'; readonly comparison?: string }
  | { readonly type: 'rejected' | 'unavailable'; readonly message: string }
  | { readonly type: 'confirmed' | 'expired' | 'retry' }
export interface PairingSessionOptions {
  readonly read: PairingRead; readonly consumed: { current: boolean }
  readonly http: Pick<HubHttp, 'consumePairing' | 'refresh'>; readonly deviceLabel: string
  readonly storage: PairStorage | undefined; readonly dispatch: (action: PairAction) => void
  readonly onPaired: () => void; readonly pollMs?: number | undefined; readonly maxWaitMs?: number | undefined; readonly now?: (() => number) | undefined
}

const AWAIT_KEY = 'xerxes.pair.awaiting'
export const PAIR_AWAIT_TTL_MS = 10 * 60_000

export function rememberPairingAwait(storage: PairStorage | undefined, now: number, comparison?: string): void {
  try { storage?.setItem(AWAIT_KEY, JSON.stringify({ until: now + PAIR_AWAIT_TTL_MS, ...(comparison === undefined ? {} : { comparison: comparison.slice(0, 16) }) })) }
  catch { /* storage optional */ }
}
export const browserPairStorage = (): PairStorage | undefined => { try { return typeof sessionStorage === 'undefined' ? undefined : sessionStorage } catch { return undefined } }
export const forgetPairingAwait = (storage: PairStorage | undefined): void => { try { storage?.removeItem(AWAIT_KEY) } catch { /* ignore */ } }

export function pairingAwait(storage: PairStorage | undefined, now: number): { readonly comparison?: string } | undefined {
  let text: string | null = null
  try { text = storage?.getItem(AWAIT_KEY) ?? null } catch { return undefined }
  if (text === null) return undefined
  try {
    const value: unknown = JSON.parse(text)
    if (!isPlainObject(value)) return undefined
    const until = num(value.until)
    if (until === undefined || until <= now) { forgetPairingAwait(storage); return undefined }
    const comp = str(value.comparison)
    return comp !== undefined ? { comparison: comp.slice(0, 16) } : {}
  } catch { forgetPairingAwait(storage); return undefined }
}

export function readPairRoute(win: PairWindow, storage: PairStorage | undefined, now: number): PairingRead {
  const read = takePairingFragment(win)
  if (read.kind !== 'missing') { forgetPairingAwait(storage); return read }
  const waiting = pairingAwait(storage, now)
  return waiting === undefined ? read : waiting.comparison === undefined ? { kind: 'resume' } : { kind: 'resume', comparison: waiting.comparison }
}

function decodeBase64UrlJson(text: string): Readonly<Record<string, unknown>> | undefined {
  if (!/^[A-Za-z0-9_-]+$/.test(text) || text.length > 2048) return undefined
  try {
    const value: unknown = JSON.parse(new TextDecoder().decode(urlBase64ToBytes(text)))
    return isPlainObject(value) ? value : undefined
  } catch { return undefined }
}

export function parsePairFragment(hash: string): PairFragment | undefined {
  const body = hash.startsWith('#') ? hash.slice(1) : hash
  const relayTicket = parseRelayPairFragment(body)
  if (relayTicket !== undefined) return { pairingId: relayTicket.pairingId, code: relayTicket.code, relay: { roomId: relayTicket.roomId, roomKey: relayTicket.roomKey } }
  const ticket = decodeBase64UrlJson(body)
  if (ticket !== undefined) {
    const id = str(ticket.pairing_id), secret = str(ticket.code)
    return id && secret && id.length <= 200 && secret.length <= 512 ? { pairingId: id, code: secret } : undefined
  }
  const params = new URLSearchParams(body), pairingId = params.get('pairing_id') ?? params.get('p'), code = params.get('code') ?? params.get('c')
  if (!pairingId || !code || pairingId.length > 200 || code.length > 512) return undefined
  const comparison = params.get('cc') ?? params.get('comparison')
  return { pairingId, code, ...(comparison ? { comparison: comparison.slice(0, 16) } : {}) }
}

export function takePairingFragment(win: PairWindow): PairingRead {
  const { hash } = win.location
  if (hash.length <= 1) return { kind: 'missing' }
  const fragment = parsePairFragment(hash)
  win.history.replaceState(null, '', `${win.location.pathname}${win.location.search}`)
  return fragment ? { kind: 'found', fragment } : { kind: 'invalid' }
}

export const deviceLabelFromUserAgent = (ua: string): string =>
  /iPhone/i.test(ua) ? 'iPhone' : /iPad/i.test(ua) ? 'iPad' : /Android/i.test(ua) ? (/Mobile/i.test(ua) ? 'Android phone' : 'Android tablet') : 'Browser'

const comparisonOf = (state: PairState): { readonly comparison?: string } => ('comparison' in state && state.comparison !== undefined ? { comparison: state.comparison } : {})

export function initialPairState(read: PairingRead): PairState {
  if (read.kind === 'missing' || read.kind === 'invalid') return { phase: read.kind }
  const comparison = read.kind === 'resume' ? read.comparison : read.fragment.comparison
  return { phase: read.kind === 'resume' ? 'waiting' : 'submitting', ...(comparison === undefined ? {} : { comparison }) }
}

export function reducePair(state: PairState, action: PairAction): PairState {
  switch (action.type) {
    case 'accepted': { const c = action.comparison ?? ('comparison' in state ? state.comparison : undefined); return c === undefined ? { phase: 'waiting' } : { phase: 'waiting', comparison: c } }
    case 'rejected': return { phase: 'rejected', message: action.message }
    case 'unavailable': return { phase: 'unavailable', message: action.message, ...comparisonOf(state) }
    case 'confirmed': return state.phase === 'waiting' ? { phase: 'paired' } : state
    case 'expired': return state.phase === 'waiting' ? { phase: 'timeout', ...comparisonOf(state) } : state
    case 'retry': return state.phase === 'unavailable' ? { phase: 'submitting', ...comparisonOf(state) } : state
  }
}

export function startPairingSession(options: PairingSessionOptions): () => void {
  const { read, consumed, http, deviceLabel, storage, dispatch, onPaired } = options
  if (read.kind !== 'found' && read.kind !== 'resume') return () => undefined
  const now = options.now ?? Date.now, pollMs = options.pollMs ?? 2_000, maxWait = options.maxWaitMs ?? 5 * 60_000
  let cancelled = false, pollTimer: ReturnType<typeof setTimeout> | undefined, wakePoll: (() => void) | undefined
  const paired = (): void => { forgetPairingAwait(storage); dispatch({ type: 'confirmed' }); onPaired() }

  void (async () => {
    if (read.kind === 'found' && !consumed.current) {
      const { fragment } = read
      const outcome = await http.consumePairing({ pairing_id: fragment.pairingId, code: fragment.code, device_label: deviceLabel })
      if (cancelled) return
      if (outcome.status === 'rejected' || outcome.status === 'unavailable') { dispatch({ type: outcome.status, message: outcome.message }); return }
      consumed.current = true
      dispatch(outcome.comparisonCode === undefined ? { type: 'accepted' } : { type: 'accepted', comparison: outcome.comparisonCode })
      if (outcome.active) { paired(); return }
      rememberPairingAwait(storage, now(), outcome.comparisonCode ?? fragment.comparison)
    }
    const started = now()
    while (!cancelled) {
      const refreshed = await http.refresh()
      if (cancelled) return
      if (refreshed.status === 'ok') { paired(); return }
      if (refreshed.status === 'denied') { forgetPairingAwait(storage); dispatch({ type: 'rejected', message: 'The desktop did not accept this phone, or the pairing expired. Create a new pairing code and scan it again.' }); return }
      if (now() - started > maxWait) { forgetPairingAwait(storage); dispatch({ type: 'expired' }); return }
      await new Promise<void>(resolve => { wakePoll = resolve; pollTimer = setTimeout(() => { pollTimer = wakePoll = undefined; resolve() }, pollMs) })
    }
  })()

  return () => { cancelled = true; if (pollTimer !== undefined) clearTimeout(pollTimer); pollTimer = undefined; wakePoll?.(); wakePoll = undefined }
}
