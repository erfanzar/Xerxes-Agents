// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import http from 'node:http'
import https from 'node:https'
import { join } from 'node:path'

import { errorMessage, isRecord } from '../../core/parse.js'
import {
  HUB_HEALTH_ACTIONS, HUB_HEALTH_CHANNEL_PREFIX, asHubWorkspaceCounts, isHubHealthAction, isHubNoticeKind,
  type HubHealthDismissed, type HubHealthResult, type HubHealthState,
} from '../hubHealthShared.js'
import { HUB_SETTINGS_FILE, readStoredHubCached } from './hubStorage.js'
import { readCachedSync, writeAtomicSync } from './jsonStore.js'

export const HUB_NOTICE_FILE = 'desktop-hub-notice.json'
export const HUB_HEALTH_TIMEOUT_MS = 10_000
export const HUB_FOCUS_RECHECK_MS = 30_000
const MAX_BODY_BYTES = 64 * 1024, NOTICE_TAG = 'hub-notice'

export interface HubHealthPort {
  readHub(): { readonly target: string | null; readonly origin: string } | undefined
  get(url: string, timeoutMs: number): Promise<{ readonly status: number; readonly body: string }>
  readDismissed(): HubHealthDismissed; writeDismissed(value: HubHealthDismissed): void; now(): number
}
export interface HubHealth {
  handle(action: unknown, params: unknown): Promise<HubHealthResult>; check(): Promise<HubHealthState>
  recheckOnFocus(): void; state(): HubHealthState; onChange(listener: (state: HubHealthState) => void): () => void
}
export interface HubHealthIpcMain { handle(channel: string, listener: (event: unknown, ...args: unknown[]) => unknown): void }

const oneLine = (text: string, max = 200): string => text.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max)
const bodyOf = (text: string): Record<string, unknown> => { try { const v: unknown = JSON.parse(text); return isRecord(v) ? v : {} } catch { return {} } }

export function readHealthz(status: number, text: string): Pick<HubHealthState, 'kind' | 'detail' | 'workspaces'> {
  if (status < 200 || status >= 300) return { kind: 'unreachable', detail: `the Hub answered HTTP ${status}`, workspaces: null }
  const body = bodyOf(text), workspaces = asHubWorkspaceCounts(body.workspaces ?? null) ?? null
  if (body.status === 'identity_unavailable') return { kind: 'degraded', detail: 'the Hub is running without its sign-in identity', workspaces }
  if (body.status === 'degraded' && workspaces) {
    const offline = workspaces.total - workspaces.online
    return { kind: 'degraded', detail: offline > 0 ? `${offline} of ${workspaces.total} workspace${workspaces.total === 1 ? '' : 's'} offline` : 'some workspaces report problems', workspaces }
  }
  if (body.status === 'ok' || body.status === 'degraded') return { kind: body.status === 'ok' ? 'online' : 'degraded', detail: null, workspaces }
  return { kind: 'unreachable', detail: 'the address answered, but not as a Xerxes Hub', workspaces: null }
}

const sameHealthState = (a: HubHealthState, b: HubHealthState): boolean =>
  a.kind === b.kind && a.target === b.target && a.origin === b.origin && a.detail === b.detail
  && a.dismissed.not_configured === b.dismissed.not_configured && a.dismissed.unreachable === b.dismissed.unreachable
  && a.workspaces?.total === b.workspaces?.total && a.workspaces?.online === b.workspaces?.online && a.workspaces?.degraded === b.workspaces?.degraded

export function createHubHealth(port: HubHealthPort): HubHealth {
  const listeners = new Set<(state: HubHealthState) => void>()
  let dismissed = port.readDismissed(), running: Promise<HubHealthState> | undefined, lastCheck = -Infinity
  let current: HubHealthState = { kind: 'unknown', target: null, origin: null, detail: null, workspaces: null, checked_at: null, dismissed }
  const publish = (next: HubHealthState): HubHealthState => {
    const changed = !sameHealthState(current, next); current = next
    if (changed) for (const fn of listeners) { try { fn(next) } catch {} }
    return next
  }
  const run = async (): Promise<HubHealthState> => {
    lastCheck = port.now()
    const hub = port.readHub(), at = new Date(port.now()).toISOString()
    if (!hub) return publish({ kind: 'not_configured', target: null, origin: null, detail: null, workspaces: null, checked_at: at, dismissed })
    let verdict: Pick<HubHealthState, 'kind' | 'detail' | 'workspaces'>
    try { const res = await port.get(`${hub.origin.replace(/\/+$/, '')}/healthz`, HUB_HEALTH_TIMEOUT_MS); verdict = readHealthz(res.status, res.body) }
    catch (error) { verdict = { kind: 'unreachable', detail: oneLine(errorMessage(error)) || 'no answer', workspaces: null } }
    return publish({ ...verdict, target: hub.target, origin: hub.origin, checked_at: new Date(port.now()).toISOString(), dismissed })
  }
  const check = (): Promise<HubHealthState> => (running ??= run().finally(() => { running = undefined }))
  const setDismissed = (kind: unknown, value: boolean): HubHealthResult => {
    if (!isHubNoticeKind(kind)) return { ok: false, code: 'invalid_request', message: 'kind must be not_configured or unreachable' }
    const next = { ...dismissed, [kind]: value }; port.writeDismissed(next); dismissed = next
    return { ok: true, state: publish({ ...current, dismissed }) }
  }
  return {
    async handle(action, params) {
      if (!isHubHealthAction(action)) return { ok: false, code: 'unknown_action', message: 'Unknown Hub health action' }
      const fields = isRecord(params) ? params : {}
      if (action === 'status') return { ok: true, state: current.kind === 'unknown' ? await check() : current }
      if (action === 'recheck') return { ok: true, state: await check() }
      return setDismissed(fields.kind, action === 'dismiss')
    },
    check, recheckOnFocus() { if (!running && port.now() - lastCheck >= HUB_FOCUS_RECHECK_MS) void check() },
    state: () => current, onChange(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
  }
}

function nodeGet(url: string, timeoutMs: number): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    let parsed: URL
    try { parsed = new URL(url) } catch { reject(new Error('the saved Hub address is not a valid URL')); return }
    const secure = parsed.protocol === 'https:'
    if (!secure && parsed.protocol !== 'http:') { reject(new Error('the saved Hub address is not http(s)')); return }
    const req = (secure ? https : http).get(parsed, { agent: false, timeout: timeoutMs, headers: { accept: 'application/json' } }, res => {
      const chunks: Buffer[] = []
      let size = 0
      res.on('data', (chunk: Buffer) => { if ((size += chunk.length) > MAX_BODY_BYTES) res.destroy(new Error('the Hub answered with too much data')); else chunks.push(chunk) })
      res.on('error', reject)
      res.on('end', () => resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') }))
    })
    req.on('timeout', () => req.destroy(new Error(`no answer within ${Math.round(timeoutMs / 1000)} s`)))
    req.on('error', reject)
  })
}

export function createNodeHubHealthPort(options: { readonly home: string }): HubHealthPort {
  const settingsFile = join(options.home, HUB_SETTINGS_FILE), noticeFile = join(options.home, HUB_NOTICE_FILE)
  return {
    readHub() { const hub = readStoredHubCached(settingsFile); return hub ? { target: hub.target, origin: hub.origin } : undefined },
    get: nodeGet,
    readDismissed() {
      const res = readCachedSync(noticeFile, raw => {
        const p = bodyOf(raw)
        return { not_configured: p.not_configured === true, unreachable: p.unreachable === true } satisfies HubHealthDismissed
      }, NOTICE_TAG)
      return res.ok ? { ...res.value } : { not_configured: false, unreachable: false }
    },
    writeDismissed(value) { writeAtomicSync(noticeFile, `${JSON.stringify({ version: 1, ...value }, null, 2)}\n`, { fileMode: 0o600, tag: NOTICE_TAG, cacheValue: { ...value } }) },
    now: () => Date.now(),
  }
}

export const hubHealthChannels = (): readonly string[] => HUB_HEALTH_ACTIONS.map(a => HUB_HEALTH_CHANNEL_PREFIX + a)

export function registerHubHealthIpc(ipc: HubHealthIpcMain, health: HubHealth): void {
  for (const action of HUB_HEALTH_ACTIONS) {
    ipc.handle(HUB_HEALTH_CHANNEL_PREFIX + action, async (_e, params) => {
      try { return await health.handle(action, params ?? {}) }
      catch (error) { return { ok: false, code: 'failed', message: oneLine(errorMessage(error)) } satisfies HubHealthResult }
    })
  }
}
