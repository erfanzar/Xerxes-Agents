// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const HUB_WS_SUFFIX = '/api/hub/v1/ws'
export const COCKPIT_CHANNEL_PREFIX = 'hub.cockpit.'
export const COCKPIT_SOCKET_EVENT = 'hub.cockpit.socket'
export const COCKPIT_PROGRESS_EVENT = 'hub.cockpit.progress'
export const COCKPIT_MAX_FRAME_BYTES = 1024 * 1024
export const COCKPIT_ACTIONS = [
  'status', 'save', 'setupLocal', 'localStatus', 'localStart', 'localStop',
  'tailscaleEnable', 'tailscaleDisable', 'relayStatus', 'relayEnable', 'relayDisable', 'relayRotate',
  'forget', 'link', 'pair', 'confirm', 'machines', 'syncSsh', 'devices', 'revokeDevice', 'signin',
  'socket.open', 'socket.send', 'socket.close',
] as const

export type CockpitAction = (typeof COCKPIT_ACTIONS)[number]
export type HubMode = 'local' | 'remote'
export type PairTransport = 'direct' | 'relay'
export type InputCheck<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly message: string }
export type CockpitFailureCode =
  | 'invalid_input' | 'no_target' | 'no_origin' | 'cli_unavailable' | 'cli_failed' | 'bad_output'
  | 'timeout' | 'busy' | 'not_signed_in' | 'hub_unreachable' | 'socket_closed' | 'storage_failed'

export interface CockpitFailure { readonly ok: false; readonly code: CockpitFailureCode; readonly message: string; readonly denied?: true }
export type CockpitResult<T extends object = Record<string, unknown>> = ({ readonly ok: true } & T) | CockpitFailure
export interface CockpitStatus {
  readonly mode?: HubMode; readonly target: string | null; readonly origin: string | null; readonly wsUrl: string | null
  readonly fingerprint: string | null; readonly hubVersion: string | null; readonly linkedMachineId: string | null
  readonly hasSession: boolean; readonly relayOrigin?: string | null; readonly tailscaleOrigin?: string | null
}
export interface CockpitRelayStatus { readonly enabled: boolean; readonly relayOrigin: string | null; readonly roomId: string | null; readonly tailscaleOrigin: string | null; readonly dualMode: boolean }
export interface CockpitLocalStatus { readonly running: boolean; readonly pid: number | null; readonly httpReady: boolean; readonly workspaceCount: number }
export interface CockpitTailscaleResult { readonly enabled: boolean; readonly tailscaleOrigin: string | null; readonly active: boolean; readonly approvalUrl: string | null; readonly note: string | null }
export interface CockpitProject { readonly workspaceId: string; readonly projectDir: string; readonly label: string; readonly health: string }
export interface CockpitMachine { readonly id: string; readonly label: string; readonly endpointKind: string; readonly discover: boolean; readonly projects: readonly CockpitProject[] }
export interface CockpitLink { readonly machineId: string; readonly remoteSocket: string; readonly servicePath: string | null }
export interface CockpitPairing { readonly pairingId: string; readonly url: string; readonly comparisonCode: string; readonly expiresAt: string; readonly confirmRequired: boolean; readonly qrDataUrl: string | null }
export interface CockpitDevice { readonly id: string; readonly userId: string; readonly displayName: string; readonly label: string; readonly status: string; readonly createdAt: string | null; readonly lastSeenAt: string | null; readonly revokedAt: string | null }

export interface CockpitReplyMap {
  readonly status: { readonly status: CockpitStatus }
  readonly save: { readonly status: CockpitStatus }
  readonly setupLocal: { readonly status: CockpitStatus; readonly relay: CockpitRelayStatus; readonly running: boolean; readonly enrolled: boolean; readonly machines: readonly CockpitMachine[]; readonly machinesError: string | null; readonly tailscaleApprovalUrl?: string | null; readonly tailscaleNote?: string | null }
  readonly localStatus: { readonly local: CockpitLocalStatus }
  readonly localStart: { readonly local: CockpitLocalStatus; readonly status: CockpitStatus }
  readonly localStop: { readonly local: CockpitLocalStatus }
  readonly tailscaleEnable: { readonly tailscale: CockpitTailscaleResult; readonly relay: CockpitRelayStatus; readonly status: CockpitStatus; readonly restarted: boolean }
  readonly tailscaleDisable: { readonly tailscale: CockpitTailscaleResult; readonly relay: CockpitRelayStatus; readonly status: CockpitStatus; readonly restarted: boolean }
  readonly relayStatus: { readonly relay: CockpitRelayStatus; readonly status: CockpitStatus }
  readonly relayEnable: { readonly relay: CockpitRelayStatus; readonly status: CockpitStatus; readonly restarted: boolean }
  readonly relayDisable: { readonly relay: CockpitRelayStatus; readonly status: CockpitStatus; readonly restarted: boolean }
  readonly relayRotate: { readonly relay: CockpitRelayStatus; readonly status: CockpitStatus; readonly restarted: boolean }
  readonly forget: { readonly status: CockpitStatus }
  readonly link: { readonly link: CockpitLink; readonly machines: readonly CockpitMachine[]; readonly machinesError: string | null; readonly status: CockpitStatus }
  readonly pair: { readonly pairing: CockpitPairing }
  readonly confirm: { readonly deviceId: string }
  readonly machines: { readonly machines: readonly CockpitMachine[] }
  readonly syncSsh: { readonly machines: readonly CockpitMachine[]; readonly syncedCount: number; readonly totalSaved: number; readonly skippedCount: number }
  readonly devices: { readonly devices: readonly CockpitDevice[] }
  readonly revokeDevice: { readonly deviceId: string }
  readonly signin: { readonly origin: string; readonly wsUrl: string }
  readonly 'socket.open': object
  readonly 'socket.send': object
  readonly 'socket.close': object
}

export type HubSocketEvent =
  | { readonly id: string; readonly type: 'open' }
  | { readonly id: string; readonly type: 'message'; readonly data: string }
  | { readonly id: string; readonly type: 'binary' }
  | { readonly id: string; readonly type: 'error'; readonly message: string }
  | { readonly id: string; readonly type: 'close'; readonly code: number; readonly reason: string }
export interface CockpitProgress { readonly op: 'link'; readonly line: string }

const USER = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/
const HOST = /^[A-Za-z0-9][A-Za-z0-9._-]{0,253}$/
const LABEL = /^[\p{L}\p{N}][\p{L}\p{N} ._()-]{0,39}$/u
const QR_MAX_CHARS = 262_144

export function checkHubTarget(value: unknown): InputCheck<string> {
  if (typeof value !== 'string') return { ok: false, message: 'The Hub SSH address must be text.' }
  const target = value.trim()
  if (target === '') return { ok: false, message: 'Enter the Hub SSH address, for example xerxes@203.0.113.10.' }
  if (target.length > 320) return { ok: false, message: 'That address is too long.' }
  if (target.startsWith('-')) return { ok: false, message: 'An address cannot start with a dash.' }
  const at = target.indexOf('@'), user = at < 0 ? undefined : target.slice(0, at), host = at < 0 ? target : target.slice(at + 1)
  if (user !== undefined && !USER.test(user)) return { ok: false, message: 'The user name in that address is not valid.' }
  if (!HOST.test(host) || host.includes('..')) return { ok: false, message: 'Use a host name, an IP address or an SSH alias, like xerxes@203.0.113.10. No spaces or special characters.' }
  return { ok: true, value: target }
}

export function checkDeviceLabel(value: unknown): InputCheck<string> {
  if (typeof value !== 'string') return { ok: false, message: 'The device label must be text.' }
  const label = value.trim()
  return LABEL.test(label) ? { ok: true, value: label } : { ok: false, message: 'Use 1 to 40 letters, numbers or spaces for the device label.' }
}

const regexCheck = (re: RegExp, msg: string, trim: boolean) => (value: unknown): InputCheck<string> => {
  const s = typeof value === 'string' ? (trim ? value.trim() : value) : ''
  return typeof value === 'string' && re.test(s) ? { ok: true, value: s } : { ok: false, message: msg }
}
export const checkPairingId = regexCheck(/^[A-Za-z0-9_][A-Za-z0-9_-]{0,99}$/, 'That pairing id is not valid.', false)
export const checkComparisonCode = regexCheck(/^[A-Za-z0-9][A-Za-z0-9-]{0,19}$/, 'That code is not valid.', true)
export const checkDeviceId = regexCheck(/^[A-Za-z0-9_][A-Za-z0-9_-]{0,99}$/, 'That device id is not valid.', true)

export function checkRelayOrigin(value: unknown): InputCheck<string> {
  if (typeof value !== 'string') return { ok: false, message: 'The relay address must be text.' }
  const trimmed = value.trim()
  if (trimmed === '') return { ok: false, message: 'Enter your Cloudflare Worker URL, for example https://xerxes-rc.yourname.workers.dev.' }
  if (trimmed.length > 320) return { ok: false, message: 'That relay address is too long.' }
  if (trimmed.startsWith('-')) return { ok: false, message: 'A relay address cannot start with a dash.' }
  if (/\s/.test(trimmed)) return { ok: false, message: 'A relay address cannot contain spaces.' }
  let origin: string
  try { origin = parseHubOrigin(trimmed) } catch (e) { return { ok: false, message: e instanceof Error ? e.message : 'That relay address is not valid.' } }
  return origin.includes('*') ? { ok: false, message: 'Wildcard relay addresses are not allowed.' } : { ok: true, value: origin }
}

const loopback = (h: string): boolean => h === 'localhost' || h === '127.0.0.1' || h === '[::1]' || h === '::1'

export function parseHubOrigin(value: string): string {
  const trimmed = value.trim()
  if (trimmed === '') throw new Error('The Hub reported no web address.')
  let url: URL
  try { url = new URL(trimmed.includes('://') ? trimmed : `https://${trimmed}`) } catch { throw new Error('The Hub reported a web address this app cannot read.') }
  if (url.username !== '' || url.password !== '') throw new Error('The Hub web address must not contain a password or token.')
  if (url.search !== '' || url.hash !== '') throw new Error('The Hub web address must not have a query or fragment.')
  if (url.pathname !== '' && url.pathname !== '/') throw new Error('The Hub web address must not have a path.')
  const secure = url.protocol === 'https:', plain = url.protocol === 'http:'
  if (!secure && !plain) throw new Error('The Hub web address must start with https://.')
  if (plain && !loopback(url.hostname)) throw new Error('A Hub away from this machine must use https://. Plain http is only allowed for localhost.')
  return `${url.protocol}//${url.host}`
}

export const hubWebSocketUrlFor = (origin: string): string => `${origin.startsWith('https:') ? 'wss' : 'ws'}://${origin.replace(/^https?:\/\//, '')}${HUB_WS_SUFFIX}`
export const displayOrigin = (origin: string): string => origin.replace(/^https?:\/\//, '')
export const isHubConfigured = (status: CockpitStatus | undefined): boolean =>
  status !== undefined && status.origin !== null && (status.mode === 'local' || status.target !== null)
export const isCockpitAction = (value: unknown): value is CockpitAction => typeof value === 'string' && (COCKPIT_ACTIONS as readonly string[]).includes(value)
export const socketIdOk = (value: unknown): value is string => typeof value === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(value)

export function parsePairingTicket(url: string): { readonly pairingId: string; readonly code: string } | undefined {
  const hash = url.indexOf('#')
  if (hash < 0) return undefined
  const body = url.slice(hash + 1)
  if (body === '') return undefined
  if (/^[A-Za-z0-9_-]+$/.test(body) && body.length <= 2048) {
    try {
      const padded = body.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(body.length / 4) * 4, '=')
      const value: unknown = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(padded), c => c.charCodeAt(0))))
      if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
        const { pairing_id: id, code } = value as Record<string, unknown>
        if (typeof id === 'string' && typeof code === 'string' && id && code && id.length <= 200 && code.length <= 512) return { pairingId: id, code }
      }
    } catch { /* fall through to query form */ }
  }
  const params = new URLSearchParams(body)
  const id = params.get('pairing_id') ?? params.get('p'), code = params.get('code') ?? params.get('c')
  return id && code && id.length <= 200 && code.length <= 512 ? { pairingId: id, code } : undefined
}

export function qrDataUrl(svg: unknown): string | undefined {
  if (typeof svg !== 'string') return undefined
  const text = svg.trim()
  if (!text || text.length > QR_MAX_CHARS) return undefined
  if (!/^(?:<\?xml[^>]*\?>\s*)?(?:<!--[\s\S]*?-->\s*)?(?:<!DOCTYPE\s+svg[^>[]*>\s*)?<svg[\s>]/i.test(text)) return undefined
  if (/<script|<foreignObject|<iframe|<object|<embed|<!ENTITY|javascript:|\son[a-z]+\s*=/i.test(text)) return undefined
  const bytes = new TextEncoder().encode(text)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return `data:image/svg+xml;base64,${btoa(binary)}`
}

export function asHubSocketEvent(value: unknown): HubSocketEvent | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined
  const item = value as Record<string, unknown>, id = item.id
  if (!socketIdOk(id)) return undefined
  if (item.type === 'open' || item.type === 'binary') return { id, type: item.type }
  if (item.type === 'message') return typeof item.data === 'string' && item.data.length <= COCKPIT_MAX_FRAME_BYTES ? { id, type: 'message', data: item.data } : undefined
  if (item.type === 'error') return { id, type: 'error', message: typeof item.message === 'string' ? item.message.slice(0, 300) : 'The Hub link failed.' }
  if (item.type === 'close') return { id, type: 'close', code: typeof item.code === 'number' && Number.isInteger(item.code) ? item.code : 1006, reason: typeof item.reason === 'string' ? item.reason.slice(0, 300) : '' }
  return undefined
}

export function asCockpitProgress(value: unknown): CockpitProgress | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined
  const item = value as Record<string, unknown>
  return item.op === 'link' && typeof item.line === 'string' ? { op: 'link', line: item.line.slice(0, 300) } : undefined
}
