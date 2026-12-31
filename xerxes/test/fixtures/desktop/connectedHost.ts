// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Desktop-only services in their connected state, so those pages can be reviewed without a real Hub, account or permission. */

import type { CockpitDevice, CockpitMachine, CockpitRelayStatus, CockpitStatus } from '../../../src/desktop/hubShared.js'
import { MAC_PERMISSION_SETTINGS_URLS, type MacPermissionId, type MacPermissionsState, type MacPermissionStatus } from '../../../src/desktop/macPermissionsShared.js'
import type { ProfileSnapshot } from '../../../src/client/personalization.js'
import type { XerxesBridge } from '../../../src/desktop/renderer/types.js'

const ago = (hours: number): string => new Date(Date.now() - hours * 3_600_000).toISOString()
const relayOrigin = 'https://xerxes-rc.example.workers.dev', tailscaleOrigin = 'https://studio-mac.example.ts.net'

let status: CockpitStatus = {
  mode: 'local', target: null, origin: 'http://127.0.0.1:11997', wsUrl: 'ws://127.0.0.1:11997/ws', fingerprint: 'SHA256:9f2c 71aa 04de 5b18 c6e3 2d90', hubVersion: '0.10.8',
  linkedMachineId: 'studio-mac', hasSession: true, relayOrigin, tailscaleOrigin,
}
let relay: CockpitRelayStatus = { enabled: true, relayOrigin, roomId: 'room-4c19', tailscaleOrigin, dualMode: true }
let running = true
const project = (id: string, health = 'online') => ({ workspaceId: id, projectDir: `/Users/sam/Projects/${id}`, label: id, health })
const machines: readonly CockpitMachine[] = [
  { id: 'studio-mac', label: 'studio-mac', endpointKind: 'local', discover: true, projects: [project('storefront-web'), project('checkout-service'), project('design-tokens', 'stale')] },
  { id: 'prism-dev-1', label: 'prism-v5p-128_dev_1', endpointKind: 'ssh', discover: true, projects: [] },
  { id: 'build-box', label: 'build-box', endpointKind: 'ssh', discover: false, projects: [project('release-pipeline', 'offline')] },
]
let devices: readonly CockpitDevice[] = [
  { id: 'd1', userId: 'u1', displayName: 'Sam', label: 'Phone', status: 'active', createdAt: ago(24 * 9), lastSeenAt: ago(0.1), revokedAt: null },
  { id: 'd2', userId: 'u1', displayName: 'Sam', label: 'Kitchen iPad with a rather long name', status: 'active', createdAt: ago(24 * 31), lastSeenAt: ago(52), revokedAt: null },
  { id: 'd3', userId: 'u1', displayName: 'Sam', label: 'Old phone', status: 'revoked', createdAt: ago(24 * 90), lastSeenAt: ago(24 * 40), revokedAt: ago(24 * 39) },
]
const qrDataUrl = `data:image/svg+xml;utf8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 25 25" shape-rendering="crispEdges"><rect width="25" height="25" fill="#fff"/>${
  Array.from({ length: 625 }, (_, i) => [i % 25, Math.floor(i / 25)] as const).filter(([x, y]) => (x * 7 + y * 13 + x * y) % 5 < 2).map(([x, y]) => `<rect x="${x}" y="${y}" width="1" height="1"/>`).join('')}</svg>`)}`

function cockpit(action: string, params: Record<string, unknown> = {}): Record<string, unknown> {
  const local = { running, pid: running ? 4410 : null, httpReady: running, workspaceCount: 4 }
  switch (action) {
    case 'status': return { ok: true, status }
    case 'localStatus': return { ok: true, local }
    case 'localStart': running = true; return { ok: true, status, local: { ...local, running: true, httpReady: true } }
    case 'localStop': running = false; return { ok: true, local: { ...local, running: false, httpReady: false } }
    case 'machines': return { ok: true, machines }
    case 'syncSsh': return { ok: true, machines, syncedCount: 1, totalSaved: 2, skippedCount: 1 }
    case 'devices': return { ok: true, devices }
    case 'revokeDevice': devices = devices.map(d => d.id === params.deviceId ? { ...d, status: 'revoked', revokedAt: ago(0) } : d); return { ok: true, deviceId: params.deviceId }
    case 'relayStatus': return { ok: true, relay, status }
    case 'relayEnable': case 'relayRotate': relay = { ...relay, enabled: true, relayOrigin }; status = { ...status, relayOrigin }; return { ok: true, relay, status, restarted: true }
    case 'relayDisable': relay = { ...relay, enabled: false, relayOrigin: null, dualMode: false }; status = { ...status, relayOrigin: null }; return { ok: true, relay, status, restarted: true }
    case 'tailscaleEnable': case 'tailscaleDisable': {
      const active = action === 'tailscaleEnable'
      relay = { ...relay, tailscaleOrigin: active ? tailscaleOrigin : null, dualMode: active && relay.enabled }; status = { ...status, tailscaleOrigin: active ? tailscaleOrigin : null }
      return { ok: true, relay, status, restarted: true, tailscale: { enabled: active, active, tailscaleOrigin: active ? tailscaleOrigin : null, approvalUrl: null, note: null } }
    }
    case 'link': return { ok: true, status, machines, machinesError: null, link: { machineId: 'studio-mac', remoteSocket: '/tmp/hub.sock', servicePath: null } }
    case 'pair': return { ok: true, pairing: { pairingId: 'p1', url: `${tailscaleOrigin}/pair#p1.482913`, comparisonCode: '482 913', expiresAt: new Date(Date.now() + 290_000).toISOString(), confirmRequired: true, qrDataUrl } }
    case 'confirm': return { ok: true, deviceId: 'd1' }
    case 'forget': status = { mode: 'remote', target: null, origin: null, wsUrl: null, fingerprint: null, hubVersion: null, linkedMachineId: null, hasSession: false }; return { ok: true, status }
    default: return { ok: false, code: 'unsupported', message: 'The preview has no Hub behind it.' }
  }
}

const accounts = [
  { id: 'a1', kind: 'claude', label: 'Personal', profileName: 'claude-personal', provider: 'anthropic', model: 'fixture-opus', available: true },
  { id: 'a2', kind: 'codex', label: 'Work', profileName: 'codex-work', provider: 'openai', model: 'fixture-codex', available: true },
  { id: 'a3', kind: 'claude-code', label: 'Team seat', profileName: 'claude-team', provider: 'claude-code', model: 'fixture-sonnet', available: false },
  { id: 'a4', kind: 'api_key', label: 'Gemini', profileName: 'gemini', provider: 'google', model: 'fixture-gemini', available: true },
]
const resets = (hours: number): string => new Date(Date.now() + hours * 3_600_000).toISOString()
function account(action: string, params: Record<string, unknown> = {}): Record<string, unknown> {
  if (action === 'list') return { ok: true, accounts, can_sync: true, destination: 'build-box' }
  if (action === 'agy-status') return { ok: true, agyInstalled: true, canSync: true, destination: 'build-box', syncedDestination: null, syncedMode: null, recommendedMode: 'gemini_api_key', sources: [
    { mode: 'gemini_api_key', label: 'Gemini API key', available: true, detail: 'Found in your saved profile', headlessSafe: true },
    { mode: 'adc', label: 'Google Cloud ADC', available: false, detail: 'Run gcloud auth application-default login', headlessSafe: true },
    { mode: 'keyring', label: 'Antigravity sign-in', available: true, detail: 'Stays on this Mac', headlessSafe: false },
  ] }
  if (action !== 'usage') return { ok: true, review: 'r1', destination: 'build-box' }
  if (params.accountId === 'a1') return { status: 'ok', windows: [
    { label: '5-hour', used_percent: 62, resets_at: resets(2.4), detail: null }, { label: 'Weekly', used_percent: 91, resets_at: resets(61), detail: null },
  ], recorded: { status: 'available', profile: 'claude-personal', since: Date.now() - 6 * 86_400_000, calls: 412, input_tokens: 1_284_551, output_tokens: 92_114, cache_read_tokens: 18_440_212, cache_write_tokens: 803_117, cost_usd: 31.4126 } }
  if (params.accountId === 'a2') return { status: 'ok', windows: [{ label: '5-hour', used_percent: 8, resets_at: resets(4.1), detail: null }] }
  return { status: 'unknown', reason: 'Sign in again to read usage' }
}

const permissions: readonly (readonly [MacPermissionId, string, MacPermissionStatus, string])[] = [
  ['accessibility', 'Accessibility', 'granted', 'Lets agents click and type in the apps you allow'],
  ['screen', 'Screen Recording', 'denied', 'Lets agents see the windows they control'],
  ['app_screen', 'Screen Recording for Xerxes', 'not_determined', 'Attach screenshots to a message'],
  ['automation', 'Automation', 'granted', 'Open files in your editor'],
  ['app_management', 'App Management', 'unknown', 'Install updates in place'],
  ['microphone', 'Microphone', 'granted', 'Dictation and live voice'],
  ['full_disk', 'Full Disk Access', 'not_determined', 'Work in folders macOS protects'],
]
const macState = (): MacPermissionsState => ({ platform: 'darwin', app_label: 'Xerxes Agents', dismissed: true, notice: false, checked_at: ago(0),
  items: permissions.map(([id, label, value, required_for]) => ({ id, label, status: value, required_for, settings_url: MAC_PERMISSION_SETTINGS_URLS[id], can_request: value === 'not_determined', detail: null })) })

const note = (id: string, text: string, category: ProfileSnapshot['notes'][number]['category'], source: ProfileSnapshot['notes'][number]['source'], hours: number) =>
  ({ id, text, category, source, scope: 'global' as const, createdAt: Date.now() - hours * 3_600_000, updatedAt: Date.now() - hours * 3_600_000 })
const profile: ProfileSnapshot = { revision: 4, enabled: true, learning: true, chatOff: false, used: [],
  notes: [
    note('n1', 'Prefers short answers with the result first.', 'communication', 'manual', 400),
    note('n2', 'Runs the narrowest test while working and the full check before handing anything over. Wants to be told which checks did not run.', 'workflow', 'chat', 90),
    note('n3', 'Maintains the storefront and checkout services.', 'background', 'claude', 900),
  ],
  suggestions: [note('n4', 'Uses tabs, not spaces, in the design tokens project.', 'preference', 'chat', 2)] }
let google = { ok: true, configured: true, gmail: 'connected', calendar: 'expired' }

/** Daemon replies that only a local macOS window gets. */
export function connectedReply(method: string, params: Record<string, unknown> = {}): Record<string, unknown> | undefined {
  if (method === 'personalization.get' || method === 'personalization.update') return { ok: true, profile }
  if (method === 'personalization.superagent') return { ok: true, entries: [{ key: 'm1', text: 'Reviews happen after lunch.', kind: 'habit', updatedAt: Date.now() - 86_400_000 }] }
  if (method === 'personalization.legacy') return { ok: true, text: '' }
  if (method !== 'mcp.google') return undefined
  if (params.action === 'signin' || params.action === 'signout') google = { ...google, [String(params.service)]: params.action === 'signin' ? 'connected' : 'disconnected' }
  return google
}

const after = <T>(value: T): Promise<T> => new Promise(resolve => { setTimeout(() => resolve(value), 60) })
const silent = () => () => undefined
export const connectedHost = {
  hubCockpit: (action: string, params?: Record<string, unknown>) => after(cockpit(action, params)), onHubSocket: silent, onHubProgress: silent,
  accounts: ((action: string, params?: Record<string, unknown>) => after(account(action, params))) as NonNullable<XerxesBridge['accounts']>, onAccountLogin: silent,
  macPermissions: () => after({ ok: true, state: macState() }), onMacPermissions: silent,
} satisfies Partial<XerxesBridge>
