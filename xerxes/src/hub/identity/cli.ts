// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isHubRole } from '../../security/principal.js'
import { hubPaths, type HubPaths } from '../paths.js'
import { loadRelayCredentials } from '../relayState.js'
import { loadOrCreateHubSigner } from '../signer.js'
import { HubIdentityError } from './core.js'
import { createHubIdentity } from './index.js'

/** Local-only identity administration CLI: `xerxes hub owner|pair|devices|users|invite|audit`. */

export interface HubIdentityCliOptions {
  readonly paths?: HubPaths; readonly environment?: Record<string, string | undefined>
  readonly out?: (line: string) => void; readonly err?: (line: string) => void
}

const USAGE = [
  'usage: xerxes hub <command>',
  '  owner init --name <name>',
  '  pair [--label <text>] [--user <id>] [--role <role>] [--no-confirm] [--origin <https-origin>]',
  '  pair confirm <pairing-id> <comparison-code>',
  '  devices list [--all] | devices revoke <device-id>',
  '  users list | users revoke <user-id>',
  '  invite create --workspace <id> [--session <id>] --role <viewer|steer|operator> [--expires 24h] [--no-confirm]',
  '  audit verify',
].join('\n')

const VALUE_FLAGS: ReadonlySet<string> = new Set(['name', 'label', 'user', 'role', 'origin', 'workspace', 'session', 'expires'])
const iso = (ms: number): string => new Date(ms).toISOString()

interface Parsed { readonly positional: string[]; readonly flags: Map<string, string | true> }

function parse(args: readonly string[]): Parsed {
  const positional: string[] = [], flags = new Map<string, string | true>()
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] ?? ''
    if (!arg.startsWith('--')) { positional.push(arg); continue }
    const name = arg.slice(2)
    if (VALUE_FLAGS.has(name)) {
      const value = args[++i]
      if (value === undefined || value.startsWith('--')) throw new HubIdentityError('invalid_request', `--${name} needs a value`)
      flags.set(name, value)
    } else flags.set(name, true)
  }
  return { positional, flags }
}

const flag = (p: Parsed, name: string): string | undefined => { const v = p.flags.get(name); return typeof v === 'string' ? v : undefined }

export function parseDuration(text: string): number {
  const match = /^(\d+)(s|m|h|d)$/.exec(text)
  if (!match) throw new HubIdentityError('invalid_request', `duration ${JSON.stringify(text)} must look like 30m, 24h or 7d`)
  return Number(match[1]) * { s: 1000, m: 60_000, h: 3_600_000, d: 86_400_000 }[match[2] as 's' | 'm' | 'h' | 'd']
}

export async function runHubIdentityCli(args: readonly string[], options: HubIdentityCliOptions = {}): Promise<number> {
  const out = options.out ?? (l => console.log(l)), err = options.err ?? (l => console.error(l)), env = options.environment ?? process.env
  let parsed: Parsed
  try { parsed = parse(args) } catch (error) { err(error instanceof Error ? error.message : String(error)); err(USAGE); return 2 }
  const [group, action, ...rest] = parsed.positional
  if (group === undefined) { err(USAGE); return 2 }

  const paths = options.paths ?? hubPaths(env), signer = await loadOrCreateHubSigner({ paths })
  const explicitOrigin = flag(parsed, 'origin')
  const directOrigin = explicitOrigin ?? env.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(s => s.trim()).find(Boolean)
  const wantRelay = parsed.flags.has('relay'), wantDirect = parsed.flags.has('direct')
  if (wantRelay && wantDirect) { err('Cannot combine --relay and --direct.'); return 1 }
  const relayCreds = wantDirect ? undefined : await loadRelayCredentials(paths)
  const useRelay = wantRelay || (group === 'pair' && action === undefined && directOrigin === undefined && relayCreds !== undefined)
  if (wantRelay && relayCreds === undefined) { err('No saved E2EE relay credentials found. Run `xerxes hub relay enable https://...` or `xerxes rc --relay https://...` first.'); return 1 }
  const origin = useRelay ? (explicitOrigin ?? relayCreds!.relayOrigin) : directOrigin
  const identity = await createHubIdentity({ paths, signerFingerprint: signer.fingerprint, ...(origin === undefined ? {} : { publicOrigin: origin }), revocationPollMs: 0 })
  try {
    const { admin } = identity, json = parsed.flags.has('json'), cmd = `${group}:${action ?? ''}`
    const ownerId = (): string => { const id = admin.ownerUserId(); if (id === undefined) throw new HubIdentityError('conflict', 'no owner yet: run `xerxes hub owner init --name <name>`'); return id }
    if (cmd === 'owner:init') {
      const name = flag(parsed, 'name')
      if (name === undefined) throw new HubIdentityError('invalid_request', '--name is required')
      out(`owner created: ${admin.bootstrapOwner({ name }).userId}`)
    } else if (cmd === 'pair:confirm') {
      const [id, code] = rest
      if (id === undefined || code === undefined) throw new HubIdentityError('invalid_request', 'usage: pair confirm <pairing-id> <comparison-code>')
      const { deviceId } = admin.confirmPairing(id, code)
      out(json ? JSON.stringify({ device_id: deviceId }) : `device ${deviceId} is now active`)
    } else if (cmd === 'pair:') {
      const role = flag(parsed, 'role'), label = flag(parsed, 'label')
      if (role !== undefined && !isHubRole(role)) throw new HubIdentityError('invalid_request', 'unknown role')
      const c = admin.createPairing({
        userId: flag(parsed, 'user') ?? ownerId(), ...(label === undefined ? {} : { label }), ...(role === undefined ? {} : { role }),
        ...(parsed.flags.has('no-confirm') ? { confirm: false } : {}),
        ...(useRelay && relayCreds !== undefined ? { relay: { roomId: relayCreds.roomId, roomKey: relayCreds.roomKey } } : {}),
      })
      if (json) out(JSON.stringify({ pairing_id: c.pairingId, url: c.url, comparison_code: c.comparisonCode, expires_at: iso(c.expiresAt), confirm_required: c.confirmRequired, qr_svg: c.qrSvg }))
      else {
        out(`pairing ${c.pairingId} (expires ${iso(c.expiresAt)})\nopen on the phone: ${c.url}\ncomparison code: ${c.comparisonCode}\nhub key fingerprint: ${c.fingerprint}`)
        out(c.confirmRequired ? `after the phone connects, run: xerxes hub pair confirm ${c.pairingId} ${c.comparisonCode}` : 'no confirmation required (--no-confirm): the device is active as soon as it connects')
        if (c.qrTerminal !== null) out(c.qrTerminal)
      }
    } else if (cmd === 'devices:list') {
      const devices = admin.listDevices({ includeRevoked: parsed.flags.has('all') })
      if (json) out(JSON.stringify({ devices: devices.map(d => ({ id: d.id, user_id: d.userId, display_name: d.displayName, label: d.label, status: d.status, created_at: iso(d.createdAt), activated_at: d.activatedAt === null ? null : iso(d.activatedAt), last_seen_at: d.lastSeenAt === null ? null : iso(d.lastSeenAt), expires_at: iso(d.expiresAt), revoked_at: d.revokedAt === null ? null : iso(d.revokedAt), revoked_reason: d.revokedReason })) }))
      else for (const d of devices) out(`${d.id}\t${d.status}\t${d.displayName}\t${d.label}\tlast seen ${d.lastSeenAt === null ? 'never' : iso(d.lastSeenAt)}`)
    } else if (cmd === 'devices:revoke') {
      const [id] = rest
      if (id === undefined) throw new HubIdentityError('invalid_request', 'usage: devices revoke <device-id>')
      admin.revokeDevice(id, 'revoked_by_admin')
      out(json ? JSON.stringify({ ok: true, device_id: id }) : `device ${id} revoked`)
    } else if (cmd === 'users:list') {
      for (const u of admin.listUsers()) out(`${u.id}\t${u.owner ? 'owner' : 'user'}\t${u.revoked ? 'revoked' : 'active'}\t${u.displayName}`)
    } else if (cmd === 'users:revoke') {
      const [id] = rest
      if (id === undefined) throw new HubIdentityError('invalid_request', 'usage: users revoke <user-id>')
      admin.revokeUser(id, 'revoked_by_admin')
      out(`user ${id} revoked`)
    } else if (cmd === 'invite:create') {
      const workspaceId = flag(parsed, 'workspace'), role = flag(parsed, 'role'), sessionId = flag(parsed, 'session'), expires = flag(parsed, 'expires')
      if (workspaceId === undefined || role === undefined) throw new HubIdentityError('invalid_request', '--workspace and --role are required')
      if (!isHubRole(role)) throw new HubIdentityError('invalid_request', 'unknown role')
      const c = admin.createInvite({ createdBy: ownerId(), workspaceId, role, ...(sessionId === undefined ? {} : { sessionId }), ...(expires === undefined ? {} : { expiresInMs: parseDuration(expires) }), ...(parsed.flags.has('no-confirm') ? { confirm: false } : {}) })
      out(`invite ${c.inviteId} (expires ${iso(c.expiresAt)})\nsend this link once: ${c.url}\ncomparison code: ${c.comparisonCode}`)
      if (c.confirmRequired) out(`after they accept, run: xerxes hub pair confirm ${c.inviteId} ${c.comparisonCode}`)
      if (c.qrTerminal !== null) out(c.qrTerminal)
    } else if (cmd === 'audit:verify') {
      const res = admin.verifyAuditChain()
      if (!res.ok) { err(`audit chain BROKEN at sequence ${res.sequence}: ${res.reason}`); return 1 }
      out(`audit chain ok: ${res.count} events, head ${res.headHash}`)
    } else { err(USAGE); return 2 }
    return 0
  } catch (error) {
    if (error instanceof HubIdentityError) { err(`${error.code}: ${error.message}`); return error.code === 'invalid_request' ? 2 : 1 }
    throw error
  } finally { identity.close() }
}
