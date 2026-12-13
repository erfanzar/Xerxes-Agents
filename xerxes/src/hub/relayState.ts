// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmod, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { randomBase64url } from '../client/relayCrypto.js'
import { isRelayRoomId, isRelayRoomKeyB64, normalizeRelayOrigin } from '../client/relayProtocol.js'
import type { HubPaths } from './paths.js'

export const RELAY_CREDENTIALS_FILENAME = 'relay.json'
const HOST_SECRET_RE = /^[A-Za-z0-9_-]{32,128}$/
export interface RelayCredentials {
  readonly version: 1; readonly relayOrigin: string; readonly roomId: string
  readonly hostSecret: string; readonly roomKey: string; readonly createdAt: string
}
export class HubRelayStateError extends Error { constructor(message: string) { super(message); this.name = 'HubRelayStateError' } }
export const relayCredentialsPath = (paths: Pick<HubPaths, 'stateDir'>): string => join(paths.stateDir, RELAY_CREDENTIALS_FILENAME)

function parseCredentials(value: unknown, where: string): RelayCredentials {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new HubRelayStateError(`${where} must be a JSON object`)
  const r = value as Record<string, unknown>
  if (r.version !== 1) throw new HubRelayStateError(`${where} has an unsupported version`)
  if (typeof r.relay_origin !== 'string') throw new HubRelayStateError(`${where} is missing relay_origin`)
  let relayOrigin: string
  try { relayOrigin = normalizeRelayOrigin(r.relay_origin) } catch (e) { throw new HubRelayStateError(`${where}: ${e instanceof Error ? e.message : String(e)}`) }
  if (!isRelayRoomId(r.room_id)) throw new HubRelayStateError(`${where} has an invalid room_id`)
  if (typeof r.host_secret !== 'string' || !HOST_SECRET_RE.test(r.host_secret)) throw new HubRelayStateError(`${where} has an invalid host_secret`)
  if (!isRelayRoomKeyB64(r.room_key)) throw new HubRelayStateError(`${where} has an invalid room_key`)
  const createdAt = typeof r.created_at === 'string' && r.created_at.length > 0 ? r.created_at : new Date().toISOString()
  return { version: 1, relayOrigin, roomId: r.room_id, hostSecret: r.host_secret, roomKey: r.room_key, createdAt }
}

export async function loadRelayCredentials(paths: Pick<HubPaths, 'stateDir'>): Promise<RelayCredentials | undefined> {
  const path = relayCredentialsPath(paths); let raw: string
  try { raw = await readFile(path, 'utf8') } catch (e) { if (e && typeof e === 'object' && 'code' in e && e.code === 'ENOENT') return undefined; throw e }
  try { return parseCredentials(JSON.parse(raw) as unknown, path) }
  catch (e) { throw e instanceof HubRelayStateError ? e : new HubRelayStateError(`${path} is not valid JSON. Fix or remove it before starting the relay.`) }
}

export async function saveRelayCredentials(paths: Pick<HubPaths, 'stateDir'>, creds: RelayCredentials): Promise<void> {
  const wire = { version: 1, relay_origin: normalizeRelayOrigin(creds.relayOrigin), room_id: creds.roomId, host_secret: creds.hostSecret, room_key: creds.roomKey, created_at: creds.createdAt }
  parseCredentials(wire, 'relay credentials')
  await mkdir(paths.stateDir, { recursive: true, mode: 0o700 })
  const path = relayCredentialsPath(paths), temp = `${path}.${process.pid}.${Date.now()}.tmp`
  await writeFile(temp, `${JSON.stringify(wire, null, 2)}\n`, { mode: 0o600 })
  await chmod(temp, 0o600); await rename(temp, path)
}

export const generateRelayCredentials = (relayOrigin: string): RelayCredentials => ({
  version: 1, relayOrigin: normalizeRelayOrigin(relayOrigin), roomId: `rm_${randomBase64url(16)}`,
  hostSecret: randomBase64url(32), roomKey: randomBase64url(32), createdAt: new Date().toISOString(),
})

export async function loadOrCreateRelayCredentials(paths: Pick<HubPaths, 'stateDir'>, relayOrigin: string, options: { readonly rotate?: boolean } = {}): Promise<RelayCredentials> {
  const normalized = normalizeRelayOrigin(relayOrigin)
  if (options.rotate !== true) { const existing = await loadRelayCredentials(paths); if (existing?.relayOrigin === normalized) return existing }
  const fresh = generateRelayCredentials(normalized); await saveRelayCredentials(paths, fresh); return fresh
}
