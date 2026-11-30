// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Persistent E2EE relay credentials stored locally under `<XERXES_HOME>/hub/relay.json`
 * (mode 0600). Reusing the same `(roomId, hostSecret, roomKey)` across restarts allows
 * already-paired phones to reconnect automatically whenever this machine is online.
 */

import { chmod, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { randomBase64url } from '../client/relayCrypto.js'
import { isRelayRoomId, isRelayRoomKeyB64, normalizeRelayOrigin } from '../client/relayProtocol.js'
import type { HubPaths } from './paths.js'

export const RELAY_CREDENTIALS_FILENAME = 'relay.json'
const HOST_SECRET_RE = /^[A-Za-z0-9_-]{32,128}$/

export interface RelayCredentials {
  readonly version: 1
  readonly relayOrigin: string
  readonly roomId: string
  readonly hostSecret: string
  readonly roomKey: string
  readonly createdAt: string
}

export class HubRelayStateError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'HubRelayStateError'
  }
}

export function relayCredentialsPath(paths: Pick<HubPaths, 'stateDir'>): string {
  return join(paths.stateDir, RELAY_CREDENTIALS_FILENAME)
}

function parseCredentials(value: unknown, where: string): RelayCredentials {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new HubRelayStateError(`${where} must be a JSON object`)
  }
  const row = value as Record<string, unknown>
  if (row.version !== 1) throw new HubRelayStateError(`${where} has an unsupported version`)
  if (typeof row.relay_origin !== 'string') throw new HubRelayStateError(`${where} is missing relay_origin`)
  let relayOrigin: string
  try {
    relayOrigin = normalizeRelayOrigin(row.relay_origin)
  } catch (error) {
    throw new HubRelayStateError(`${where}: ${error instanceof Error ? error.message : String(error)}`)
  }
  if (!isRelayRoomId(row.room_id)) throw new HubRelayStateError(`${where} has an invalid room_id`)
  if (typeof row.host_secret !== 'string' || !HOST_SECRET_RE.test(row.host_secret)) {
    throw new HubRelayStateError(`${where} has an invalid host_secret`)
  }
  if (!isRelayRoomKeyB64(row.room_key)) throw new HubRelayStateError(`${where} has an invalid room_key`)
  const createdAt = typeof row.created_at === 'string' && row.created_at.length > 0 ? row.created_at : new Date().toISOString()
  return {
    version: 1,
    relayOrigin,
    roomId: row.room_id,
    hostSecret: row.host_secret,
    roomKey: row.room_key,
    createdAt,
  }
}

export async function loadRelayCredentials(paths: Pick<HubPaths, 'stateDir'>): Promise<RelayCredentials | undefined> {
  const path = relayCredentialsPath(paths)
  let raw: string
  try {
    raw = await readFile(path, 'utf8')
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') return undefined
    throw error
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(raw) as unknown
  } catch {
    throw new HubRelayStateError(`${path} is not valid JSON. Fix or remove it before starting the relay.`)
  }
  return parseCredentials(parsed, path)
}

export async function saveRelayCredentials(paths: Pick<HubPaths, 'stateDir'>, creds: RelayCredentials): Promise<void> {
  const wire = {
    version: 1,
    relay_origin: normalizeRelayOrigin(creds.relayOrigin),
    room_id: creds.roomId,
    host_secret: creds.hostSecret,
    room_key: creds.roomKey,
    created_at: creds.createdAt,
  }
  parseCredentials(wire, 'relay credentials')
  await mkdir(paths.stateDir, { recursive: true, mode: 0o700 })
  const path = relayCredentialsPath(paths)
  const temp = `${path}.${process.pid}.${Date.now()}.tmp`
  await writeFile(temp, `${JSON.stringify(wire, null, 2)}\n`, { mode: 0o600 })
  await chmod(temp, 0o600)
  await rename(temp, path)
}

export function generateRelayCredentials(relayOrigin: string): RelayCredentials {
  return {
    version: 1,
    relayOrigin: normalizeRelayOrigin(relayOrigin),
    roomId: `rm_${randomBase64url(16)}`,
    hostSecret: randomBase64url(32),
    roomKey: randomBase64url(32),
    createdAt: new Date().toISOString(),
  }
}

export async function loadOrCreateRelayCredentials(
  paths: Pick<HubPaths, 'stateDir'>,
  relayOrigin: string,
  options: { readonly rotate?: boolean } = {},
): Promise<RelayCredentials> {
  const normalized = normalizeRelayOrigin(relayOrigin)
  if (options.rotate !== true) {
    const existing = await loadRelayCredentials(paths)
    if (existing !== undefined && existing.relayOrigin === normalized) {
      return existing
    }
  }
  const fresh = generateRelayCredentials(normalized)
  await saveRelayCredentials(paths, fresh)
  return fresh
}
