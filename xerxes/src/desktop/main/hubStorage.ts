// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { isRecord } from '../../core/parse.js'
import { checkHubTarget, checkRelayOrigin, parseHubOrigin } from '../hubShared.js'
import type { HubCockpitStorage, StoredHub } from './hubCockpit.js'
import { readCachedSync, removeCached, removeCachedSync, writeAtomic, writeAtomicSync } from './jsonStore.js'

/** Platform async encryption (macOS keychain must stay async so startup never blocks). */
export interface SecretBox {
  available(): Promise<boolean>
  encrypt(text: string): Promise<Uint8Array>
  decrypt(bytes: Uint8Array): Promise<{ readonly text: string; readonly stale: boolean }>
}

export const HUB_SETTINGS_FILE = 'desktop-hub.json'
export const HUB_SESSION_FILE = 'desktop-hub-session.bin'
const HUB_TAG = 'hub-settings'

const text = (value: unknown, max: number): string | null =>
  typeof value === 'string' && value.length > 0 && value.length <= max ? value : null

function optionalOrigin(value: unknown, relay: boolean): string | null | undefined {
  if (value === undefined || value === null) return value
  if (relay) { const checked = checkRelayOrigin(value); return checked.ok ? checked.value : null }
  if (typeof value !== 'string') return null
  try { return parseHubOrigin(value) } catch { return null }
}

/** Reads the address file. Anything that does not validate is treated as "no Hub saved". */
export function parseStoredHub(raw: string): StoredHub | undefined {
  let value: unknown
  try { value = JSON.parse(raw) } catch { return undefined }
  if (!isRecord(value) || typeof value.origin !== 'string') return undefined
  let origin: string
  try { origin = parseHubOrigin(value.origin) } catch { return undefined }
  const relayOrigin = optionalOrigin(value.relay_origin, true)
  const tailscaleOrigin = optionalOrigin(value.tailscale_origin, false)
  const common = {
    origin,
    fingerprint: text(value.fingerprint, 200),
    hubVersion: text(value.hub_version, 64),
    linkedMachineId: text(value.linked_machine_id, 200),
    ...(relayOrigin === undefined ? {} : { relayOrigin }),
    ...(tailscaleOrigin === undefined ? {} : { tailscaleOrigin }),
  }
  if (value.mode === 'local') {
    return value.target !== undefined && value.target !== null ? undefined : { mode: 'local', target: null, ...common, ...(value.local_stopped === true ? { localStopped: true } : {}) }
  }
  if (value.mode !== undefined && value.mode !== 'remote') return undefined
  const target = checkHubTarget(value.target)
  if (!target.ok) return undefined
  return { ...(value.mode === 'remote' ? { mode: 'remote' as const } : {}), target: target.value, ...common }
}

/** Read cached Hub settings from `desktop-hub.json` with stat-gated invalidation. */
export function readStoredHubCached(path: string): StoredHub | undefined {
  const res = readCachedSync(path, parseStoredHub, HUB_TAG)
  return res.ok && res.value ? { ...res.value } : undefined
}

export function createHubStorage(directory: string, box: SecretBox): HubCockpitStorage {
  const settingsPath = join(directory, HUB_SETTINGS_FILE)
  const sessionPath = join(directory, HUB_SESSION_FILE)
  return {
    loadSettings: () => readStoredHubCached(settingsPath),
    saveSettings(value) {
      if (value === undefined) { removeCachedSync(settingsPath); return }
      const serialized = JSON.stringify({
        version: 1, mode: value.mode ?? 'remote', target: value.target, origin: value.origin,
        fingerprint: value.fingerprint, hub_version: value.hubVersion, linked_machine_id: value.linkedMachineId,
        ...(value.relayOrigin === undefined ? {} : { relay_origin: value.relayOrigin }),
        ...(value.tailscaleOrigin === undefined ? {} : { tailscale_origin: value.tailscaleOrigin }),
        ...(value.localStopped === true ? { local_stopped: true } : {}),
      }, null, 2)
      writeAtomicSync(settingsPath, serialized, { fileMode: 0o600, tag: HUB_TAG, cacheValue: { ...value } })
    },
    async loadSession() {
      let bytes: Buffer
      try { bytes = await readFile(sessionPath) } catch { return undefined }
      // Keychain is only consulted once a saved session file actually exists.
      if (!(await box.available())) return undefined
      let opened: { readonly text: string; readonly stale: boolean }
      try { opened = await box.decrypt(bytes) } catch { return undefined }
      if (opened.stale) {
        try { await writeAtomic(sessionPath, await box.encrypt(opened.text), { fileMode: 0o600 }) } catch { /* keep old copy */ }
      }
      return opened.text
    },
    async saveSession(value) {
      if (value === undefined || !(await box.available())) { await removeCached(sessionPath); return }
      await writeAtomic(sessionPath, await box.encrypt(value), { fileMode: 0o600 })
    },
  }
}
