// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createPrivateKey, createPublicKey, generateKeyPairSync, type KeyObject } from 'node:crypto'
import { link, lstat, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { publicKeyFingerprint, signHubAuth, type HubAuthClaims, type HubAuthEnvelope } from '../security/hubAuthEnvelope.js'
import { ensureHubDirectories, type HubPaths } from './paths.js'

export interface HubSigner {
  readonly hubId: string
  readonly publicKeyPem: string
  readonly fingerprint: string
  sign(claims: HubAuthClaims): HubAuthEnvelope
}
export const HUB_KEY_FILENAME = 'hub-key.pem'
export class HubSignerError extends Error {
  constructor(message: string) { super(message); this.name = 'HubSignerError' }
}

export function createHubSigner(privateKeyPem: string): HubSigner {
  let privateKey: KeyObject
  try { privateKey = createPrivateKey(privateKeyPem) } catch { throw new HubSignerError('Hub signing key is not a valid PEM private key') }
  if (privateKey.asymmetricKeyType !== 'ed25519') throw new HubSignerError('Hub signing key must be Ed25519')
  const publicKey = createPublicKey(privateKey), fingerprint = publicKeyFingerprint(publicKey), hubId = `hub-${fingerprint.slice(0, 16)}`
  return Object.freeze({
    hubId, publicKeyPem: publicKey.export({ type: 'spki', format: 'pem' }).toString(), fingerprint,
    sign(claims: HubAuthClaims): HubAuthEnvelope {
      if (claims.hub_id !== hubId) throw new HubSignerError('refusing to sign claims for a different hub')
      return signHubAuth(claims, privateKey)
    },
  })
}

async function inspect(path: string): Promise<'present' | 'missing'> {
  let info
  try { info = await lstat(path) } catch (e) {
    if (!!e && typeof e === 'object' && 'code' in e && e.code === 'ENOENT') return 'missing'
    throw e
  }
  if (!info.isFile()) throw new HubSignerError('Hub signing key path must be a regular file, not a link or directory')
  if ((info.mode & 0o077) !== 0) throw new HubSignerError(`Hub signing key ${path} is readable by other users; run chmod 600 on it or rotate it`)
  return 'present'
}

export async function loadOrCreateHubSigner(options: { readonly paths: HubPaths; readonly keyPath?: string }): Promise<HubSigner> {
  await ensureHubDirectories(options.paths)
  const keyPath = options.keyPath ?? join(options.paths.stateDir, HUB_KEY_FILENAME)
  let existing = await inspect(keyPath)
  if (existing === 'missing') {
    const pem = generateKeyPairSync('ed25519').privateKey.export({ type: 'pkcs8', format: 'pem' }).toString()
    const temporary = `${keyPath}.${crypto.randomUUID()}.tmp`
    try {
      await writeFile(temporary, pem, { mode: 0o600, flag: 'wx' })
      try { await link(temporary, keyPath) } catch (e) { if (!(e && typeof e === 'object' && 'code' in e && e.code === 'EEXIST')) throw e }
    } finally { await rm(temporary, { force: true }) }
    existing = await inspect(keyPath)
  }
  if (existing === 'missing') throw new HubSignerError('Hub signing key could not be created')
  return createHubSigner(await readFile(keyPath, 'utf8'))
}
