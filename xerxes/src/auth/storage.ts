// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createCipheriv, createDecipheriv, createHash, randomBytes } from 'node:crypto'
import { mkdir, open, readFile, readdir, rename, unlink } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'

import { isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { OAuthToken } from '../mcp/oauth.js'
import { base64Url } from './oauthFlows.js'

const FILE_MODE = 0o600, DIR_MODE = 0o700, ALGO = 'aes-256-gcm', VERSION = 1, KEY_BYTES = 32, IV_BYTES = 12
const PROVIDER_NAME = /^[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,127})$/

export interface CredentialStorageOptions { readonly credentialKey?: string | Uint8Array; readonly keyPath?: string }
interface EncryptedCredential { readonly algorithm: typeof ALGO; readonly ciphertext: string; readonly iv: string; readonly tag: string; readonly version: typeof VERSION }
export interface StoredCredential { readonly fingerprint: string | null; readonly token: OAuthToken | undefined }
export interface CredentialSaveOptions { readonly expectedFingerprint?: string | null }

export class CredentialTamperedError extends Error {
  constructor(readonly provider: string, message: string, options?: { readonly cause?: unknown }) { super(message, options); this.name = 'CredentialTamperedError' }
}
export class CredentialConflictError extends Error {
  constructor(readonly provider: string, readonly expectedFingerprint: string | null, readonly currentFingerprint: string | null) {
    super(`Credential record for provider "${provider}" changed on disk since it was loaded; refusing to overwrite it`); this.name = 'CredentialConflictError'
  }
}

export class CredentialStorage {
  readonly baseDirectory: string
  private readonly configuredKey: string | Uint8Array | undefined
  private keyPromise: Promise<Buffer> | undefined
  private readonly keyPath: string

  constructor(baseDirectory = join(xerxesHome(), 'credentials'), options: CredentialStorageOptions = {}) {
    this.baseDirectory = resolve(baseDirectory)
    this.keyPath = resolve(options.keyPath ?? join(dirname(this.baseDirectory), '.credential_key'))
    this.configuredKey = options.credentialKey ?? (process.env.XERXES_CREDENTIAL_KEY || undefined)
  }

  static default(options: CredentialStorageOptions = {}): CredentialStorage { return new CredentialStorage(undefined, options) }

  async save(provider: string, token: OAuthToken, options: CredentialSaveOptions = {}): Promise<string> {
    const normalized = validatedProvider(provider), path = this.pathFor(normalized)
    if (options.expectedFingerprint !== undefined) {
      const raw = await this.readRawRecord(path), current = raw === null ? null : fingerprintOf(raw)
      if (current !== options.expectedFingerprint) throw new CredentialConflictError(normalized, options.expectedFingerprint, current)
    }
    const key = await this.encryptionKey()
    await writeAtomic(path, `${JSON.stringify(encrypt(normalized, Buffer.from(JSON.stringify(token.toRecord()), 'utf8'), key))}\n`)
    return path
  }

  async load(provider: string): Promise<OAuthToken | undefined> { return (await this.loadWithFingerprint(validatedProvider(provider))).token }

  async loadWithFingerprint(provider: string): Promise<StoredCredential> {
    const normalized = validatedProvider(provider)
    let raw = await this.readRawRecord(this.pathFor(normalized))
    if (raw === null) return { fingerprint: null, token: undefined }
    let parsed: unknown
    try { parsed = JSON.parse(raw) } catch { return { fingerprint: fingerprintOf(raw), token: undefined } }
    if (!isEncryptedCredential(parsed)) {
      if (isRecord(parsed) && ('algorithm' in parsed || 'ciphertext' in parsed || 'iv' in parsed || 'tag' in parsed)) {
        throw new CredentialTamperedError(normalized, `Credential for provider "${normalized}" is a structurally invalid encrypted record; refusing to trust it`)
      }
      let legacy: OAuthToken
      try { legacy = OAuthToken.fromRecord(parsed) } catch { return { fingerprint: fingerprintOf(raw), token: undefined } }
      await this.save(normalized, legacy)
      raw = await this.readRawRecord(this.pathFor(normalized))
      return { fingerprint: raw === null ? null : fingerprintOf(raw), token: legacy }
    }
    const key = await this.encryptionKey()
    try {
      return { fingerprint: fingerprintOf(raw), token: OAuthToken.fromRecord(JSON.parse(decrypt(normalized, parsed, key).toString('utf8')) as unknown) }
    } catch (error) {
      throw new CredentialTamperedError(normalized, `Credential for provider "${normalized}" failed authentication/decryption; the record may be tampered with or the encryption key changed`, { cause: error })
    }
  }

  async remove(provider: string): Promise<boolean> {
    try { await unlink(this.pathFor(validatedProvider(provider))); return true }
    catch (error) { if (isMissingFileError(error)) return false; throw error }
  }

  async listProviders(): Promise<string[]> {
    try {
      return (await readdir(this.baseDirectory, { encoding: 'utf8', withFileTypes: true }))
        .filter(e => e.isFile() && e.name.endsWith('.json')).map(e => e.name.slice(0, -5)).filter(n => PROVIDER_NAME.test(n)).sort()
    } catch (error) { if (isMissingFileError(error)) return []; throw error }
  }

  private pathFor(provider: string): string { return join(this.baseDirectory, `${provider}.json`) }
  private async readRawRecord(path: string): Promise<string | null> {
    try { return await readFile(path, 'utf8') } catch (e) { if (isMissingFileError(e)) return null; throw e }
  }
  private encryptionKey(): Promise<Buffer> {
    this.keyPromise ??= (this.configuredKey !== undefined ? Promise.resolve(createHash('sha256').update(this.configuredKey).digest()) : readOrCreateKey(this.keyPath))
      .catch(error => { this.keyPromise = undefined; throw error })
    return this.keyPromise
  }
}

export async function credentialEncryptionKey(options: CredentialStorageOptions & { readonly home?: string } = {}): Promise<Buffer> {
  const configured = options.credentialKey ?? (process.env.XERXES_CREDENTIAL_KEY || undefined)
  return configured !== undefined ? createHash('sha256').update(configured).digest() : readOrCreateKey(resolve(options.keyPath ?? join(options.home ?? xerxesHome(), '.credential_key')))
}

let defaultStorage: CredentialStorage | undefined
export const defaultCredentialStorage = (): CredentialStorage => (defaultStorage ??= CredentialStorage.default())
export const save = (provider: string, token: OAuthToken): Promise<string> => defaultCredentialStorage().save(provider, token)
export const load = (provider: string): Promise<OAuthToken | undefined> => defaultCredentialStorage().load(provider)
export const remove = (provider: string): Promise<boolean> => defaultCredentialStorage().remove(provider)
export const listProviders = (): Promise<string[]> => defaultCredentialStorage().listProviders()

async function writeAtomic(path: string, data: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: DIR_MODE })
  const temp = join(dirname(path), `.${basename(path)}.${process.pid}.${randomBytes(12).toString('hex')}.tmp`)
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(temp, 'wx', FILE_MODE); await handle.writeFile(data, 'utf8'); await handle.sync(); await handle.close(); handle = undefined
    await rename(temp, path)
  } catch (error) { await handle?.close().catch(() => undefined); await unlink(temp).catch(() => undefined); throw error }
}

async function readOrCreateKey(path: string): Promise<Buffer> {
  try { return validateKey(await readFile(path)) } catch (e) { if (!isMissingFileError(e)) throw e }
  await mkdir(dirname(path), { recursive: true, mode: DIR_MODE })
  const fresh = randomBytes(KEY_BYTES)
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(path, 'wx', FILE_MODE); await handle.writeFile(fresh); await handle.sync(); await handle.close()
    return fresh
  } catch (error) {
    await handle?.close().catch(() => undefined)
    if (!isAlreadyExistsError(error)) throw error
    return validateKey(await readFile(path))
  }
}

function validateKey(value: Buffer): Buffer {
  if (value.length === KEY_BYTES) return value
  const text = value.toString('utf8').trim()
  if (/^[A-Za-z0-9+/_-]+={0,2}$/.test(text)) { const d = Buffer.from(text, 'base64url'); if (d.length === KEY_BYTES) return d }
  throw new Error(`Credential key at rest must be ${KEY_BYTES} bytes, or a base64 encoding of ${KEY_BYTES} bytes`)
}

const aad = (p: string): Buffer => Buffer.from(`xerxes/oauth/v${VERSION}/${p}`, 'utf8')
const fingerprintOf = (raw: string): string => createHash('sha256').update(raw, 'utf8').digest('hex')
const fromBase64Url = (v: string): Buffer => Buffer.from(`${v.replaceAll('-', '+').replaceAll('_', '/')}${'='.repeat((4 - v.length % 4) % 4)}`, 'base64')
const isEncryptedCredential = (v: unknown): v is EncryptedCredential =>
  isRecord(v) && v.version === VERSION && v.algorithm === ALGO && typeof v.iv === 'string' && typeof v.tag === 'string' && typeof v.ciphertext === 'string'
const validatedProvider = (p: string): string => { if (!PROVIDER_NAME.test(p)) throw new Error('Credential provider must be a simple non-empty filename'); return p }

function encrypt(provider: string, plain: Buffer, key: Buffer): EncryptedCredential {
  const iv = randomBytes(IV_BYTES), cipher = createCipheriv(ALGO, key, iv)
  cipher.setAAD(aad(provider))
  const ciphertext = Buffer.concat([cipher.update(plain), cipher.final()])
  return { version: VERSION, algorithm: ALGO, iv: base64Url(iv), tag: base64Url(cipher.getAuthTag()), ciphertext: base64Url(ciphertext) }
}

function decrypt(provider: string, env: EncryptedCredential, key: Buffer): Buffer {
  const decipher = createDecipheriv(ALGO, key, fromBase64Url(env.iv))
  decipher.setAAD(aad(provider)); decipher.setAuthTag(fromBase64Url(env.tag))
  return Buffer.concat([decipher.update(fromBase64Url(env.ciphertext)), decipher.final()])
}
