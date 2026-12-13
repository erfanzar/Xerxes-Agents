// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto'
import { chmod, mkdir, open, readFile, rename, stat, unlink } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'

import { credentialEncryptionKey } from '../auth/storage.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { PLUGIN_SECRET_NAME } from './plugins.js'

const ALGORITHM = 'aes-256-gcm', PLUGIN_NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/, MAX_SECRET_BYTES = 16_384
interface SealedValue { readonly iv: string; readonly tag: string; readonly data: string }
type SecretDocument = Record<string, Record<string, SealedValue>>
export interface PluginSecretStoreOptions { readonly key?: () => Promise<Buffer> }

const aad = (plugin: string, name: string): Buffer => Buffer.from(`xerxes/plugin-secret/v1/${plugin}/${name}`)
const statSig = (s: { mtimeMs: number; ctimeMs: number; size: number; ino: number }): string => `${s.mtimeMs}:${s.ctimeMs}:${s.size}:${s.ino}`

function validPlugin(plugin: string): string {
  if (typeof plugin !== 'string' || !PLUGIN_NAME.test(plugin)) throw new TypeError('Plugin name must be a simple name (letters, digits, _ . -)')
  return plugin
}
function validName(name: string): string {
  if (typeof name !== 'string' || !PLUGIN_SECRET_NAME.test(name)) throw new TypeError('Secret names are UPPER_SNAKE_CASE (A-Z, 0-9, _; at most 64 characters)')
  return name
}

/** Per-plugin secrets encrypted at rest with AES-256-GCM in a mode-0600 store. */
export class PluginSecretStore {
  private queue: Promise<unknown> = Promise.resolve()
  private cache: { readonly sig: string; readonly doc: SecretDocument } | undefined

  constructor(private readonly path: string, private readonly options: PluginSecretStoreOptions = {}) {}

  async names(plugin: string): Promise<string[]> { return Object.keys((await this.read())[validPlugin(plugin)] ?? {}).sort() }

  async set(plugin: string, name: string, value: string): Promise<void> {
    validPlugin(plugin); validName(name)
    if (typeof value !== 'string' || !value.length) throw new TypeError('Secret value must be a non-empty string')
    if (Buffer.byteLength(value) > MAX_SECRET_BYTES) throw new TypeError(`Secret value must be at most ${MAX_SECRET_BYTES} bytes`)
    const key = await this.key()
    await this.mutate(doc => { doc[plugin] = { ...(doc[plugin] ?? {}), [name]: seal(key, plugin, name, value) } })
  }

  async unset(plugin: string, name: string): Promise<boolean> {
    validPlugin(plugin); validName(name)
    let removed = false
    await this.mutate(doc => {
      const entries = doc[plugin]
      if (!entries || !(name in entries)) return
      removed = true; delete entries[name]
      if (!Object.keys(entries).length) delete doc[plugin]
    })
    return removed
  }

  async values(plugin: string, names: readonly string[]): Promise<Record<string, string>> {
    if (!names.length) return {}
    const entries = (await this.read())[validPlugin(plugin)] ?? {}
    const wanted = names.filter(name => name in entries)
    if (!wanted.length) return {}
    const key = await this.key()
    return Object.fromEntries(wanted.map(name => [name, open_(key, plugin, name, entries[name]!)]))
  }

  private key(): Promise<Buffer> { return this.options.key ? this.options.key() : credentialEncryptionKey() }

  private async read(): Promise<SecretDocument> {
    let sig: string
    try { sig = statSig(await stat(this.path)) } catch (error) {
      if (isMissingFileError(error)) { this.cache = undefined; return {} }
      throw error
    }
    if (this.cache?.sig === sig) return this.cache.doc
    const parsed: unknown = JSON.parse(await readFile(this.path, 'utf8'))
    if (!isRecord(parsed)) throw new Error('Plugin secret store is malformed')
    const doc: SecretDocument = {}
    for (const [plugin, entries] of Object.entries(parsed)) {
      if (!PLUGIN_NAME.test(plugin) || !isRecord(entries)) throw new Error('Plugin secret store is malformed')
      doc[plugin] = {}
      for (const [name, s] of Object.entries(entries)) {
        if (!PLUGIN_SECRET_NAME.test(name) || !isRecord(s) || typeof s.iv !== 'string' || typeof s.tag !== 'string' || typeof s.data !== 'string') throw new Error('Plugin secret store is malformed')
        doc[plugin]![name] = { iv: s.iv, tag: s.tag, data: s.data }
      }
    }
    this.cache = { sig, doc }
    return doc
  }

  private mutate(change: (doc: SecretDocument) => void): Promise<void> {
    const op = this.queue.then(async () => {
      const doc: SecretDocument = Object.fromEntries(Object.entries(await this.read()).map(([k, v]) => [k, { ...v }]))
      change(doc)
      await writePrivateFile(this.path, `${JSON.stringify(doc, null, 2)}\n`)
      try { this.cache = { sig: statSig(await stat(this.path)), doc } } catch { this.cache = undefined }
    })
    this.queue = op.catch(() => undefined)
    return op
  }
}

function seal(key: Buffer, plugin: string, name: string, value: string): SealedValue {
  const iv = randomBytes(12), cipher = createCipheriv(ALGORITHM, key, iv)
  cipher.setAAD(aad(plugin, name))
  const data = Buffer.concat([cipher.update(value, 'utf8'), cipher.final()])
  return { iv: iv.toString('base64'), tag: cipher.getAuthTag().toString('base64'), data: data.toString('base64') }
}

function open_(key: Buffer, plugin: string, name: string, sealed: SealedValue): string {
  try {
    const decipher = createDecipheriv(ALGORITHM, key, Buffer.from(sealed.iv, 'base64'))
    decipher.setAAD(aad(plugin, name)); decipher.setAuthTag(Buffer.from(sealed.tag, 'base64'))
    return Buffer.concat([decipher.update(Buffer.from(sealed.data, 'base64')), decipher.final()]).toString('utf8')
  } catch { throw new Error(`Secret ${name} of plugin ${plugin} could not be decrypted; the key changed or the store was modified. Set it again.`) }
}

/** Atomically write a mode-0600 file inside a mode-0700 parent directory with fsync. */
export async function writePrivateFile(path: string, data: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 })
  const temp = join(dirname(path), `.${basename(path)}.${process.pid}.${randomBytes(8).toString('hex')}.tmp`)
  let handle: Awaited<ReturnType<typeof open>> | undefined
  try {
    handle = await open(temp, 'wx', 0o600)
    await handle.writeFile(data, 'utf8'); await handle.sync(); await handle.close(); handle = undefined
    await rename(temp, path); await chmod(path, 0o600)
  } catch (error) { await handle?.close().catch(() => undefined); await unlink(temp).catch(() => undefined); throw error }
}
