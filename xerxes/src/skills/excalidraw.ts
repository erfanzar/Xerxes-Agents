// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { deflateSync } from 'node:zlib'

import { errorMessage } from '../core/parse.js'
import { requireSkillText, skillFetchJson, skillJsonObject, type SkillFetch } from './http.js'

export const EXCALIDRAW_UPLOAD_URL = 'https://json.excalidraw.com/api/v2/post/'

const ENCODER = new TextEncoder()
const EMPTY_METADATA = ENCODER.encode('{}')
const ENCODING_METADATA = ENCODER.encode(JSON.stringify({ version: 2, compression: 'pako@1', encryption: 'AES-GCM' }))

export type ExcalidrawCompressor = (payload: Uint8Array) => Promise<Uint8Array>
export interface ExcalidrawCrypto { encrypt(key: Uint8Array, iv: Uint8Array, plaintext: Uint8Array): Promise<Uint8Array> }
export interface ExcalidrawEncryptedPayload { readonly encryptionKey: Uint8Array; readonly iv: Uint8Array; readonly payload: Uint8Array }
export interface ExcalidrawUploadOptions {
  readonly compressor?: ExcalidrawCompressor; readonly crypto?: ExcalidrawCrypto; readonly fetchImplementation?: SkillFetch
  readonly randomBytes?: (length: number) => Uint8Array; readonly signal?: AbortSignal; readonly uploadUrl?: string
}

export function parseExcalidrawDocument(excalidrawJson: string): unknown {
  try { return JSON.parse(requireSkillText(excalidrawJson, 'excalidrawJson')) as unknown }
  catch (error) { throw new TypeError(`Excalidraw document is not valid JSON: ${errorMessage(error)}`) }
}

export function concatExcalidrawBuffers(...buffers: readonly Uint8Array[]): Uint8Array {
  let size = 4
  for (const buffer of buffers) {
    if (buffer.byteLength > 0xffff_ffff) throw new RangeError('Excalidraw buffer is too large')
    size += 4 + buffer.byteLength
  }
  if (!Number.isSafeInteger(size)) throw new RangeError('Excalidraw payload is too large')
  const output = new Uint8Array(size), view = new DataView(output.buffer)
  view.setUint32(0, 1, false)
  let offset = 4
  for (const buffer of buffers) {
    view.setUint32(offset, buffer.byteLength, false)
    output.set(buffer, offset + 4)
    offset += 4 + buffer.byteLength
  }
  return output
}

export const compressExcalidrawPayload = async (payload: Uint8Array): Promise<Uint8Array> => new Uint8Array(deflateSync(payload))

export const nativeExcalidrawCrypto: ExcalidrawCrypto = {
  async encrypt(key, iv, plaintext) {
    const cryptoKey = await globalThis.crypto.subtle.importKey('raw', new Uint8Array(key), { name: 'AES-GCM' }, false, ['encrypt'])
    return new Uint8Array(await globalThis.crypto.subtle.encrypt({ name: 'AES-GCM', iv: new Uint8Array(iv) }, cryptoKey, new Uint8Array(plaintext)))
  },
}

export async function createExcalidrawEncryptedPayload(
  excalidrawJson: string,
  options: Pick<ExcalidrawUploadOptions, 'compressor' | 'crypto' | 'randomBytes'> = {},
): Promise<ExcalidrawEncryptedPayload> {
  parseExcalidrawDocument(excalidrawJson)
  const rng = options.randomBytes ?? ((length: number) => globalThis.crypto.getRandomValues(new Uint8Array(length)))
  const compressed = await (options.compressor ?? compressExcalidrawPayload)(concatExcalidrawBuffers(EMPTY_METADATA, ENCODER.encode(excalidrawJson)))
  const encryptionKey = checkedRandomBytes(rng, 16, 'encryption key')
  const iv = checkedRandomBytes(rng, 12, 'initialization vector')
  const encrypted = await (options.crypto ?? nativeExcalidrawCrypto).encrypt(encryptionKey, iv, compressed)
  return { encryptionKey, iv, payload: concatExcalidrawBuffers(ENCODING_METADATA, iv, encrypted) }
}

export async function uploadExcalidrawDocument(excalidrawJson: string, options: ExcalidrawUploadOptions = {}): Promise<string> {
  const { encryptionKey, payload } = await createExcalidrawEncryptedPayload(excalidrawJson, options)
  const body = payload.buffer instanceof ArrayBuffer && payload.byteOffset === 0 && payload.byteLength === payload.buffer.byteLength
    ? payload.buffer : new Uint8Array(payload).buffer
  const result = skillJsonObject(
    await skillFetchJson(options.fetchImplementation ?? fetch, requireSkillText(options.uploadUrl ?? EXCALIDRAW_UPLOAD_URL, 'uploadUrl'), {
      method: 'POST', body, headers: { Accept: 'application/json', 'Content-Type': 'application/octet-stream' },
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    }),
    'Excalidraw upload response',
  )
  if (typeof result.id !== 'string' || !result.id.trim()) throw new Error(`Excalidraw upload returned no file ID. Response: ${JSON.stringify(result)}`)
  return `https://excalidraw.com/#json=${result.id},${Buffer.from(encryptionKey).toString('base64url')}`
}

function checkedRandomBytes(randomBytes: (length: number) => Uint8Array, length: number, purpose: string): Uint8Array {
  const bytes = randomBytes(length)
  if (!(bytes instanceof Uint8Array) || bytes.byteLength !== length) throw new TypeError(`${purpose} generator must return exactly ${length} bytes`)
  return new Uint8Array(bytes)
}
