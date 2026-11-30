// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Browser-pure Web Crypto E2EE primitives for `xerxes-e2ee-v1`.
 *
 * Security properties:
 * - Zero-knowledge relay: the Cloudflare Worker never learns `roomKey`, session
 *   keys, Hub tokens/cookies, or message plaintexts.
 * - Forward secrecy per WebSocket connection: ephemeral ECDH P-256 shared
 *   secret combined with the 256-bit pre-shared `roomKey` via HKDF-SHA-256.
 * - Mutual authentication & MITM prevention: `c_hello` carries an HMAC-SHA-256
 *   under `roomKey`, and both sides exchange HKDF-derived transcript verification
 *   MACs (`sVerify` / `cVerify`) bound to `(roomId, clientPk, clientNonce,
 *   serverPk, serverNonce)` before any application data flows.
 * - Replay, reordering, and nonce-reuse immunity: directional AES-256-GCM keys,
 *   strictly monotonic 64-bit sequence numbers starting at 1, deterministic
 *   96-bit nonces (`ivBase[4B] || uint64be(seq)`), and AAD binding direction,
 *   roomId, and sequence number.
 *
 * Zero Node or Bun globals (`tsconfig.mobile.json`, `types: []`).
 */

import {
  RELAY_ECDH_RAW_PUBLIC_BYTES,
  RELAY_NONCE_BYTES,
  RELAY_ROOM_KEY_BYTES,
  decodeEncryptedFrame,
  encodeEncryptedFrame,
} from './relayProtocol.js'

const UTF8_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true })

const DOMAIN = 'xerxes-e2ee-v1'
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/
/** NIST SP 800-38D single-key invocation bound (2^32 - 1) before forcing a reconnect/re-key. */
const MAX_AES_GCM_SEQ = 0xffff_ffff

function subtle(): SubtleCrypto {
  const api = globalThis.crypto?.subtle
  if (api === undefined) throw new Error('Web Crypto API (crypto.subtle) is unavailable; HTTPS is required')
  return api
}

function owned(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength))
  copy.set(bytes)
  return copy
}

export function concatBytes(...parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
  let length = 0
  for (const part of parts) length += part.byteLength
  const out = new Uint8Array(new ArrayBuffer(length))
  let offset = 0
  for (const part of parts) {
    out.set(part, offset)
    offset += part.byteLength
  }
  return out
}

export function randomBytes(length: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(length))
  globalThis.crypto.getRandomValues(out)
  return out
}

export function base64urlEncode(bytes: Uint8Array): string {
  let binary = ''
  for (let index = 0; index < bytes.byteLength; index += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(index, index + 0x8000))
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export function base64urlDecode(text: string): Uint8Array<ArrayBuffer> | undefined {
  if (text.length === 0 || !BASE64URL_RE.test(text)) return undefined
  const remainder = text.length % 4
  if (remainder === 1) return undefined
  const padded = remainder === 0 ? text : text + '='.repeat(4 - remainder)
  try {
    const binary = atob(padded.replace(/-/g, '+').replace(/_/g, '/'))
    const out = new Uint8Array(new ArrayBuffer(binary.length))
    for (let index = 0; index < binary.length; index += 1) {
      out[index] = binary.charCodeAt(index)
    }
    return out
  } catch {
    return undefined
  }
}

export function randomBase64url(byteLength: number): string {
  return base64urlEncode(randomBytes(byteLength))
}

export function decodeRoomKey(roomKeyB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(roomKeyB64)
  return bytes !== undefined && bytes.byteLength === RELAY_ROOM_KEY_BYTES ? bytes : undefined
}

export function constantTimeEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false
  let diff = 0
  for (let index = 0; index < left.byteLength; index += 1) {
    diff |= (left[index] ?? 0) ^ (right[index] ?? 0)
  }
  return diff === 0
}

export async function sha256(data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  const digest = await subtle().digest('SHA-256', owned(data))
  return new Uint8Array(digest)
}

async function hmacSha256(keyBytes: Uint8Array, data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  const key = await subtle().importKey('raw', owned(keyBytes), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'])
  const mac = await subtle().sign('HMAC', key, owned(data))
  return new Uint8Array(mac)
}

/**
 * Pre-ECDH authentication tag on `c_hello` so the host can reject unauthorized
 * room visitors immediately without allocating ECDH state.
 */
export async function computeHelloMac(
  roomKey: Uint8Array,
  roomId: string,
  clientPkB64: string,
  clientNonceB64: string,
): Promise<Uint8Array<ArrayBuffer>> {
  const input = UTF8_ENCODER.encode(`${DOMAIN}|c_hello|${roomId}|${clientPkB64}|${clientNonceB64}`)
  return hmacSha256(roomKey, input)
}

export async function verifyHelloMac(
  roomKey: Uint8Array,
  roomId: string,
  clientPkB64: string,
  clientNonceB64: string,
  macB64: string,
): Promise<boolean> {
  const received = base64urlDecode(macB64)
  if (received === undefined || received.byteLength !== 32) return false
  const expected = await computeHelloMac(roomKey, roomId, clientPkB64, clientNonceB64)
  return constantTimeEqual(expected, received)
}

export interface EphemeralKeyPair {
  readonly publicKeyRaw: Uint8Array<ArrayBuffer>
  readonly publicKeyB64: string
  readonly privateKey: CryptoKey
}

export async function generateEphemeralKeyPair(): Promise<EphemeralKeyPair> {
  const pair = await subtle().generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits'])
  const exported = await subtle().exportKey('raw', pair.publicKey)
  const publicKeyRaw = new Uint8Array(exported)
  if (publicKeyRaw.byteLength !== RELAY_ECDH_RAW_PUBLIC_BYTES) {
    throw new Error('Unexpected P-256 raw public key length')
  }
  return {
    publicKeyRaw,
    publicKeyB64: base64urlEncode(publicKeyRaw),
    privateKey: pair.privateKey,
  }
}

export function decodeEcdhPublicKey(publicKeyB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(publicKeyB64)
  if (bytes === undefined || bytes.byteLength !== RELAY_ECDH_RAW_PUBLIC_BYTES || bytes[0] !== 0x04) {
    return undefined
  }
  return bytes
}

export function decodeNonce(nonceB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(nonceB64)
  return bytes !== undefined && bytes.byteLength === RELAY_NONCE_BYTES ? bytes : undefined
}

export type RelayRole = 'client' | 'host'

export interface DeriveSessionKeysInput {
  readonly roomKey: Uint8Array
  readonly roomId: string
  readonly role: RelayRole
  readonly localPrivateKey: CryptoKey
  readonly peerPublicKeyRaw: Uint8Array
  readonly clientPkB64: string
  readonly clientNonceB64: string
  readonly serverPkB64: string
  readonly serverNonceB64: string
}

export interface DerivedRelaySession {
  readonly cipher: RelayCipher
  /** Base64url 32-byte server verification tag (host sends in `hello_ack`, client checks). */
  readonly serverVerifyB64: string
  /** Base64url 32-byte client verification tag (client sends in `finish`, host checks). */
  readonly clientVerifyB64: string
}

async function hkdfExpand(baseKey: CryptoKey, salt: Uint8Array<ArrayBuffer>, label: string, byteLength: number): Promise<Uint8Array<ArrayBuffer>> {
  const bits = await subtle().deriveBits(
    { name: 'HKDF', hash: 'SHA-256', salt, info: UTF8_ENCODER.encode(`${DOMAIN}|${label}`) },
    baseKey,
    byteLength * 8,
  )
  return new Uint8Array(bits)
}

export async function deriveRelaySession(input: DeriveSessionKeysInput): Promise<DerivedRelaySession> {
  if (input.roomKey.byteLength !== RELAY_ROOM_KEY_BYTES) throw new RangeError('roomKey must be 32 bytes')
  const peerKey = await subtle().importKey(
    'raw',
    owned(input.peerPublicKeyRaw),
    { name: 'ECDH', namedCurve: 'P-256' },
    false,
    [],
  )
  const sharedBits = new Uint8Array(
    await subtle().deriveBits({ name: 'ECDH', public: peerKey }, input.localPrivateKey, 256),
  )
  const transcript = UTF8_ENCODER.encode(
    `${DOMAIN}|transcript|${input.roomId}|${input.clientPkB64}|${input.clientNonceB64}|${input.serverPkB64}|${input.serverNonceB64}`,
  )
  const salt = await sha256(transcript)
  const ikm = concatBytes(sharedBits, input.roomKey)
  const hkdfKey = await subtle().importKey('raw', ikm, 'HKDF', false, ['deriveBits'])

  const [c2sKeyBytes, s2cKeyBytes, c2sIvBase, s2cIvBase, serverVerify, clientVerify] = await Promise.all([
    hkdfExpand(hkdfKey, salt, 'c2s-key', 32),
    hkdfExpand(hkdfKey, salt, 's2c-key', 32),
    hkdfExpand(hkdfKey, salt, 'c2s-iv', 4),
    hkdfExpand(hkdfKey, salt, 's2c-iv', 4),
    hkdfExpand(hkdfKey, salt, 's-verify', 32),
    hkdfExpand(hkdfKey, salt, 'c-verify', 32),
  ])

  const isClient = input.role === 'client'
  const [sendKey, recvKey] = await Promise.all([
    subtle().importKey('raw', isClient ? c2sKeyBytes : s2cKeyBytes, { name: 'AES-GCM' }, false, ['encrypt']),
    subtle().importKey('raw', isClient ? s2cKeyBytes : c2sKeyBytes, { name: 'AES-GCM' }, false, ['decrypt']),
  ])

  const cipher = new RelayCipher({
    roomId: input.roomId,
    sendDir: isClient ? 'c2s' : 's2c',
    recvDir: isClient ? 's2c' : 'c2s',
    sendKey,
    recvKey,
    sendIvBase: isClient ? c2sIvBase : s2cIvBase,
    recvIvBase: isClient ? s2cIvBase : c2sIvBase,
  })

  return {
    cipher,
    serverVerifyB64: base64urlEncode(serverVerify),
    clientVerifyB64: base64urlEncode(clientVerify),
  }
}

export function verifyTagB64(expectedB64: string, receivedB64: string): boolean {
  const expected = base64urlDecode(expectedB64)
  const received = base64urlDecode(receivedB64)
  if (expected === undefined || received === undefined || expected.byteLength !== 32) return false
  return constantTimeEqual(expected, received)
}

interface RelayCipherConfig {
  readonly roomId: string
  readonly sendDir: 'c2s' | 's2c'
  readonly recvDir: 'c2s' | 's2c'
  readonly sendKey: CryptoKey
  readonly recvKey: CryptoKey
  readonly sendIvBase: Uint8Array<ArrayBuffer>
  readonly recvIvBase: Uint8Array<ArrayBuffer>
}

function buildIv(ivBase: Uint8Array<ArrayBuffer>, seq: number): Uint8Array<ArrayBuffer> {
  const buffer = new ArrayBuffer(12)
  const out = new Uint8Array(buffer)
  out.set(ivBase, 0)
  new DataView(buffer).setBigUint64(4, BigInt(seq), false)
  return out
}

function buildAad(roomId: string, dir: 'c2s' | 's2c', seq: number): Uint8Array<ArrayBuffer> {
  return owned(UTF8_ENCODER.encode(`${DOMAIN}|${roomId}|${dir}|${seq}`))
}

/**
 * Stateful authenticated stream cipher for one peer-host connection.
 * Enforces strict in-order monotonic sequence numbers starting at 1 so
 * replays, frame swaps, and truncated/duplicated messages fail closed.
 */
export class RelayCipher {
  private nextSendSeq = 1
  private expectedRecvSeq = 1

  constructor(private readonly config: RelayCipherConfig) {}

  async encryptText(plaintext: string): Promise<Uint8Array<ArrayBuffer>> {
    const seq = this.nextSendSeq
    if (!Number.isSafeInteger(seq) || seq > MAX_AES_GCM_SEQ) {
      throw new Error('Relay cipher sequence exhausted; reconnect to re-key')
    }
    this.nextSendSeq = seq + 1
    const iv = buildIv(this.config.sendIvBase, seq)
    const aad = buildAad(this.config.roomId, this.config.sendDir, seq)
    const encoded = owned(UTF8_ENCODER.encode(plaintext))
    const ct = new Uint8Array(
      await subtle().encrypt({ name: 'AES-GCM', iv, additionalData: aad, tagLength: 128 }, this.config.sendKey, encoded),
    )
    return encodeEncryptedFrame(seq, ct)
  }

  async decryptFrame(frameBytes: ArrayBuffer | Uint8Array): Promise<string> {
    const decoded = decodeEncryptedFrame(frameBytes)
    if (decoded === undefined) throw new Error('Malformed encrypted relay frame')
    if (decoded.seq !== this.expectedRecvSeq) {
      throw new Error(`Unexpected relay frame sequence: got ${decoded.seq}, expected ${this.expectedRecvSeq}`)
    }
    const iv = buildIv(this.config.recvIvBase, decoded.seq)
    const aad = buildAad(this.config.roomId, this.config.recvDir, decoded.seq)
    let plaintext: ArrayBuffer
    try {
      plaintext = await subtle().decrypt(
        { name: 'AES-GCM', iv, additionalData: aad, tagLength: 128 },
        this.config.recvKey,
        decoded.ciphertext,
      )
    } catch {
      throw new Error('Relay frame authentication failed')
    }
    this.expectedRecvSeq = decoded.seq + 1
    return UTF8_DECODER.decode(new Uint8Array(plaintext))
  }
}
