// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure Web Crypto E2EE primitives for `xerxes-e2ee-v1` (ECDH P-256 + PSK + HKDF-SHA-256 + AES-256-GCM). */

import { RELAY_ECDH_RAW_PUBLIC_BYTES, RELAY_NONCE_BYTES, RELAY_ROOM_KEY_BYTES, decodeEncryptedFrame, encodeEncryptedFrame } from './relayProtocol.js'

const UTF8_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true })
const DOMAIN = 'xerxes-e2ee-v1'
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/
const MAX_AES_GCM_SEQ = 0xffff_ffff

function subtle(): SubtleCrypto {
  const api = globalThis.crypto?.subtle
  if (!api) throw new Error('Web Crypto API (crypto.subtle) is unavailable; HTTPS is required')
  return api
}

const owned = (bytes: Uint8Array): Uint8Array<ArrayBuffer> => {
  const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength))
  copy.set(bytes)
  return copy
}

export function concatBytes(...parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
  let len = 0
  for (const p of parts) len += p.byteLength
  const out = new Uint8Array(new ArrayBuffer(len))
  let offset = 0
  for (const p of parts) { out.set(p, offset); offset += p.byteLength }
  return out
}

export function randomBytes(length: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(length))
  globalThis.crypto.getRandomValues(out)
  return out
}

export function base64urlEncode(bytes: Uint8Array): string {
  let binary = ''
  for (let i = 0; i < bytes.byteLength; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export function base64urlDecode(text: string): Uint8Array<ArrayBuffer> | undefined {
  if (!text || !BASE64URL_RE.test(text)) return undefined
  const rem = text.length % 4
  if (rem === 1) return undefined
  const padded = rem === 0 ? text : text + '='.repeat(4 - rem)
  try {
    const binary = atob(padded.replace(/-/g, '+').replace(/_/g, '/'))
    const out = new Uint8Array(new ArrayBuffer(binary.length))
    for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i)
    return out
  } catch { return undefined }
}

export const randomBase64url = (byteLength: number): string => base64urlEncode(randomBytes(byteLength))

export function decodeRoomKey(roomKeyB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(roomKeyB64)
  return bytes?.byteLength === RELAY_ROOM_KEY_BYTES ? bytes : undefined
}

export function constantTimeEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false
  let diff = 0
  for (let i = 0; i < left.byteLength; i += 1) diff |= (left[i] ?? 0) ^ (right[i] ?? 0)
  return diff === 0
}

export const sha256 = async (data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> => new Uint8Array(await subtle().digest('SHA-256', owned(data)))

async function hmacSha256(keyBytes: Uint8Array, data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  const key = await subtle().importKey('raw', owned(keyBytes), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'])
  return new Uint8Array(await subtle().sign('HMAC', key, owned(data)))
}

export const computeHelloMac = (roomKey: Uint8Array, roomId: string, clientPkB64: string, clientNonceB64: string): Promise<Uint8Array<ArrayBuffer>> =>
  hmacSha256(roomKey, UTF8_ENCODER.encode(`${DOMAIN}|c_hello|${roomId}|${clientPkB64}|${clientNonceB64}`))

export async function verifyHelloMac(roomKey: Uint8Array, roomId: string, clientPkB64: string, clientNonceB64: string, macB64: string): Promise<boolean> {
  const received = base64urlDecode(macB64)
  return received?.byteLength === 32 && constantTimeEqual(await computeHelloMac(roomKey, roomId, clientPkB64, clientNonceB64), received)
}

export interface EphemeralKeyPair { readonly publicKeyRaw: Uint8Array<ArrayBuffer>; readonly publicKeyB64: string; readonly privateKey: CryptoKey }
export type RelayRole = 'client' | 'host'

export interface DeriveSessionKeysInput {
  readonly roomKey: Uint8Array; readonly roomId: string; readonly role: RelayRole
  readonly localPrivateKey: CryptoKey; readonly peerPublicKeyRaw: Uint8Array
  readonly clientPkB64: string; readonly clientNonceB64: string; readonly serverPkB64: string; readonly serverNonceB64: string
}

export interface DerivedRelaySession { readonly cipher: RelayCipher; readonly serverVerifyB64: string; readonly clientVerifyB64: string }

export async function generateEphemeralKeyPair(): Promise<EphemeralKeyPair> {
  const pair = await subtle().generateKey({ name: 'ECDH', namedCurve: 'P-256' }, true, ['deriveBits'])
  const publicKeyRaw = new Uint8Array(await subtle().exportKey('raw', pair.publicKey))
  if (publicKeyRaw.byteLength !== RELAY_ECDH_RAW_PUBLIC_BYTES) throw new Error('Unexpected P-256 raw public key length')
  return { publicKeyRaw, publicKeyB64: base64urlEncode(publicKeyRaw), privateKey: pair.privateKey }
}

export function decodeEcdhPublicKey(publicKeyB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(publicKeyB64)
  return bytes?.byteLength === RELAY_ECDH_RAW_PUBLIC_BYTES && bytes[0] === 0x04 ? bytes : undefined
}

export function decodeNonce(nonceB64: string): Uint8Array<ArrayBuffer> | undefined {
  const bytes = base64urlDecode(nonceB64)
  return bytes?.byteLength === RELAY_NONCE_BYTES ? bytes : undefined
}

const hkdfExpand = async (baseKey: CryptoKey, salt: Uint8Array<ArrayBuffer>, label: string, byteLength: number): Promise<Uint8Array<ArrayBuffer>> =>
  new Uint8Array(await subtle().deriveBits({ name: 'HKDF', hash: 'SHA-256', salt, info: UTF8_ENCODER.encode(`${DOMAIN}|${label}`) }, baseKey, byteLength * 8))

export async function deriveRelaySession(input: DeriveSessionKeysInput): Promise<DerivedRelaySession> {
  if (input.roomKey.byteLength !== RELAY_ROOM_KEY_BYTES) throw new RangeError('roomKey must be 32 bytes')
  const peerKey = await subtle().importKey('raw', owned(input.peerPublicKeyRaw), { name: 'ECDH', namedCurve: 'P-256' }, false, [])
  const sharedBits = new Uint8Array(await subtle().deriveBits({ name: 'ECDH', public: peerKey }, input.localPrivateKey, 256))
  const salt = await sha256(UTF8_ENCODER.encode(`${DOMAIN}|transcript|${input.roomId}|${input.clientPkB64}|${input.clientNonceB64}|${input.serverPkB64}|${input.serverNonceB64}`))
  const hkdfKey = await subtle().importKey('raw', concatBytes(sharedBits, input.roomKey), 'HKDF', false, ['deriveBits'])
  const [c2sKey, s2cKey, c2sIv, s2cIv, serverVerify, clientVerify] = await Promise.all([
    hkdfExpand(hkdfKey, salt, 'c2s-key', 32), hkdfExpand(hkdfKey, salt, 's2c-key', 32),
    hkdfExpand(hkdfKey, salt, 'c2s-iv', 4), hkdfExpand(hkdfKey, salt, 's2c-iv', 4),
    hkdfExpand(hkdfKey, salt, 's-verify', 32), hkdfExpand(hkdfKey, salt, 'c-verify', 32),
  ])
  const isClient = input.role === 'client'
  const [sendKey, recvKey] = await Promise.all([
    subtle().importKey('raw', isClient ? c2sKey : s2cKey, { name: 'AES-GCM' }, false, ['encrypt']),
    subtle().importKey('raw', isClient ? s2cKey : c2sKey, { name: 'AES-GCM' }, false, ['decrypt']),
  ])
  return {
    cipher: new RelayCipher({
      roomId: input.roomId, sendDir: isClient ? 'c2s' : 's2c', recvDir: isClient ? 's2c' : 'c2s',
      sendKey, recvKey, sendIvBase: isClient ? c2sIv : s2cIv, recvIvBase: isClient ? s2cIv : c2sIv,
    }),
    serverVerifyB64: base64urlEncode(serverVerify),
    clientVerifyB64: base64urlEncode(clientVerify),
  }
}

export function verifyTagB64(expectedB64: string, receivedB64: string): boolean {
  const expected = base64urlDecode(expectedB64), received = base64urlDecode(receivedB64)
  return expected?.byteLength === 32 && received !== undefined && constantTimeEqual(expected, received)
}

interface RelayCipherConfig {
  readonly roomId: string; readonly sendDir: 'c2s' | 's2c'; readonly recvDir: 'c2s' | 's2c'
  readonly sendKey: CryptoKey; readonly recvKey: CryptoKey
  readonly sendIvBase: Uint8Array<ArrayBuffer>; readonly recvIvBase: Uint8Array<ArrayBuffer>
}

const buildIv = (ivBase: Uint8Array<ArrayBuffer>, seq: number): Uint8Array<ArrayBuffer> => {
  const buffer = new ArrayBuffer(12), out = new Uint8Array(buffer)
  out.set(ivBase, 0)
  new DataView(buffer).setBigUint64(4, BigInt(seq), false)
  return out
}
const buildAad = (roomId: string, dir: 'c2s' | 's2c', seq: number): Uint8Array<ArrayBuffer> =>
  owned(UTF8_ENCODER.encode(`${DOMAIN}|${roomId}|${dir}|${seq}`))

export class RelayCipher {
  private nextSendSeq = 1
  private expectedRecvSeq = 1
  constructor(private readonly config: RelayCipherConfig) {}

  async encryptText(plaintext: string): Promise<Uint8Array<ArrayBuffer>> {
    const seq = this.nextSendSeq
    if (!Number.isSafeInteger(seq) || seq > MAX_AES_GCM_SEQ) throw new Error('Relay cipher sequence exhausted; reconnect to re-key')
    this.nextSendSeq = seq + 1
    const ct = new Uint8Array(await subtle().encrypt(
      { name: 'AES-GCM', iv: buildIv(this.config.sendIvBase, seq), additionalData: buildAad(this.config.roomId, this.config.sendDir, seq), tagLength: 128 },
      this.config.sendKey, owned(UTF8_ENCODER.encode(plaintext)),
    ))
    return encodeEncryptedFrame(seq, ct)
  }

  async decryptFrame(frameBytes: ArrayBuffer | Uint8Array): Promise<string> {
    const decoded = decodeEncryptedFrame(frameBytes)
    if (!decoded) throw new Error('Malformed encrypted relay frame')
    if (decoded.seq !== this.expectedRecvSeq) throw new Error(`Unexpected relay frame sequence: got ${decoded.seq}, expected ${this.expectedRecvSeq}`)
    let plaintext: ArrayBuffer
    try {
      plaintext = await subtle().decrypt(
        { name: 'AES-GCM', iv: buildIv(this.config.recvIvBase, decoded.seq), additionalData: buildAad(this.config.roomId, this.config.recvDir, decoded.seq), tagLength: 128 },
        this.config.recvKey, decoded.ciphertext,
      )
    } catch { throw new Error('Relay frame authentication failed') }
    this.expectedRecvSeq = decoded.seq + 1
    return UTF8_DECODER.decode(new Uint8Array(plaintext))
  }
}
