// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createCipheriv, createECDH, createPrivateKey, createPublicKey, generateKeyPairSync, hkdfSync, randomBytes, sign } from 'node:crypto'

/** RFC 8291 (`aes128gcm`) Web Push encryption and RFC 8292 (ES256 JWT) VAPID helpers. */

export const MAX_PUSH_PLAINTEXT_BYTES = 3993
const RECORD_SIZE = 4096

export interface VapidJwtInput { readonly privateKeyPem: string; readonly audience: string; readonly subject: string; readonly expiresAtSeconds: number }
export interface EncryptWebPushInput { readonly payload: Uint8Array; readonly p256dh: Uint8Array; readonly auth: Uint8Array; readonly salt?: Uint8Array }

export const generateVapidPem = (): string =>
  generateKeyPairSync('ec', { namedCurve: 'prime256v1' }).privateKey.export({ type: 'pkcs8', format: 'pem' }).toString()

export function vapidPublicKeyOf(privateKeyPem: string): string {
  const jwk = createPublicKey(createPrivateKey(privateKeyPem)).export({ format: 'jwk' })
  if (typeof jwk.x !== 'string' || typeof jwk.y !== 'string') throw new Error('VAPID key is not an EC key')
  return Buffer.concat([Buffer.from([0x04]), Buffer.from(jwk.x, 'base64url'), Buffer.from(jwk.y, 'base64url')]).toString('base64url')
}

export function createVapidJwt(input: VapidJwtInput): string {
  const b64 = (v: unknown): string => Buffer.from(JSON.stringify(v), 'utf8').toString('base64url')
  const signingInput = `${b64({ typ: 'JWT', alg: 'ES256' })}.${b64({ aud: input.audience, exp: input.expiresAtSeconds, sub: input.subject })}`
  const sig = sign('sha256', Buffer.from(signingInput, 'utf8'), { key: createPrivateKey(input.privateKeyPem), dsaEncoding: 'ieee-p1363' })
  return `${signingInput}.${sig.toString('base64url')}`
}

export const vapidAuthorization = (jwt: string, publicKey: string): string => `vapid t=${jwt}, k=${publicKey}`

export function encryptWebPush(input: EncryptWebPushInput): Uint8Array {
  if (input.payload.length > MAX_PUSH_PLAINTEXT_BYTES) throw new RangeError(`push payload exceeds ${MAX_PUSH_PLAINTEXT_BYTES} bytes`)
  if (input.p256dh.length !== 65 || input.p256dh[0] !== 0x04) throw new RangeError('p256dh must be a 65 byte uncompressed P-256 point')
  if (input.auth.length !== 16) throw new RangeError('auth secret must be 16 bytes')
  const salt = Buffer.from(input.salt ?? randomBytes(16))
  if (salt.length !== 16) throw new RangeError('salt must be 16 bytes')
  const sender = createECDH('prime256v1'), senderPublic = sender.generateKeys(), p256dh = Buffer.from(input.p256dh)
  const ikm = Buffer.from(hkdfSync('sha256', sender.computeSecret(p256dh), Buffer.from(input.auth), Buffer.concat([Buffer.from('WebPush: info\0', 'utf8'), p256dh, senderPublic]), 32))
  const key = Buffer.from(hkdfSync('sha256', ikm, salt, Buffer.from('Content-Encoding: aes128gcm\0', 'utf8'), 16))
  const nonce = Buffer.from(hkdfSync('sha256', ikm, salt, Buffer.from('Content-Encoding: nonce\0', 'utf8'), 12))
  const cipher = createCipheriv('aes-128-gcm', key, nonce)
  const encrypted = Buffer.concat([cipher.update(Buffer.concat([Buffer.from(input.payload), Buffer.from([0x02])])), cipher.final(), cipher.getAuthTag()])
  const header = Buffer.alloc(21)
  salt.copy(header, 0); header.writeUInt32BE(RECORD_SIZE, 16); header.writeUInt8(senderPublic.length, 20)
  return Buffer.concat([header, senderPublic, encrypted])
}
