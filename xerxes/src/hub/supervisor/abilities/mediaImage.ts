// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { imageSize } from '../../../core/imageFit.js'
import { isRecord } from '../../protocol.js'

export const MEDIA_EDGE = 1440
export const MEDIA_IMAGE_BYTES = 256 * 1024
export const MEDIA_TURN_BYTES = 512 * 1024
export const MEDIA_FRAMES = 4
export const JPEG_PREFIX = 'data:image/jpeg;base64,'

export interface MediaImage {
  readonly kind: 'xerxes-media/v1'; readonly viewId: string; readonly mime: 'image/jpeg'
  readonly width: number; readonly height: number; readonly byteLength: number
  readonly sha256: string; readonly imageUrl: string
}

const sha = (bytes: Uint8Array) => new Bun.CryptoHasher('sha256').update(bytes).digest('hex')
const invalid = (): never => { throw new Error('Invalid bounded local media image') }
const KEYS = new Set(['kind', 'viewId', 'mime', 'width', 'height', 'byteLength', 'sha256', 'imageUrl'])

/** Only single-scan baseline JPEGs from the local encoder. No EXIF, comments, profiles or trailers. */
function dimensions(bytes: Buffer) {
  const size = imageSize(bytes)
  if (!size || size.format !== 'jpeg' || size.width > MEDIA_EDGE || size.height > MEDIA_EDGE
    || bytes.length > MEDIA_IMAGE_BYTES || bytes.readUInt16BE(bytes.length - 2) !== 0xffd9) return invalid()
  let header = false, quant = false, huffman = false
  for (let i = 2; i + 4 < bytes.length;) {
    const marker = bytes.readUInt16BE(i), length = bytes.readUInt16BE(i + 2), end = i + 2 + length
    if (length < 2 || end >= bytes.length - 2) return invalid()
    if (marker === 0xffe0 && i === 2 && length === 16 && bytes.toString('latin1', i + 4, i + 9) === 'JFIF\0') { /* JFIF */ }
    else if (marker === 0xffdb) quant = true
    else if (marker === 0xffc4) huffman = true
    else if (marker === 0xffc0 && !header && length === 17 && bytes[i + 4] === 8) header = true
    else if (marker === 0xffda && header && quant && huffman && length === 12) {
      for (let j = end; j < bytes.length - 2; j++) if (bytes[j] === 255 && bytes[++j] !== 0) return invalid()
      return size
    } else return invalid()
    i = end
  }
  return invalid()
}

export function mediaImage(bytes: Buffer): MediaImage {
  const { width, height } = dimensions(bytes)
  return Object.freeze({
    kind: 'xerxes-media/v1', viewId: crypto.randomUUID().replaceAll('-', ''), mime: 'image/jpeg',
    width, height, byteLength: bytes.length, sha256: sha(bytes), imageUrl: JPEG_PREFIX + bytes.toString('base64'),
  })
}

/** The daemon also checks exact membership in the current turn's disclosed image set. */
export function validateMediaImage(value: unknown): MediaImage {
  if (!isRecord(value) || Object.keys(value).some(k => !KEYS.has(k)) || value.kind !== 'xerxes-media/v1' || value.mime !== 'image/jpeg'
    || typeof value.viewId !== 'string' || !/^[a-f0-9]{32}$/.test(value.viewId)
    || typeof value.imageUrl !== 'string' || !value.imageUrl.startsWith(JPEG_PREFIX)
    || value.imageUrl.length > JPEG_PREFIX.length + 4 * Math.ceil(MEDIA_IMAGE_BYTES / 3)) return invalid()
  const b64 = value.imageUrl.slice(JPEG_PREFIX.length), bytes = Buffer.from(b64, 'base64')
  const { width, height } = dimensions(bytes)
  if (bytes.toString('base64') !== b64 || value.byteLength !== bytes.length || value.sha256 !== sha(bytes)
    || width !== value.width || height !== value.height) return invalid()
  return Object.freeze({ kind: value.kind, mime: value.mime, viewId: value.viewId, width, height, byteLength: bytes.length, sha256: value.sha256, imageUrl: value.imageUrl })
}
