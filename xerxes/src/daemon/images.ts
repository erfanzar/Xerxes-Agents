// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { sniffImageMediaType } from '../core/multimodal.js'
import type { ImageUrlContentPart } from '../types/messages.js'

export const MAX_TURN_IMAGE_BYTES = 10 * 1024 * 1024
export const MAX_TURN_IMAGES_TOTAL_BYTES = 20 * 1024 * 1024
export const MAX_TURN_IMAGES = 16
export const MAX_TRANSCRIPT_INLINE_IMAGE_BYTES = 1024 * 1024
export const MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES = 2 * 1024 * 1024

export interface TurnImage { readonly data: string; readonly mediaType: string }

/** Validate the optional `images` array on `turn.submit` with strict base64 & magic-byte checks. */
export function validateTurnImages(raw: unknown): readonly TurnImage[] {
  if (raw === undefined || raw === null) return []
  if (!Array.isArray(raw)) throw new ValidationError('images', 'must be an array of { media_type, data } entries')
  if (raw.length > MAX_TURN_IMAGES) throw new ValidationError('images', `must contain at most ${MAX_TURN_IMAGES} entries`, raw.length)
  const images: TurnImage[] = []
  let totalBytes = 0
  for (let i = 0; i < raw.length; i += 1) {
    const entry: unknown = raw[i], field = `images[${i}]`
    if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) {
      throw new ValidationError(field, 'must be an object with media_type and data')
    }
    const { data, media_type } = entry as Record<string, unknown>
    if (typeof data !== 'string' || !data.trim()) throw new ValidationError(`${field}.data`, 'must be a non-empty base64 string')
    const normalized = data.replace(/\s/g, '')
    if (!/^[A-Za-z0-9+/]*={0,2}$/.test(normalized) || normalized.length % 4 !== 0) {
      throw new ValidationError(`${field}.data`, 'must contain valid base64 image data')
    }
    const bytes = new Uint8Array(Buffer.from(normalized, 'base64'))
    if (!bytes.byteLength) throw new ValidationError(`${field}.data`, 'must decode to non-empty image bytes')
    if (bytes.byteLength > MAX_TURN_IMAGE_BYTES) {
      throw new ValidationError(`${field}.data`, `exceeds the ${MAX_TURN_IMAGE_BYTES}-byte per-image limit`, bytes.byteLength)
    }
    const sniffed = sniffImageMediaType(bytes)
    if (!sniffed) throw new ValidationError(`${field}.data`, 'must decode to a png, jpeg, gif, or webp payload (magic-byte check failed)')
    const declared = typeof media_type === 'string' ? media_type.trim().toLowerCase() : ''
    if (declared && declared !== sniffed) {
      throw new ValidationError(`${field}.media_type`, `declares ${declared} but the payload sniffs as ${sniffed}`, declared)
    }
    totalBytes += bytes.byteLength
    if (totalBytes > MAX_TURN_IMAGES_TOTAL_BYTES) {
      throw new ValidationError('images', `exceed the ${MAX_TURN_IMAGES_TOTAL_BYTES}-byte combined turn limit`)
    }
    images.push({ data: Buffer.from(bytes).toString('base64'), mediaType: sniffed })
  }
  return images
}

export const imageUrlContentParts = (images: readonly TurnImage[]): ImageUrlContentPart[] =>
  images.map(img => ({ type: 'image_url' as const, image_url: { url: `data:${img.mediaType};base64,${img.data}` } }))
