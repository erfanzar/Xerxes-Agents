// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import type { decode as DecodePngFn } from 'fast-png'

let decodePngCache: typeof DecodePngFn | undefined
let jpegCache: typeof import('jpeg-js') | undefined
const loadDecodePng = (): typeof DecodePngFn => (decodePngCache ??= (require('fast-png') as { decode: typeof DecodePngFn }).decode)
const loadJpeg = (): typeof import('jpeg-js') => {
  if (!jpegCache) {
    const mod = require('jpeg-js') as { default?: typeof import('jpeg-js') } & typeof import('jpeg-js')
    jpegCache = mod.default ?? mod
  }
  return jpegCache
}

export const MAX_IMAGE_EDGE = 2000
export const MAX_IMAGE_BYTES = 3_750_000
export const MAX_IMAGE_TOKENS = 4784
const IMAGE_TILE = 28
const MAX_REMEMBERED = 64

export interface ImageData64 {
  readonly mediaType: string
  readonly data: string
}

export const imageTokens = (width: number, height: number): number =>
  width <= 0 || height <= 0 ? 0 : Math.ceil(width / IMAGE_TILE) * Math.ceil(height / IMAGE_TILE)

const roundHalfEven = (v: number): number => {
  const w = Math.floor(v), f = v - w
  return f > 0.5 || (f === 0.5 && w % 2 === 1) ? w + 1 : w
}

export function fittedImageSize(width: number, height: number): [number, number] {
  let w = width, h = height
  if (w > MAX_IMAGE_EDGE) { h = Math.round(h * MAX_IMAGE_EDGE / w); w = MAX_IMAGE_EDGE }
  if (h > MAX_IMAGE_EDGE) { w = Math.round(w * MAX_IMAGE_EDGE / h); h = MAX_IMAGE_EDGE }
  if (imageTokens(w, h) <= MAX_IMAGE_TOKENS) return [w, h]
  if (h > w) { const [short, long] = fittedImageSize(h, w); return [long, short] }
  const ratio = w / h
  let low = 1, high = w
  while (low + 1 < high) {
    const mid = Math.floor((low + high) / 2)
    if (imageTokens(mid, Math.max(roundHalfEven(mid / ratio), 1)) <= MAX_IMAGE_TOKENS) low = mid
    else high = mid
  }
  return [low, Math.max(roundHalfEven(low / ratio), 1)]
}

const fitted = new Map<string, ImageData64>()

export function fitImage(image: ImageData64): ImageData64 {
  const bytes = Buffer.from(image.data, 'base64')
  const size = imageSize(bytes)
  if (!size) return image
  const [width, height] = fittedImageSize(size.width, size.height)
  if (width === size.width && height === size.height && bytes.length <= MAX_IMAGE_BYTES) return image
  const key = createHash('sha256').update(image.data).digest('hex')
  const known = fitted.get(key)
  if (known) return known
  let result: ImageData64
  try { result = scaled(bytes, size.format, width, height) } catch { return image }
  fitted.set(key, result)
  if (fitted.size > MAX_REMEMBERED) fitted.delete(fitted.keys().next().value!)
  return result
}

export function imageSize(bytes: Uint8Array): { width: number; height: number; format: 'png' | 'jpeg' } | undefined {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length >= 24 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    const width = view.getUint32(16), height = view.getUint32(20)
    return width > 0 && height > 0 ? { width, height, format: 'png' } : undefined
  }
  if (bytes.length >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    let offset = 2
    while (offset < bytes.length) {
      if (bytes[offset] !== 0xff) { offset += 1; continue }
      while (offset < bytes.length && bytes[offset] === 0xff) offset += 1
      if (offset >= bytes.length) break
      const marker = bytes[offset++]!
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue
      if (marker === 0xd9 || marker === 0xda) break
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        if (offset + 7 > bytes.length) break
        const height = view.getUint16(offset + 3), width = view.getUint16(offset + 5)
        return width > 0 && height > 0 ? { width, height, format: 'jpeg' } : undefined
      }
      if (offset + 2 > bytes.length) break
      const segLen = view.getUint16(offset)
      if (segLen < 2) break
      offset += segLen
    }
  }
  return undefined
}

export interface Rgba { readonly width: number; readonly height: number; readonly data: Uint8Array }

function scaled(bytes: Uint8Array, format: 'png' | 'jpeg', width: number, height: number): ImageData64 {
  const source = decodeRgba(bytes, format)
  return encodeJpeg(width !== source.width || height !== source.height ? boxScaled(source, width, height) : source)
}

export function decodeRgba(bytes: Uint8Array, format: 'png' | 'jpeg'): Rgba {
  if (format === 'png') return pngRgba(bytes)
  const d = loadJpeg().decode(bytes, { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 2048, maxResolutionInMP: 400 })
  return { width: d.width, height: d.height, data: d.data }
}

export function encodeJpeg(image: Rgba, maxBytes = MAX_IMAGE_BYTES): ImageData64 {
  const jpeg = loadJpeg()
  for (const quality of [90, 80, 70, 60]) {
    const encoded = jpeg.encode({ data: Buffer.from(image.data.buffer, image.data.byteOffset, image.data.byteLength), width: image.width, height: image.height }, quality).data
    if (encoded.length <= maxBytes || quality === 60) return { mediaType: 'image/jpeg', data: Buffer.from(encoded).toString('base64') }
  }
  throw new Error('unreachable')
}

function pngRgba(bytes: Uint8Array): Rgba {
  const png = loadDecodePng()(bytes), { width, height, channels, depth, palette } = png
  const pixels = width * height, out = new Uint8Array(pixels * 4)
  const sample = (i: number) => { const v = png.data[i]!; return depth === 16 ? v >> 8 : depth < 8 ? Math.round(v * 255 / ((1 << depth) - 1)) : v }
  for (let p = 0; p < pixels; p += 1) {
    let r: number, g: number, b: number, a = 255
    if (palette) { const e = palette[png.data[p]!] ?? [0, 0, 0]; r = e[0]!; g = e[1]!; b = e[2]!; a = e[3] ?? 255 }
    else if (channels >= 3) { r = sample(p * channels); g = sample(p * channels + 1); b = sample(p * channels + 2); if (channels === 4) a = sample(p * channels + 3) }
    else { r = g = b = sample(p * channels); if (channels === 2) a = sample(p * channels + 1) }
    const o = p * 4
    out[o] = Math.round((r * a + 255 * (255 - a)) / 255)
    out[o + 1] = Math.round((g * a + 255 * (255 - a)) / 255)
    out[o + 2] = Math.round((b * a + 255 * (255 - a)) / 255)
    out[o + 3] = 255
  }
  return { width, height, data: out }
}

export function boxScaled(source: Rgba, width: number, height: number): Rgba {
  const out = new Uint8Array(width * height * 4), xR = source.width / width, yR = source.height / height
  for (let y = 0; y < height; y += 1) {
    const y0 = Math.floor(y * yR), y1 = Math.max(y0 + 1, Math.floor((y + 1) * yR))
    for (let x = 0; x < width; x += 1) {
      const x0 = Math.floor(x * xR), x1 = Math.max(x0 + 1, Math.floor((x + 1) * xR))
      let r = 0, g = 0, b = 0, count = 0
      for (let sy = y0; sy < y1 && sy < source.height; sy += 1) {
        for (let sx = x0, i = (sy * source.width + x0) * 4; sx < x1 && sx < source.width; sx += 1, i += 4) {
          r += source.data[i]!; g += source.data[i + 1]!; b += source.data[i + 2]!; count += 1
        }
      }
      const o = (y * width + x) * 4
      out[o] = Math.round(r / count); out[o + 1] = Math.round(g / count); out[o + 2] = Math.round(b / count); out[o + 3] = 255
    }
  }
  return { width, height, data: out }
}
