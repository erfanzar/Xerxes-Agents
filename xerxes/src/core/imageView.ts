// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from './parse.js'
import { boxScaled, decodeRgba, encodeJpeg, fittedImageSize, imageSize, MAX_IMAGE_EDGE, type ImageData64, type Rgba } from './imageFit.js'

export const DEFAULT_VIEW_EDGE = 1568
/** Keeps a call with several images well inside provider request limits. */
export const MAX_VIEW_BYTES = 1_500_000
/** Checked from the header, before any pixel is decoded. */
export const MAX_VIEW_PIXELS = 64_000_000

export type ImageFormat = 'png' | 'jpeg' | 'gif' | 'webp'
export interface ImageCrop { readonly x: number; readonly y: number; readonly width: number; readonly height: number }
export interface ImageView {
  readonly image: ImageData64
  readonly format: ImageFormat
  readonly width: number; readonly height: number
  /** Size of the upright source image, which crop coordinates refer to. */
  readonly sourceWidth: number; readonly sourceHeight: number
}
/** Turns a GIF or WebP into PNG bytes. */
export type PngConverter = (bytes: Uint8Array) => Promise<Uint8Array>
export interface ImageViewOptions {
  readonly crop?: ImageCrop
  readonly maxEdge?: number
  /** null means this host cannot decode GIF or WebP. */
  readonly toPng?: PngConverter | null
}

interface BunImageHandle { png(): { bytes(): Promise<Uint8Array> } }

/** Bun gained an image decoder after the oldest version Xerxes supports, so look it up at run time. */
export function bunPngConverter(host: object = Bun): PngConverter | null {
  const decoder: unknown = Reflect.get(host, 'Image')
  if (typeof decoder !== 'function') return null
  return bytes => (Reflect.construct(decoder, [bytes]) as BunImageHandle).png().bytes()
}

/** Prepare one image for a model: upright, cropped, and no larger than the limits. Throws on anything that is not a readable image. */
export async function viewImage(bytes: Uint8Array, options: ImageViewOptions = {}): Promise<ImageView> {
  const header = imageHeader(bytes)
  if (!header) throw new Error('is not a readable PNG, JPEG, WebP or GIF image')
  const { format } = header
  if (header.width * header.height > MAX_VIEW_PIXELS) {
    throw new Error(`is ${header.width}x${header.height}, over the ${MAX_VIEW_PIXELS / 1_000_000} megapixel limit`)
  }
  const orientation = format === 'jpeg' ? jpegOrientation(bytes) : 1
  const sideways = orientation >= 5
  const sourceWidth = sideways ? header.height : header.width, sourceHeight = sideways ? header.width : header.height
  const crop = options.crop ?? { x: 0, y: 0, width: sourceWidth, height: sourceHeight }
  checkCrop(crop, sourceWidth, sourceHeight)
  const ratio = Math.min(1, (options.maxEdge ?? DEFAULT_VIEW_EDGE) / Math.max(crop.width, crop.height))
  const [width, height] = fittedImageSize(Math.max(1, Math.round(crop.width * ratio)), Math.max(1, Math.round(crop.height * ratio)))
  const unchanged = orientation === 1 && width === sourceWidth && height === sourceHeight && bytes.length <= MAX_VIEW_BYTES

  const source = await decode(bytes, format, options.toPng === undefined ? bunPngConverter() : options.toPng, unchanged)
  const view = { format, width, height, sourceWidth, sourceHeight }
  if (unchanged || !source) return { ...view, image: { mediaType: `image/${format}`, data: Buffer.from(bytes).toString('base64') } }
  const region = cropped(source, crop, orientation)
  return { ...view, image: encodeJpeg(width === region.width && height === region.height ? region : boxScaled(region, width, height), MAX_VIEW_BYTES) }
}

/** Decoding also proves the file is intact: a broken image kept in the conversation would fail every later request. */
async function decode(bytes: Uint8Array, format: ImageFormat, toPng: PngConverter | null, unchanged: boolean): Promise<Rgba | undefined> {
  if ((format === 'gif' || format === 'webp') && !toPng) {
    if (unchanged) return undefined
    throw new Error(`is a ${format.toUpperCase()} that needs cropping or shrinking, which this Bun version cannot do. Convert it to PNG first`)
  }
  try {
    if (format === 'png' || format === 'jpeg') return decodeRgba(bytes, format)
    return toPng ? decodeRgba(await toPng(bytes), 'png') : undefined
  } catch (error) { throw new Error(`could not be decoded: ${errorMessage(error).slice(0, 200)}`) }
}

function checkCrop(crop: ImageCrop, width: number, height: number): void {
  const whole = [crop.x, crop.y, crop.width, crop.height].every(Number.isSafeInteger)
  if (!whole || crop.x < 0 || crop.y < 0 || crop.width < 1 || crop.height < 1 || crop.x + crop.width > width || crop.y + crop.height > height) {
    throw new Error(`crop must be whole pixels inside the ${width}x${height} image`)
  }
}

function cropped(source: Rgba, crop: ImageCrop, orientation: number): Rgba {
  if (orientation === 1 && crop.width === source.width && crop.height === source.height) return source
  const { width: W, height: H } = source, out = new Uint8Array(crop.width * crop.height * 4)
  for (let row = 0; row < crop.height; row += 1) {
    const y = crop.y + row, at = row * crop.width * 4
    if (orientation === 1) {
      const from = (y * W + crop.x) * 4
      out.set(source.data.subarray(from, from + crop.width * 4), at)
      continue
    }
    for (let col = 0; col < crop.width; col += 1) {
      const x = crop.x + col
      const sx = orientation >= 5 ? (orientation >= 7 ? W - 1 - y : y) : orientation === 4 ? x : W - 1 - x
      const sy = orientation >= 5 ? (orientation === 6 || orientation === 7 ? H - 1 - x : x) : orientation === 2 ? y : H - 1 - y
      const from = (sy * W + sx) * 4
      out.set(source.data.subarray(from, from + 4), at + col * 4)
    }
  }
  return { width: crop.width, height: crop.height, data: out }
}

export function imageHeader(bytes: Uint8Array): { readonly width: number; readonly height: number; readonly format: ImageFormat } | undefined {
  const known = imageSize(bytes)
  if (known) return known
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const ascii = (from: number, to: number): string => String.fromCharCode(...bytes.subarray(from, to))
  const sized = (format: ImageFormat, width: number, height: number) => width > 0 && height > 0 ? { width, height, format } : undefined
  if (bytes.length >= 10 && /^GIF8[79]a$/.test(ascii(0, 6))) return sized('gif', view.getUint16(6, true), view.getUint16(8, true))
  if (bytes.length < 30 || ascii(0, 4) !== 'RIFF' || ascii(8, 12) !== 'WEBP') return undefined
  const u24 = (at: number): number => view.getUint16(at, true) | (bytes[at + 2]! << 16)
  switch (ascii(12, 16)) {
    case 'VP8X': return sized('webp', u24(24) + 1, u24(27) + 1)
    case 'VP8L': { const bits = view.getUint32(21, true); return sized('webp', (bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1) }
    case 'VP8 ': return sized('webp', view.getUint16(26, true) & 0x3fff, view.getUint16(28, true) & 0x3fff)
    default: return undefined
  }
}

/** EXIF orientation 1 to 8. Phone photos are often stored sideways and rely on this tag, which re-encoding drops. */
export function jpegOrientation(bytes: Uint8Array): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  for (let at = 2; at + 4 <= bytes.length && bytes[at] === 0xff;) {
    const marker = bytes[at + 1]!, length = view.getUint16(at + 2)
    if (marker === 0xda || length < 2) break
    const end = Math.min(at + 2 + length, bytes.length), tiff = at + 10
    if (marker === 0xe1 && tiff + 8 <= end && view.getUint32(at + 4) === 0x45786966) {
      const little = view.getUint16(tiff) === 0x4949, ifd = tiff + view.getUint32(tiff + 4, little)
      if (ifd + 2 > end) break
      for (let i = 0, count = view.getUint16(ifd, little); i < count; i += 1) {
        const entry = ifd + 2 + i * 12
        if (entry + 12 > end) break
        if (view.getUint16(entry, little) !== 0x0112) continue
        const value = view.getUint16(entry + 8, little)
        return value >= 1 && value <= 8 ? value : 1
      }
      break
    }
    at += 2 + length
  }
  return 1
}

export const MAX_VIEW_EDGE = MAX_IMAGE_EDGE
