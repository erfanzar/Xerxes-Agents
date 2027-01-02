// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterAll, beforeAll, expect, test } from 'bun:test'
import { mkdir, mkdtemp, realpath, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { encode as encodePng } from 'fast-png'
import jpeg from 'jpeg-js'

import { screenshotParts } from '../src/context/screenshotSuperseder.js'
import { decodeRgba, imageSize } from '../src/core/imageFit.js'
import { bunPngConverter, imageHeader, viewImage } from '../src/core/imageView.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { permissionDisposition } from '../src/streaming/permissions.js'
import { registerFileTools } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerViewImageTool } from '../src/tools/viewImage.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

type Pixel = readonly [number, number, number]
const RED: Pixel = [255, 0, 0], BLUE: Pixel = [0, 0, 255]
const TINY_GIF = Buffer.from('R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7', 'base64')

function pixels(width: number, height: number, at: (x: number, y: number) => Pixel): Uint8Array {
  const data = new Uint8Array(width * height * 4)
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) data.set([...at(x, y), 255], (y * width + x) * 4)
  return data
}
const png = (width: number, height: number, at: (x: number, y: number) => Pixel = () => RED): Uint8Array =>
  encodePng({ width, height, data: pixels(width, height, at), channels: 4, depth: 8 })

/** A JPEG whose EXIF tag says how a phone held it. */
function orientedJpeg(width: number, height: number, orientation: number, at: (x: number, y: number) => Pixel): Uint8Array {
  const plain = jpeg.encode({ width, height, data: Buffer.from(pixels(width, height, at)) }, 95).data
  const exif = Buffer.from([
    0xff, 0xe1, 0, 34, 0x45, 0x78, 0x69, 0x66, 0, 0, 0x4d, 0x4d, 0, 42, 0, 0, 0, 8,
    0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0,
  ])
  return new Uint8Array(Buffer.concat([plain.subarray(0, 2), exif, plain.subarray(2)]))
}
const isRed = (data: Uint8Array, at: number): boolean => data[at]! > 180 && data[at + 2]! < 80

let base = '', root = ''
const registry = new ToolRegistry()
const view = (inputs: JsonObject, signal?: AbortSignal): Promise<string> => registry.execute(toolCall('ViewImage', inputs), { metadata: {} }, signal)

beforeAll(async () => {
  base = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-view-image-')))
  root = join(base, 'project')
  await mkdir(root)
  for (let i = 1; i <= 6; i += 1) await Bun.write(join(root, `shot-${i}.png`), png(40 + i, 80))
  await Bun.write(join(root, 'wide.png'), png(3000, 300, x => (x < 1500 ? RED : BLUE)))
  await Bun.write(join(root, 'notes.png'), 'this is text, not a picture')
  await Bun.write(join(root, 'cut.png'), png(60, 60, (x, y) => [x * 4, y * 4, 9]).slice(0, 90))
  await Bun.write(join(base, 'secret.png'), png(10, 10))
  await symlink(join(base, 'secret.png'), join(root, 'link.png'))
  const paths = new WorkspacePathResolver(root)
  registerViewImageTool(registry, paths); registerFileTools(registry, paths)
})
afterAll(() => rm(base, { recursive: true, force: true }))

test('six local images reach the model as images from one call', async () => {
  const shot = screenshotParts(await view({ images: [1, 2, 3, 4, 5, 6].map(i => ({ path: `shot-${i}.png` })) }))
  expect(shot?.images).toHaveLength(6)
  expect(shot?.images.map(i => imageSize(Buffer.from(i.data, 'base64'))?.width)).toEqual([41, 42, 43, 44, 45, 46])
  expect(shot?.text).toContain('Image 6: shot-6.png (PNG, 46x80), shown at 46x80')
  expect(shot?.text).not.toContain('base64')
})

test('large images are shrunk, and a crop shows the chosen part at full detail', async () => {
  const small = screenshotParts(await view({ images: [{ path: 'wide.png' }], max_edge: 1000 }))
  expect(imageSize(Buffer.from(small!.images[0]!.data, 'base64'))).toEqual({ width: 1000, height: 100, format: 'jpeg' })
  const crop = screenshotParts(await view({ images: [{ path: 'wide.png', crop: { x: 1600, y: 10, width: 200, height: 50 } }] }))
  const bytes = Buffer.from(crop!.images[0]!.data, 'base64'), out = decodeRgba(bytes, 'jpeg')
  expect([out.width, out.height]).toEqual([200, 50])
  expect(out.data[2]!).toBeGreaterThan(200); expect(out.data[0]!).toBeLessThan(60)
})

test('files outside the workspace, links out of it, and broken or fake images are refused', async () => {
  await expect(view({ images: [{ path: join(base, 'secret.png') }] })).rejects.toThrow('escapes workspace root')
  await expect(view({ images: [{ path: '../secret.png' }] })).rejects.toThrow('escapes workspace root')
  await expect(view({ images: [{ path: 'link.png' }] })).rejects.toThrow('outside workspace root')
  await expect(view({ images: [{ path: 'missing.png' }] })).rejects.toThrow('does not exist')
  await expect(view({ images: [{ path: '.' }] })).rejects.toThrow('not a regular file')
  await expect(view({ images: [{ path: 'notes.png' }] })).rejects.toThrow('not a readable PNG')
  await expect(view({ images: [{ path: 'cut.png' }] })).rejects.toThrow('could not be decoded')
  await expect(view({ images: [{ path: 'shot-1.png', crop: { x: 0, y: 0, width: 999, height: 5 } }] })).rejects.toThrow('inside the 41x80 image')
  await expect(view({ images: [] })).rejects.toThrow()
  await expect(view({ images: Array.from({ length: 9 }, () => ({ path: 'shot-1.png' })) })).rejects.toThrow()
  await expect(view({ images: [{ path: 'shot-1.png' }] }, AbortSignal.abort())).rejects.toThrow('cancelled')
})

test('an image that would need too much memory is refused from its header alone', async () => {
  const huge = png(4, 4)
  new DataView(huge.buffer, huge.byteOffset).setUint32(16, 50_000); new DataView(huge.buffer, huge.byteOffset).setUint32(20, 50_000)
  await expect(viewImage(huge)).rejects.toThrow('megapixel limit')
})

test('sideways phone photos are turned upright for every orientation', async () => {
  // The stored corner that ends up top left once the photo is upright.
  const corners: Record<number, readonly [number, number]> = { 2: [1, 0], 3: [1, 1], 4: [0, 1], 5: [0, 0], 6: [0, 1], 7: [1, 1], 8: [1, 0] }
  for (const [key, [cx, cy]] of Object.entries(corners)) {
    const orientation = Number(key)
    const bytes = orientedJpeg(64, 32, orientation, (x, y) => (Math.floor(x / 32) === cx && Math.floor(y / 16) === cy ? RED : BLUE))
    const result = await viewImage(bytes), out = decodeRgba(Buffer.from(result.image.data, 'base64'), 'jpeg')
    expect([out.width, out.height], key).toEqual(orientation >= 5 ? [32, 64] : [64, 32])
    expect(isRed(out.data, (4 * out.width + 4) * 4), key).toBe(true)
    expect(isRed(out.data, ((out.height - 4) * out.width + out.width - 4) * 4), key).toBe(false)
  }
})

test('GIF and WebP pass through, and need a decoder only to be changed', async () => {
  expect((await viewImage(TINY_GIF, { toPng: null })).image).toEqual({ mediaType: 'image/gif', data: TINY_GIF.toString('base64') })
  const lossless = Buffer.alloc(30)
  lossless.write('RIFF', 0); lossless.write('WEBPVP8L', 8); lossless[20] = 0x2f; lossless.writeUInt32LE((2999) | (1999 << 14), 21)
  expect(imageHeader(lossless)).toEqual({ width: 3000, height: 2000, format: 'webp' })
  await expect(viewImage(lossless, { toPng: null })).rejects.toThrow('Convert it to PNG first')
  const converted = await viewImage(lossless, { toPng: async () => png(3000, 2000) })
  expect(converted.width).toBeLessThanOrEqual(1568); expect(converted.image.mediaType).toBe('image/jpeg')
  await expect(viewImage(TINY_GIF, { toPng: async () => { throw new Error('bad frame') } })).rejects.toThrow('could not be decoded: bad frame')
  expect(bunPngConverter({})).toBeNull()
})

test('viewing is read-only, allowed in plan mode, and still respects private paths', () => {
  const call = toolCall('ViewImage', { images: [{ path: 'shot-1.png' }, { path: 'private/id.png' }] })
  expect(registry.capabilities('ViewImage')).toMatchObject({ readOnly: true, destructive: false, openWorld: false, concurrencySafe: true })
  expect(permissionDisposition(call, 'plan')).toBe('allow'); expect(permissionDisposition(call, 'manual')).toBe('prompt')
  const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['private/**'] } }, {}), root)
  expect(boundary.toolDisposition(call, { trust: 'cloud' })).toBe('deny')
  expect(boundary.toolDisposition(toolCall('ViewImage', { images: [{ path: 'shot-1.png' }] }), { trust: 'cloud' })).toBeUndefined()
})

test('ReadFile points to ViewImage instead of leaving the agent stuck', async () => {
  await expect(registry.execute(toolCall('ReadFile', { file_path: 'shot-1.png' }), { metadata: {} })).rejects.toThrow('look at it with ViewImage')
})
