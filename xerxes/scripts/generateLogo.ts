// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Makes every logo picture in `assets/` from `assets/logo-source.png` (the Simurgh on plain white). */

import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { decode, encode } from 'fast-png'

import { REPO_ROOT } from './buildCommon.js'

/** Colours are premultiplied 0..1, so pictures can be scaled and laid over each other without dark edges. */
interface Picture { readonly width: number; readonly height: number; readonly data: Float32Array }

const PAPER = 228
/** A white area smaller than this is a highlight on a feather, not a gap between feathers. */
const SMALLEST_GAP = 60

/** Clears the white paper, and unmixes it from the ink along every edge. */
function cutOut(width: number, height: number, channels: number, source: Uint8Array): Picture {
  const tone = (i: number): number => source[i * channels + 1] ?? 255
  const paper = new Uint8Array(width * height), seen = new Uint8Array(width * height)
  for (let start = 0; start < seen.length; start += 1) {
    if (seen[start] || tone(start) <= PAPER) continue
    const area = [start]
    seen[start] = 1
    for (let n = 0; n < area.length; n += 1) {
      const i = area[n] ?? 0, x = i % width
      for (const next of [x > 0 ? i - 1 : -1, x < width - 1 ? i + 1 : -1, i - width, i + width]) {
        if (next < 0 || next >= seen.length || seen[next] || tone(next) <= PAPER) continue
        seen[next] = 1
        area.push(next)
      }
    }
    if (area.length >= SMALLEST_GAP) for (const i of area) paper[i] = 1
  }
  const data = new Float32Array(width * height * 4)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x
      let edge = false, ink = i
      for (let yy = Math.max(0, y - 2); yy <= Math.min(height - 1, y + 2); yy += 1) {
        for (let xx = Math.max(0, x - 2); xx <= Math.min(width - 1, x + 2); xx += 1) {
          const j = yy * width + xx
          if (paper[j]) edge = true
          if (tone(j) < tone(ink)) ink = j
        }
      }
      let alpha = 1
      if (edge) {
        alpha = tone(ink) > 200 ? 0 : Math.min(1, Math.max(0, (250 - tone(i)) / (250 - tone(ink))))
        if (paper[i] && alpha < 0.08) alpha = 0
      }
      const from = edge ? ink : i
      for (let c = 0; c < 3; c += 1) data[i * 4 + c] = ((source[from * channels + c] ?? 0) / 255) * alpha
      data[i * 4 + 3] = alpha
    }
  }
  return { width, height, data }
}

/** The smallest square around the drawing, with the drawing in its middle. */
function trimToSquare(picture: Picture): Picture {
  const { width, height, data } = picture
  let left = width, right = 0, top = height, bottom = 0
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if ((data[(y * width + x) * 4 + 3] ?? 0) < 0.3) continue
      left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y)
    }
  }
  const size = Math.max(right - left, bottom - top) + 9
  const x0 = Math.round((left + right - size) / 2), y0 = Math.round((top + bottom - size) / 2)
  const out = new Float32Array(size * size * 4)
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const sx = x + x0, sy = y + y0
      if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue
      for (let c = 0; c < 4; c += 1) out[(y * size + x) * 4 + c] = data[(sy * width + sx) * 4 + c] ?? 0
    }
  }
  return { width: size, height: size, data: out }
}

/** Shrinks by averaging the exact area under each new pixel. */
function shrink(picture: Picture, size: number): Picture {
  const { width, height, data } = picture
  const out = new Float32Array(size * size * 4), sx = width / size, sy = height / size
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      let total = 0
      const sum = [0, 0, 0, 0]
      for (let yy = Math.floor(y * sy); yy < Math.min(height, (y + 1) * sy); yy += 1) {
        const tall = Math.min(yy + 1, (y + 1) * sy) - Math.max(yy, y * sy)
        for (let xx = Math.floor(x * sx); xx < Math.min(width, (x + 1) * sx); xx += 1) {
          const share = tall * (Math.min(xx + 1, (x + 1) * sx) - Math.max(xx, x * sx))
          total += share
          for (let c = 0; c < 4; c += 1) sum[c] = (sum[c] ?? 0) + (data[(yy * width + xx) * 4 + c] ?? 0) * share
        }
      }
      for (let c = 0; c < 4; c += 1) out[(y * size + x) * 4 + c] = (sum[c] ?? 0) / total
    }
  }
  return { width: size, height: size, data: out }
}

/** The bird on a white tile. `inset` is the clear edge around the tile; `round` gives it the Mac's soft corners. */
function tile(bird: Picture, size: number, { inset, round, fill }: { readonly inset: number; readonly round: boolean; readonly fill: number }): Picture {
  const out = new Float32Array(size * size * 4), side = size - inset * 2, half = side / 2, middle = size / 2, radius = side * 0.225
  // How much of the pixel at (x, y) the tile covers; `soft` blurs its edge for the shadow.
  const cover = (x: number, y: number, soft: number): number => {
    if (!round) return 1
    const dx = Math.abs(x + 0.5 - middle) - (half - radius), dy = Math.abs(y + 0.5 - middle) - (half - radius)
    const past = dx > 0 && dy > 0 ? (dx ** 2.4 + dy ** 2.4) ** (1 / 2.4) : Math.max(dx, dy)
    return Math.min(1, Math.max(0, 0.5 - (past - radius) / soft))
  }
  const drawn = Math.round(side * fill), art = shrink(bird, drawn), at = Math.round((size - drawn) / 2)
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const i = (y * size + x) * 4, face = cover(x, y, 1)
      const shade = inset > 0 ? cover(x, y - inset * 0.1, inset * 0.55) ** 2 * 0.3 * (1 - face) : 0
      const down = (y - inset) / side, ax = x - at, ay = y - at
      const j = ax >= 0 && ay >= 0 && ax < drawn && ay < drawn ? (ay * drawn + ax) * 4 : -1
      const over = j < 0 ? 0 : art.data[j + 3] ?? 0
      // White, cooling very slightly towards the foot.
      const white = [1 - 0.035 * down, 1 - 0.05 * down, 1 - 0.015 * down]
      for (let c = 0; c < 3; c += 1) out[i + c] = face * ((j < 0 ? 0 : art.data[j + c] ?? 0) + (white[c] ?? 1) * (1 - over))
      out[i + 3] = face + shade
    }
  }
  return { width: size, height: size, data: out }
}

function toPng({ width, height, data }: Picture, opaque = false): Uint8Array {
  const channels = opaque ? 3 : 4, out = new Uint8Array(width * height * channels)
  for (let i = 0; i < width * height; i += 1) {
    const alpha = data[i * 4 + 3] ?? 0
    for (let c = 0; c < 3; c += 1) out[i * channels + c] = alpha === 0 ? 0 : Math.round(Math.min(1, (data[i * 4 + c] ?? 0) / alpha) * 255)
    if (!opaque) out[i * 4 + 3] = Math.round(alpha * 255)
  }
  return encode({ width, height, channels, depth: 8, data: out })
}

export async function generateLogo(assets: string): Promise<void> {
  const source = decode(new Uint8Array(await readFile(join(assets, 'logo-source.png'))))
  if (source.depth !== 8 || source.channels < 3) throw new Error('assets/logo-source.png must be an 8-bit colour picture')
  const bird = trimToSquare(cutOut(source.width, source.height, source.channels, source.data as Uint8Array))
  await Promise.all([
    // The Mac app icon: Apple's 1024 grid, with an 824 tile and room for its shadow.
    writeFile(join(assets, 'logo.png'), toPng(tile(bird, 1024, { inset: 100, round: true, fill: 0.86 }))),
    // Phones cut their own corners, so this one is a full square with no clear parts.
    writeFile(join(assets, 'logo-512.png'), toPng(tile(bird, 512, { inset: 0, round: false, fill: 0.82 }), true)),
    // VS Code shows its icon on both light and dark, with no room around it.
    writeFile(join(assets, 'logo-tile-128.png'), toPng(tile(bird, 128, { inset: 0, round: true, fill: 0.88 }))),
    // Inside the app and on the web page: the bird alone.
    writeFile(join(assets, 'logo-128.png'), toPng(shrink(bird, 128))),
  ])
}

if (import.meta.main) await generateLogo(join(REPO_ROOT, 'assets'))
