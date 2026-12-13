// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Native browser-pure QR encoder (byte mode, level M, versions 1-10, SVG & terminal renderers). */

const SPECS: readonly (readonly [number, ...readonly (readonly [number, number])[]])[] = [
  [10, [1, 16]], [16, [1, 28]], [26, [1, 44]], [18, [2, 32]], [24, [2, 43]],
  [16, [4, 27]], [18, [4, 31]], [22, [2, 38], [2, 39]], [22, [3, 36], [2, 37]], [26, [4, 43], [1, 44]],
]
const ALIGNMENT: readonly (readonly number[])[] = [
  [], [6, 18], [6, 22], [6, 26], [6, 30], [6, 34], [6, 22, 38], [6, 24, 42], [6, 26, 46], [6, 28, 50],
]
const MASKS: readonly ((r: number, c: number) => boolean)[] = [
  (r, c) => (r + c) % 2 === 0, r => r % 2 === 0, (_, c) => c % 3 === 0, (r, c) => (r + c) % 3 === 0,
  (r, c) => (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0, (r, c) => ((r * c) % 2) + ((r * c) % 3) === 0,
  (r, c) => (((r * c) % 2) + ((r * c) % 3)) % 2 === 0, (r, c) => (((r + c) % 2) + ((r * c) % 3)) % 2 === 0,
]

export const QR_MAX_VERSION = 10
export const QR_MAX_BYTES = 213

export interface QrVersionInfo {
  readonly version: number; readonly size: number; readonly ecCodewordsPerBlock: number
  readonly blocks: readonly number[]; readonly dataCodewords: number; readonly totalCodewords: number
}
export interface QrCode {
  readonly version: number; readonly size: number; readonly mask: number
  readonly modules: readonly (readonly boolean[])[]; readonly isFunction: readonly (readonly boolean[])[]
}

export function qrVersionInfo(version: number): QrVersionInfo {
  const spec = Number.isInteger(version) ? SPECS[version - 1] : undefined
  if (!spec) throw new RangeError(`QR version ${version} is not supported`)
  const [ecCodewordsPerBlock, ...groups] = spec
  const blocks: number[] = []
  for (const [count, length] of groups) for (let i = 0; i < count; i += 1) blocks.push(length)
  const dataCodewords = blocks.reduce((s, n) => s + n, 0)
  return { version, size: 17 + 4 * version, ecCodewordsPerBlock, blocks, dataCodewords, totalCodewords: dataCodewords + ecCodewordsPerBlock * blocks.length }
}

export function rawDataModules(version: number): number {
  let result = (16 * version + 128) * version + 64
  if (version >= 2) {
    const a = Math.floor(version / 7) + 2
    result -= (25 * a - 10) * a - 55 + (version >= 7 ? 36 : 0)
  }
  return result
}

const bit = (v: number, i: number): boolean => ((v >>> i) & 1) !== 0
const bch = (data: number, bits: number, poly: number): number => {
  let rem = data
  for (let i = 0; i < bits; i += 1) rem = (rem << 1) ^ ((rem >>> (bits - 1)) * poly)
  return (data << bits) | rem
}

function gfMul(x: number, y: number): number {
  let z = 0
  for (let i = 7; i >= 0; i -= 1) z = ((z << 1) ^ ((z >>> 7) * 0x11d)) ^ (((y >>> i) & 1) * x)
  return z
}

function rsDivisor(deg: number): number[] {
  const res = new Array<number>(deg).fill(0)
  res[deg - 1] = 1
  for (let i = 0, root = 1; i < deg; i += 1, root = gfMul(root, 0x02)) {
    for (let j = 0; j < deg; j += 1) res[j] = gfMul(res[j] ?? 0, root) ^ (j + 1 < deg ? (res[j + 1] ?? 0) : 0)
  }
  return res
}

function rsRemainder(data: readonly number[], div: readonly number[]): number[] {
  const res = new Array<number>(div.length).fill(0)
  for (const byte of data) {
    const f = byte ^ (res.shift() ?? 0)
    res.push(0)
    for (let i = 0; i < div.length; i += 1) res[i] = (res[i] ?? 0) ^ gfMul(div[i] ?? 0, f)
  }
  return res
}

function buildCodewords(bytes: Uint8Array, version: number): number[] {
  const info = qrVersionInfo(version), bits: number[] = []
  const push = (v: number, len: number): void => { for (let i = len - 1; i >= 0; i -= 1) bits.push((v >>> i) & 1) }
  push(0b0100, 4); push(bytes.length, version <= 9 ? 8 : 16)
  for (const b of bytes) push(b, 8)
  const cap = info.dataCodewords * 8
  push(0, Math.min(4, cap - bits.length))
  while (bits.length % 8 !== 0) bits.push(0)
  for (let pad = 0xec; bits.length < cap; pad ^= 0xfd) push(pad, 8)
  const data: number[] = []
  for (let i = 0; i < bits.length; i += 8) {
    let v = 0
    for (let j = 0; j < 8; j += 1) v = (v << 1) | (bits[i + j] ?? 0)
    data.push(v)
  }
  const div = rsDivisor(info.ecCodewordsPerBlock), dBlocks: number[][] = [], eBlocks: number[][] = []
  for (let off = 0, i = 0; i < info.blocks.length; i += 1) {
    const block = data.slice(off, (off += info.blocks[i] ?? 0))
    dBlocks.push(block); eBlocks.push(rsRemainder(block, div))
  }
  const out: number[] = []
  for (let i = 0, max = Math.max(...info.blocks); i < max; i += 1) for (const b of dBlocks) if (i < b.length) out.push(b[i] ?? 0)
  for (let i = 0; i < info.ecCodewordsPerBlock; i += 1) for (const b of eBlocks) out.push(b[i] ?? 0)
  return out
}

function penaltyScore(modules: readonly (readonly boolean[])[], size: number): number {
  let score = 0, dark = 0
  const scan = (get: (i: number) => boolean): void => {
    let prev = get(0), run = 1, win = prev ? 1 : 0
    for (let i = 1; i < size; i += 1) {
      const cur = get(i)
      if (cur === prev) run += 1; else { if (run >= 5) score += run - 2; prev = cur; run = 1 }
      win = ((win << 1) | (cur ? 1 : 0)) & 0x7ff
      if (i >= 10 && (win === 0x5d0 || win === 0x05d)) score += 40
    }
    if (run >= 5) score += run - 2
  }
  for (let i = 0; i < size; i += 1) { const row = modules[i]; scan(x => row?.[x] === true); scan(y => modules[y]?.[i] === true) }
  for (let y = 0; y < size; y += 1) {
    const row = modules[y], next = modules[y + 1]
    for (let x = 0; x < size; x += 1) {
      const v = row?.[x] === true
      if (v) dark += 1
      if (y < size - 1 && x < size - 1 && v === (row?.[x + 1] === true) && v === (next?.[x] === true) && v === (next?.[x + 1] === true)) score += 3
    }
  }
  const total = size * size
  return score + Math.max(0, Math.ceil(Math.abs(dark * 20 - total * 10) / total) - 1) * 10
}

export function encodeQr(text: string): QrCode {
  const bytes = new TextEncoder().encode(text)
  let version = 0
  for (let v = 1; v <= QR_MAX_VERSION; v += 1) if (4 + (v <= 9 ? 8 : 16) + bytes.length * 8 <= qrVersionInfo(v).dataCodewords * 8) { version = v; break }
  if (version === 0) throw new RangeError(`QR payload of ${bytes.length} bytes exceeds the ${QR_MAX_BYTES} byte capacity`)
  const codewords = buildCodewords(bytes, version), size = 17 + 4 * version
  const grid = (): boolean[][] => Array.from({ length: size }, () => new Array<boolean>(size).fill(false))
  const modules = grid(), isFunction = grid()
  const setFn = (x: number, y: number, d: boolean): void => {
    const row = modules[y], marks = isFunction[y]
    if (row && marks && x >= 0 && x < size) { row[x] = d; marks[x] = true }
  }
  const drawBox = (cx: number, cy: number, r: number, darkAt: (d: number) => boolean): void => {
    for (let dy = -r; dy <= r; dy += 1) for (let dx = -r; dx <= r; dx += 1) setFn(cx + dx, cy + dy, darkAt(Math.max(Math.abs(dx), Math.abs(dy))))
  }
  for (let i = 0; i < size; i += 1) { setFn(6, i, i % 2 === 0); setFn(i, 6, i % 2 === 0) }
  for (const [cx, cy] of [[3, 3], [size - 4, 3], [3, size - 4]] as const) drawBox(cx, cy, 4, d => d !== 2 && d !== 4)
  const pos = ALIGNMENT[version - 1] ?? []
  pos.forEach((cy, i) => pos.forEach((cx, j) => {
    if ((i === 0 && (j === 0 || j === pos.length - 1)) || (i === pos.length - 1 && j === 0)) return
    drawBox(cx, cy, 2, d => d !== 1)
  }))
  const drawFormat = (mask: number): void => {
    const bits = bch(mask, 10, 0x537) ^ 0x5412
    for (let i = 0; i <= 5; i += 1) setFn(8, i, bit(bits, i))
    setFn(8, 7, bit(bits, 6)); setFn(8, 8, bit(bits, 7)); setFn(7, 8, bit(bits, 8))
    for (let i = 9; i < 15; i += 1) setFn(14 - i, 8, bit(bits, i))
    for (let i = 0; i < 8; i += 1) setFn(size - 1 - i, 8, bit(bits, i))
    for (let i = 8; i < 15; i += 1) setFn(8, size - 15 + i, bit(bits, i))
    setFn(8, size - 8, true)
  }
  drawFormat(0)
  if (version >= 7) {
    const bits = bch(version, 12, 0x1f25)
    for (let i = 0; i < 18; i += 1) { const a = size - 11 + (i % 3), b = Math.floor(i / 3); setFn(a, b, bit(bits, i)); setFn(b, a, bit(bits, i)) }
  }
  for (let idx = 0, right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5
    for (let v = 0; v < size; v += 1) {
      const y = ((right + 1) & 2) === 0 ? size - 1 - v : v
      for (let j = 0; j < 2; j += 1) {
        const x = right - j
        if (!isFunction[y]?.[x] && idx < codewords.length * 8) { const row = modules[y]; if (row) row[x] = bit(codewords[idx >>> 3] ?? 0, 7 - (idx & 7)); idx += 1 }
      }
    }
  }
  const applyMask = (mask: number): void => {
    const fn = MASKS[mask] ?? MASKS[7]!
    for (let y = 0; y < size; y += 1) {
      const row = modules[y], fns = isFunction[y]
      if (row && fns) for (let x = 0; x < size; x += 1) if (!fns[x] && fn(y, x)) row[x] = !row[x]
    }
  }
  let bestMask = 0, bestScore = Number.POSITIVE_INFINITY
  for (let mask = 0; mask < 8; mask += 1) {
    applyMask(mask); drawFormat(mask)
    const score = penaltyScore(modules, size)
    if (score < bestScore) { bestScore = score; bestMask = mask }
    applyMask(mask)
  }
  applyMask(bestMask); drawFormat(bestMask)
  return { version, size, mask: bestMask, modules, isFunction }
}

export function qrToSvg(qr: QrCode, options: { readonly quiet?: number; readonly dark?: string; readonly light?: string } = {}): string {
  const q = options.quiet ?? 4, dark = options.dark ?? '#000000', light = options.light ?? '#ffffff', dim = qr.size + q * 2
  const parts: string[] = []
  for (let y = 0; y < qr.size; y += 1) {
    for (let x = 0; x < qr.size; ) {
      if (qr.modules[y]?.[x] !== true) { x += 1; continue }
      let end = x
      while (end < qr.size && qr.modules[y]?.[end] === true) end += 1
      parts.push(`M${x + q} ${y + q}h${end - x}v1h-${end - x}z`); x = end
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${dim} ${dim}" shape-rendering="crispEdges"><rect width="${dim}" height="${dim}" fill="${light}"/><path d="${parts.join('')}" fill="${dark}"/></svg>`
}

export function qrToTerminal(qr: QrCode, quiet = 2): string {
  const dark = (x: number, y: number): boolean => qr.modules[y]?.[x] === true
  const lines: string[] = []
  for (let y = -quiet; y < qr.size + quiet; y += 2) {
    let line = ''
    for (let x = -quiet; x < qr.size + quiet; x += 1) line += dark(x, y) ? (dark(x, y + 1) ? ' ' : '\u2584') : dark(x, y + 1) ? '\u2580' : '\u2588'
    lines.push(line)
  }
  return lines.join('\n')
}

export function tryRenderQr(text: string): { readonly qrSvg: string | null; readonly qrTerminal: string | null } {
  try { const qr = encodeQr(text); return { qrSvg: qrToSvg(qr), qrTerminal: qrToTerminal(qr) } }
  catch (error) { if (error instanceof RangeError) return { qrSvg: null, qrTerminal: null }; throw error }
}
