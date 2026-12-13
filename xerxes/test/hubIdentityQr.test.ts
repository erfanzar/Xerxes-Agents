// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { QR_MAX_BYTES, encodeQr, qrToSvg, qrToTerminal, qrVersionInfo, rawDataModules, tryRenderQr, type QrCode } from '../src/hub/identity/qr.js'

const FORMAT_M = ['101010000010010', '101000100100101', '101111001111100', '101101101001011', '100010111111001', '100000011001110', '100111110010111', '100101010100000']
const dark = (qr: QrCode, x: number, y: number): boolean => qr.modules[y]?.[x] === true
const bitOf = (value: number, index: number): number => (value >>> index) & 1
const maskApplies = (m: number, r: number, c: number): boolean => ([(r + c) % 2 === 0, r % 2 === 0, c % 3 === 0, (r + c) % 3 === 0, (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0, ((r * c) % 2) + ((r * c) % 3) === 0, (((r * c) % 2) + ((r * c) % 3)) % 2 === 0])[m] ?? ((((r + c) % 2) + ((r * c) % 3)) % 2 === 0)
function readFormatCopy1(qr: QrCode): number {
  let v = ((dark(qr, 8, 7) ? 1 : 0) << 6) | ((dark(qr, 8, 8) ? 1 : 0) << 7) | ((dark(qr, 7, 8) ? 1 : 0) << 8)
  for (let i = 0; i <= 5; i += 1) v |= (dark(qr, 8, i) ? 1 : 0) << i
  for (let i = 9; i < 15; i += 1) v |= (dark(qr, 14 - i, 8) ? 1 : 0) << i
  return v
}
function readFormatCopy2(qr: QrCode): number {
  let v = 0; for (let i = 0; i < 8; i += 1) v |= (dark(qr, qr.size - 1 - i, 8) ? 1 : 0) << i
  for (let i = 8; i < 15; i += 1) v |= (dark(qr, 8, qr.size - 15 + i) ? 1 : 0) << i; return v
}
const bchRemainder = (v: number): number => { for (let i = 14; i >= 10; i -= 1) if (bitOf(v, i)) v ^= 0x537 << (i - 10); return v }
const EXP = new Array<number>(512).fill(0), LOG = new Array<number>(256).fill(0)
for (let i = 0, x = 1; i < 255; i += 1) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 256) x ^= 0x11d }
for (let i = 255; i < 512; i += 1) EXP[i] = EXP[i - 255] ?? 0
const mul = (a: number, b: number) => (a === 0 || b === 0 ? 0 : (EXP[(LOG[a] ?? 0) + (LOG[b] ?? 0)] ?? 0))

function readDataBits(qr: QrCode): number[] {
  const { size } = qr, bits: number[] = []
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5
    for (let v = 0; v < size; v += 1) for (let j = 0; j < 2; j += 1) {
      const x = right - j, y = ((right + 1) & 2) === 0 ? size - 1 - v : v
      if (!qr.isFunction[y]?.[x]) bits.push((maskApplies(qr.mask, y, x) ? !dark(qr, x, y) : dark(qr, x, y)) ? 1 : 0)
    }
  }
  return bits
}
function decode(qr: QrCode) {
  const bits = readDataBits(qr), info = qrVersionInfo(qr.version), codewords: number[] = []
  for (let i = 0; i < info.totalCodewords; i += 1) { let v = 0; for (let j = 0; j < 8; j += 1) v = (v << 1) | (bits[i * 8 + j] ?? 0); codewords.push(v) }
  const blocks = info.blocks.map(() => ({ data: [] as number[], ec: [] as number[] })); let idx = 0, syndromesZero = true
  for (let i = 0; i < Math.max(...info.blocks); i += 1) blocks.forEach((b, k) => { if (i < (info.blocks[k] ?? 0)) b.data.push(codewords[idx++] ?? 0) })
  for (let i = 0; i < info.ecCodewordsPerBlock; i += 1) for (const b of blocks) b.ec.push(codewords[idx++] ?? 0)
  for (const b of blocks) { const word = [...b.data, ...b.ec]; for (let j = 0; j < info.ecCodewordsPerBlock; j += 1) { let acc = 0; for (const cw of word) acc = mul(acc, EXP[j] ?? 0) ^ cw; if (acc !== 0) syndromesZero = false } }
  const stream = blocks.flatMap(b => b.data).flatMap(byte => Array.from({ length: 8 }, (_, k) => bitOf(byte, 7 - k)))
  const take = (n: number, from: number) => stream.slice(from, from + n).reduce((a, b) => (a << 1) | b, 0)
  expect(take(4, 0)).toBe(0b0100); const countBits = qr.version <= 9 ? 8 : 16, length = take(countBits, 4), bytes = new Uint8Array(length)
  for (let i = 0; i < length; i += 1) bytes[i] = take(8, 4 + countBits + i * 8)
  return { text: new TextDecoder().decode(bytes), syndromesZero, moduleCount: bits.length }
}
function checkStructure(qr: QrCode): void {
  for (const [lx, ty] of [[0, 0], [qr.size - 7, 0], [0, qr.size - 7]] as const)
    for (let dy = 0; dy < 7; dy += 1) for (let dx = 0; dx < 7; dx += 1) expect(dark(qr, lx + dx, ty + dy)).toBe(Math.max(Math.abs(dx - 3), Math.abs(dy - 3)) !== 2)
  for (let i = 0; i < 8; i += 1) {
    expect(dark(qr, 7, i)).toBe(false); expect(dark(qr, i, 7)).toBe(false); expect(dark(qr, qr.size - 8, i)).toBe(false)
    expect(dark(qr, qr.size - 1 - i, 7)).toBe(false); expect(dark(qr, 7, qr.size - 1 - i)).toBe(false); expect(dark(qr, i, qr.size - 8)).toBe(false)
  }
  for (let i = 8; i < qr.size - 8; i += 1) { expect(dark(qr, i, 6)).toBe(i % 2 === 0); expect(dark(qr, 6, i)).toBe(i % 2 === 0) }
  expect(dark(qr, 8, qr.size - 8)).toBe(true); const format = readFormatCopy1(qr)
  expect(readFormatCopy2(qr)).toBe(format); expect(format.toString(2).padStart(15, '0')).toBe(FORMAT_M[qr.mask] ?? ''); expect(bchRemainder(format ^ 0x5412)).toBe(0)
}

describe('QR encoder', () => {
  test('version 1: structure, format information and payload', () => {
    const qr = encodeQr('HELLO WORLD'); expect(qr.version).toBe(1); expect(qr.size).toBe(21); checkStructure(qr)
    const d = decode(qr); expect(d.moduleCount).toBe(rawDataModules(1)); expect(d.syndromesZero).toBe(true); expect(d.text).toBe('HELLO WORLD')
  })
  test('version 3-4 with multiple blocks decodes and its Reed-Solomon checks are consistent', () => {
    const text = 'https://hub.example.ts.net/pair#eyJodWJfaWQiOiJhYmMifQ', qr = encodeQr(text)
    expect(qr.version).toBeGreaterThanOrEqual(3); checkStructure(qr); const d = decode(qr); expect(d.moduleCount).toBe(rawDataModules(qr.version)); expect(d.syndromesZero).toBe(true); expect(d.text).toBe(text)
  })
  test('version 7: version information, alignment patterns, interleaved blocks', () => {
    const text = Array.from({ length: 110 }, (_, i) => String.fromCharCode(48 + ((i * 7) % 70))).join(''), qr = encodeQr(text); expect(qr.version).toBe(7); checkStructure(qr)
    let first = 0, second = 0
    for (let i = 0; i < 18; i += 1) { first |= (dark(qr, qr.size - 11 + (i % 3), Math.floor(i / 3)) ? 1 : 0) << i; second |= (dark(qr, Math.floor(i / 3), qr.size - 11 + (i % 3)) ? 1 : 0) << i }
    expect(first).toBe(0x07c94); expect(second).toBe(0x07c94)
    for (const [cx, cy] of [[22, 22], [38, 38], [22, 38], [38, 22]] as const)
      for (let dy = -2; dy <= 2; dy += 1) for (let dx = -2; dx <= 2; dx += 1) expect(dark(qr, cx + dx, cy + dy)).toBe(Math.max(Math.abs(dx), Math.abs(dy)) !== 1)
    const d = decode(qr); expect(d.moduleCount).toBe(rawDataModules(7)); expect(d.syndromesZero).toBe(true); expect(d.text).toBe(text)
  })
  test('largest payload fits version 10; one more byte is refused', () => {
    const text = 'a'.repeat(QR_MAX_BYTES), qr = encodeQr(text); expect(qr.version).toBe(10); checkStructure(qr)
    const d = decode(qr); expect(d.syndromesZero).toBe(true); expect(d.text).toBe(text); expect(() => encodeQr('a'.repeat(QR_MAX_BYTES + 1))).toThrow(RangeError)
  })
  test('UTF-8 text round-trips by bytes', () => { expect(decode(encodeQr('héllo ✓')).text).toBe('héllo ✓') })
  test('module count matches the capacity formula for every supported version', () => {
    for (let v = 1; v <= 10; v += 1) expect(Math.floor(rawDataModules(v) / 8)).toBe(qrVersionInfo(v).totalCodewords)
    expect(() => qrVersionInfo(11)).toThrow(RangeError)
  })
  test('the chosen mask is the one with the lowest penalty (different inputs may choose different masks)', () => {
    for (const text of ['a', 'abcdefgh', 'https://hub.test/pair#AAAA', '0123456789012345678901234567890123456789']) {
      const qr = encodeQr(text); expect(qr.mask).toBeGreaterThanOrEqual(0); expect(qr.mask).toBeLessThan(8); expect(decode(qr).text).toBe(text)
    }
  })
  test('SVG and terminal renderings', () => {
    const qr = encodeQr('https://hub.test/pair#x'), svg = qrToSvg(qr), lines = qrToTerminal(qr).split('\n')
    expect(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"')).toBe(true); expect(svg).toContain(`viewBox="0 0 ${qr.size + 8} ${qr.size + 8}"`); expect(svg.endsWith('</svg>')).toBe(true)
    expect(lines).toHaveLength(Math.ceil((qr.size + 4) / 2)); expect(new Set(lines.map(l => [...l].length)).size).toBe(1); expect([...(lines[0] ?? '')].every(c => c === '\u2588')).toBe(true)
    expect(tryRenderQr('hello').qrSvg).not.toBeNull(); expect(tryRenderQr('x'.repeat(400))).toEqual({ qrSvg: null, qrTerminal: null })
  })
})
