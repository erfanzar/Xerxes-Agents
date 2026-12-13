// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { DiffLine } from './gitDiff.js'

export interface WordRange { readonly end: number; readonly start: number }

export const WORD_TINT_ADD = 0.3
export const WORD_TINT_DEL = 0.26

const HEX_COLOR = /^#([0-9a-f]{6})$/i
const FUNC_COLOR = /^rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$/i

function parseRgbColor(color: string): [number, number, number] | null {
  const s = color.trim(), hex = HEX_COLOR.exec(s)
  if (hex) { const p = Number.parseInt(hex[1]!, 16); return [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff] }
  const fn = FUNC_COLOR.exec(s)
  return fn ? [Number(fn[1]), Number(fn[2]), Number(fn[3])] : null
}

export function blendColors(base: string, overlay: string, ratio: number): string {
  const from = parseRgbColor(base), to = parseRgbColor(overlay)
  if (!from || !to || !Number.isFinite(ratio)) return base
  const t = Math.min(1, Math.max(0, ratio))
  const ch = (i: 0 | 1 | 2) => Math.round(from[i]! + (to[i]! - from[i]!) * t).toString(16).padStart(2, '0')
  return `#${ch(0)}${ch(1)}${ch(2)}`
}

function changedRange(removed: string, added: string): { added: WordRange; removed: WordRange } | null {
  const maxPrefix = Math.min(removed.length, added.length)
  let prefix = 0, suffix = 0
  while (prefix < maxPrefix && removed[prefix] === added[prefix]) prefix += 1
  const maxSuffix = maxPrefix - prefix
  while (suffix < maxSuffix && removed[removed.length - 1 - suffix] === added[added.length - 1 - suffix]) suffix += 1
  const rem = { start: prefix, end: removed.length - suffix }, add = { start: prefix, end: added.length - suffix }
  return rem.end <= rem.start && add.end <= add.start ? null : { added: add, removed: rem }
}

export function intraLineWordRanges(lines: readonly DiffLine[]): ReadonlyMap<number, WordRange> {
  const ranges = new Map<number, WordRange>()
  let delRun: number[] = [], addRun: number[] = []
  const flush = (): void => {
    const pairs = Math.min(delRun.length, addRun.length)
    for (let i = 0; i < pairs; i += 1) {
      const change = changedRange(lines[delRun[i]!]!.text.slice(1), lines[addRun[i]!]!.text.slice(1))
      if (change) { ranges.set(delRun[i]!, change.removed); ranges.set(addRun[i]!, change.added) }
    }
    delRun = []; addRun = []
  }
  lines.forEach((line, index) => {
    if (line.kind === 'del') { if (addRun.length) flush(); delRun.push(index) }
    else if (line.kind === 'add') { if (delRun.length) addRun.push(index) }
    else flush()
  })
  flush()
  return ranges
}
