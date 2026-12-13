// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { contentColumnWidth } from '../domain/startupLayout.js'
import type { Role } from '../types.js'
import { stringWidth, wrapAnsi } from './terminalRuntime.opentui.js'

export const COMPOSER_PROMPT_GAP_WIDTH = 1

let _seg: Intl.Segmenter | null = null
const seg = () => (_seg ??= new Intl.Segmenter(undefined, { granularity: 'grapheme' }))
const graphemes = (value: string) =>
  [...seg().segment(value)].map(({ segment, index }) => ({ end: index + segment.length, index, segment, width: Math.max(1, stringWidth(segment)) }))

function visualLines(value: string, cols: number): { end: number; start: number }[] {
  if (!value.length) return [{ start: 0, end: 0 }]
  const wrapped = wrapAnsi(value, Math.max(1, cols), { hard: true, trim: false })
  const lines: { end: number; start: number }[] = []
  let orig = 0, start = 0
  for (let i = 0; i < wrapped.length; i += 1) {
    const ch = wrapped[i]!
    if (ch === '\n') {
      lines.push({ start, end: orig })
      if (orig < value.length && value[orig] === '\n') orig += 1
      start = orig
      continue
    }
    if (orig >= value.length) break
    if (value[orig] !== ch) {
      const sync = value.indexOf(ch, orig)
      if (sync === -1) break
      orig = sync
    }
    orig += 1
  }
  lines.push({ start, end: orig })
  return lines.length ? lines : [{ start: 0, end: 0 }]
}

export function cursorLayout(value: string, cursor: number, cols: number) {
  const pos = Math.max(0, Math.min(cursor, value.length))
  const lines = visualLines(value, Math.max(1, cols))
  let lineIndex = 0
  for (let i = 0; i < lines.length && lines[i]!.start <= pos; i += 1) lineIndex = i
  const line = lines[lineIndex]!
  const column = graphemes(value.slice(line.start, Math.min(pos, line.end))).reduce((w, p) => w + p.width, 0)
  return { column, line: lineIndex }
}

export function offsetFromPosition(value: string, row: number, col: number, cols: number) {
  if (!value.length) return 0
  const lines = visualLines(value, cols)
  const target = lines[Math.max(0, Math.min(lines.length - 1, Math.floor(row)))]!
  const targetCol = Math.max(0, Math.floor(col))
  let column = 0
  for (const part of graphemes(value.slice(target.start, target.end))) {
    if (targetCol <= column + Math.max(0, part.width - 1)) return target.start + part.index
    column += part.width
  }
  return target.end
}

export const inputVisualHeight = (value: string, columns: number) => cursorLayout(value, value.length, columns).line + 1
export const composerPromptWidth = (promptText: string) => Math.max(1, stringWidth(promptText)) + COMPOSER_PROMPT_GAP_WIDTH
export const transcriptGutterWidth = (role: Role, userPrompt: string) => (role === 'user' ? composerPromptWidth(userPrompt) : 3)

export const transcriptBodyWidth = (totalCols: number, role: Role, userPrompt: string, termuxMode = false) => {
  const gutter = transcriptGutterWidth(role, userPrompt)
  return termuxMode ? Math.max(1, totalCols - gutter - 2) : Math.max(20, contentColumnWidth(totalCols) - gutter)
}

export const stableComposerColumns = (totalCols: number, promptWidth: number, termuxMode = false) =>
  Math.max(1, totalCols - promptWidth - 2 - (totalCols - promptWidth >= (termuxMode ? 36 : 24) ? 2 : 0))
