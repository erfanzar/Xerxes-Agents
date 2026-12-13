// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
const ESC = '\x1b', BEL = '\x07', ETX = '\x03', BACKSPACE = '\x08', DEL = '\x7f'
const MAX_EARLY_INPUT_CHARS = 4096, MAX_PENDING_CHARS = 256
const DECODER = new TextDecoder()
const SEGMENTER = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter(undefined, { granularity: 'grapheme' }) : null

export interface EarlyInputState { interrupt: boolean; pending: string; text: string }
export const EMPTY_EARLY_INPUT: EarlyInputState = { interrupt: false, pending: '', text: '' }

type DataListener = (chunk: string | Uint8Array) => void
export interface EarlyInputStdin { isTTY?: boolean; off: (event: 'data', listener: DataListener) => unknown; on: (event: 'data', listener: DataListener) => unknown; setRawMode?: (mode: boolean) => unknown }
export interface EarlyInputCaptureOptions { onInterrupt?: () => void; stdin?: EarlyInputStdin }
export interface EarlyInputCapture { stop: () => string }

function scanEscape(input: string, start: number): { consumed: number; incomplete: boolean } {
  const next = input[start + 1]
  if (next === undefined) return { consumed: 0, incomplete: true }
  if (next === '[') {
    for (let i = start + 2; i < input.length; i++) {
      const c = input.charCodeAt(i)
      if (c >= 0x40 && c <= 0x7e) return { consumed: i - start + 1, incomplete: false }
    }
    return { consumed: 0, incomplete: true }
  }
  if (next === ']' || next === 'P' || next === 'X' || next === '^' || next === '_') {
    for (let i = start + 2; i < input.length; i++) {
      if (input[i] === BEL) return { consumed: i - start + 1, incomplete: false }
      if (input[i] === ESC) {
        if (input[i + 1] === undefined) return { consumed: 0, incomplete: true }
        if (input[i + 1] === '\\') return { consumed: i - start + 2, incomplete: false }
      }
    }
    return { consumed: 0, incomplete: true }
  }
  if (next === 'O') return input[start + 2] === undefined ? { consumed: 0, incomplete: true } : { consumed: 3, incomplete: false }
  return { consumed: 2, incomplete: false }
}

export function dropLastGrapheme(value: string): string {
  if (!value) return ''
  if (SEGMENTER) {
    let start = 0
    for (const seg of SEGMENTER.segment(value)) start = seg.index
    return value.slice(0, start)
  }
  const last = value.codePointAt(value.length - 2)
  return value.slice(0, value.length - (last !== undefined && last > 0xffff ? 2 : 1))
}

const append = (value: string, addition: string): string => (value.length >= MAX_EARLY_INPUT_CHARS ? value : value + addition)

export function reduceEarlyInput(previous: EarlyInputState, chunk: string | Uint8Array): EarlyInputState {
  const input = previous.pending + (typeof chunk === 'string' ? chunk : DECODER.decode(chunk))
  let { text, interrupt } = previous, pending = '', i = 0
  while (i < input.length) {
    const ch = input[i]!
    if (ch === ESC) {
      const scan = scanEscape(input, i)
      if (scan.incomplete) { pending = input.slice(i); break }
      i += scan.consumed; continue
    }
    i += 1
    if (ch === ETX) { interrupt = true; continue }
    if (ch === '\r') { if (input[i] === '\n') i += 1; text = append(text, '\n'); continue }
    if (ch === '\n' || ch === '\t') { text = append(text, ch); continue }
    if (ch === BACKSPACE || ch === DEL) { text = dropLastGrapheme(text); continue }
    if (ch.charCodeAt(0) < 0x20) continue
    text = append(text, ch)
  }
  return { interrupt, pending: pending.length > MAX_PENDING_CHARS ? '' : pending, text }
}

export const finalizeEarlyInputText = (state: EarlyInputState): string => (state.interrupt ? '' : state.text.trimEnd())

export function startEarlyInputCapture(options: EarlyInputCaptureOptions = {}): EarlyInputCapture {
  const stdin = options.stdin ?? (process.stdin as unknown as EarlyInputStdin)
  if (!stdin.isTTY) return { stop: () => '' }
  let state = EMPTY_EARLY_INPUT, stopped = false, interruptReported = false
  const listener: DataListener = chunk => {
    state = reduceEarlyInput(state, chunk)
    if (state.interrupt && !interruptReported) { interruptReported = true; options.onInterrupt?.() }
  }
  try { stdin.setRawMode?.(true) } catch { /* ignore */ }
  stdin.on('data', listener)
  return {
    stop: () => {
      if (!stopped) { stopped = true; try { stdin.off('data', listener) } catch { /* ignore */ } }
      return finalizeEarlyInputText(state)
    },
  }
}

let seededEarlyInput = ''
export const setEarlyInputText = (text: string): void => { seededEarlyInput = text }
export const takeEarlyInputText = (): string => { const t = seededEarlyInput; seededEarlyInput = ''; return t }
