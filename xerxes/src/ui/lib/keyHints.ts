// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { stringWidth } from './terminalRuntime.opentui.js'

interface AcceptKeyEvent { ctrl?: boolean; meta?: boolean; name?: string; shift?: boolean; super?: boolean }
const isEnter = (e: AcceptKeyEvent) => e.name === 'return' || e.name === 'enter' || e.name === 'kpenter'

export const isAcceptKey = (e: AcceptKeyEvent): boolean => isEnter(e) && !e.ctrl && !e.meta && !e.super && !e.shift
export const isNewlineKey = (e: AcceptKeyEvent): boolean => isEnter(e) && (e.shift === true || e.meta === true)
export const ESC_CLOSE_HINT = 'Esc close'
export const ESC_BACK_HINT = 'Esc back'

export function fitHints(pinned: readonly string[], optional: readonly string[], width: number): string {
  const kept = [...optional], join = (parts: readonly string[]) => parts.filter(Boolean).join(' · ')
  let line = join([...kept, ...pinned])
  while (kept.length > 0 && stringWidth(line) > width) { kept.shift(); line = join([...kept, ...pinned]) }
  return line
}

export function fitSegments(segments: readonly string[], width: number, separator = ' · '): string {
  const kept = segments.filter(Boolean)
  let line = kept.join(separator)
  while (kept.length > 1 && stringWidth(line) > width) { kept.pop(); line = kept.join(separator) }
  return line
}
