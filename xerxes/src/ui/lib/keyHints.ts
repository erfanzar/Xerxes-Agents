// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
//
// One key vocabulary for every overlay, so a footer hint and the handler it
// describes cannot drift apart.
//
// - Enter is matched by one predicate: terminals report it as `return`,
//   `enter`, or `kpenter` (keypad) depending on the emulator and mode.
// - Esc wording has exactly two meanings: `Esc close` dismisses the overlay,
//   `Esc back` returns one level (detail -> list, editor -> form).
// - When a narrow footer has to drop hints, Esc is the LAST to go: a panel
//   you cannot see how to leave is worse than one that hides a shortcut.

import { stringWidth } from './terminalRuntime.opentui.js'

interface AcceptKeyEvent {
  ctrl?: boolean
  meta?: boolean
  name?: string
  shift?: boolean
  super?: boolean
}

/** Plain Enter, whichever name the terminal uses for it. */
export const isAcceptKey = (event: AcceptKeyEvent): boolean =>
  (event.name === 'return' || event.name === 'enter' || event.name === 'kpenter') &&
  !event.ctrl && !event.meta && !event.super && !event.shift

/** Enter with a newline modifier (Shift/Alt), for multi-line fields. */
export const isNewlineKey = (event: AcceptKeyEvent): boolean =>
  (event.name === 'return' || event.name === 'enter' || event.name === 'kpenter') &&
  (event.shift === true || event.meta === true)

export const ESC_CLOSE_HINT = 'Esc close'
export const ESC_BACK_HINT = 'Esc back'

/**
 * Fit footer hints into `width` cells. List `optional` LEAST important
 * first: hints are dropped from the front. `pinned` is never dropped — it
 * should carry the Esc hint. Hints are joined with ` · `.
 */
export function fitHints(pinned: readonly string[], optional: readonly string[], width: number): string {
  const kept = [...optional]
  const join = (parts: readonly string[]) => parts.filter(Boolean).join(' · ')
  let line = join([...kept, ...pinned])
  // Terminal cells, not UTF-16 units: a CJK glyph is two cells, a combining mark zero.
  while (kept.length > 0 && stringWidth(line) > width) {
    kept.shift()
    line = join([...kept, ...pinned])
  }
  return line
}

/**
 * Join segments with ` · ` dropping whole segments (from the end of the
 * array, i.e. least important last) until the line fits, instead of
 * truncating mid-string — a cut inside `00:42` reads as a different number.
 */
export function fitSegments(segments: readonly string[], width: number, separator = ' · '): string {
  const kept = segments.filter(Boolean)
  let line = kept.join(separator)
  while (kept.length > 1 && stringWidth(line) > width) {
    kept.pop()
    line = kept.join(separator)
  }
  return line
}
