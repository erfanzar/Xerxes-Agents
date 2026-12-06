// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
//
// The transcript voice table — the single place that answers "who is
// speaking" in colour.
//
// The boot emblem animates a lapis → violet → gold gradient
// (`derafshGradientPalette`). That gradient is the legend for this table:
//
//   violet → the model's speaker label, opening each of its turns
//   gold   → the human
//   lapis  → tools
//   violet → the system, and its own quieter thinking
//
// Two rules keep this from becoming noise:
//
//  1. Exactly one hued element per row. A voice earns either a bar or a
//     glyph, never both, and body prose stays neutral so it never fights the
//     markdown syntax colours (which already claim `accent` and `primary`).
//  2. The assistant's marker is small and singular: a ✦ that OPENS a turn
//     (redesign spec, transcript anatomy element ②) and nothing else. The
//     earlier "no marker at all" rule is superseded by the v3 redesign; the
//     model's body prose still carries no chrome, so the ✦ reads as a turn
//     boundary, not a per-line flag. The dim turn rail continues to span
//     multi-paragraph answers beside it.
import type { Theme } from '../theme.js'
import type { Role } from '../types.js'

export interface Voice {
  /** Left rule colour for a banded voice; '' for voices that carry no bar. */
  bar: string
  /** Body text colour. */
  body: string
  /** Leading glyph; '' for voices that carry none. */
  glyph: string
  /** Glyph colour — the hued element for glyph-marked voices. */
  glyphColor: string
}

export const VOICE: Record<Role, (t: Theme) => Voice> = {
  // Assistant prose sits directly at column 0 with neutral body text and no leading bullet.
  assistant: t => ({ bar: '', body: t.ds.prose, glyph: '', glyphColor: t.color.text }),
  // Rare enough that a full-line hue is affordable and instantly identifiable.
  system: t => ({ bar: '', body: t.color.system, glyph: '·', glyphColor: t.color.system }),
  // Solid `●` outcome glyph (green on ok, red on error, brand accent while active)
  // paired with crisp primary `toolName`.
  tool: t => ({ bar: '', body: t.color.muted, glyph: '●', glyphColor: t.color.accent }),
  // User prompt band marked by the `>` glyph on a subtle slate band.
  user: t => ({ bar: t.color.userBar, body: t.color.userText, glyph: '>', glyphColor: t.color.prompt })
}
