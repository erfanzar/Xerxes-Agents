// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { Theme } from '../theme.js'
import type { Role } from '../types.js'

export interface Voice { bar: string; body: string; glyph: string; glyphColor: string }

export const VOICE: Record<Role, (t: Theme) => Voice> = {
  assistant: t => ({ bar: '', body: t.ds.prose, glyph: '', glyphColor: t.color.text }),
  system: t => ({ bar: '', body: t.color.system, glyph: '·', glyphColor: t.color.system }),
  tool: t => ({ bar: '', body: t.color.muted, glyph: '●', glyphColor: t.color.accent }),
  user: t => ({ bar: t.color.userBar, body: t.color.userText, glyph: '>', glyphColor: t.color.prompt })
}
