// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { formatExitHint } from './exitHint.js'

it.each([
  ['prints a resume command when a session id exists', { sessionId: 'abc123' }, 'Goodbye.\nResume this session: xerxes -r abc123\nor: bun run xerxes -r abc123'],
  ['falls back to a start command before a session exists', { sessionId: null }, 'Goodbye.\nResume a saved session: xerxes -r <session-id>\nor start again: bun run xerxes'],
  ['supports the caller command label', { aliasCommand: 'x', bunCommand: 'bun run x', sessionId: 's1' }, 'Goodbye.\nResume this session: x -r s1\nor: bun run x -r s1'],
])('%s', (_n, opts, want) => expect(formatExitHint(opts)).toBe(want))
