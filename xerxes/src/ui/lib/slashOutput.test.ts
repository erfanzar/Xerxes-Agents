// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { slashExecText } from './slashOutput.js'

it.each([
  ['renders nothing for empty object', {}, null],
  ['renders nothing for empty output', { output: '' }, null],
  ['keeps real output', { output: 'done' }, 'done'],
  ['keeps warnings even without output', { warning: 'careful' }, 'warning: careful'],
  ['combines warnings with output', { output: 'done', warning: 'careful' }, 'warning: careful\ndone'],
])('%s', (_n, input, want) => expect(slashExecText(input)).toBe(want))
