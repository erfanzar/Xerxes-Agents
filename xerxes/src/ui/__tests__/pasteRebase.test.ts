// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { rebasePasteResult } from '../opentui/pasteRebase.js'

it.each([
  ['keeps text typed while the clipboard read is pending', { cursor: 0, value: '' }, { cursor: 6, value: 'pasted' }, { cursor: 5, value: 'later' }, { cursor: 11, value: 'pastedlater' }],
  ['rebases an insertion in the middle without dropping the original suffix', { cursor: 2, value: 'abCD' }, { cursor: 3, value: 'abXCD' }, { cursor: 3, value: 'abYCD' }, { cursor: 4, value: 'abXYCD' }],
  ['uses the resolved result directly when the textarea did not change', { cursor: 1, value: 'ab' }, { cursor: 2, value: 'aXb' }, { cursor: 1, value: 'ab' }, { cursor: 2, value: 'aXb' }],
])('%s', (_n, before, resolved, current, want) => expect(rebasePasteResult(before, resolved, current)).toEqual(want))
