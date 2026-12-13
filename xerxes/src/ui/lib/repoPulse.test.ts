// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { branchLabel, diffLabel, EMPTY_PULSE, parseNumstat, parseStatusPorcelainV2 } from './repoPulse.js'

const STATUS = [
  '# branch.oid a3f9c2100000000000000000000000000000abcd', '# branch.head fix/scheduler-lease', '# branch.ab +2 -1',
  '1 .M N... 100644 100644 100644 aaa bbb packages/runtime/scheduler.ts', '1 M. N... 100644 100644 100644 ccc ddd packages/runtime/lease.ts',
  '2 R. N... 100644 100644 100644 eee fff R100 new.ts\told.ts', '? notes.md', '',
].join('\n')

it.each([
  ['reads branch, ahead/behind, and dirty count', STATUS, { ahead: 2, behind: 1, branch: 'fix/scheduler-lease', dirty: 4 }],
  ['reports no branch on detached HEAD', '# branch.head (detached)\n', { ahead: 0, behind: 0, branch: null, dirty: 0 }],
  ['reports no upstream as zero ahead/behind', '# branch.head main\n', { ahead: 0, behind: 0, branch: 'main', dirty: 0 }],
])('parseStatusPorcelainV2: %s', (_n, input, want) => expect(parseStatusPorcelainV2(input)).toEqual(want))

it.each([
  ['sums line counts and files', '21\t6\tscheduler.ts\n371\t0\tscheduler.test.ts\n', { additions: 392, changedFiles: 2, deletions: 6 }],
  ['counts a binary file without inventing counts', '-\t-\tlogo.png\n', { additions: 0, changedFiles: 1, deletions: 0 }],
])('parseNumstat: %s', (_n, input, want) => expect(parseNumstat(input)).toEqual(want))

it('branchLabel names the branch and how far out of step it is', () => {
  for (const [inp, want] of [[{ ahead: 2, behind: 0, branch: 'main' }, '⎇ main ↑2'], [{ ahead: 0, behind: 3, branch: 'main' }, '⎇ main ↓3'], [{ ahead: 2, behind: 3, branch: 'main' }, '⎇ main ↑2 ↓3']] as const) expect(branchLabel(inp)).toBe(want)
})
it('branchLabel says nothing outside a repository', () => expect(branchLabel({ ahead: 0, behind: 0, branch: null })).toBe(''))

it.each([
  ['states totals and file count', { additions: 418, changedFiles: 4, deletions: 96 }, '+418 −96 · 4 files'],
  ['omits a zero half', { additions: 371, changedFiles: 1 }, '+371 · 1 file'],
  ['says nothing on a clean tree', {}, ''],
])('diffLabel: %s', (_n, patch, want) => expect(diffLabel({ ...EMPTY_PULSE, ...patch })).toBe(want))
