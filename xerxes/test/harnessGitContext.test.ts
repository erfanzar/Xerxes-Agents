// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { clipBootstrapGitStatus, collectGitInfo } from '../src/runtime/bootstrap.js'

const runner = (status: string) => async (args: readonly string[]) => {
  const cmd = args.join(' ')
  return cmd.startsWith('rev-parse') ? 'main' : cmd.startsWith('status') ? status : 'abc1234 last change'
}

test('90 changed files render counts, 20 paths and the exact "N more" line', async () => {
  const status = Array.from({ length: 90 }, (_, i) => {
    const p = `src/f${String(i).padStart(3, '0')}.ts`
    return i < 60 ? ` M ${p}` : i < 75 ? `?? ${p}` : i < 85 ? `A  ${p}` : ` D ${p}`
  }).join('\n')
  const info = await collectGitInfo('/w', runner(status))
  const block = info.slice(info.indexOf('Status:\n') + 8, info.indexOf('\nRecent commits:')).split('\n')
  expect(block[0]).toBe('90 changed: 60 modified, 10 added, 5 deleted, 15 untracked')
  expect(block.slice(1, 21)).toEqual(status.split('\n').slice(0, 20))
  expect(block[21]).toBe('… and 70 more changed paths; run git status for the full list')
  expect(block).toHaveLength(22)
  expect(info).toContain('Recent commits:\nabc1234 last change')
})

test('a clean tree and a small dirty tree render exactly as before', async () => {
  expect(await collectGitInfo('/w', runner(''))).toBe('Branch: main\nRecent commits:\nabc1234 last change')
  const small = ' M a.ts\n?? b.ts'
  expect(clipBootstrapGitStatus(small)).toBe(small)
})

test('the capped snapshot is byte-stable across renders', async () => {
  const status = Array.from({ length: 50 }, (_, i) => ` M p${i}.ts`).join('\n')
  expect(await collectGitInfo('/w', runner(status))).toBe(await collectGitInfo('/w', runner(status)))
})
