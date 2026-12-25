// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { listPullRequests, parsePullRequests, rollupChecks, type GhRunner } from '../src/workspace/pullRequests.js'

const row = (number: number, extra: Record<string, unknown> = {}) =>
  ({ number, title: `Change ${number}`, state: 'OPEN', url: `https://github.com/acme/app/pull/${number}`, isDraft: false, statusCheckRollup: [], ...extra })
const ok = (rows: unknown) => ({ code: 0, stdout: JSON.stringify(rows), stderr: '' })
const fail = (stderr: string) => ({ code: 1, stdout: '', stderr })

test('checks: any failure wins, unfinished work is pending, skipped checks do not fail', () => {
  const run = (status: string, conclusion = '') => ({ status, conclusion })
  expect(rollupChecks([])).toBe('none')
  expect(rollupChecks([run('COMPLETED', 'SUCCESS'), run('COMPLETED', 'SKIPPED'), { state: 'SUCCESS' }])).toBe('passed')
  expect(rollupChecks([run('COMPLETED', 'SUCCESS'), run('IN_PROGRESS')])).toBe('pending')
  expect(rollupChecks([{ state: 'PENDING' }])).toBe('pending')
  expect(rollupChecks([run('IN_PROGRESS'), run('COMPLETED', 'FAILURE')])).toBe('failed')
  expect(rollupChecks([{ state: 'ERROR' }])).toBe('failed')
})

test('rows map to one state each, and malformed or non-https rows are dropped', () => {
  const rows = parsePullRequests(JSON.stringify([
    row(1), row(2, { isDraft: true }), row(3, { state: 'MERGED' }), row(4, { state: 'CLOSED' }),
    row(5, { url: 'javascript:alert(1)' }), row(6, { title: 7 }), null,
  ]), false)
  expect(rows.map(p => [p.number, p.state])).toEqual([[1, 'open'], [2, 'draft'], [3, 'merged'], [4, 'closed']])
})

test('the branch pull request comes first and is not repeated, and results are cached briefly', async () => {
  const calls: string[][] = []
  const run: GhRunner = async args => { calls.push([...args]); return ok(args.includes('--head') ? [row(7, { state: 'MERGED' }), row(9)] : [row(9), row(8)]) }
  const found = await listPullRequests('/repo/a', 'feat/x', run, 1000)
  expect(found?.pulls.map(p => [p.number, p.current])).toEqual([[7, true], [9, true], [8, false]])
  expect(found?.has_more).toBe(false)
  await listPullRequests('/repo/a', 'feat/x', run, 2000)
  expect(calls).toHaveLength(2)
  await listPullRequests('/repo/a', 'feat/x', run, 62_000)
  expect(calls).toHaveLength(4)
})

test('a full page of open pull requests says there are more', async () => {
  const found = await listPullRequests('/repo/many', null, async () => ok(Array.from({ length: 30 }, (_, i) => row(i + 1))), 1000)
  expect(found?.pulls).toHaveLength(30)
  expect(found?.has_more).toBe(true)
})

test('a missing gh or remote is unavailable; other failures are reported and never cached', async () => {
  expect(await listPullRequests('/repo/no-gh', 'main', async () => null, 1000)).toBeNull()
  expect(await listPullRequests('/repo/no-remote', 'main', async () => fail('no git remotes found'), 1000)).toBeNull()
  await expect(listPullRequests('/repo/auth', 'main', async () => fail('To get started with GitHub CLI, please run: gh auth login'), 1000)).rejects.toThrow('gh auth login')
  expect((await listPullRequests('/repo/auth', 'main', async () => ok([]), 1001))?.pulls).toEqual([])
})
