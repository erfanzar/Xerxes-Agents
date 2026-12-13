// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { collectGitDiff, parseUnifiedDiff, type GitDiffRunner } from '../lib/gitDiff.js'

const SAMPLE_DIFF = [
  'diff --git a/src/a.ts b/src/a.ts', 'index 1111111..2222222 100644', '--- a/src/a.ts', '+++ b/src/a.ts',
  '@@ -1,3 +1,4 @@', ' context line', '-removed line', '+added line', '+another add',
  'diff --git a/src/b.ts b/src/b.ts', 'index 3333333..4444444 100644', '--- a/src/b.ts', '+++ b/src/b.ts',
  '@@ -10,1 +10,1 @@', '-old', '+new', ''
].join('\n')

const fakeRunner = (handlers: Record<string, { code: number; stdout?: string; stderr?: string }>): GitDiffRunner => async args => {
  const key = args.join(' ')
  for (const [prefix, res] of Object.entries(handlers)) if (key.startsWith(prefix)) return { code: res.code, stderr: res.stderr ?? '', stdout: res.stdout ?? '' }
  throw new Error(`unexpected git argv: ${key}`)
}
const repoHandlers = (extra: Record<string, { code: number; stdout?: string; stderr?: string }>) =>
  fakeRunner({ 'rev-parse --is-inside-work-tree': { code: 0, stdout: 'true\n' }, 'rev-parse --verify HEAD': { code: 0, stdout: 'abc123\n' }, ...extra })

describe('parseUnifiedDiff', () => {
  it('classifies rows and counts files, insertions, and deletions', () => {
    const parsed = parseUnifiedDiff(SAMPLE_DIFF)
    expect(parsed).toMatchObject({ files: 2, insertions: 3, deletions: 2, truncated: false })
    const kinds = parsed.lines.map(l => l.kind)
    for (const k of ['file', 'hunk', 'add', 'del', 'context']) expect(kinds).toContain(k)
    expect(parsed.lines[0]).toEqual({ kind: 'file', text: 'src/a.ts' })
    expect(parsed.lines.find(l => l.text === ' context line')).toMatchObject({ oldLine: 1, newLine: 1 })
    const del = parsed.lines.find(l => l.text === '-removed line')
    expect(del).toMatchObject({ oldLine: 2 }); expect(del?.newLine).toBeUndefined()
    const add = parsed.lines.find(l => l.text === '+added line')
    expect(add).toMatchObject({ newLine: 2 }); expect(add?.oldLine).toBeUndefined()
    expect(parsed.lines.some(l => l.text.startsWith('---'))).toBe(false)
    expect(parsed.lines.some(l => l.text.startsWith('+++'))).toBe(false)
  })

  it('truncates at the line cap with an explicit marker', () => {
    const parsed = parseUnifiedDiff(SAMPLE_DIFF, { maxLines: 3 })
    expect(parsed.lines).toHaveLength(3); expect(parsed.truncated).toBe(true)
  })

  it('truncates at the byte cap', () => {
    const parsed = parseUnifiedDiff(SAMPLE_DIFF, { maxBytes: 30 })
    expect(parsed.truncated).toBe(true); expect(parsed.lines.length).toBeLessThan(5)
  })

  it('bounds a minified generated row without hiding later source files', () => {
    const huge = 'x'.repeat(300_000)
    const parsed = parseUnifiedDiff(['diff --git a/dist/bundle.js b/dist/bundle.js', '--- a/dist/bundle.js', '+++ b/dist/bundle.js', '@@ -1 +1 @@', `-${huge}`, `+${huge}`, 'diff --git a/src/visible.ts b/src/visible.ts', '--- a/src/visible.ts', '+++ b/src/visible.ts', '@@ -1 +1 @@', '-old', '+new'].join('\n'))
    expect(parsed.truncated).toBe(true)
    expect(parsed.lines.some(l => l.kind === 'file' && l.text === 'src/visible.ts')).toBe(true)
    expect(Math.max(...parsed.lines.map(l => l.text.length))).toBeLessThan(10_000)
  })
})

describe('collectGitDiff', () => {
  it('reports an honest error outside a git repository', async () => {
    const res = await collectGitDiff({ cwd: '/tmp/nope', run: fakeRunner({ 'rev-parse --is-inside-work-tree': { code: 128, stderr: 'fatal: not a git repository' } }) })
    expect(res).toEqual({ kind: 'error', message: 'not a git repository — the diff viewer needs a git worktree' })
  })

  it('reports a clean worktree when there is no diff and no untracked files', async () => {
    const res = await collectGitDiff({ cwd: '/repo', run: repoHandlers({ 'diff --no-color --no-ext-diff HEAD --': { code: 0, stdout: '' }, 'ls-files --others --exclude-standard': { code: 0, stdout: '' } }) })
    expect(res).toEqual({ kind: 'clean' })
  })

  it('returns parsed diff plus capped untracked files', async () => {
    const res = await collectGitDiff({ cwd: '/repo', maxUntracked: 1, run: repoHandlers({ 'diff --no-color --no-ext-diff HEAD --': { code: 0, stdout: SAMPLE_DIFF }, 'ls-files --others --exclude-standard': { code: 0, stdout: 'new-one.ts\nnew-two.ts\n' } }) })
    expect(res.kind).toBe('ok')
    if (res.kind !== 'ok') return
    expect(res.diff).toMatchObject({ files: 2, insertions: 3, deletions: 2, untracked: ['new-one.ts'], untrackedTruncated: true })
  })

  it('falls back to the empty tree when the repository has no HEAD commit', async () => {
    const seen: string[] = []
    const base = fakeRunner({ 'rev-parse --is-inside-work-tree': { code: 0, stdout: 'true\n' }, 'rev-parse --verify HEAD': { code: 1 }, 'diff ': { code: 0 }, 'ls-files ': { code: 0, stdout: 'first.ts\n' } })
    const res = await collectGitDiff({ cwd: '/repo', run: async args => { seen.push(args.join(' ')); return base(args) } })
    expect(seen.some(argv => argv.includes('4b825dc642cb6eb9a060e54bf8d69288fbee4904'))).toBe(true)
    expect(res.kind).toBe('ok')
  })

  it('surfaces a git diff failure with stderr context', async () => {
    const res = await collectGitDiff({ cwd: '/repo', run: repoHandlers({ 'diff --no-color --no-ext-diff HEAD --': { code: 1, stderr: 'fatal: bad revision' } }) })
    expect(res).toEqual({ kind: 'error', message: 'git diff failed: fatal: bad revision' })
  })
})
