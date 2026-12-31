// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { lstat } from 'node:fs/promises'
import { join } from 'node:path'
import { runGit } from '../src/core/git.js'
import { factoryCache, removeFactoryCache, resetFactoryCache } from '../src/daemon/factoryCache.js'
import { carryPatch, EARLIER_PATCH, ignoredTargets, patchFiles, removeIgnoredFiles } from '../src/daemon/factoryCarry.js'
import { withTempGitRepo } from './support/tempWorkspace.js'

const exists = (path: string) => lstat(path).then(() => true, () => false)
const added = (path: string, text: string) => `diff --git a/${path} b/${path}\nnew file mode 100644\n--- /dev/null\n+++ b/${path}\n@@ -0,0 +1 @@\n+${text}\n`

test('what still fits is carried file by file; the rest is handed back and withheld files stay out', () => withTempGitRepo(async ({ dir, write }) => {
  await write('taken.ts', 'the owner wrote this meanwhile\n')
  const diff = [added('my file.ts', 'fits'), added('taken.ts', 'does not fit'), added('package.json', '{}')].join('')
  expect(patchFiles(diff).map(file => file.path)).toEqual(['my file.ts', 'taken.ts', 'package.json'])
  const { complete, leftover } = await carryPatch(dir, diff, path => path === 'package.json')
  expect(complete).toBe(false)
  expect(leftover).toBe(added('taken.ts', 'does not fit'))
  expect(await Bun.file(join(dir, 'my file.ts')).text()).toBe('fits\n')
  expect(await Bun.file(join(dir, 'taken.ts')).text()).toContain('the owner')
  expect(await exists(join(dir, 'package.json'))).toBe(false)
  expect(await carryPatch(dir, added('b.ts', 'x'), () => false)).toEqual({ complete: true, leftover: '' })
  const long = await carryPatch(dir, added('taken.ts', 'x'.repeat(EARLIER_PATCH)), () => false)
  expect(long.leftover).toContain('also changed: taken.ts')
}))

test('files Git ignores are refused, and gone before anything is verified', () => withTempGitRepo(async ({ dir, write }) => {
  await write('.gitignore', 'dist/\n*.log\nnode_modules/\n'); await write('dist/index.js', ''); await write('src/a.log', ''); await write('src/a.ts', ''); await write('node_modules/a/index.js', '')
  expect(await ignoredTargets(dir, ['src/a.ts', 'dist/new.js'])).toEqual(['dist/new.js'])
  expect(await ignoredTargets(dir, ['src/a.ts'])).toEqual([])
  expect((await removeIgnoredFiles(dir, 'HEAD')).sort()).toEqual(['dist', 'src/a.log'])
  expect([await exists(join(dir, 'dist')), await exists(join(dir, 'src/a.ts')), await exists(join(dir, 'node_modules/a/index.js'))]).toEqual([false, true, true])
}))

test('a new ignore rule never removes the owner\'s uncommitted files, only what the build made', () => withTempGitRepo(async ({ dir, write }) => {
  await write('notes.txt', 'mine'); await write('data/mine.csv', 'mine')
  await runGit(['add', '-A'], { cwd: dir })
  const tree = (await runGit(['write-tree'], { cwd: dir })).stdout.trim()
  await runGit(['reset', '-q'], { cwd: dir })
  await write('.gitignore', 'notes.txt\ndata/\nCargo.lock\n'); await write('data/made.csv', 'build'); await write('Cargo.lock', 'version = 4\n')
  expect(await ignoredTargets(dir, ['notes.txt', 'data/made.csv'], tree)).toEqual(['data/made.csv'])
  expect(await removeIgnoredFiles(dir, tree)).toEqual(['data/made.csv'])
  expect(await Promise.all(['notes.txt', 'data/mine.csv', 'data/made.csv', 'Cargo.lock'].map(path => exists(join(dir, path))))).toEqual([true, true, false, true])
}))

test('compiled Swift modules do not move to another folder, everything else does', async () => {
  const job = `test-${crypto.randomUUID()}`
  try {
    const base = await factoryCache(job, 'base')
    for (const name of ['cargo/a', 'swift/b', 'swift-modules/c']) await Bun.write(join(base!, name), 'x')
    await resetFactoryCache(job, 'base', 'verify', new AbortController().signal)
    const verify = await factoryCache(job, 'verify')
    expect(await Promise.all(['cargo/a', 'swift', 'swift-modules'].map(name => exists(join(verify!, name))))).toEqual([true, false, false])
  } finally { await removeFactoryCache(job) }
})
