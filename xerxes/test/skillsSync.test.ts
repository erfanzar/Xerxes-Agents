// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, realpath, stat, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { SkillSyncError, installSkillBundle, syncSkillManifest, type SkillSyncBundle } from '../src/extensions/skillsSync.js'
import { withTempDir } from './support/tempWorkspace.js'

const bundle = (name: string, bodyMarkdown: string): SkillSyncBundle => ({ bodyMarkdown, name, version: '1.0.0' })
const pathExists = (p: string) => stat(p).then(() => true, (e: unknown) => {
  if (typeof e === 'object' && e !== null && 'code' in e && e.code === 'ENOENT') return false
  throw e
})

test('skill bundle installation writes only a contained SKILL.md child', () => withTempDir(async root => {
  const escaped = `escape-${crypto.randomUUID()}`
  const output = await installSkillBundle(bundle('review', '# review instructions'), root)
  expect(output).toBe(join(await realpath(root), 'review', 'SKILL.md'))
  expect(await readFile(output, 'utf8')).toBe('# review instructions')
  await expect(installSkillBundle(bundle(`../${escaped}`, 'outside'), root)).rejects.toBeInstanceOf(SkillSyncError)
  await expect(installSkillBundle(bundle('.hub', 'guard state'), root)).rejects.toBeInstanceOf(SkillSyncError)
  expect(await pathExists(join(dirname(root), escaped, 'SKILL.md'))).toBeFalse()
}, 'xerxes-skills-sync-'))

test('skill manifest sync is deterministic, preserves installed entries, and prunes only stray directories', () => withTempDir(async root => {
  const calls: string[] = []
  await Promise.all([
    installSkillBundle(bundle('alpha', 'already installed'), root),
    installSkillBundle(bundle('zeta', 'stray'), root),
    installSkillBundle(bundle('gamma', 'stray'), root),
    mkdir(join(root, '.hub'), { recursive: true }),
  ])
  await Promise.all([
    writeFile(join(root, '.hub', 'trusted_hashes.json'), '{}', 'utf8'),
    writeFile(join(root, 'notes.txt'), 'not a skill directory', 'utf8'),
  ])

  const res = await syncSkillManifest(
    [{ identifier: 'beta', source: 'catalog' }, { identifier: 'missing', source: 'unknown' }, { identifier: 'alpha', source: 'catalog' }, { identifier: 'beta', source: 'catalog' }],
    { catalog: { fetch: id => { calls.push(id); return bundle(id, `instructions for ${id}`) } } },
    { prune: true, targetDirectory: root },
  )
  expect(calls).toEqual(['beta'])
  expect(res).toEqual({ failed: [{ identifier: 'missing', reason: 'unknown source: unknown' }], installed: ['beta'], removed: ['gamma', 'zeta'], skipped: ['alpha'] })
  expect(await readFile(join(root, 'beta', 'SKILL.md'), 'utf8')).toBe('instructions for beta')
  expect(await pathExists(join(root, 'gamma'))).toBeFalse()
  expect(await pathExists(join(root, 'zeta'))).toBeFalse()
  expect(await readFile(join(root, '.hub', 'trusted_hashes.json'), 'utf8')).toBe('{}')
  expect(await readFile(join(root, 'notes.txt'), 'utf8')).toBe('not a skill directory')
}, 'xerxes-skills-sync-'))

test('invalid, conflicting, and mismatched manifest entries fail without escaping or pruning requested skills', () => withTempDir(async root => {
  const escaped = `escape-${crypto.randomUUID()}`, calls: string[] = []
  await installSkillBundle(bundle('wanted', 'preserve this skill'), root)
  const res = await syncSkillManifest(
    [{ identifier: 'wanted', source: 'source-z' }, { identifier: `../${escaped}`, source: 'catalog' }, { identifier: 'mismatch', source: 'catalog' }, { identifier: 'wanted', source: 'source-a' }],
    { catalog: { fetch: id => { calls.push(id); return bundle('returned-name', 'unexpected name') } } },
    { prune: true, targetDirectory: root },
  )
  expect(calls).toEqual(['mismatch'])
  expect(res).toMatchObject({ installed: [], skipped: [], removed: [] })
  expect(res.failed.map(f => f.identifier)).toEqual([`../${escaped}`, 'mismatch', 'wanted'])
  expect(res.failed[0]?.reason).toContain('single contained directory name')
  expect(res.failed[1]?.reason).toContain('returned bundle name')
  expect(res.failed[2]?.reason).toBe('manifest identifier is declared by multiple sources: source-a, source-z')
  expect(await readFile(join(root, 'wanted', 'SKILL.md'), 'utf8')).toBe('preserve this skill')
  expect(await pathExists(join(root, 'returned-name'))).toBeFalse()
  expect(await pathExists(join(dirname(root), escaped, 'SKILL.md'))).toBeFalse()
}, 'xerxes-skills-sync-'))
