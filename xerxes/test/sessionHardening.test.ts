// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, test } from 'bun:test'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { SessionRecord, TurnRecord } from '../src/session/models.js'
import { SessionIndex } from '../src/session/search.js'
import { SnapshotManager } from '../src/session/snapshots.js'
import { withTempDir } from './support/tempWorkspace.js'

const turn = (turnId: string, prompt = 'hello world') =>
  new TurnRecord({ turnId, prompt, responseContent: 'a useful response', startedAt: '2026-01-01T00:00:00.000Z' })

const matchFailingDb = (matchError: Error, likeRows: Array<Record<string, unknown>> = []) => ({
  run() {}, close() {},
  query: (sql: string) => ({ run() {}, get: () => null, all: () => { if (sql.includes('MATCH')) throw matchError; return likeRows } }),
}) as unknown as Database

test('shadow snapshots never track the broader secret denylist', () => !Bun.which('git') ? undefined : withTempDir(async dir => {
  const ws = join(dir, 'workspace')
  mkdirSync(join(ws, '.ssh'), { recursive: true })
  writeFileSync(join(ws, 'a.txt'), 'tracked content', 'utf8')
  const secrets = ['.env.local', '.npmrc', '.netrc', join('.ssh', 'id_ed25519'), 'secrets.yaml', 'cert.p12', 'store.keystore', 'kubeconfig']
  for (const s of secrets) writeFileSync(join(ws, s), 'secret-material', 'utf8')

  const mgr = new SnapshotManager(ws, { shadowRoot: join(dir, 'shadow') })
  await mgr.snapshot('base')
  const tracked = await mgr.runGit(['ls-files'])
  expect(tracked).toContain('a.txt')
  for (const s of secrets) expect(tracked.split(/\r?\n/)).not.toContain(s.split('\\').join('/'))

  writeFileSync(join(ws, 'a.txt'), 'changed', 'utf8')
  await mgr.rollback(mgr.list()[0]!.id)
  for (const s of secrets) expect(readFileSync(join(ws, s), 'utf8')).toBe('secret-material')
}, 'xerxes-snapshot-secret-denylist-'))

test('rollback preserves unbacked ignored output and captures a pre-rollback snapshot', () => !Bun.which('git') ? undefined : withTempDir(async dir => {
  const ws = join(dir, 'workspace')
  mkdirSync(join(ws, 'build'), { recursive: true })
  writeFileSync(join(ws, '.gitignore'), 'build/\n', 'utf8')
  writeFileSync(join(ws, 'a.txt'), 'first version', 'utf8')
  const mgr = new SnapshotManager(ws, { shadowRoot: join(dir, 'shadow') })
  const first = await mgr.snapshot('first')

  writeFileSync(join(ws, 'build', 'output.js'), 'post-snapshot artifact', 'utf8')
  writeFileSync(join(ws, 'a.txt'), 'dirty version', 'utf8')
  await mgr.rollback(first.id)
  expect(readFileSync(join(ws, 'a.txt'), 'utf8')).toBe('first version')
  expect(readFileSync(join(ws, 'build', 'output.js'), 'utf8')).toBe('post-snapshot artifact')

  const pre = mgr.list().at(-1)
  expect(pre?.label).toBe(`pre-rollback:${first.id}`)
  await mgr.rollback(pre!.id)
  expect(readFileSync(join(ws, 'a.txt'), 'utf8')).toBe('dirty version')
  expect(readFileSync(join(ws, 'build', 'output.js'), 'utf8')).toBe('post-snapshot artifact')
}, 'xerxes-snapshot-rollback-safety-'))

test('snapshot refs reject empty and short prefixes and raise on ambiguity', () => !Bun.which('git') ? undefined : withTempDir(async dir => {
  const ws = join(dir, 'workspace')
  mkdirSync(ws)
  writeFileSync(join(ws, 'a.txt'), 'content', 'utf8')
  const mgr = new SnapshotManager(ws, { shadowRoot: join(dir, 'shadow') })
  await mgr.snapshot('base')
  expect(mgr.get('')).toBeUndefined()
  expect(mgr.get('ab1')).toBeUndefined()
  await expect(mgr.rollback('')).rejects.toThrow('snapshot not found')
  await expect(mgr.rollback('ab1')).rejects.toThrow('snapshot not found')

  writeFileSync(join(mgr.shadowDirectory, '_records.txt'), [
    ['id-one', 'one', `aaaa1111${'0'.repeat(32)}`, '2026-01-01T00:00:00.000Z', ws].join('\t'),
    ['id-two', 'two', `aaaa2222${'0'.repeat(32)}`, '2026-01-02T00:00:00.000Z', ws].join('\t'), '',
  ].join('\n'), 'utf8')
  expect(mgr.get('aaaa1')?.id).toBe('id-one')
  expect(() => mgr.get('aaaa')).toThrow(/ambiguous snapshot ref/)
  await expect(mgr.rollback('aaaa')).rejects.toThrow(/ambiguous snapshot ref/)
}, 'xerxes-snapshot-ref-guard-'))

test('SessionIndex degrades to LIKE only for malformed MATCH expressions', () => {
  const index = new SessionIndex({ database: matchFailingDb(new Error('fts5: syntax error near "%"'), [{ session_id: 'fallback', turn_id: 't1', agent_id: null, prompt: 'hello world', response: 'a useful response', started_at: '2026-01-01T00:00:00.000Z', metadata: '{}', embedding: '' }]) })
  expect(index.ftsAvailable).toBe(true)
  const hits = index.search('100%')
  expect(hits).toHaveLength(1)
  expect(hits[0]?.sessionId).toBe('fallback')
})

test('SessionIndex surfaces FTS storage failures instead of silently degrading to LIKE', () => {
  expect(() => new SessionIndex({ database: matchFailingDb(new Error('fts5: database disk image is malformed')) }).search('hello')).toThrow(/disk image is malformed/)
})

test('SessionIndex surfaces a missing FTS table instead of downgrading to LIKE', () => {
  const db = new Database(':memory:')
  try {
    const index = new SessionIndex({ database: db })
    index.indexSession(new SessionRecord({ sessionId: 's', turns: [turn('t1')] }))
    expect(index.search('hello')).toHaveLength(1)
    db.run('DROP TABLE session_turns_fts')
    expect(() => index.search('hello')).toThrow(/no such table/)
  } finally { db.close() }
})
