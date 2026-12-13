// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, mock, test } from 'bun:test'
import { createHash } from 'node:crypto'
import * as nodeFs from 'node:fs'
import { mkdirSync, readdirSync, readFileSync, utimesSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { FileStorage, SQLiteStorage } from '../src/memory/index.js'
import { withTempDir } from './support/tempWorkspace.js'

const originalFs = Object.fromEntries(Object.entries(nodeFs)) as typeof nodeFs
const storageModule = pathToFileURL(resolve(import.meta.dir, '../src/memory/storage.ts')).href
const hashOf = (key: string) => createHash('md5').update(key).digest('hex')
const userVersion = (dbPath: string): number => {
  const db = new Database(dbPath)
  try { return (db.query('PRAGMA user_version').get() as { user_version: number }).user_version } finally { db.close() }
}

test('file storage round-trips through a non-normalized directory and stores basenames in the index', () => withTempDir(dir => {
  const raw = join(dir, 'store') + '/'
  const storage = new FileStorage(raw)
  expect(storage.directory).toBe(resolve(raw))
  expect(storage.save('alpha', { value: 1 })).toBeTrue()
  expect(storage.save('beta', 'two')).toBeTrue()
  expect(JSON.parse(readFileSync(join(storage.directory, '_index.json'), 'utf8'))).toEqual({ alpha: `${hashOf('alpha')}.json`, beta: `${hashOf('beta')}.json` })
  const restored = new FileStorage(raw)
  expect(restored.load('alpha')).toEqual({ value: 1 })
  expect(restored.load('beta')).toBe('two')
  expect(restored.listKeys().sort()).toEqual(['alpha', 'beta'])
  expect(restored.delete('alpha')).toBeTrue()
  expect(restored.load('alpha')).toBeUndefined()
  expect(restored.clear()).toBe(1)
  expect(readdirSync(storage.directory).filter(e => e.endsWith('.json') && !e.startsWith('_index'))).toEqual([])
}))

test('two file storage instances on one directory merge their index writes instead of orphaning records', () => withTempDir(dir => {
  const root = join(dir, 'store')
  const first = new FileStorage(root)
  const second = new FileStorage(root)
  expect(first.save('from-first', 1)).toBeTrue()
  expect(second.save('from-second', 2)).toBeTrue()
  const merged = new FileStorage(root)
  expect(merged.load('from-first')).toBe(1)
  expect(merged.load('from-second')).toBe(2)
  expect(merged.listKeys().sort()).toEqual(['from-first', 'from-second'])
  expect(new FileStorage(root).delete('from-second')).toBeTrue()
  expect(second.save('from-second-again', 3)).toBeTrue()
  const after = new FileStorage(root)
  expect(after.load('from-second')).toBeUndefined()
  expect(after.load('from-first')).toBe(1)
  expect(after.load('from-second-again')).toBe(3)
}))

test("long-lived file storage instances see each other's writes through read operations", () => withTempDir(dir => {
  const root = join(dir, 'store')
  const first = new FileStorage(root)
  const second = new FileStorage(root)
  expect(first.exists('shared')).toBeFalse()
  expect(second.listKeys()).toEqual([])
  expect(first.save('shared', { writer: 'first' })).toBeTrue()
  expect(second.exists('shared')).toBeTrue()
  expect(second.load('shared')).toEqual({ writer: 'first' })
  expect(second.listKeys()).toEqual(['shared'])
  expect(second.save('shared', { writer: 'second' })).toBeTrue()
  expect(first.load('shared')).toEqual({ writer: 'second' })
  expect(first.listKeys()).toEqual(['shared'])
  expect(second.save('only-second', 2)).toBeTrue()
  expect(first.exists('only-second')).toBeTrue()
  expect(first.listKeys().sort()).toEqual(['only-second', 'shared'])
  expect(first.delete('shared')).toBeTrue()
  expect(second.exists('shared')).toBeFalse()
  expect(second.load('shared')).toBeUndefined()
  expect(second.listKeys()).toEqual(['only-second'])
}))

test('concurrent file storage index writers preserve every disjoint entry', () => withTempDir(async dir => {
  const root = join(dir, 'store')
  const workerPath = join(dir, 'writer.ts')
  writeFileSync(workerPath, `import { FileStorage } from ${JSON.stringify(storageModule)}\nconst [d, p] = process.argv.slice(2); const s = new FileStorage(d); for (let i = 0; i < 40; i += 1) s.save(p + i, i)\n`, 'utf8')
  const workers = Array.from({ length: 4 }, (_, i) => Bun.spawn({ cmd: [process.execPath, 'run', workerPath, root, `writer-${i}-`], stdout: 'pipe', stderr: 'pipe' }))
  const results = await Promise.all(workers.map(async w => ({ exitCode: await w.exited, stderr: await new Response(w.stderr).text() })))
  expect(results).toEqual(Array.from({ length: 4 }, () => ({ exitCode: 0, stderr: '' })))
  const restored = new FileStorage(root)
  expect(restored.listKeys()).toHaveLength(160)
  for (let w = 0; w < 4; w += 1) for (let i = 0; i < 40; i += 1) expect(restored.load(`writer-${w}-${i}`)).toBe(i)
}))

test('concurrent same-key file storage saves leave one complete indexed payload', () => withTempDir(async dir => {
  const root = join(dir, 'store')
  const workerPath = join(dir, 'same-key-writer.ts')
  const barrier = join(dir, 'start')
  writeFileSync(workerPath, `import { existsSync } from 'node:fs'\nimport { FileStorage } from ${JSON.stringify(storageModule)}\nconst [d, b, w] = process.argv.slice(2)\nwhile (!existsSync(b)) await Bun.sleep(1)\nif (!new FileStorage(d).save('shared-key', { writer: w, content: w.repeat(100_000) })) process.exit(2)\n`, 'utf8')
  const writers = ['a', 'b', 'c', 'd']
  const workers = writers.map(w => Bun.spawn({ cmd: [process.execPath, 'run', workerPath, root, barrier, w], stdout: 'pipe', stderr: 'pipe' }))
  writeFileSync(barrier, 'start', 'utf8')
  const results = await Promise.all(workers.map(async w => ({ exitCode: await w.exited, stderr: await new Response(w.stderr).text() })))
  expect(results).toEqual(writers.map(() => ({ exitCode: 0, stderr: '' })))
  const restored = new FileStorage(root)
  expect(restored.listKeys()).toEqual(['shared-key'])
  const val = restored.load('shared-key') as { writer: string; content: string }
  expect(writers).toContain(val.writer)
  expect(val.content).toBe(val.writer.repeat(100_000))
  expect(JSON.parse(readFileSync(join(root, '_index.json'), 'utf8'))).toEqual({ 'shared-key': `${hashOf('shared-key')}.json` })
}))

test('file storage recovers a stale lock and cleans payloads when index persistence fails', () => withTempDir(dir => {
  const root = join(dir, 'store')
  const storage = new FileStorage(root, { lockTimeoutMs: 50, staleLockMs: 1_000 })
  const lock = join(root, '_index.json.lock')
  mkdirSync(lock)
  const old = new Date(Date.now() - 60_000)
  utimesSync(lock, old, old)
  expect(storage.save('recovered', 1)).toBeTrue()
  expect(new FileStorage(root).load('recovered')).toBe(1)
  mkdirSync(lock)
  const hashes = () => readdirSync(root).filter(e => /^[0-9a-f]{32}\.json$/.test(e)).sort()
  const before = hashes()
  expect(storage.save('blocked', 2)).toBeFalse()
  expect(hashes()).toEqual(before)
  expect(new FileStorage(root).load('blocked')).toBeUndefined()
}))

test('a corrupt file index is backed up and rebuilt from scanned data files', () => withTempDir(dir => {
  const root = join(dir, 'store')
  const storage = new FileStorage(root)
  expect(storage.save('key-a', { a: 1 })).toBeTrue()
  expect(storage.save('key-b', 'b')).toBeTrue()
  writeFileSync(join(root, '_index.json'), '{{{ corrupt', 'utf8')
  const rebuilt = new FileStorage(root)
  expect(readdirSync(root).filter(e => e.startsWith('_index.json.corrupt-'))).toHaveLength(1)
  expect(rebuilt.listKeys().sort()).toEqual([hashOf('key-a'), hashOf('key-b')].sort())
  expect(rebuilt.load(hashOf('key-a'))).toEqual({ a: 1 })
  expect(rebuilt.load(hashOf('key-b'))).toBe('b')
  expect(rebuilt.clear()).toBe(2)
  expect(readdirSync(root).filter(e => /^[0-9a-f]{32}\.json$/.test(e))).toEqual([])
  expect(rebuilt.save('fresh', true)).toBeTrue()
  expect(new FileStorage(root).load('fresh')).toBeTrue()
}))

test('a wrong-shaped file index is also backed up and rebuilt', () => withTempDir(dir => {
  const root = join(dir, 'store')
  expect(new FileStorage(root).save('key', 42)).toBeTrue()
  writeFileSync(join(root, '_index.json'), JSON.stringify(['not', 'a', 'map']), 'utf8')
  const rebuilt = new FileStorage(root)
  expect(rebuilt.listKeys()).toEqual([hashOf('key')])
  expect(rebuilt.load(hashOf('key'))).toBe(42)
}))

test('SQLite storage warns and returns undefined for a corrupt row instead of throwing', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const storage = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(storage.save('good', { value: 1 })).toBeTrue()
  expect(storage.save('bad', 'will be corrupted')).toBeTrue()
  storage.close()
  const raw = new Database(path)
  raw.query('UPDATE memory SET data = ? WHERE key = ?').run('not json', 'bad')
  raw.close()
  const warnings: unknown[][] = []
  const orig = console.warn
  console.warn = (...args: unknown[]) => { warnings.push(args) }
  try {
    const reopened = new SQLiteStorage({ dbPath: path, writeEnabled: true })
    expect(reopened.load('bad')).toBeUndefined()
    expect(reopened.load('good')).toEqual({ value: 1 })
    expect(reopened.exists('bad')).toBeTrue()
    reopened.close()
  } finally { console.warn = orig }
  expect(warnings).toHaveLength(1)
  expect(String(warnings[0]?.[0])).toContain('bad')
}))

test('SQLite access updates wait through transient migration contention and remain atomic', () => withTempDir(async dir => {
  const path = join(dir, 'memory.db')
  const init = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(init.save('memory', { access_count: 4, content: 'preserved' })).toBeTrue()
  init.close()
  let blocker: Database | undefined = new Database(path)
  try {
    blocker.run('PRAGMA user_version = 0')
    blocker.run('BEGIN IMMEDIATE')
    const writer = Bun.spawn([
      process.execPath, '-e',
      `import { SQLiteStorage } from './src/memory/storage.ts'; const s = new SQLiteStorage({ dbPath: process.env.XERXES_CONTENTION_DB, writeEnabled: true }); try { const result = s.updateAccessState('memory', 3, '2026-08-03T00:00:00.000Z'); console.log(JSON.stringify({ result, value: s.load('memory') })) } finally { s.close() }`,
    ], { cwd: join(import.meta.dir, '..'), env: { ...process.env, XERXES_CONTENTION_DB: path }, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
    await Bun.sleep(80)
    expect(writer.exitCode).toBeNull()
    blocker.run('COMMIT'); blocker.close(); blocker = undefined
    const [stdout, stderr, exitCode] = await Promise.all([new Response(writer.stdout).text(), new Response(writer.stderr).text(), writer.exited])
    expect(exitCode, stderr).toBe(0)
    expect(JSON.parse(stdout)).toEqual({ result: 'updated', value: { access_count: 7, content: 'preserved', last_accessed: '2026-08-03T00:00:00.000Z' } })
  } finally { if (blocker) { try { blocker.run('ROLLBACK') } finally { blocker.close() } } }
}))

test('SQLite access updates fail atomically when contention outlasts the busy timeout', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const init = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(init.save('memory', { access_count: 4, content: 'preserved' })).toBeTrue()
  init.close()
  const blocker = new Database(path)
  let storage: SQLiteStorage | undefined
  try {
    blocker.run('BEGIN IMMEDIATE')
    storage = new SQLiteStorage({ dbPath: path, writeEnabled: true, busyTimeoutMs: 25 })
    expect(storage.updateAccessState('memory', 3, '2026-08-03T00:00:00.000Z')).toBe('failed')
    expect(storage.load('memory')).toEqual({ access_count: 4, content: 'preserved' })
  } finally { storage?.close(); try { blocker.run('ROLLBACK') } finally { blocker.close() } }
}))

test('SQLite storage applies ordered user_version migrations and skips them on reopen', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const s1 = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(s1.save('persisted', 'value')).toBeTrue()
  s1.close()
  expect(userVersion(path)).toBe(1)
  const s2 = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(s2.load('persisted')).toBe('value')
  s2.close()
  expect(userVersion(path)).toBe(1)
  const future = new Database(path); future.run('PRAGMA user_version = 99'); future.close()
  const s3 = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(s3.load('persisted')).toBe('value')
  s3.close()
  expect(userVersion(path)).toBe(99)
}))

test('SQLite storage migrates a legacy user_version=0 database with an existing memory table', () => withTempDir(dir => {
  const path = join(dir, 'memory.db')
  const legacy = new Database(path)
  legacy.run('CREATE TABLE memory (key TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)')
  legacy.query('INSERT INTO memory (key, data, created_at, updated_at) VALUES (?, ?, ?, ?)').run('legacy', JSON.stringify({ old: true }), 'then', 'then')
  legacy.close()
  const storage = new SQLiteStorage({ dbPath: path, writeEnabled: true })
  expect(storage.load('legacy')).toEqual({ old: true })
  expect(storage.save('new', [1, 2, 3])).toBeTrue()
  storage.close()
  expect(userVersion(path)).toBe(1)
}))

test('file storage save keeps its boolean contract when finally cleanup throws', () => withTempDir(dir => {
  const root = join(dir, 'store')
  const origRm = nodeFs.rmSync
  let cleanupAttempts = 0
  try {
    mock.module('node:fs', () => ({
      ...originalFs,
      rmSync: (p: string, opts?: { force?: boolean; recursive?: boolean }) => {
        if (typeof p === 'string' && !p.includes('_index.json') && (p.endsWith('.tmp') || p.endsWith('.replaced'))) {
          cleanupAttempts += 1
          throw new Error(`cleanup refused: ${p}`)
        }
        return origRm(p, opts)
      },
    }))
    const storage = new FileStorage(root)
    expect(storage.save('key', 'value')).toBeTrue()
    expect(cleanupAttempts).toBeGreaterThan(0)
    expect(storage.load('key')).toBe('value')
    expect(new FileStorage(root).load('key')).toBe('value')
  } finally { mock.module('node:fs', () => originalFs) }
}))

test('file storage delete and clear keep their committed index when backup cleanup fails', () => withTempDir(dir => {
  const root = join(dir, 'store')
  const origRm = nodeFs.rmSync
  let cleanupAttempts = 0
  try {
    mock.module('node:fs', () => ({
      ...originalFs,
      rmSync: (p: string, opts?: { force?: boolean; recursive?: boolean }) => {
        if (typeof p === 'string' && p.endsWith('.deleted')) { cleanupAttempts += 1; throw new Error(`cleanup refused: ${p}`) }
        return origRm(p, opts)
      },
    }))
    const storage = new FileStorage(root)
    expect(storage.save('a', 1)).toBeTrue()
    expect(storage.save('b', 2)).toBeTrue()
    expect(storage.delete('a')).toBeTrue()
    expect(cleanupAttempts).toBeGreaterThan(0)
    expect(storage.exists('a')).toBeFalse()
    expect(storage.load('a')).toBeUndefined()
    const afterDelete = new FileStorage(root)
    expect(afterDelete.listKeys().sort()).toEqual(['b'])
    expect(afterDelete.load('a')).toBeUndefined()
    expect(afterDelete.load('b')).toBe(2)
    expect(storage.clear()).toBe(1)
    expect(storage.listKeys()).toEqual([])
    expect(storage.exists('b')).toBeFalse()
    expect(new FileStorage(root).listKeys()).toEqual([])
  } finally { mock.module('node:fs', () => originalFs) }
}))

test('file storage validates lock ownership before removing a stale-looking lock', () => withTempDir(async dir => {
  const root = join(dir, 'store')
  const storage = new FileStorage(root, { lockTimeoutMs: 2_000, staleLockMs: 100 })
  const lock = join(root, '_index.json.lock')
  mkdirSync(lock)
  const old = new Date(Date.now() - 60_000)
  utimesSync(lock, old, old)
  const refresher = Bun.spawn([
    process.execPath, '-e',
    `const fs = require('node:fs'); const lock = process.argv[1]; const id = setInterval(() => { try { fs.utimesSync(lock, new Date(), new Date()) } catch { process.exit(0) } }, 25); setTimeout(() => { clearInterval(id); process.exit(0) }, 300);`,
    lock,
  ], { stdout: 'ignore', stderr: 'ignore' })
  await Bun.sleep(20)
  const before = Date.now()
  expect(storage.save('after-live', 42)).toBeTrue()
  expect(Date.now() - before).toBeGreaterThanOrEqual(200)
  await refresher.exited
  expect(new FileStorage(root).load('after-live')).toBe(42)
}))

test('file storage refreshes its lock during a long transaction so it is not stolen', () => withTempDir(async dir => {
  const root = join(dir, 'store')
  const workerPath = join(dir, 'holder.ts')
  const storage = new FileStorage(root, { lockTimeoutMs: 2_000, staleLockMs: 100 })
  writeFileSync(workerPath, `
    import { FileStorage } from ${JSON.stringify(storageModule)}; import { writeFileSync } from 'node:fs'
    const [root] = process.argv.slice(2)
    const s = new FileStorage(root, { lockTimeoutMs: 2_000, staleLockMs: 100 })
    ;(s as any).withIndexLock((touch: () => void) => {
      process.stdout.write('locked\\n')
      const end = Date.now() + 350
      while (Date.now() < end) { touch(); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10) }
      writeFileSync(root + '/holder-completed', 'complete')
    })
  `, 'utf8')
  const worker = Bun.spawn([process.execPath, 'run', workerPath, root], { stdout: 'pipe', stderr: 'pipe' })
  const reader = worker.stdout.getReader()
  try {
    const { value, done } = await reader.read()
    expect(done).toBe(false)
    expect(new TextDecoder().decode(value)).toContain('locked')
  } finally { reader.releaseLock() }
  expect(storage.save('key', 1)).toBeTrue()
  expect(nodeFs.existsSync(join(root, 'holder-completed'))).toBeTrue()
  const [stderr, exitCode] = await Promise.all([new Response(worker.stderr).text(), worker.exited])
  expect(exitCode, stderr).toBe(0)
  expect(new FileStorage(root).load('key')).toBe(1)
}))
