// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync, readdirSync, readFileSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import {
  FileStateTracker,
  describeChange,
  fileReadsForMetadata,
  fileStateTracker,
  guardedCreate,
  guardedWrite,
  hydrateFileReadsFromMetadata,
  isFileFreshnessEnforced,
  recordFileRead,
  setFileFreshnessEnforcement,
} from '../src/tools/fileState.js'
import { withTempDir } from './support/tempWorkspace.js'

const SESSION = 'session-a'
const inWs = (run: (ws: string) => Promise<void> | void) => withTempDir(run, 'xerxes-file-state-')
const recordCur = (tracker: FileStateTracker, path: string, partialView = false, session = SESSION): void => {
  const s = statSync(path)
  recordFileRead({ sessionId: session }, path, readFileSync(path, 'utf8'), { mtimeMs: s.mtimeMs, partialView, size: s.size }, tracker)
}
const extWrite = (path: string, content: string): void => {
  writeFileSync(path, content)
  const future = new Date(Date.now() + 5_000)
  utimesSync(path, future, future)
}
const gWrite = (
  path: string,
  transform: (cur: string) => string,
  opts: { mode?: 'targeted' | 'overwrite'; toolName?: string; sessionId?: string | undefined; tracker?: FileStateTracker } = {},
) => guardedWrite({
  absolutePath: path, displayPath: basename(path), mode: opts.mode ?? 'targeted',
  sessionId: 'sessionId' in opts ? opts.sessionId : SESSION,
  toolName: opts.toolName ?? (opts.mode === 'overwrite' ? 'WriteFile' : 'FileEditTool'), transform,
}, opts.tracker)

const withFile = (name: string, content: string, run: (ctx: { ws: string; path: string; tracker: FileStateTracker }) => void, opts?: { maxSnapshotBytes?: number }) =>
  inWs(ws => { const path = join(ws, name); writeFileSync(path, content); run({ ws, path, tracker: new FileStateTracker(opts) }) })

afterEach(() => { fileStateTracker.clear(); setFileFreshnessEnforcement(undefined) })

test('guardedWrite refuses a file the session never read and points at the kill switch', () => withFile('a.txt', 'one\n', ({ path, tracker }) => {
  expect(() => gWrite(path, () => 'two\n', { tracker })).toThrow('requires reading "a.txt" first — read the file, then retry')
  expect(() => gWrite(path, () => 'two\n', { tracker })).toThrow('XERXES_FILE_FRESHNESS=off')
  expect(readFileSync(path, 'utf8')).toBe('one\n')
}))

test('a recorded read unblocks the write and the post-write state unblocks the next one', () => withFile('a.txt', 'one\n', ({ path, tracker }) => {
  recordCur(tracker, path)
  const first = gWrite(path, cur => cur + 'two\n', { tracker })
  expect(first.changed).toBe(true); expect(first.staleNotice).toBeUndefined()
  expect(gWrite(path, cur => cur + 'three\n', { tracker }).previous).toBe('one\ntwo\n')
  expect(readFileSync(path, 'utf8')).toBe('one\ntwo\nthree\n')
}))

test('a rewrite that produced identical bytes is not drift even with a newer mtime', () => withFile('a.txt', 'stable\n', ({ path, tracker }) => {
  recordCur(tracker, path); extWrite(path, 'stable\n')
  expect(gWrite(path, () => 'rewritten\n', { mode: 'overwrite', tracker }).staleNotice).toBeUndefined()
  expect(readFileSync(path, 'utf8')).toBe('rewritten\n')
}))

test('a targeted edit on a drifted file proceeds and reports what changed', () => withFile('a.txt', 'alpha\nbeta\ngamma\n', ({ path, tracker }) => {
  recordCur(tracker, path); extWrite(path, 'alpha\nBETA CHANGED\ngamma\n')
  const { staleNotice } = gWrite(path, cur => cur.replace('gamma', 'GAMMA'), { tracker })
  for (const s of ['[stale-read] a.txt changed on disk', 'at line 2: -1 +1', '-beta', '+BETA CHANGED']) expect(staleNotice).toContain(s)
  expect(readFileSync(path, 'utf8')).toBe('alpha\nBETA CHANGED\nGAMMA\n')
}))

test('a whole-file overwrite of a drifted file is refused and carries the same report', () => withFile('a.txt', 'alpha\nbeta\n', ({ path, tracker }) => {
  recordCur(tracker, path); extWrite(path, 'alpha\nbeta rewritten by someone else\n')
  expect(() => gWrite(path, () => 'clobbered\n', { mode: 'overwrite', tracker })).toThrow('a whole-file write would discard those changes')
  expect(() => gWrite(path, () => 'clobbered\n', { mode: 'overwrite', tracker })).toThrow('+beta rewritten by someone else')
  expect(readFileSync(path, 'utf8')).toBe('alpha\nbeta rewritten by someone else\n')
}))

test('drift after a partial or binary read is refused because no cheap report exists', () => withFile('ranged.txt', 'one\ntwo\nthree\n', ({ ws, path, tracker }) => {
  recordCur(tracker, path, true); extWrite(path, 'one\ntwo\nthree\nfour\n')
  expect(() => gWrite(path, cur => cur.replace('one', 'ONE'), { tracker })).toThrow('your read covered only part of the file')
  const bin = join(ws, 'blob.bin'); writeFileSync(bin, 'head\u0000tail'); recordCur(tracker, bin); extWrite(bin, 'head\u0000tail changed')
  expect(() => gWrite(bin, cur => cur + '!', { tracker })).toThrow('cannot be summarised here')
}))

test('a file over the snapshot ceiling is still guarded but reported without a diff', () => withFile('big.txt', 'x'.repeat(200) + '\n', ({ path, tracker }) => {
  recordCur(tracker, path); extWrite(path, 'y'.repeat(300) + '\n')
  expect(() => gWrite(path, cur => cur + 'z', { tracker })).toThrow('cannot be summarised here')
}, { maxSnapshotBytes: 32 }))

test('the kill switch and a missing session both disable the freshness requirement', () => withFile('a.txt', 'one\n', ({ path, tracker }) => {
  expect(gWrite(path, () => 'two\n', { mode: 'overwrite', sessionId: undefined, tracker }).changed).toBe(true)
  setFileFreshnessEnforcement(false)
  expect(gWrite(path, () => 'three\n', { mode: 'overwrite', tracker }).changed).toBe(true)
  expect(readFileSync(path, 'utf8')).toBe('three\n')
}))

test('freshness enforcement resolves environment over the runtime setting', () => {
  expect(isFileFreshnessEnforced({})).toBe(true)
  setFileFreshnessEnforcement(false)
  expect(isFileFreshnessEnforced({})).toBe(false)
  expect(isFileFreshnessEnforced({ XERXES_FILE_FRESHNESS: 'on' })).toBe(true)
  expect(isFileFreshnessEnforced({ XERXES_FILE_FRESHNESS: 'nonsense' })).toBe(false)
  setFileFreshnessEnforcement(undefined)
  expect(isFileFreshnessEnforced({ XERXES_FILE_FRESHNESS: '0' })).toBe(false)
})

test('an unchanged transform leaves the file alone', () => withFile('a.txt', 'one\n', ({ path, tracker }) => {
  recordCur(tracker, path); const before = statSync(path).mtimeMs
  expect(gWrite(path, cur => cur, { toolName: 'find_and_replace', tracker }).changed).toBe(false)
  expect(statSync(path).mtimeMs).toBe(before)
}))

test('guardedCreate fails atomically when the path appeared after the existence check', () => withFile('race.txt', 'winner\n', ({ ws, path }) => {
  expect(() => guardedCreate({ absolutePath: path, content: 'loser\n', displayPath: 'race.txt', sessionId: SESSION })).toThrow('already exists; pass overwrite=true to replace it')
  expect(readFileSync(path, 'utf8')).toBe('winner\n')
  const fresh = join(ws, 'new.txt'); guardedCreate({ absolutePath: fresh, content: 'made\n', displayPath: 'new.txt', sessionId: SESSION })
  expect(gWrite(fresh, cur => cur + 'again\n').changed).toBe(true)
}))

test('the tracker bounds itself, keeps sessions apart, and exposes the session read list', () => inWs(ws => {
  const tracker = new FileStateTracker({ maxEntries: 2 })
  const paths = ['a.txt', 'b.txt', 'c.txt'].map(n => join(ws, n))
  for (const p of paths) { writeFileSync(p, p + '\n'); recordCur(tracker, p) }
  expect(tracker.size).toBe(2)
  expect(tracker.peek(SESSION, paths[0] ?? '')).toBeUndefined()
  expect(tracker.pathsForSession(SESSION).sort()).toEqual([paths[1] ?? '', paths[2] ?? ''].sort())
  recordCur(tracker, paths[1] ?? '', false, 'session-b')
  expect(tracker.pathsForSession('session-b')).toEqual([paths[1] ?? ''])
  expect(tracker.forget('session-b', paths[1] ?? '')).toBe(true)
  expect(tracker.clearSession(SESSION)).toBeGreaterThan(0)
  expect(tracker.size).toBe(0)
}))

test("other sessions reading or hydrating past the cap never evict a live session's reads", () => withFile('parent.ts', 'const parent = 1\n', ({ path, tracker }) => {
  recordCur(tracker, path)
  for (let c = 0; c < 6; c += 1) for (let f = 0; f < 50; f += 1) tracker.record(`subagent-${c}`, `/work/child-${c}/${f}.ts`, 'x', { mtimeMs: 1, partialView: false, size: 1 })
  const saved = Array.from({ length: 200 }, (_, i) => ({ path: `/saved/${i}.ts`, digest: 'd' + i, mtime_ms: 1, partial: false, size: 1 }))
  expect(hydrateFileReadsFromMetadata('resumed-session', { file_reads: saved }, tracker)).toBe(200)
  expect(fileReadsForMetadata(SESSION, tracker).map(e => e.path)).toEqual([path])
  expect(() => gWrite(path, cur => cur.replace('1', '2'), { tracker })).not.toThrow()
  expect(readFileSync(path, 'utf8')).toBe('const parent = 2\n')
}))

test('the process-wide ceiling drops whole idle sessions, never the active one', () => {
  const tracker = new FileStateTracker({ maxEntries: 2, maxTotalEntries: 4 })
  const read = (s: string, p: string) => tracker.record(s, p, p, { mtimeMs: 1, partialView: false, size: 1 })
  read('idle', '/a'); read('idle', '/b'); read('busy', '/c'); read('busy', '/d'); read('newest', '/e')
  expect(tracker.pathsForSession('idle')).toEqual([])
  expect(tracker.pathsForSession('busy')).toEqual(['/c', '/d'])
  expect(tracker.pathsForSession('newest')).toEqual(['/e'])
  expect(tracker.size).toBe(3)
})

test('describeChange trims the common head and tail and caps a long side', () => {
  expect(describeChange('a\nb\nc\n', 'a\nB\nc\n')).toBe('at line 2: -1 +1\n-b\n+B')
  const report = describeChange('head\ntail', ['head', ...Array.from({ length: 20 }, (_, i) => 'line ' + i), 'tail'].join('\n'))
  expect(report).toContain('at line 2: -0 +20'); expect(report).toContain('+… (8 more lines)')
  expect(describeChange('head\nshort', 'head\n' + 'z'.repeat(400))).toContain('…')
})

test('guardedWrite leaves the original intact when the transform throws', () => withFile('precious.txt', 'original bytes\n', ({ ws, path, tracker }) => {
  recordCur(tracker, path)
  expect(() => gWrite(path, () => { throw new Error('boom after read') }, { mode: 'overwrite', tracker })).toThrow('boom after read')
  expect(readFileSync(path, 'utf8')).toBe('original bytes\n')
  expect(readdirSync(ws).filter(n => n !== 'precious.txt')).toEqual([])
}))

test('a successful guardedWrite replaces content atomically without stray temp files', () => withFile('swap.txt', 'before\n', ({ ws, path, tracker }) => {
  recordCur(tracker, path)
  expect(gWrite(path, cur => cur.replace('before', 'after'), { tracker }).changed).toBe(true)
  expect(readFileSync(path, 'utf8')).toBe('after\n')
  expect(gWrite(path, cur => cur + 'again\n', { tracker }).changed).toBe(true)
  expect(readFileSync(path, 'utf8')).toBe('after\nagain\n')
  expect(readdirSync(ws).filter(n => n !== 'swap.txt')).toEqual([])
}))

test('guardedWrite preserves permission bits through the atomic rename', () => withFile('run.sh', '#!/bin/sh\necho one\n', ({ ws, path, tracker }) => {
  chmodSync(path, 0o755); recordCur(tracker, path); gWrite(path, cur => cur.replace('one', 'two'), { tracker })
  expect(readFileSync(path, 'utf8')).toBe('#!/bin/sh\necho two\n')
  expect(statSync(path).mode & 0o777).toBe(0o755)
  expect(readdirSync(ws).filter(n => n !== 'run.sh')).toEqual([])
  const secret = join(ws, 'secret.env'); writeFileSync(secret, 'TOKEN=a\n'); chmodSync(secret, 0o600); recordCur(tracker, secret)
  gWrite(secret, cur => cur.replace('a', 'b'), { tracker })
  expect(statSync(secret).mode & 0o777).toBe(0o600)
}))

test('read state serializes into session metadata without pinning file contents', () => {
  const tracker = new FileStateTracker()
  tracker.record(SESSION, '/tmp/one.ts', 'one', { mtimeMs: 111, partialView: false, size: 3 })
  tracker.record(SESSION, '/tmp/big.ts', 'huge', { mtimeMs: 222, partialView: true, size: 4 })
  const persisted = fileReadsForMetadata(SESSION, tracker)
  expect(persisted.map(e => e.path).sort()).toEqual(['/tmp/big.ts', '/tmp/one.ts'])
  expect(persisted.find(e => e.path === '/tmp/one.ts')).toMatchObject({ digest: expect.any(String), mtime_ms: 111, partial: false, size: 3 })
  expect(fileReadsForMetadata('other-session', tracker)).toEqual([])
  expect(fileReadsForMetadata(undefined, tracker)).toEqual([])
})

test('hydrated metadata restores the guard across a restart, minus the diff snapshots', () => withFile('resume.ts', 'const original = 1\n', ({ ws, path, tracker: first }) => {
  recordCur(first, path)
  const rehydrated = new FileStateTracker()
  expect(hydrateFileReadsFromMetadata(SESSION, { file_reads: fileReadsForMetadata(SESSION, first) }, rehydrated)).toBe(1)
  const rec = rehydrated.peek(SESSION, path)
  expect(rec?.digest).toBe(first.peek(SESSION, path)?.digest); expect(rec?.snapshot).toBeUndefined()
  expect(() => gWrite(path, cur => cur.replace('original', 'resumed'), { tracker: rehydrated })).not.toThrow()
  expect(readFileSync(path, 'utf8')).toBe('const resumed = 1\n')
  const never = join(ws, 'never.ts'); writeFileSync(never, 'x\n')
  expect(() => gWrite(never, () => 'y\n', { tracker: rehydrated })).toThrow('requires reading "never.ts" first')
}))

test('malformed persisted read state is ignored instead of poisoning the tracker', () => {
  const tracker = new FileStateTracker()
  expect(hydrateFileReadsFromMetadata(SESSION, undefined, tracker)).toBe(0)
  expect(hydrateFileReadsFromMetadata(SESSION, { file_reads: 'junk' }, tracker)).toBe(0)
  expect(hydrateFileReadsFromMetadata(SESSION, { file_reads: [null, 42, { path: '/tmp/no-digest.ts', mtime_ms: 1, size: 1 }, { path: '/tmp/ok.ts', digest: 'abc', mtime_ms: 5, partial: false, size: 10 }] }, tracker)).toBe(1)
  expect(tracker.peek(SESSION, '/tmp/ok.ts')?.size).toBe(10)
})

test('clearing read state — what compaction does — forces a fresh read before editing', () => withFile('compact.ts', 'before\n', ({ path, tracker }) => {
  recordCur(tracker, path); expect(tracker.clearSession(SESSION)).toBe(1)
  expect(() => gWrite(path, cur => cur.replace('before', 'after'), { tracker })).toThrow('requires reading "compact.ts" first')
  expect(readFileSync(path, 'utf8')).toBe('before\n')
  recordCur(tracker, path); expect(() => gWrite(path, cur => cur.replace('before', 'after'), { tracker })).not.toThrow()
}))
