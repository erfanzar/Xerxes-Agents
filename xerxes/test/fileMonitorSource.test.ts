// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { utimesSync, writeFileSync } from 'node:fs'
import { mkdir, rename, stat, symlink, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { nativeFileMonitorSource } from '../src/runtime/fileMonitorSource.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

type Ev = { text: string; identity: string }
const withFixture = (fn: (root: string, file: string) => Promise<void>) =>
  withTempDir(async root => { const file = join(root, 'watched.txt'); await writeFile(file, 'a'); await fn(root, file) }, 'xerxes-file-monitor-')
const nextEvent = async (events: Ev[], timeoutMs = 1_000): Promise<Ev> => { await waitUntil(() => events.length > 0, timeoutMs, 5); return events.shift()! }
const waitForError = (errors: unknown[], text: string) => waitUntil(() => errors.some(e => String(e).includes(text)), 2_000, 10)
const withOpen = async (root: string, target: string, onEv: (e: Ev) => void, onErr: (e: unknown) => void, fn: (m: Awaited<ReturnType<typeof nativeFileMonitorSource.open>>) => Promise<void>, sig?: AbortSignal) => {
  const m = await nativeFileMonitorSource.open(root, target, onEv, onErr, sig); try { await fn(m) } finally { m.close() }
}

test('file monitor reports changes, atomic replacement, deletion, and recreation without initial event', () =>
  withFixture(async (root, file) => {
    const events: Ev[] = []
    await withOpen(root, 'watched.txt', e => events.push(e), err => { throw err }, async () => {
      expect(events).toEqual([])
      await writeFile(file, 'b'); const changed = await nextEvent(events)
      expect(JSON.parse(changed.text)).toMatchObject({ event: 'changed', path: 'watched.txt' })
      const rep = join(root, 'replacement.txt'); await writeFile(rep, 'c'); await rename(rep, file)
      expect(JSON.parse((await nextEvent(events)).text)).toMatchObject({ event: 'changed', path: 'watched.txt' })
      await unlink(file); const deleted = await nextEvent(events)
      expect(JSON.parse(deleted.text)).toMatchObject({ event: 'deleted', path: 'watched.txt' }); expect(deleted.identity).not.toBe(changed.identity)
      await writeFile(file, 'd'); expect(JSON.parse((await nextEvent(events)).text)).toMatchObject({ event: 'recreated', path: 'watched.txt' })
    })
  }))

test('file monitor rejects lexical traversal and closes when parent directory is replaced', () =>
  withTempDir(async root => {
    const nested = join(root, 'nested'), errors: unknown[] = []; await mkdir(nested); await writeFile(join(nested, 'watched.txt'), 'a')
    await expect(nativeFileMonitorSource.open(root, '../watched.txt', () => undefined, e => errors.push(e))).rejects.toThrow(/traversal|inside/)
    await withOpen(root, 'nested/watched.txt', () => undefined, e => errors.push(e), async () => {
      await rename(nested, join(root, 'old-nested')); await mkdir(nested); await writeFile(join(nested, 'watched.txt'), 'b')
      await waitForError(errors, 'parent directory was replaced')
    })
  }, 'xerxes-file-monitor-parent-'))

test('file monitor rejects a symlink swap outside the workspace after opening', () =>
  withFixture((root, file) => withTempDir(async outside => {
    const errors: unknown[] = [], events: Ev[] = []
    await withOpen(root, file, e => events.push(e), e => errors.push(e), async () => {
      await unlink(file); await nextEvent(events); await symlink(join(outside, 'secret.txt'), file); await writeFile(join(outside, 'secret.txt'), 'secret')
      await waitForError(errors, 'outside')
    })
  }, 'xerxes-file-monitor-swap-')))

test('file monitor allows A to B to A transitions', () =>
  withFixture(async (root, file) => {
    const events: Ev[] = []
    await withOpen(root, file, e => events.push(e), err => { throw err }, async () => {
      await writeFile(file, 'b'); const first = await nextEvent(events); await writeFile(file, 'a'); const second = await nextEvent(events)
      expect(first.identity).not.toBe(second.identity)
    })
  }))

test('file monitor detects same-size content changes with an identical metadata signature', () =>
  withFixture(async (root, file) => {
    const events: Ev[] = [], ts = new Date('2024-01-01T00:00:00Z'); utimesSync(file, ts, ts)
    const initial = await stat(file), sig = (i: Awaited<ReturnType<typeof stat>>) => `${i.dev}:${i.ino}:${i.size}:${i.mtimeMs}`
    await withOpen(root, file, e => events.push(e), err => { throw err }, async () => {
      const replace = (text: string) => { writeFileSync(file, text); utimesSync(file, ts, ts) }
      replace('b'); expect(sig(await stat(file))).toBe(sig(initial)); const first = await nextEvent(events)
      replace('a'); expect(sig(await stat(file))).toBe(sig(initial)); const second = await nextEvent(events)
      expect(first.identity).not.toBe(second.identity); expect(JSON.parse(first.text)).toMatchObject({ event: 'changed', path: 'watched.txt' })
      expect(JSON.parse(second.text)).toEqual({ event: 'changed', path: 'watched.txt', size: 1, mtime_ms: initial.mtimeMs })
      await Bun.sleep(250); expect(events).toEqual([])
    })
  }))

test('large-file content checks sample the head and tail, not an unbounded interior', () =>
  withFixture(async (root, file) => {
    const events: Ev[] = [], content = Buffer.alloc(256 * 1024), ts = new Date('2024-01-01T00:00:00Z')
    const replace = () => { writeFileSync(file, content); utimesSync(file, ts, ts) }; replace()
    await withOpen(root, file, e => events.push(e), err => { throw err }, async () => {
      content[128 * 1024] = 1; replace(); await Bun.sleep(350); expect(events).toEqual([])
      content[0] = 1; replace(); const head = await nextEvent(events); content[content.length - 1] = 1; replace(); const tail = await nextEvent(events)
      expect(head.identity).not.toBe(tail.identity); expect(JSON.parse(tail.text)).toMatchObject({ event: 'changed', size: content.length })
    })
  }))

test('file monitor resolves an internal symlink once and watches its canonical target', () =>
  withTempDir(async root => {
    const targetDir = join(root, 'targets'), target = join(targetDir, 'watched.txt'), link = join(root, 'watched.txt'), events: Ev[] = []
    await mkdir(targetDir); await writeFile(target, 'a'); await symlink(target, link)
    await withOpen(root, link, e => events.push(e), err => { throw err }, async m => {
      expect(m.path.endsWith('/targets/watched.txt')).toBe(true); await writeFile(target, 'b')
      expect(JSON.parse((await nextEvent(events)).text)).toMatchObject({ event: 'changed', path: 'targets/watched.txt' })
    })
  }, 'xerxes-file-monitor-link-'))

test('file monitor closes on abort, rejects symlink escapes, and reports watcher errors through cleanup', () =>
  withFixture((root, file) => withTempDir(async outside => {
    const escape = join(root, 'escape.txt'); await symlink(join(outside, 'secret.txt'), escape); await writeFile(join(outside, 'secret.txt'), 'secret')
    await expect(nativeFileMonitorSource.open(root, escape, () => undefined, () => undefined)).rejects.toThrow(/outside|regular/)
    const controller = new AbortController(), events: Ev[] = []
    await withOpen(root, file, e => events.push(e), () => { throw new Error('unexpected watcher error') }, async () => {
      controller.abort(); await writeFile(file, 'after abort'); await Bun.sleep(100); expect(events).toEqual([])
    }, controller.signal)
  }, 'xerxes-file-monitor-outside-')))

test('file monitor rejects a signal already aborted before asynchronous setup', () =>
  withFixture(async (root, file) => {
    const controller = new AbortController(); controller.abort(new Error('setup cancelled'))
    await expect(nativeFileMonitorSource.open(root, file, () => undefined, () => undefined, controller.signal)).rejects.toThrow('setup cancelled')
  }))
