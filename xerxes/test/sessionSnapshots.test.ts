// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmodSync, existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { SnapshotManager } from '../src/session/snapshots.js'
import { withTempDir } from './support/tempWorkspace.js'

const withWs = (fn: (ctx: { dir: string; shadow: string; ws: string; snaps: SnapshotManager }) => Promise<void> | void, requireGit = false) =>
  withTempDir(async dir => {
    if (requireGit && !Bun.which('git')) return
    const ws = join(dir, 'workspace'), shadow = join(dir, 'shadow'); mkdirSync(ws)
    await fn({ dir, shadow, ws, snaps: new SnapshotManager(ws, { shadowRoot: shadow }) })
  })
type GitRunner = { runGitUnlocked(args: readonly string[], index?: string, max?: number): Promise<string> }
const patchGit = (snaps: SnapshotManager, wrap: (orig: GitRunner['runGitUnlocked'], args: readonly string[], index?: string, max?: number) => Promise<string>) => {
  const git = snaps as unknown as GitRunner, orig = git.runGitUnlocked.bind(snaps)
  git.runGitUnlocked = (args, index, max) => wrap(orig, args, index, max)
  return () => { git.runGitUnlocked = orig }
}
const read = (p: string) => readFileSync(p, 'utf8'), wr = (p: string, s: string) => writeFileSync(p, s, 'utf8')

test('snapshots exclude their own storage when it lives inside the workspace', () => withWs(async ({ ws }) => {
  const shadow = join(ws, 'private-state'), manager = new SnapshotManager(ws, { shadowRoot: shadow })
  wr(join(ws, 'a.txt'), 'original')
  const first = await manager.snapshot('first')
  wr(join(shadow, 'must-not-capture.txt'), 'private state'); wr(join(ws, 'a.txt'), 'changed')
  await manager.snapshot('second'); await manager.rollback(first.id)
  expect(read(join(shadow, 'must-not-capture.txt'))).toBe('private state')
  expect(read(join(ws, 'a.txt'))).toBe('original')
}))

test('snapshot records carry the session and turn they precede', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'turn zero'); await snaps.snapshot('turn-0', { sessionId: 'a1b2c3d4', turnIndex: 0 })
  wr(join(ws, 'a.txt'), 'turn one'); const second = await snaps.snapshot('turn-1', { sessionId: 'a1b2c3d4', turnIndex: 1 })
  await snaps.snapshot('turn-0', { sessionId: 'ffffffff', turnIndex: 0 })
  const manual = await snaps.snapshot('manual')
  expect(manual.sessionId).toBeUndefined(); expect(manual.turnIndex).toBeUndefined()
  expect(snaps.listForSession('a1b2c3d4').map(r => r.turnIndex)).toEqual([0, 1])
  expect(snaps.getForTurn('a1b2c3d4', 1)?.id).toBe(second.id)
  expect(snaps.getForTurn('a1b2c3d4', 9)).toBeUndefined(); expect(snaps.getForTurn('', 0)).toBeUndefined()
  wr(join(ws, 'a.txt'), 'agent damage'); await snaps.rollback(second.id)
  expect(read(join(ws, 'a.txt'))).toBe('turn one')
}, true))

test('concurrent managers serialize snapshots through one shadow repository', () => withWs(async ({ ws, shadow }) => {
  wr(join(ws, 'a.txt'), 'shared content')
  const records = await Promise.all(Array.from({ length: 8 }, (_, i) => new SnapshotManager(ws, { shadowRoot: shadow }).snapshot(`parallel-${i}`)))
  expect(new SnapshotManager(ws, { shadowRoot: shadow }).list()).toHaveLength(records.length)
  expect(new Set(records.map(r => r.id)).size).toBe(records.length)
  expect(new Set(records.map(r => r.commitSha)).size).toBe(records.length)
}, true))

test('separate processes serialize first snapshot initialization', () => withWs(async ({ dir, ws, shadow }) => {
  const realGit = Bun.which('git')!, bin = join(dir, 'bin'), gate = join(dir, 'init-gate')
  mkdirSync(bin); mkdirSync(gate); wr(join(ws, 'a.txt'), 'shared content')
  const gitWrapper = join(bin, 'git')
  wr(gitWrapper, `#!${process.execPath}\nimport { closeSync, openSync, readdirSync } from 'node:fs'\nimport { join } from 'node:path'\nconst args = process.argv.slice(2)\nif (args[0] === 'init') { closeSync(openSync(join(process.env.SNAPSHOT_INIT_GATE!, String(process.pid)), 'w')); const d = Date.now() + 150; while (readdirSync(process.env.SNAPSHOT_INIT_GATE!).length < 2 && Date.now() < d) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 2) }\nprocess.exit(Bun.spawnSync([process.env.REAL_GIT!, ...args], { cwd: process.cwd(), env: process.env, stdout: 'inherit', stderr: 'inherit' }).exitCode)\n`)
  chmodSync(gitWrapper, 0o755)
  const worker = join(dir, 'worker.ts')
  wr(worker, `import { SnapshotManager } from ${JSON.stringify(join(import.meta.dir, '../src/session/snapshots.ts'))}\nawait new SnapshotManager(process.argv[2]!, { shadowRoot: process.argv[3]! }).snapshot(process.argv[4]!)\n`)
  const env = { ...process.env, PATH: `${bin}:${process.env.PATH ?? ''}`, REAL_GIT: realGit, SNAPSHOT_INIT_GATE: gate }
  const results = await Promise.all(['process-one', 'process-two'].map(async l => {
    const c = Bun.spawn([process.execPath, worker, ws, shadow, l], { env, stdout: 'pipe', stderr: 'pipe' })
    return { exitCode: await c.exited, stderr: await new Response(c.stderr).text() }
  }))
  expect(results).toEqual([{ exitCode: 0, stderr: '' }, { exitCode: 0, stderr: '' }])
  expect(new SnapshotManager(ws, { shadowRoot: shadow }).list()).toHaveLength(2)
}, true))

test('an abandoned stale repository lock is recovered', () => withWs(async ({ ws, shadow, snaps }) => {
  wr(join(ws, 'a.txt'), 'content'); mkdirSync(shadow, { recursive: true })
  const lock = `${snaps.shadowDirectory}.lock`, stale = new Date(Date.now() - 120_000)
  wr(lock, '999999999\n'); utimesSync(lock, stale, stale)
  expect((await snaps.snapshot('after-stale-lock')).label).toBe('after-stale-lock')
  expect(existsSync(lock)).toBeFalse()
}, true))

test('reset waits behind an in-flight repository operation', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'content')
  await Promise.all([snaps.snapshot('in-flight'), snaps.reset()])
  expect(snaps.list()).toEqual([]); expect(existsSync(snaps.shadowDirectory)).toBeFalse()
}, true))

test('a retried turn resolves to its newest capture', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'first attempt'); await snaps.snapshot('turn-3', { sessionId: 'a1b2c3d4', turnIndex: 3 })
  wr(join(ws, 'a.txt'), 'second attempt'); const retry = await snaps.snapshot('turn-3', { sessionId: 'a1b2c3d4', turnIndex: 3 })
  expect(snaps.getForTurn('a1b2c3d4', 3)?.id).toBe(retry.id)
}, true))

test('records written before the session link stay readable and roll back', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'legacy content'); const record = await snaps.snapshot('legacy')
  wr(join(snaps.shadowDirectory, '_records.txt'), `${[record.id, record.label, record.commitSha, record.createdAt, record.workspaceDir].join('\t')}\n`)
  const [restored] = snaps.list()
  expect(restored?.id).toBe(record.id); expect(restored?.sessionId).toBeUndefined(); expect(restored?.turnIndex).toBeUndefined()
  wr(join(ws, 'a.txt'), 'changed'); await snaps.rollback(record.id)
  expect(read(join(ws, 'a.txt'))).toBe('legacy content')
}, true))

test('pruning keeps the session link on the rewritten records', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'one'); await snaps.snapshot('turn-0', { sessionId: 'a1b2c3d4', turnIndex: 0 })
  wr(join(ws, 'a.txt'), 'two'); const second = await snaps.snapshot('turn-1', { sessionId: 'a1b2c3d4', turnIndex: 1 })
  expect(await snaps.prune({ keep: 1 })).toBe(1)
  const retained = snaps.list()
  expect(retained).toHaveLength(1)
  expect(retained[0]).toMatchObject({ id: second.id, sessionId: 'a1b2c3d4', turnIndex: 1 })
}, true))

test('single-file restore leaves unrelated edits alone and can be undone', () => withWs(async ({ ws, snaps }) => {
  mkdirSync(join(ws, 'src')); wr(join(ws, 'src', 'damaged.txt'), 'good version'); wr(join(ws, 'keep.txt'), 'original')
  const snap = await snaps.snapshot('base', { sessionId: 'a1b2c3d4', turnIndex: 0 })
  wr(join(ws, 'src', 'damaged.txt'), 'agent damage'); wr(join(ws, 'keep.txt'), 'deliberate later edit'); wr(join(ws, 'added.txt'), 'new work')
  const restored = await snaps.restoreFile(snap.id, 'src/damaged.txt')
  expect(restored.path).toBe('src/damaged.txt'); expect(read(join(ws, 'src', 'damaged.txt'))).toBe('good version')
  expect(read(join(ws, 'keep.txt'))).toBe('deliberate later edit'); expect(existsSync(join(ws, 'added.txt'))).toBe(true)
  await snaps.rollback(restored.previous.id)
  expect(read(join(ws, 'src', 'damaged.txt'))).toBe('agent damage')
}, true))

test('single-file restore refuses untracked files and paths outside the workspace', () => withWs(async ({ dir, ws, snaps }) => {
  wr(join(dir, 'outside.txt'), 'do not touch'); wr(join(ws, 'a.txt'), 'content')
  const snap = await snaps.snapshot('base')
  await expect(snaps.restoreFile(snap.id, '../outside.txt')).rejects.toThrow(/escapes the snapshot workspace/)
  await expect(snaps.restoreFile(snap.id, 'never-existed.txt')).rejects.toThrow(/does not track never-existed.txt/)
  await expect(snaps.restoreFile('missing-ref', 'a.txt')).rejects.toThrow(/snapshot not found/)
  await expect(snaps.restoreFile(snap.id, '   ')).rejects.toThrow(/file path is required/)
  expect(snaps.list()).toHaveLength(1); expect(read(join(dir, 'outside.txt'))).toBe('do not touch')
}, true))

test('rollback preserves ignored files absent from its backup even when ignore rules change', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'tracked.txt'), 'before'); const target = await snaps.snapshot('target')
  wr(join(ws, 'tracked.txt'), 'edited'); wr(join(ws, '.gitignore'), 'local-data/\nprivate.log\n')
  mkdirSync(join(ws, 'local-data')); wr(join(ws, 'local-data', 'unsaved.txt'), 'irreplaceable')
  wr(join(ws, 'private.log'), 'ignored evidence'); wr(join(ws, 'new[1].txt'), 'backed up'); wr(join(ws, 'new1.txt'), 'also backed up')
  await snaps.rollback(target.id)
  expect(read(join(ws, 'tracked.txt'))).toBe('before'); expect(read(join(ws, 'local-data', 'unsaved.txt'))).toBe('irreplaceable')
  expect(read(join(ws, 'private.log'))).toBe('ignored evidence'); expect(existsSync(join(ws, 'new[1].txt'))).toBe(false); expect(existsSync(join(ws, 'new1.txt'))).toBe(false)
  await snaps.rollback(snaps.list().find(r => r.label === `pre-rollback:${target.id}`)!.id)
  expect(read(join(ws, 'new[1].txt'))).toBe('backed up'); expect(read(join(ws, 'private.log'))).toBe('ignored evidence')
}))

test('snapshot preview includes new files while preserving workspace and shadow index', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'before\n'); wr(join(ws, 'deleted.txt'), 'restore me\n'); wr(join(ws, '.gitignore'), '*.log\n')
  for (const args of [['init', '--quiet'], ['add', 'a.txt']]) expect(Bun.spawnSync(['git', ...args], { cwd: ws }).exitCode).toBe(0)
  const realIndex = readFileSync(join(ws, '.git', 'index')), record = await snaps.snapshot('target')
  const index = join(snaps.shadowDirectory, '.git', 'index'), before = readFileSync(index)
  wr(join(ws, 'a.txt'), 'after\n'); wr(join(ws, 'new.txt'), 'remove me\n'); wr(join(ws, 'ignored.log'), 'not captured'); rmSync(join(ws, 'deleted.txt'))
  const diff = await snaps.diff(record.id, true)
  for (const s of ['-after', '+before', '-remove me', '+restore me']) expect(diff).toContain(s)
  expect(diff).not.toContain('ignored.log')
  expect(readFileSync(index)).toEqual(before); expect(readFileSync(join(ws, '.git', 'index'))).toEqual(realIndex)
  expect(read(join(ws, 'a.txt'))).toBe('after\n'); expect(snaps.list()).toHaveLength(1)
  await expect(snaps.diff('missing-snapshot')).rejects.toThrow('not found')
}))

test('oversized snapshot previews fail explicitly and allow a later preview', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'before\n'); const record = await snaps.snapshot('target')
  wr(join(ws, 'a.txt'), 'a'.repeat(3 * 1024 * 1024))
  await expect(snaps.diff(record.id)).rejects.toThrow('output exceeded')
  wr(join(ws, 'a.txt'), 'small\n')
  expect(await snaps.diff(record.id)).toContain('+small'); expect(snaps.list()).toHaveLength(1)
}))

test.each(['edit', 'create', 'delete'] as const)('reviewed restore refuses a concurrent %s and accepts a fresh preview', change => withWs(async ({ ws, snaps }) => {
  const p = join(ws, 'a.txt'); wr(p, 'target\n'); const target = await snaps.snapshot('target')
  wr(p, 'reviewed\n'); const preview = await snaps.preview(target.id)
  if (change === 'edit') wr(p, 'concurrent\n'); if (change === 'create') wr(join(ws, 'new.txt'), 'concurrent\n'); if (change === 'delete') rmSync(p)
  await expect(snaps.rollback(target.id, preview.revision)).rejects.toThrow('preview is stale')
  if (change === 'delete') expect(existsSync(p)).toBe(false); else expect(read(p)).toBe(change === 'edit' ? 'concurrent\n' : 'reviewed\n')
  if (change === 'create') expect(read(join(ws, 'new.txt'))).toBe('concurrent\n')
  await snaps.rollback(target.id, (await snaps.preview(target.id)).revision)
  expect(read(p)).toBe('target\n')
}))

test('restore revisions cannot be reused for another snapshot target', () => withWs(async ({ ws, snaps }) => {
  const p = join(ws, 'a.txt'); wr(p, 'first'); const first = await snaps.snapshot('first')
  wr(p, 'second'); const second = await snaps.snapshot('second')
  await expect(snaps.rollback(second.id, (await snaps.preview(first.id)).revision)).rejects.toThrow('another target')
  expect(read(p)).toBe('second')
}))

test.each(['directory', 'file-parent', 'symlink-parent'] as const)('restore preflight preserves earlier files when a later target has a %s obstruction', obstruction => withWs(async ({ dir, ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'target'); mkdirSync(join(ws, 'z')); wr(join(ws, 'z', 'last.txt'), 'target last')
  const target = await snaps.snapshot('target'); wr(join(ws, 'a.txt'), 'keep my edits'); rmSync(join(ws, 'z'), { recursive: true })
  if (obstruction === 'directory') { mkdirSync(join(ws, 'z', 'last.txt'), { recursive: true }); wr(join(ws, 'z', 'last.txt', 'ignored.log'), 'unbacked data') }
  else if (obstruction === 'file-parent') wr(join(ws, 'z'), 'blocking file')
  else { mkdirSync(join(dir, 'outside')); wr(join(dir, 'outside', 'last.txt'), 'outside data'); symlinkSync(join(dir, 'outside'), join(ws, 'z')) }
  await expect(snaps.rollback(target.id)).rejects.toThrow('Restore refused')
  expect(read(join(ws, 'a.txt'))).toBe('keep my edits')
  await expect(snaps.restoreFile(target.id, 'z/last.txt')).rejects.toThrow('Restore refused')
  expect(snaps.list()).toHaveLength(1)
  if (obstruction === 'symlink-parent') expect(read(join(dir, 'outside', 'last.txt'))).toBe('outside data')
  if (obstruction === 'directory') expect(read(join(ws, 'z', 'last.txt', 'ignored.log'))).toBe('unbacked data')
}))

test('file-scoped preview restores a literal filename while preserving later unrelated edits', () => withWs(async ({ ws, snaps }) => {
  const filename = ' a[1].txt '; wr(join(ws, filename), 'target'); wr(join(ws, 'other.txt'), 'original other')
  const target = await snaps.snapshot('target'); wr(join(ws, filename), 'reviewed')
  const preview = await snaps.preview(target.id, true, filename)
  expect(preview.files).toContain(filename); expect(preview.action).toBe('restore')
  wr(join(ws, 'other.txt'), 'new unrelated edit'); await snaps.restoreFile(target.id, filename, preview.revision)
  expect(read(join(ws, filename))).toBe('target'); expect(read(join(ws, 'other.txt'))).toBe('new unrelated edit')
  wr(join(ws, filename), 'concurrent')
  await expect(snaps.restoreFile(target.id, filename, preview.revision)).rejects.toThrow('stale')
  expect(read(join(ws, filename))).toBe('concurrent')
  await expect(snaps.preview(target.id, true, '../outside')).rejects.toThrow('escapes')
}))

test('guarded file removal is explicit, backed up, and leaves unrelated files intact', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'other.txt'), 'target'); const target = await snaps.snapshot('target'); wr(join(ws, 'new.txt'), 'new file')
  const preview = await snaps.preview(target.id, true, 'new.txt')
  expect(preview.action).toBe('remove'); expect(preview.diff).toContain('-new file')
  wr(join(ws, 'other.txt'), 'unrelated'); const removed = await snaps.restoreFile(target.id, 'new.txt', preview.revision)
  expect(existsSync(join(ws, 'new.txt'))).toBe(false); expect(read(join(ws, 'other.txt'))).toBe('unrelated')
  await snaps.restoreFile(removed.previous.id, 'new.txt'); expect(read(join(ws, 'new.txt'))).toBe('new file')
  await expect(snaps.preview(target.id, true, 'absent.txt')).rejects.toThrow('absent')
}))

test('restore journals precede writes, persist failure details, and pin recovery backups during pruning', () => withWs(async ({ ws, shadow, snaps }) => {
  wr(join(ws, 'a.txt'), 'target'); const target = await snaps.snapshot('target'); wr(join(ws, 'a.txt'), 'original work')
  patchGit(snaps, async (orig, args, index, max) => {
    if (args[0] === 'checkout-index') {
      expect((await new SnapshotManager(ws, { shadowRoot: shadow }).restoreAttempts()).at(-1)?.phase).toBe('prepared')
      expect(read(join(ws, 'a.txt'))).toBe('original work'); wr(join(ws, 'a.txt'), 'partially restored')
      throw new Error('injected checkout failure')
    }
    return orig(args, index, max)
  })
  await expect(snaps.rollback(target.id)).rejects.toThrow('workspace may be partially changed')
  const fresh = new SnapshotManager(ws, { shadowRoot: shadow }), attempt = (await fresh.restoreAttempts()).at(-1)!
  expect(attempt.phase).toBe('failed'); expect(attempt.error).toContain('injected checkout failure'); expect(attempt.targetId).toBe(target.id)
  await fresh.prune({ keep: 0 }); expect(fresh.get(attempt.backupId)).toBeDefined(); expect(fresh.get(target.id)).toBeDefined()
  wr(join(fresh.shadowDirectory, '_restore-attempts.json'), JSON.stringify(Array.from({ length: 128 }, (_, i) => ({ ...attempt, id: i === 0 ? attempt.id : `pending-${i}` }))))
  await fresh.rollback(attempt.backupId); expect(read(join(ws, 'a.txt'))).toBe('original work')
  expect((await fresh.restoreAttempts()).at(-1)?.phase).toBe('completed')
  expect((await fresh.restoreAttempts()).find(r => r.id === attempt.id)?.phase).toBe('recovered')
}))

test('corrupt restore recovery metadata refuses mutation instead of hiding evidence', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'target'); const target = await snaps.snapshot('target'); wr(join(ws, 'a.txt'), 'keep current work')
  wr(join(snaps.shadowDirectory, '_restore-attempts.json'), '[{"phase":"invented"}]')
  await expect(snaps.rollback(target.id)).rejects.toThrow('Invalid restore recovery record')
  expect(read(join(ws, 'a.txt'))).toBe('keep current work')
  await expect(snaps.restoreAttempts()).rejects.toThrow('Invalid restore recovery record')
}))

test('a killed restore owner leaves recoverable prepared evidence and releases its dead-owner lock promptly', () => withWs(async ({ dir, ws, shadow }) => {
  const worker = join(dir, 'restore-owner.ts')
  wr(worker, `import { SnapshotManager } from ${JSON.stringify(join(import.meta.dir, '../src/session/snapshots.ts'))}; import { writeFileSync } from 'node:fs'; import { join } from 'node:path';
const ws = process.argv[2]!, m = new SnapshotManager(ws, { shadowRoot: process.argv[3]! });
writeFileSync(join(ws, 'a.txt'), 'target'); const target = await m.snapshot('target');
writeFileSync(join(ws, 'a.txt'), 'original work'); const orig = m.runGitUnlocked.bind(m);
m.runGitUnlocked = async (args, index, max) => { if (args[0] === 'checkout-index') { writeFileSync(join(ws, 'a.txt'), 'partially restored'); console.log(JSON.stringify((await m.restoreAttempts()).at(-1))); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 5000); } return orig(args, index, max); };
await m.rollback(target.id);`)
  const child = Bun.spawn([process.execPath, worker, ws, shadow], { stdout: 'pipe', stderr: 'pipe', timeout: 12000 })
  try {
    const reader = child.stdout.getReader(); let text = ''
    while (!text.includes('\n')) { const chunk = await reader.read(); if (chunk.done) throw new Error(`Restore child exited before checkpoint: ${await new Response(child.stderr).text()}`); text += new TextDecoder().decode(chunk.value) }
    reader.releaseLock()
    const cp = JSON.parse(text.split('\n')[0]!) as { id: string; backupId: string }
    child.kill('SIGKILL'); await child.exited
    const fresh = new SnapshotManager(ws, { shadowRoot: shadow })
    expect((await fresh.restoreAttempts()).find(r => r.id === cp.id)?.phase).toBe('prepared')
    expect(read(join(ws, 'a.txt'))).toBe('partially restored')
    await fresh.rollback(cp.backupId); expect(read(join(ws, 'a.txt'))).toBe('original work')
    expect((await fresh.restoreAttempts()).find(r => r.id === cp.id)?.phase).toBe('recovered')
  } finally { child.kill('SIGKILL'); await child.exited }
}), 15000)

test('failed recovery retries retain the original backup without growing unresolved journal records', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'original'); const backup = await snaps.snapshot('backup'); wr(join(ws, 'a.txt'), 'partial')
  const anchor = { id: 'anchor', targetId: 'original-target', backupId: backup.id, path: null, phase: 'failed' as const, updatedAt: new Date().toISOString() }
  wr(join(snaps.shadowDirectory, '_restore-attempts.json'), JSON.stringify([anchor]))
  let failure = 0
  const restore = patchGit(snaps, async (orig, args, index, max) => {
    if (args[0] === 'checkout-index') { wr(join(ws, 'a.txt'), `unknown partial write ${++failure}`); throw new Error('retry failure') }
    return orig(args, index, max)
  })
  for (let retry = 0; retry < 4; retry++) {
    await expect(snaps.rollback(backup.id)).rejects.toThrow('retry failure')
    const attempts = await snaps.restoreAttempts(); expect(attempts).toHaveLength(2); expect(attempts[0]).toEqual(anchor)
  }
  restore(); await snaps.rollback(backup.id); expect(read(join(ws, 'a.txt'))).toBe('original')
  expect((await snaps.restoreAttempts()).filter(r => r.phase === 'failed' || r.phase === 'prepared')).toHaveLength(0)
}))

test.each([false, true])('failed checkout reverses known target files and preserves concurrent content (conflict=%s)', conflict => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'a.txt'), 'target A'); wr(join(ws, 'b.txt'), 'target B'); wr(join(ws, 'added.txt'), 'target addition')
  const target = await snaps.snapshot('target')
  wr(join(ws, 'a.txt'), 'original A'); wr(join(ws, 'b.txt'), 'original B'); rmSync(join(ws, 'added.txt')); wr(join(ws, 'removed.txt'), 'original removed')
  patchGit(snaps, async (orig, args, index, max) => {
    const res = await orig(args, index, max)
    if (args[0] === 'checkout-index') { rmSync(join(ws, 'removed.txt')); if (conflict) wr(join(ws, 'b.txt'), 'concurrent work'); throw new Error('injected failure after target writes') }
    return res
  })
  await expect(snaps.rollback(target.id)).rejects.toThrow(conflict ? 'need review' : 'restored automatically')
  expect(read(join(ws, 'a.txt'))).toBe('original A'); expect(read(join(ws, 'b.txt'))).toBe(conflict ? 'concurrent work' : 'original B')
  expect(existsSync(join(ws, 'added.txt'))).toBe(false); expect(read(join(ws, 'removed.txt'))).toBe('original removed')
  expect((await snaps.restoreAttempts()).at(-1)?.phase).toBe(conflict ? 'failed' : 'reverted')
}))

test('failed selected-file removal restores its backed-up leaf automatically', () => withWs(async ({ ws, snaps }) => {
  wr(join(ws, 'other.txt'), 'unrelated'); const target = await snaps.snapshot('target'); wr(join(ws, 'new.txt'), 'recover this file')
  const preview = await snaps.preview(target.id, true, 'new.txt')
  patchGit(snaps, (orig, args, index, max) => args[0] === 'update-index' && args[1] === '--force-remove' ? Promise.reject(new Error('injected index write failure')) : orig(args, index, max))
  await expect(snaps.restoreFile(target.id, 'new.txt', preview.revision)).rejects.toThrow('restored automatically')
  expect(read(join(ws, 'new.txt'))).toBe('recover this file'); expect(read(join(ws, 'other.txt'))).toBe('unrelated')
  expect((await snaps.restoreAttempts()).at(-1)?.phase).toBe('reverted')
}))
