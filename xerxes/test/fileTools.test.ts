// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { utimesSync } from 'node:fs'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { fileStateTracker, setFileFreshnessEnforcement } from '../src/tools/fileState.js'
import {
  DEFAULT_MAX_READ_FILE_BYTES,
  MAX_READ_WINDOW_CHARS,
  READ_FILE_DEFINITION,
  appendFile,
  editFile,
  readFile,
  resolveMaxReadFileBytes,
  setMaxReadFileBytes,
  writeFile,
} from '../src/tools/fileTools.js'
import type { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const inWs = (run: (ws: string, paths: WorkspacePathResolver) => Promise<void>) =>
  withTempWorkspace(({ dir, paths }) => run(dir, paths), 'xerxes-file-tools-')

async function extWrite(path: string, content: string): Promise<void> {
  await Bun.write(path, content)
  const future = new Date(Date.now() + 5_000)
  utimesSync(path, future, future)
}

afterEach(() => { setMaxReadFileBytes(undefined); setFileFreshnessEnforcement(undefined); fileStateTracker.clear() })

test('AppendFile rechecks the destination immediately before mutation', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'log.txt'), 'before\n')
  let rechecked = false
  const orig = paths.recheck.bind(paths)
  paths.recheck = async target => { rechecked = true; return orig(target) }
  await appendFile({ file_path: 'log.txt', lines: 'after' }, paths)
  expect(rechecked).toBeTrue()
}))

test('AppendFile counts as a fresh read, so the session can edit or rewrite the file afterwards', () => inWs(async (ws, paths) => {
  const ctx = { sessionId: 'session-append' }
  await Bun.write(join(ws, 'CHANGELOG.md'), '# Changes\n')
  await readFile({ file_path: 'CHANGELOG.md' }, paths, ctx)
  await appendFile({ file_path: 'CHANGELOG.md', lines: '- entry' }, paths, ctx)
  expect(await editFile({ file_path: 'CHANGELOG.md', old_string: '- entry', new_string: '- fixed entry' }, paths, ctx)).not.toContain('[stale-read]')
  await expect(writeFile({ file_path: 'CHANGELOG.md', content: '# Rewritten\n', overwrite: true }, paths, ctx)).resolves.toContain('overwrote')
  await appendFile({ file_path: 'notes/new.md', lines: 'first' }, paths, ctx)
  await expect(editFile({ file_path: 'notes/new.md', old_string: 'first', new_string: 'second' }, paths, ctx)).resolves.toBeString()
  expect(await Bun.file(join(ws, 'notes/new.md')).text()).toBe('second\n')
}))

test("AppendFile does not launder an outside change made after the session's read", () => inWs(async (ws, paths) => {
  const ctx = { sessionId: 'session-append-drift' }; const p = join(ws, 'shared.md')
  await Bun.write(p, 'one\n')
  await readFile({ file_path: 'shared.md' }, paths, ctx)
  await extWrite(p, 'one\nfrom elsewhere\n')
  await appendFile({ file_path: 'shared.md', lines: 'mine' }, paths, ctx)
  await expect(writeFile({ file_path: 'shared.md', content: 'replaced\n', overwrite: true }, paths, ctx)).rejects.toThrow('changed on disk after you read it')
}))

test('ReadFile refuses a one-line minified window that the line limit cannot bound', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'bundle.min.js'), 'a'.repeat(MAX_READ_WINDOW_CHARS + 1))
  const rej = readFile({ file_path: 'bundle.min.js' }, paths)
  await expect(rej).rejects.toThrow(String(MAX_READ_WINDOW_CHARS) + '-character ReadFile window ceiling')
  await expect(rej).rejects.toThrow('GrepTool')
  await expect(rej).rejects.toThrow('max_chars')
  await expect(readFile({ file_path: 'bundle.min.js', limit: 1 }, paths)).rejects.toThrow('window ceiling')
  const capped = await readFile({ file_path: 'bundle.min.js', max_chars: 1_000 }, paths)
  expect(capped).toContain('truncated by max_chars'); expect(capped.length).toBeLessThan(MAX_READ_WINDOW_CHARS)
}))

test('ReadFile refuses an oversized whole-file read and names the line limit that fits', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'wide.txt'), ('x'.repeat(49) + '\n').repeat(2_000))
  await expect(readFile({ file_path: 'wide.txt', limit: -1 }, paths)).rejects.toThrow('retry with limit=800')
  await expect(readFile({ file_path: 'wide.txt', limit: 2_000 }, paths)).rejects.toThrow('window ceiling')
  expect(await readFile({ file_path: 'wide.txt' }, paths)).toContain('Continue with offset=400, limit=400')
}))

test('a file over the whole-file ceiling is read in windows, and a window is enough to edit it', () => inWs(async (ws, paths) => {
  const body = Array.from({ length: 6_000 }, (_, i) => `def step_${i}(state):  # ${'pad'.repeat(12)}\n`).join('')
  expect(body.length).toBeGreaterThan(DEFAULT_MAX_READ_FILE_BYTES)
  await Bun.write(join(ws, 'trainer.py'), body)
  await expect(readFile({ file_path: 'trainer.py', limit: -1 }, paths)).rejects.toThrow('over the ' + DEFAULT_MAX_READ_FILE_BYTES + '-byte limit for a whole-file ReadFile read; read it in windows')
  const ctx = { sessionId: 'session-large' }
  expect(await readFile({ file_path: 'trainer.py', offset: 4_200, limit: 5 }, paths, ctx)).toContain('def step_4200(state):')
  expect(await editFile({ file_path: 'trainer.py', old_string: 'def step_4201(state):', new_string: 'def step_4201(state, resume=False):' }, paths, ctx)).toContain('Applied 1 replacement(s)')
  expect(await Bun.file(join(ws, 'trainer.py')).text()).toContain('def step_4201(state, resume=False):')
}))

test('ReadFile byte ceiling defaults low and resolves environment over runtime setting', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'huge.txt'), 'x'.repeat(DEFAULT_MAX_READ_FILE_BYTES + 1))
  await expect(readFile({ file_path: 'huge.txt', limit: -1 }, paths)).rejects.toThrow(String(DEFAULT_MAX_READ_FILE_BYTES) + '-byte limit for a whole-file ReadFile read')
  expect(resolveMaxReadFileBytes({})).toBe(DEFAULT_MAX_READ_FILE_BYTES)
  setMaxReadFileBytes(1_024)
  expect(resolveMaxReadFileBytes({})).toBe(1_024)
  expect(resolveMaxReadFileBytes({ XERXES_MAX_READ_FILE_BYTES: '4096' })).toBe(4_096)
  expect(resolveMaxReadFileBytes({ XERXES_MAX_READ_FILE_BYTES: 'not-a-number' })).toBe(1_024)
  setMaxReadFileBytes(undefined)
  expect(resolveMaxReadFileBytes({ XERXES_MAX_READ_FILE_BYTES: '0' })).toBe(DEFAULT_MAX_READ_FILE_BYTES)
  expect(() => setMaxReadFileBytes(0)).toThrow('positive integer')
}))

test('ReadFile documents the ceiling, the paths it accepts, and the recoverable outcomes', () => {
  const desc = READ_FILE_DEFINITION.function.description ?? ''
  for (const s of [String(MAX_READ_WINDOW_CHARS), String(DEFAULT_MAX_READ_FILE_BYTES), 'GrepTool', 'ListDir', 'no line-number prefix']) expect(desc).toContain(s)
})

test('FileEditTool retries a failed match against folded quotes and keeps the file typography', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'curly.ts'), 'const label = “ready”\n')
  const res = await editFile({ file_path: 'curly.ts', old_string: 'const label = "ready"', new_string: 'const label = "done"' }, paths)
  expect(res).toContain('Applied 1 replacement(s)'); expect(res).toContain('normalized quotes and spaces')
  expect(await Bun.file(join(ws, 'curly.ts')).text()).toBe('const label = “done”\n')
}))

test('FileEditTool folds non-breaking spaces and leaves an unrelated span untouched', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'spaces.md'), 'alpha beta\nplain gamma\n')
  await editFile({ file_path: 'spaces.md', old_string: 'alpha beta', new_string: 'alpha delta' }, paths)
  expect(await Bun.file(join(ws, 'spaces.md')).text()).toBe('alpha delta\nplain gamma\n')
  expect(await editFile({ file_path: 'spaces.md', new_string: 'alpha delta epsilon', old_string: 'alpha delta' }, paths)).toContain('normalized quotes and spaces')
  expect(await Bun.file(join(ws, 'spaces.md')).text()).toBe('alpha delta epsilon\nplain gamma\n')
}))

test('FileEditTool matches an LF edit against a CRLF file and writes CRLF back', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'crlf.txt'), 'one\r\ntwo\r\nthree\r\n')
  expect(await editFile({ file_path: 'crlf.txt', old_string: 'one\ntwo', new_string: 'ONE\nTWO' }, paths)).toContain('CRLF line endings')
  expect(await Bun.file(join(ws, 'crlf.txt')).text()).toBe('ONE\r\nTWO\r\nthree\r\n')
}))

test('FileEditTool keeps the ambiguity guard and the not-found error on the forgiving retry', () => inWs(async (ws, paths) => {
  const twice = '“a”\n“a”\n'; await Bun.write(join(ws, 'twice.txt'), twice)
  await expect(editFile({ file_path: 'twice.txt', old_string: '"a"', new_string: '"b"' }, paths)).rejects.toThrow('appears 2 times; provide more context or set replace_all=true')
  expect(await Bun.file(join(ws, 'twice.txt')).text()).toBe(twice)
  expect(await editFile({ file_path: 'twice.txt', old_string: '"a"', new_string: '"b"', replace_all: true }, paths)).toContain('Applied 2 replacement(s)')
  expect(await Bun.file(join(ws, 'twice.txt')).text()).toBe('“b”\n“b”\n')
  await expect(editFile({ file_path: 'twice.txt', old_string: 'never present', new_string: 'x' }, paths)).rejects.toThrow('was not found exactly')
}))

test('FileEditTool leaves an exact match on the fast path and does not fold intentional characters', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'exact.ts'), 'const straight = "keep"\n')
  expect(await editFile({ file_path: 'exact.ts', old_string: '"keep"', new_string: '“quoted”' }, paths)).not.toContain('normalized quotes')
  expect(await Bun.file(join(ws, 'exact.ts')).text()).toBe('const straight = “quoted”\n')
}))

test('FileEditTool refuses to edit a file this session never read, and proceeds after one read', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'edit.ts'), 'const a = 1\n')
  const ctx = { sessionId: 'session-edit' }; const edit = { file_path: 'edit.ts', new_string: 'const a = 2', old_string: 'const a = 1' }
  await expect(editFile(edit, paths, ctx)).rejects.toThrow('requires reading "edit.ts" first')
  expect(await Bun.file(join(ws, 'edit.ts')).text()).toBe('const a = 1\n')
  await readFile({ file_path: 'edit.ts' }, paths, ctx)
  expect(await editFile(edit, paths, ctx)).toContain('Applied 1 replacement(s)')
  expect(await Bun.file(join(ws, 'edit.ts')).text()).toBe('const a = 2\n')
}))

test('a targeted edit on a file changed since the read applies and reports the drift', () => inWs(async (ws, paths) => {
  const p = join(ws, 'notes.md'); await Bun.write(p, 'alpha\nbeta\ngamma\n'); const ctx = { sessionId: 'session-drift' }
  await readFile({ file_path: 'notes.md' }, paths, ctx); await extWrite(p, 'alpha\nbeta edited elsewhere\ngamma\n')
  const res = await editFile({ file_path: 'notes.md', new_string: 'GAMMA', old_string: 'gamma' }, paths, ctx)
  expect(res).toContain('[stale-read] notes.md changed on disk'); expect(res).toContain('+beta edited elsewhere'); expect(res).toContain('Applied 1 replacement(s)')
  expect(await Bun.file(p).text()).toBe('alpha\nbeta edited elsewhere\nGAMMA\n')
}))

test('WriteFile refuses to overwrite a file changed since the read but still creates new ones', () => inWs(async (ws, paths) => {
  const p = join(ws, 'config.json'); await Bun.write(p, '{"a":1}\n'); const ctx = { sessionId: 'session-write' }
  await readFile({ file_path: 'config.json' }, paths, ctx); await extWrite(p, '{"a":2}\n')
  await expect(writeFile({ content: '{"a":3}\n', file_path: 'config.json', overwrite: true }, paths, ctx)).rejects.toThrow('a whole-file write would discard those changes')
  expect(await Bun.file(p).text()).toBe('{"a":2}\n')
  expect(await writeFile({ content: 'new\n', file_path: 'fresh.txt' }, paths, ctx)).toContain('(created)')
}))

test('a ranged read is a partial view, so drift under it cannot be summarised away', () => inWs(async (ws, paths) => {
  const p = join(ws, 'long.txt'); await Bun.write(p, 'one\ntwo\nthree\nfour\n'); const ctx = { sessionId: 'session-partial' }
  await readFile({ file_path: 'long.txt', limit: 2, offset: 2 }, paths, ctx); await extWrite(p, 'one\ntwo\nthree\nfour\nfive\n')
  await expect(editFile({ file_path: 'long.txt', new_string: 'THREE', old_string: 'three' }, paths, ctx)).rejects.toThrow('your read covered only part of the file')
}))

test('the freshness kill switch restores the previous read-nothing-first behaviour', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'blind.txt'), 'before\n'); setFileFreshnessEnforcement(false)
  expect(await editFile({ file_path: 'blind.txt', new_string: 'after', old_string: 'before' }, paths, { sessionId: 'session-off' })).toContain('Applied 1 replacement(s)')
  expect(await Bun.file(join(ws, 'blind.txt')).text()).toBe('after\n')
}))

test('max_chars truncation lands under the window ceiling instead of contradicting it', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'generated.txt'), 'z'.repeat(60_000))
  const capped = await readFile({ file_path: 'generated.txt', limit: -1, max_chars: MAX_READ_WINDOW_CHARS }, paths)
  expect(capped).toContain('truncated by max_chars'); expect(capped.length).toBeLessThanOrEqual(MAX_READ_WINDOW_CHARS)
  const small = await readFile({ file_path: 'generated.txt', max_chars: 100 }, paths)
  expect(small.startsWith('z'.repeat(100))).toBe(true); expect(small).toContain('truncated by max_chars'); expect(small.length).toBeLessThanOrEqual(MAX_READ_WINDOW_CHARS)
}))

test('a max_chars above the window ceiling is clamped instead of self-contradicting', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'wide.txt'), 'w'.repeat(60_000))
  const huge = await readFile({ file_path: 'wide.txt', limit: -1, max_chars: 1_000_000 }, paths)
  expect(huge).toContain('truncated by max_chars'); expect(huge.length).toBeLessThanOrEqual(MAX_READ_WINDOW_CHARS)
  expect((await readFile({ file_path: 'wide.txt', limit: -1, max_chars: 500 }, paths)).startsWith('w'.repeat(500))).toBe(true)
  await expect(readFile({ file_path: 'wide.txt', limit: -1 }, paths)).rejects.toThrow(String(MAX_READ_WINDOW_CHARS) + '-character ReadFile window ceiling')
}))
