// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { validateToolArguments } from '../src/runtime/argumentValidation.js'
import { FILE_EDIT_TOOL_DEFINITION, editFile, readFile } from '../src/tools/fileTools.js'
import type { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const inWs = (run: (ws: string, paths: WorkspacePathResolver) => Promise<void>) =>
  withTempWorkspace(({ dir, paths }) => run(dir, paths), 'xerxes-harness-edit-')

const SRC = ['function a() {', '  return 1', '}', '', 'function b() {', '  return 2', '}', ''].join('\n')

test('batched edits apply atomically against the original content', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'm.ts'), SRC)
  const res = await editFile({ file_path: 'm.ts', edits: [
    { old_string: '  return 1', new_string: '  return 10' },
    { old_string: '  return 2', new_string: '  return 20' },
  ] }, paths)
  expect(res).toContain('Applied 2 of 2 edit(s)')
  expect(res).toContain('atomically')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toBe(SRC.replace('return 1', 'return 10').replace('return 2', 'return 20'))
}))

test('a failing edit in a batch applies nothing and names its index', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'm.ts'), SRC)
  const err = await editFile({ file_path: 'm.ts', edits: [
    { old_string: '  return 1', new_string: '  return 10' },
    { old_string: 'does not exist anywhere', new_string: 'x' },
  ] }, paths).then(() => '', (e: unknown) => String(e))
  expect(err).toContain('edits[1].old_string')
  expect(err).toContain('edit 1 of 2 failed, so no edits were applied')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toBe(SRC)
}))

test('overlapping batch edits are refused without changing the file', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'm.ts'), SRC)
  await expect(editFile({ file_path: 'm.ts', edits: [
    { old_string: 'function a() {\n  return 1', new_string: 'function a() {\n  return 9' },
    { old_string: '  return 1\n}', new_string: '  return 8\n}' },
  ] }, paths)).rejects.toThrow('edits 0 and 1 overlap')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toBe(SRC)
}))

test('edits may arrive as a JSON string or as a single object, and pass schema validation', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'm.ts'), SRC)
  const asString = JSON.stringify([{ old_string: '  return 1', new_string: '  return 11' }])
  expect(await editFile({ file_path: 'm.ts', edits: asString }, paths)).toContain('Applied 1 of 1 edit(s)')
  expect(await editFile({ file_path: 'm.ts', edits: { old_string: '  return 2', new_string: '  return 22' } }, paths)).toContain('Applied 1 of 1 edit(s)')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toContain('return 11')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toContain('return 22')
  const schema = FILE_EDIT_TOOL_DEFINITION.function.parameters
  expect(validateToolArguments('FileEditTool', { file_path: 'm.ts', edits: { old_string: 'a', new_string: 'b' } }, schema).ok).toBe(true)
  expect(validateToolArguments('FileEditTool', { file_path: 'm.ts', edits: [{ old_string: 'a', new_string: 'b' }] }, schema).ok).toBe(true)
  await expect(editFile({ file_path: 'm.ts', edits: '[{not json' }, paths)).rejects.toThrow('not valid JSON')
  await expect(editFile({ file_path: 'm.ts', edits: [], }, paths)).rejects.toThrow('at least one edit')
  await expect(editFile({ file_path: 'm.ts', old_string: 'x', new_string: 'y', edits: [{ old_string: 'a', new_string: 'b' }] }, paths)).rejects.toThrow('not both')
}))

test('an edit whose new_string is already present exactly once reports already applied and changes nothing', () => inWs(async (ws, paths) => {
  const done = SRC.replace('return 1', 'return 10')
  await Bun.write(join(ws, 'm.ts'), done)
  const res = await editFile({ file_path: 'm.ts', old_string: '  return 1\n', new_string: '  return 10\n' }, paths)
  expect(res).toContain('looks already applied')
  expect(res).toContain('line 2')
  expect(await Bun.file(join(ws, 'm.ts')).text()).toBe(done)
  // ambiguous: new_string appears twice -> still an error
  await Bun.write(join(ws, 'twice.ts'), 'value = 5\nvalue = 5\n')
  await expect(editFile({ file_path: 'twice.ts', old_string: 'value = 4', new_string: 'value = 5' }, paths)).rejects.toThrow('was not found exactly')
}))

test('a fragment of old_string that already exists once is NOT reported as already applied', () => inWs(async (ws, paths) => {
  const file = 'const r = foo(3, 4)\n'
  await Bun.write(join(ws, 'f.ts'), file)
  const err = await editFile({ file_path: 'f.ts', old_string: 'foo(1, 2)', new_string: 'foo(' }, paths).then(r => r, (e: unknown) => String(e))
  expect(err).not.toContain('already applied')
  expect(err).toContain('was not found exactly')
  // short, mid-line, not a fragment of old_string -> still not reported
  await expect(editFile({ file_path: 'f.ts', old_string: 'bar(9)', new_string: '3, 4' }, paths)).rejects.toThrow('was not found exactly')
  expect(await Bun.file(join(ws, 'f.ts')).text()).toBe(file)
  // a real full-line edit already on disk, without a trailing newline in new_string, is still reported
  const res = await editFile({ file_path: 'f.ts', old_string: 'const r = foo(1, 2)', new_string: 'const r = foo(3, 4)' }, paths)
  expect(res).toContain('looks already applied')
  expect(res).toContain('line 1')
}))

test('whitespace-tolerant fallback applies a unique re-indented match and keeps the file indentation', () => inWs(async (ws, paths) => {
  const file = ['class K {', '    run() {', '        const x = 1', '        return x', '    }', '}', ''].join('\n')
  await Bun.write(join(ws, 'k.ts'), file)
  const res = await editFile({ file_path: 'k.ts', old_string: 'const x = 1\nreturn x', new_string: 'const x = 2\nif (x) log(x)\nreturn x' }, paths)
  expect(res).toContain('line-trimmed whitespace at lines 3-4')
  expect(await Bun.file(join(ws, 'k.ts')).text()).toBe(['class K {', '    run() {', '        const x = 2', '        if (x) log(x)', '        return x', '    }', '}', ''].join('\n'))
}))

test('whitespace-tolerant fallback refuses when more than one location matches', () => inWs(async (ws, paths) => {
  const file = ['if (a) {', '  go()', '}', 'if (b) {', '    go()', '}', ''].join('\n')
  await Bun.write(join(ws, 'g.ts'), file)
  await expect(editFile({ file_path: 'g.ts', old_string: '\tgo()', new_string: '\tstop()' }, paths)).rejects.toThrow('found 2 locations')
  expect(await Bun.file(join(ws, 'g.ts')).text()).toBe(file)
}))

test('exact match and freshness guard are unchanged for batches', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'm.ts'), SRC)
  const ctx = { sessionId: 'harness-edit-fresh' }
  await expect(editFile({ file_path: 'm.ts', edits: [{ old_string: '  return 1', new_string: '  return 3' }] }, paths, ctx)).rejects.toThrow('requires reading')
  await readFile({ file_path: 'm.ts' }, paths, ctx)
  expect(await editFile({ file_path: 'm.ts', old_string: '  return 1', new_string: '  return 3' }, paths, ctx)).toContain('Applied 1 replacement(s) to m.ts.')
  expect(FILE_EDIT_TOOL_DEFINITION.function.description.length).toBeGreaterThan(240)
  expect(FILE_EDIT_TOOL_DEFINITION.function.description).toContain('edits=')
}))
