// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile as readDisk } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { validateToolArguments } from '../src/runtime/argumentValidation.js'
import { fileStateTracker } from '../src/tools/fileState.js'
import { FILE_EDIT_TOOL_DEFINITION, READ_FILE_DEFINITION, editFile, readFile } from '../src/tools/fileTools.js'
import type { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const file = { file_path: 'sample.txt' }
const marked = { ...file, anchors: true, limit: -1 }
const src = 'start\r\nsame\r\ninside\r\nsame\r\nend'
const inWs = (run: (path: string, paths: WorkspacePathResolver, ctx: { sessionId: string }) => Promise<void>) =>
  withTempWorkspace(async ({ dir, paths }) => {
    const path = join(dir, file.file_path)
    await Bun.write(path, src)
    try { await run(path, paths, { sessionId: dir }) } finally { fileStateTracker.clearSession(dir) }
  }, 'xerxes-anchors-')

function tags(view: string): string[] {
  const matches = [...view.matchAll(/^([1-9]\d*#[0-9a-f]{12})\|/gm)]
  expect(matches.length).toBeGreaterThan(0)
  return matches.map(m => m[1]!)
}

test('anchored recovery is discoverable after ambiguous and missing matches; defaults remain literal', () => inWs(async (path, paths, ctx) => {
  expect(await readFile(file, paths, ctx)).toBe(src)
  for (const old_string of ['same', 'absent']) {
    await expect(editFile({ ...file, old_string, new_string: 'other' }, paths, ctx)).rejects.toThrow('anchors=true')
  }
  expect(validateToolArguments('ReadFile', marked, READ_FILE_DEFINITION.function.parameters).ok).toBe(true)
  const view = await readFile(marked, paths, ctx)
  const ids = tags(view)
  expect(ids).toHaveLength(5)
  expect(view).toContain(`${ids[3]}|same`)
  const args = { ...file, anchor: ids[3]!, new_string: 'other\nmore\n' }
  expect(validateToolArguments('FileEditTool', args, FILE_EDIT_TOOL_DEFINITION.function.parameters).ok).toBe(true)
  expect(await editFile(args, paths, ctx)).toContain('line 4')
  const changed = 'start\r\nsame\r\ninside\r\nother\r\nmore\r\nend'
  expect(await readDisk(path, 'utf8')).toBe(changed)
  expect(fileStateTracker.peek(ctx.sessionId, await paths.resolve(file.file_path))?.snapshot).toBe(changed)
  await expect(editFile(args, paths, ctx)).rejects.toThrow('anchors=true')
}))

test('inclusive range, deletion, BOM, mixed endings and missing final newline', () => inWs(async (path, paths, ctx) => {
  await Bun.write(path, '\uFEFFstart\nsame\r\ninside\r\nsame\r\nend')
  let ids = tags(await readFile(marked, paths, ctx))
  await editFile({ ...file, anchor: `${ids[1]}-${ids[3]}`, new_string: 'a\nb' }, paths, ctx)
  expect(await readDisk(path, 'utf8')).toBe('\uFEFFstart\na\r\nb\r\nend')
  ids = tags(await readFile(marked, paths, ctx))
  await editFile({ ...file, anchor: ids[0]!, new_string: '' }, paths, ctx)
  expect(await readDisk(path, 'utf8')).toBe('\uFEFFa\r\nb\r\nend')
  ids = tags(await readFile(marked, paths, ctx))
  await editFile({ ...file, anchor: ids[2]!, new_string: 'last\nline' }, paths, ctx)
  expect(await readDisk(path, 'utf8')).toBe('\uFEFFa\r\nb\r\nlast\r\nline')
}))

test('tags bind both endpoints to file, position and whole snapshot, even after a fresh reread', () => inWs(async (path, paths, ctx) => {
  const ids = tags(await readFile(marked, paths, ctx))
  const range = `${ids[1]}-${ids[3]}`
  const other = { file_path: 'other.txt' }
  await Bun.write(join(ctx.sessionId, other.file_path), src)
  await readFile({ ...marked, ...other }, paths, ctx)
  await expect(editFile({ ...other, anchor: range, new_string: 'x' }, paths, ctx)).rejects.toThrow('anchors=true')
  for (const changed of [src.replace('inside', 'INSIDE'), src.replace('end', 'END')]) {
    await Bun.write(path, changed)
    await expect(editFile({ ...file, anchor: range, new_string: 'x' }, paths, ctx)).rejects.toThrow()
    const current = tags(await readFile(marked, paths, ctx))
    for (const anchor of [range, `${current[1]}-${ids[3]}`, `${ids[1]}-${current[3]}`, current[1]!.replace(/^2/, '4')]) {
      await expect(editFile({ ...file, anchor, new_string: 'x' }, paths, ctx)).rejects.toThrow('anchors=true')
    }
    expect(await readDisk(path, 'utf8')).toBe(changed)
  }
}))

test('partial and truncated reads cannot issue or authorize anchors, including prefix overhead', () => inWs(async (path, paths, ctx) => {
  const anchor = tags(await readFile(marked, paths, ctx))[1]!
  for (const options of [{ limit: 1 }, { offset: 1 }, { max_chars: src.length }]) {
    await expect(readFile({ ...marked, ...options }, paths, ctx)).rejects.toThrow(/anchor/i)
  }
  for (const options of [{ limit: 2 }, { max_chars: 2 }]) {
    await readFile({ ...file, ...options }, paths, ctx)
    await expect(editFile({ ...file, anchor, new_string: 'x' }, paths, ctx)).rejects.toThrow('anchors=true')
  }
  expect(await readDisk(path, 'utf8')).toBe(src)
  await Bun.write(path, 'x\n'.repeat(3000))
  await expect(readFile(marked, paths, ctx)).rejects.toThrow(/anchor/i)
}))

test('invalid, reversed, conflicting and no-op edits never fall back to another edit strategy', () => inWs(async (path, paths, ctx) => {
  const ids = tags(await readFile(marked, paths, ctx))
  const anchor = ids[1]!
  const bad: JsonObject[] = [
    { anchor }, { anchor, new_string: 'same' }, { anchor, new_string: 'x', old_string: 'start' },
    { anchor, new_string: '\uD800' }, { anchor, new_string: 'x', anchor_end: ids[2]! },
    { anchor, new_string: 'x', replace_all: true }, { anchor, new_string: 'x', edit_mode: 'whole_file' },
    { anchor, edits: [{ old_string: 'start', new_string: 'x' }] },
    { edits: [{ anchor, old_string: 'start', new_string: 'x' }] },
    ...['', '2', '2#abc', `0${anchor}`, `${anchor}-`, `${ids[2]}-${anchor}`, `${anchor}junk`, `${anchor}\n`, '999#000000000000'].map(anchor => ({ anchor, new_string: 'x' })),
  ]
  for (const args of bad) await expect(editFile({ ...file, ...args }, paths, ctx)).rejects.toThrow()
  await expect(editFile({ file_path: '../escape', anchor, new_string: 'x' }, paths, ctx)).rejects.toThrow()
  expect(await readDisk(path, 'utf8')).toBe(src)
}))

test('same-snapshot concurrent writes cannot both commit; guarded winner invalidates all other tags', () => inWs(async (path, paths, ctx) => {
  const ids = tags(await readFile(marked, paths, ctx))
  const results = await Promise.allSettled([ids[1]!, ids[3]!].map(anchor => editFile({ ...file, anchor, new_string: 'ok' }, paths, ctx)))
  expect(results.filter(result => result.status === 'fulfilled')).toHaveLength(1)
  expect([src.replace('same', 'ok'), src.replace('same\r\nend', 'ok\r\nend')]).toContain(await readDisk(path, 'utf8'))
}))

test('anchors require the issuing session while ordinary tools remain stateless', () => inWs(async (path, paths, ctx) => {
  const ids = tags(await readFile(marked, paths, ctx))
  const args = { ...file, anchor: ids[1]!, new_string: 'no' }
  await expect(editFile(args, paths)).rejects.toThrow(/session/i)
  await expect(readFile(marked, paths)).rejects.toThrow(/session/i)
  const other = { sessionId: ctx.sessionId + '-other' }
  try {
    await expect(editFile(args, paths, other)).rejects.toThrow()
    await readFile(marked, paths, other)
    await expect(editFile(args, paths, other)).rejects.toThrow('anchors=true')
  } finally { fileStateTracker.clearSession(other.sessionId) }
  expect(await readFile(file, paths)).toBe(src)
  await editFile({ ...file, old_string: 'start', new_string: 'yes' }, paths)
  expect(await readDisk(path, 'utf8')).toBe(src.replace('start', 'yes'))
}))
