// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { expect, test } from 'bun:test'

import { FunctionExecutionError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerDataTools } from '../src/tools/dataTools.js'
import { registerSystemTools } from '../src/tools/systemTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'
import { withEnv, withTempWorkspace } from './support/tempWorkspace.js'

const ctx = { metadata: {} }
const execJson = async (reg: ToolRegistry, name: string, args: JsonObject): Promise<JsonObject> =>
  JSON.parse(await reg.execute(toolCall(name, args), ctx)) as JsonObject
const withDataTools = (run: (ws: string, reg: ToolRegistry) => Promise<void>) =>
  withTempWorkspace(async ({ dir, paths }) => { const reg = new ToolRegistry(); registerDataTools(reg, paths); await run(dir, reg) }, 'xerxes-bun-data-tools-')

test('JSONProcessor keeps JSON file operations inside the workspace and queries nested records', () => withDataTools(async (_ws, reg) => {
  const saved = await execJson(reg, 'JSONProcessor', { operation: 'save', file_path: 'state/settings.json', data: { users: [{ name: 'Ada', roles: ['admin'] }] } })
  expect(saved.success).toBeTrue(); expect(saved.file_path).toBe('state/settings.json')
  const loaded = await execJson(reg, 'JSONProcessor', { operation: 'load', file_path: 'state/settings.json' })
  expect(loaded.data).toEqual({ users: [{ name: 'Ada', roles: ['admin'] }] })
  if (loaded.data === undefined) throw new Error('JSONProcessor load did not return data')
  expect((await execJson(reg, 'JSONProcessor', { operation: 'query', data: loaded.data, query: 'users[0].roles.0' })).result).toBe('admin')
  await expect(reg.execute(toolCall('JSONProcessor', { operation: 'save', file_path: '../outside.json', data: { outside: true } }), ctx)).rejects.toBeInstanceOf(FunctionExecutionError)
}))

test('JSON and CSV processors reject oversized whole-file inputs before parsing', () => withDataTools(async (ws, reg) => {
  await Bun.write(join(ws, 'large.json'), ' '.repeat(10_000_001))
  await expect(reg.execute(toolCall('JSONProcessor', { operation: 'load', file_path: 'large.json' }), ctx)).rejects.toThrow('whole-file data limit')
}))

test('CSVProcessor handles quoted cells, read limits, conversion, and analysis', () => withDataTools(async (_ws, reg) => {
  expect((await execJson(reg, 'CSVProcessor', { operation: 'write', file_path: 'reports/people.csv', data: [{ age: 30, name: 'Ada', note: 'comma, kept' }, { age: 31, name: 'Grace', note: 'plain' }] })).rows_written).toBe(2)
  const read = await execJson(reg, 'CSVProcessor', { operation: 'read', file_path: 'reports/people.csv', max_rows: 1 })
  expect(read.count).toBe(1); expect(read.data).toEqual([{ age: '30', name: 'Ada', note: 'comma, kept' }])
  expect((await execJson(reg, 'CSVProcessor', { operation: 'convert', file_path: 'reports/people.csv' })).count).toBe(2)
  const analyzed = await execJson(reg, 'CSVProcessor', { operation: 'analyze', file_path: 'reports/people.csv' })
  expect(analyzed.headers).toEqual(['age', 'name', 'note']); expect(analyzed.total_rows).toBe(3)
}))

test('text, conversion, and date tools preserve practical dependency-free operations', () => withDataTools(async (_ws, reg) => {
  expect((await execJson(reg, 'TextProcessor', { operation: 'extract', text: 'Contact ada@example.com or visit https://example.com.', pattern: 'emails' })).matches).toEqual(['ada@example.com'])
  expect((await execJson(reg, 'DataConverter', { data: 'hello', from_format: 'text', to_format: 'base64' })).output).toBe('aGVsbG8=')
  expect(((await execJson(reg, 'DataConverter', { data: 'hello', from_format: 'text', to_format: 'hash' })).output as JsonObject).sha256)
    .toBe('2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824')
  expect((await execJson(reg, 'DateTimeProcessor', { operation: 'format', date_string: '2025-01-15T13:04:05Z', fmt: '%B %d, %Y', timezone: 'UTC' })).formatted).toBe('January 15, 2025')
  const shifted = await execJson(reg, 'DateTimeProcessor', { operation: 'delta', date_string: '2025-01-15T00:00:00Z', delta_days: 2, delta_minutes: 30, timezone: 'UTC' })
  expect((shifted.delta as JsonObject).total_seconds).toBe(174_600); expect(shifted.new).toBe('2025-01-17T00:30:00.000Z')
}))

test('TextProcessor refuses model-supplied regexes on oversized subjects', () => withDataTools(async (_ws, reg) => {
  const oversized = 'x'.repeat(1_000_001)
  await expect(reg.execute(toolCall('TextProcessor', { operation: 'extract', pattern: 'x+', text: oversized }), ctx)).rejects.toThrow('subject limit')
  await expect(reg.execute(toolCall('TextProcessor', { operation: 'replace', pattern: 'x+', replacement: 'y', text: oversized }), ctx)).rejects.toThrow('subject limit')
  expect((await execJson(reg, 'TextProcessor', { operation: 'stats', text: oversized })).length).toBe(1_000_001)
}))

test('SystemInfo uses Bun and Node primitives, while EnvironmentManager redacts sensitive values', async () => {
  const reg = new ToolRegistry(); registerSystemTools(reg)
  const sys = await execJson(reg, 'SystemInfo', { info_type: 'all' })
  expect((sys.os as JsonObject).system).toBeString(); expect(typeof (sys.memory as JsonObject).total).toBe('number')
  expect(typeof (sys.disk as JsonObject).available).toBe('boolean'); expect(Array.isArray((sys.network as JsonObject).interfaces)).toBeTrue()

  const key = 'XERXES_TEST_API_TOKEN'
  await withEnv({ [key]: 'not-for-tool-output' }, async () => {
    const sens = await execJson(reg, 'EnvironmentManager', { operation: 'get', key })
    expect(sens.exists).toBeFalse(); expect(sens.redacted).toBeFalse(); expect(sens.value).toBeNull()
    expect(await execJson(reg, 'EnvironmentManager', { operation: 'get', key: 'XERXES_TEST_DEFINITELY_UNSET' })).toEqual({ ...sens, key: 'XERXES_TEST_DEFINITELY_UNSET' })
    const listed = await execJson(reg, 'EnvironmentManager', { operation: 'list' })
    expect(typeof listed.count).toBe('number'); expect((listed.environment as JsonObject)[key]).toBeUndefined()
  })
  await expect(reg.execute(toolCall('EnvironmentManager', { operation: 'set', key: 'NODE_ENV' }), ctx)).rejects.toBeInstanceOf(FunctionExecutionError)
})

test('JSONProcessor save refuses an existing file without overwrite and never leaves temp residue', () => withDataTools(async (ws, reg) => {
  const existing = join(ws, 'state/keep.json'); await mkdir(dirname(existing), { recursive: true }); await writeFile(existing, '{"original":true}\n')
  await expect(reg.execute(toolCall('JSONProcessor', { operation: 'save', file_path: 'state/keep.json', data: { replacement: true }, overwrite: false }), ctx)).rejects.toThrow('already exists; pass overwrite=true to replace it')
  expect(await Bun.file(existing).text()).toBe('{"original":true}\n'); expect(await readdir(dirname(existing))).toEqual(['keep.json'])
  expect((await execJson(reg, 'JSONProcessor', { operation: 'save', file_path: 'state/keep.json', data: { replacement: true }, overwrite: true })).success).toBeTrue()
  expect(JSON.parse(await Bun.file(existing).text())).toEqual({ replacement: true })
}))

test('CSVProcessor write refuses an existing file without overwrite', () => withDataTools(async (ws, reg) => {
  const existing = join(ws, 'rows.csv'); await writeFile(existing, 'a,b\n1,2\n')
  await expect(reg.execute(toolCall('CSVProcessor', { operation: 'write', file_path: 'rows.csv', data: [{ a: 3, b: 4 }], overwrite: false }), ctx)).rejects.toThrow('already exists; pass overwrite=true to replace it')
  expect(await Bun.file(existing).text()).toBe('a,b\n1,2\n'); expect(await readdir(ws)).toEqual(['rows.csv'])
}))

test('pure data tools run concurrently; file-writing data tools stay fail-closed', () => withDataTools(async (_ws, reg) => {
  for (const name of ['TextProcessor', 'DataConverter', 'DateTimeProcessor']) expect(reg.capabilities(name)).toMatchObject({ concurrencySafe: true, readOnly: true, destructive: false, openWorld: false })
  for (const name of ['JSONProcessor', 'CSVProcessor']) expect(reg.capabilities(name)).toMatchObject({ concurrencySafe: false, readOnly: false, destructive: true })
}))
