// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { runResultChecks } from '../src/runtime/resultChecks.js'
import { registerXlsxTools } from '../src/tools/xlsxTools.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const call = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })
const ctx = { metadata: {} }

const withXlsx = (fn: (dir: string, run: (name: string, input: JsonObject) => Promise<JsonObject>, exec: (name: string, input: JsonObject) => Promise<string>, write: (rel: string, content: string) => Promise<string>) => Promise<void>) =>
  withTempWorkspace(async ({ dir, paths, write }) => {
    const reg = new ToolRegistry()
    registerXlsxTools(reg, { resolvePath: c => paths.resolve(c) })
    const exec = (name: string, input: JsonObject) => reg.execute(call(name, input), ctx)
    const run = async (name: string, input: JsonObject) => JSON.parse(await exec(name, input)) as JsonObject
    await fn(dir, run, exec, write)
  }, 'xerxes-xlsx-')

test('XlsxWriter output round-trips through XlsxReader and keeps value types', () =>
  withXlsx(async (_dir, run) => {
    const written = await run('XlsxWriter', {
      path: 'out/book.xlsx',
      sheets: [
        { name: 'Data', rows: [['name', 'qty', 'ok', 'note'], ['Ada & <Bob>', 3, true, null], ['  padded ', 2.5, false, 'line\nbreak']] },
        { name: 'Empty', rows: [] },
      ],
    })
    expect(written.success).toBe(true)
    expect(written.sheets).toBe(2)
    const read = await run('XlsxReader', { path: 'out/book.xlsx' })
    expect(read.sheet).toBe('Data')
    expect(read.sheets).toEqual(['Data', 'Empty'])
    expect(read.rows).toEqual([['name', 'qty', 'ok', 'note'], ['Ada & <Bob>', 3, true, null], ['  padded ', 2.5, false, 'line\nbreak']])
    expect((await run('XlsxReader', { path: 'out/book.xlsx', sheet: 'empty' })).rows).toEqual([])
  }))

test('XlsxReader honours max_rows and reports truncation', () =>
  withXlsx(async (_dir, run) => {
    await run('XlsxWriter', { path: 'big.xlsx', sheets: [{ name: 'S', rows: [[1], [2], [3], [4]] }] })
    const read = await run('XlsxReader', { path: 'big.xlsx', max_rows: 2 })
    expect(read.rows).toEqual([[1], [2]])
    expect(read.truncated).toBe(true)
  }))

test('runResultChecks accepts a workbook written by XlsxWriter', () =>
  withXlsx(async (dir, run) => {
    await run('XlsxWriter', { path: 'ok.xlsx', sheets: [{ name: 'S', rows: [['a', 'b'], [1, 2]] }] })
    expect(await runResultChecks({ workspaceRoot: dir, changedFiles: ['ok.xlsx'] })).toEqual([])
  }))

test('XlsxWriter validates sheet names and cells and refuses silent overwrite', () =>
  withXlsx(async (_dir, _run, exec) => {
    for (const name of ['', 'x'.repeat(32), 'a/b', 'a:b', 'a?b', 'a*b', 'a[b', 'a]b', 'a\\b', "'quoted"]) {
      await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name, rows: [] }] })).rejects.toThrow()
    }
    await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name: 'S', rows: [[{ nested: 1 }]] }] })).rejects.toThrow()
    await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name: 'S', rows: [['bad\u0001']] }] })).rejects.toThrow()
    await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name: 'S', rows: [] }, { name: 's', rows: [] }] })).rejects.toThrow('duplicates')
    await expect(exec('XlsxWriter', { path: 'a.csv', sheets: [{ name: 'S', rows: [] }] })).rejects.toThrow('.xlsx')
    await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [] })).rejects.toThrow()
    await exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name: 'S', rows: [['one']] }] })
    await expect(exec('XlsxWriter', { path: 'a.xlsx', sheets: [{ name: 'S', rows: [['two']] }] })).rejects.toThrow('overwrite')
    await exec('XlsxWriter', { path: 'a.xlsx', overwrite: true, sheets: [{ name: 'S', rows: [['two']] }] })
  }))

test('XlsxWriter and XlsxReader refuse paths outside the workspace and non-workbooks', () =>
  withXlsx(async (_dir, _run, exec, write) => {
    await expect(exec('XlsxWriter', { path: '../escape.xlsx', sheets: [{ name: 'S', rows: [] }] })).rejects.toThrow()
    await expect(exec('XlsxReader', { path: '/etc/passwd' })).rejects.toThrow()
    await expect(exec('XlsxReader', { path: 'missing.xlsx' })).rejects.toThrow('does not exist')
    await write('d/fake.xlsx', 'a,b\n1,2\n')
    await expect(exec('XlsxReader', { path: 'd/fake.xlsx' })).rejects.toThrow('not a readable')
  }))

test('the written workbook is a valid archive for the system unzip', () =>
  withXlsx(async (dir, run) => {
    const unzip = Bun.which('unzip')
    if (unzip === null) return
    await run('XlsxWriter', { path: 'z.xlsx', sheets: [{ name: 'S', rows: [['a']] }] })
    const listing = Bun.spawnSync([unzip, '-l', join(dir, 'z.xlsx')])
    const text = listing.stdout.toString()
    expect(listing.exitCode).toBe(0)
    for (const part of ['[Content_Types].xml', 'xl/workbook.xml', 'xl/worksheets/sheet1.xml']) expect(text).toContain(part)
    expect(Bun.spawnSync([unzip, '-tq', join(dir, 'z.xlsx')]).exitCode).toBe(0)
  }))

test('XlsxConvert turns a sheet into CSV and back without changing a value, and replies without the rows', () =>
  withXlsx(async (dir, run) => {
    await run('XlsxWriter', {
      path: 'sales.xlsx',
      sheets: [
        { name: 'Notes', rows: [['ignore me']] },
        { name: 'Orders', rows: [['order_id', 'region', 'units', 'unit_price', 'ok', 'memo'], ['007', 'North', 3, 33.37, true, 'a, "quoted"\nline'], ['S2', 'south ', 26, 12.5, false, null]] },
      ],
    })
    const toCsv = await run('XlsxConvert', { path: 'sales.xlsx', output_path: 'out/sales.csv', sheet: 'Orders' })
    expect(toCsv).toMatchObject({ success: true, sheet: 'Orders', sheets: ['Notes', 'Orders'], rows: 3, columns: 6, header: ['order_id', 'region', 'units', 'unit_price', 'ok', 'memo'] })
    expect(JSON.stringify(toCsv)).not.toContain('North')
    expect(await Bun.file(join(dir, 'out', 'sales.csv')).text()).toBe('order_id,region,units,unit_price,ok,memo\n007,North,3,33.37,TRUE,"a, ""quoted""\nline"\nS2,south ,26,12.5,FALSE,\n')
    expect(await run('XlsxConvert', { path: 'out/sales.csv', output_path: 'out/back.xlsx' })).toMatchObject({ success: true, sheet: 'sales', rows: 3, columns: 6 })
    expect((await run('XlsxReader', { path: 'out/back.xlsx' })).rows).toEqual([
      ['order_id', 'region', 'units', 'unit_price', 'ok', 'memo'],
      ['007', 'North', 3, 33.37, 'TRUE', 'a, "quoted"\nline'], ['S2', 'south ', 26, 12.5, 'FALSE', null],
    ])
  }))

test('XlsxConvert keeps long digit runs as text and refuses what it cannot do faithfully', () =>
  withXlsx(async (_dir, run, _exec, write) => {
    await write('ids.csv', '\ufeffaccount,amount\n12345678901234567890,-0.5\n')
    await run('XlsxConvert', { path: 'ids.csv', output_path: 'ids.xlsx', sheet: 'Accounts' })
    expect((await run('XlsxReader', { path: 'ids.xlsx' })).rows).toEqual([['account', 'amount'], ['12345678901234567890', -0.5]])
    await expect(run('XlsxConvert', { path: 'ids.csv', output_path: 'ids.xlsx' })).rejects.toThrow('overwrite')
    expect(await run('XlsxConvert', { path: 'ids.csv', output_path: 'ids.xlsx', overwrite: true })).toMatchObject({ success: true })
    await expect(run('XlsxConvert', { path: 'ids.csv', output_path: 'copy.csv' })).rejects.toThrow('.xlsx to .csv or .csv to .xlsx')
    await expect(run('XlsxConvert', { path: 'ids.xlsx', output_path: 'x.csv', sheet: 'Nope' })).rejects.toThrow('available sheets')
    await expect(run('XlsxConvert', { path: 'missing.csv', output_path: 'x.xlsx' })).rejects.toThrow('does not exist')
    await expect(run('XlsxConvert', { path: 'ids.csv', output_path: '../outside.xlsx' })).rejects.toThrow()
  }))
