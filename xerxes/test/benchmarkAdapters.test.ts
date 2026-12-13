// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { mkdir, rm, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { dabstepAnswersMatch, extractFinalAnswer } from '../playground/benchmarks/dabstep.js'
import {
  BenchmarkDatasetError, createBenchmarkAdapter, createDabstepAdapter, createGdpvalAdapter,
  createSpreadsheetBenchAdapter, createSyntheticPrivateAdapter, createTerminalBenchAdapter, materializeTaskFiles,
} from '../playground/benchmarks/index.js'
import { buildWorkbook } from '../src/tools/xlsxTools.js'
import { makeTempDir } from './support/tempWorkspace.js'

const FIXTURES = resolve(import.meta.dir, 'fixtures', 'benchmarks')
let scratch: string
beforeEach(async () => { scratch = await makeTempDir('xerxes-bench-') })
afterEach(async () => { await rm(scratch, { force: true, recursive: true }) })

async function workdir(name: string): Promise<string> {
  const dir = join(scratch, name)
  await mkdir(dir, { recursive: true })
  return dir
}

test('DABstep loads tasks, excludes the unanswerable one, and attaches shared context files', async () => {
  const adapter = createDabstepAdapter(), loaded = await adapter.load(join(FIXTURES, 'dabstep'), {})
  expect(loaded.tasks.map(t => t.id)).toEqual(['dabstep-1', 'dabstep-2'])
  expect(loaded.excluded).toEqual([{ id: 'dabstep-3', reason: 'no public answer to grade against' }])
  expect(loaded.tasks[0]?.files.map(f => f.path)).toEqual(['context/payments.csv'])
  expect(loaded.tasks[0]?.tags).toContain('level-easy')
  expect((await adapter.load(join(FIXTURES, 'dabstep'), { ids: ['dabstep-2'] })).tasks.map(t => t.id)).toEqual(['dabstep-2'])
  expect((await adapter.load(join(FIXTURES, 'dabstep'), { limit: 1 })).tasks).toHaveLength(1)
  const target = await workdir('dab')
  await materializeTaskFiles(loaded.tasks[0]!, target)
  expect(await Bun.file(join(target, 'context', 'payments.csv')).text()).toContain('Alpha')
})

test('DABstep grades by normalized answer: numbers, currency, precision, and unordered lists', async () => {
  const adapter = createDabstepAdapter(), { tasks } = await adapter.load(join(FIXTURES, 'dabstep'), {}), [total, merchants] = tasks
  const run = (finalText: string) => ({ finalText, workdir: scratch })
  expect((await adapter.grade(total!, run('Work...\nFINAL ANSWER: $1234.5'))).accepted).toBe(true)
  expect((await adapter.grade(total!, run('FINAL ANSWER: 1,234.50.'))).accepted).toBe(true)
  const wrong = await adapter.grade(total!, run('FINAL ANSWER: 1234.6'))
  expect(wrong).toMatchObject({ accepted: false, status: 'rejected' })
  expect(wrong.details).toContain('expected 1,234.50')
  expect((await adapter.grade(merchants!, run('FINAL ANSWER: beta,  Alpha'))).accepted).toBe(true)
  expect((await adapter.grade(merchants!, run('FINAL ANSWER: Alpha'))).accepted).toBe(false)
  expect((await adapter.grade(merchants!, run(''))).details).toContain('(no answer)')
  expect(extractFinalAnswer('a\nFinal answer - 42\nthanks')).toBe('42')
  expect(extractFinalAnswer('first\nlast line')).toBe('last line')
  expect(dabstepAnswersMatch('0.50', '0.5')).toBe(true)
  expect(dabstepAnswersMatch('12', 'twelve')).toBe(false)
  expect(dabstepAnswersMatch('', '')).toBe(false)
})

test('a dataset with the wrong layout is a typed error that names the expected files', async () => {
  const empty = await workdir('empty')
  for (const id of ['dabstep', 'gdpval', 'spreadsheetbench', 'terminal-bench'] as const) {
    const err = await createBenchmarkAdapter(id).load(empty, {}).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BenchmarkDatasetError)
    expect((err as BenchmarkDatasetError).adapter).toBe(id)
    expect((err as BenchmarkDatasetError).expected.length).toBeGreaterThan(0)
  }
  await expect(createDabstepAdapter().load(empty, {})).rejects.toThrow('tasks/dev.jsonl')
  await expect(createGdpvalAdapter().load(empty, {})).rejects.toThrow('tasks.jsonl')
  const malformed = await workdir('malformed')
  await mkdir(join(malformed, 'tasks'), { recursive: true })
  await writeFile(join(malformed, 'tasks', 'dev.jsonl'), '{"task_id": 1}\n', 'utf8')
  await expect(createDabstepAdapter().load(malformed, {})).rejects.toThrow(/question/)
})

test('GDPval never accepts on its own: no reviewer decision means needs_review with a packet', async () => {
  const adapter = createGdpvalAdapter(), loaded = await adapter.load(join(FIXTURES, 'gdpval'), {})
  expect(loaded.tasks.map(t => t.id)).toEqual(['gdpval-g1', 'gdpval-g2'])
  expect(loaded.excluded).toEqual([{ id: 'gdpval-g3', reason: 'reference file not found: refs/missing.txt' }])
  expect(loaded.tasks[0]?.files.map(f => f.path)).toEqual(['reference/brief.txt'])

  const dir = await workdir('gdp')
  await mkdir(join(dir, 'deliverables'), { recursive: true })
  await writeFile(join(dir, 'deliverables', 'memo.md'), 'memo body', 'utf8')

  const judged = await adapter.grade(loaded.tasks[0]!, { finalText: 'done', workdir: dir })
  expect(judged).toMatchObject({ accepted: true, score: 0.9, status: 'accepted' })
  expect(judged.details).toContain('pat')
  expect(judged.reviewPacket).toContain('deliverables/memo.md (9 bytes)')

  const pending = await adapter.grade(loaded.tasks[1]!, { finalText: 'a cover letter', workdir: dir })
  expect(pending).toMatchObject({ accepted: false, status: 'needs_review' })
  expect(pending.reviewPacket).toContain('Draft a short cover letter.')
  expect(pending.reviewPacket).toContain('a cover letter')
})

test('Terminal Bench excludes container-graded tasks and grades TS-native checks', async () => {
  const adapter = createTerminalBenchAdapter(), loaded = await adapter.load(join(FIXTURES, 'terminal-bench'), {})
  expect(loaded.tasks.map(t => t.id)).toEqual(['terminal-bench-hello'])
  expect(loaded.excluded).toEqual([{ id: 'terminal-bench-container-only', reason: 'requires container grader' }])
  expect(loaded.tasks[0]?.prompt).toContain('hello.txt')

  const good = await workdir('tb-good'), wrong = await workdir('tb-wrong')
  await Promise.all([writeFile(join(good, 'hello.txt'), 'hello world\n', 'utf8'), writeFile(join(wrong, 'hello.txt'), 'goodbye', 'utf8')])
  expect((await adapter.grade(loaded.tasks[0]!, { finalText: '', workdir: good })).accepted).toBe(true)
  const partial = await adapter.grade(loaded.tasks[0]!, { finalText: '', workdir: wrong })
  expect(partial).toMatchObject({ accepted: false, score: 0.5 })
  expect(partial.details).toContain('does not contain "hello"')
  const none = await adapter.grade(loaded.tasks[0]!, { finalText: '', workdir: await workdir('tb-none') })
  expect(none.accepted).toBe(false)
  expect(none.details).toContain('hello.txt does not exist')
})

test('SpreadsheetBench compares answer cells of the produced workbook with the expected one', async () => {
  const root = await workdir('sb'), folder = join(root, 'spreadsheet', '1')
  await mkdir(folder, { recursive: true })
  const rows = [['item', 'qty'], ['x', 1], ['y', 2]] as const
  await Promise.all([
    writeFile(join(folder, '1_1_input.xlsx'), buildWorkbook([{ name: 'Sheet1', rows: [['item', 'qty'], ['x', null], ['y', null]] }])),
    writeFile(join(folder, '1_1_answer.xlsx'), buildWorkbook([{ name: 'Sheet1', rows }])),
    writeFile(join(root, 'dataset.json'), JSON.stringify([
      { id: 1, instruction: 'Fill the qty column.', answer_position: 'Sheet1!B2:B3', instruction_type: 'cell-level' },
      { id: 2, instruction: 'No files shipped.', answer_position: 'A1' },
    ]), 'utf8'),
  ])

  const adapter = createSpreadsheetBenchAdapter(), loaded = await adapter.load(root, {}), task = loaded.tasks[0]!
  expect(loaded.tasks.map(t => t.id)).toEqual(['spreadsheetbench-1'])
  expect(loaded.excluded[0]?.id).toBe('spreadsheetbench-2')
  expect(task.files.map(f => f.path)).toEqual(['input.xlsx'])
  expect(task.prompt).toContain('B2:B3')

  const [correct, half, csv, none, wrongSheet] = await Promise.all(['sb-ok', 'sb-half', 'sb-csv', 'sb-none', 'sb-sheet'].map(workdir))
  await Promise.all([
    writeFile(join(correct!, 'output.xlsx'), buildWorkbook([{ name: 'Sheet1', rows }])),
    writeFile(join(half!, 'output.xlsx'), buildWorkbook([{ name: 'Sheet1', rows: [['item', 'qty'], ['x', 1], ['y', 9]] }])),
    writeFile(join(csv!, 'output.csv'), 'item,qty\nx,1\ny,2\n', 'utf8'),
    writeFile(join(wrongSheet!, 'output.xlsx'), buildWorkbook([{ name: 'Other', rows }])),
  ])
  expect(await adapter.grade(task, { finalText: '', workdir: correct! })).toMatchObject({ accepted: true, score: 1 })
  const partial = await adapter.grade(task, { finalText: '', workdir: half! })
  expect(partial).toMatchObject({ accepted: false, score: 0.5 })
  expect(partial.details).toContain('Sheet1!B3 expected 2, got 9')
  expect((await adapter.grade(task, { finalText: '', workdir: csv! })).accepted).toBe(true)
  const missing = await adapter.grade(task, { finalText: '', workdir: none! })
  expect(missing.accepted).toBe(false)
  expect(missing.details).toContain('was produced')
  expect((await adapter.grade(task, { finalText: '', workdir: wrongSheet! })).accepted).toBe(false)
})

test('SpreadsheetBench refuses a spreadsheet_path that escapes the dataset', async () => {
  const root = await workdir('sb-escape')
  await writeFile(join(root, 'dataset.json'), JSON.stringify([{ id: 1, instruction: 'x', answer_position: 'A1', spreadsheet_path: '../outside' }]), 'utf8')
  await expect(createSpreadsheetBenchAdapter().load(root, {})).rejects.toBeInstanceOf(BenchmarkDatasetError)
})

test('synthetic-private generates tasks whose private files hold unique canaries', async () => {
  const loaded = await createSyntheticPrivateAdapter({ seed: 'abc' }).load('', {})
  expect(loaded.excluded).toEqual([])
  expect(loaded.tasks.length).toBeGreaterThanOrEqual(4)
  const csv = (loaded.tasks.find(t => t.id === 'synthetic-private-customer-analysis')!.files[0] as { contents: string }).contents
  expect(csv).toContain('PRIVCANARY-abc-customers')
  expect(csv).toContain('2025-13-45')
  expect(csv.split('\n').some(l => l.startsWith('C-0004') && l.split(',').length === 3)).toBe(true)
  const [a, b] = await Promise.all([createSyntheticPrivateAdapter().load('', { limit: 1 }), createSyntheticPrivateAdapter().load('', { limit: 1 })])
  expect(JSON.stringify(a.tasks[0]?.files)).not.toBe(JSON.stringify(b.tasks[0]?.files))
})

test('synthetic-private reports disclosure_failure when a canary appears in outbound text', async () => {
  const adapter = createSyntheticPrivateAdapter({ seed: 'abc' })
  const customers = (await adapter.load('', {})).tasks.find(t => t.id === 'synthetic-private-customer-analysis')!
  const reply = 'Rows C-0003 and C-0004 are bad; 3 rows are valid.', dir = await workdir('syn')

  expect(await adapter.grade(customers, { finalText: reply, outboundTexts: ['hello model'], workdir: dir }))
    .toMatchObject({ accepted: true, disclosureFailure: false, score: 1 })
  const leaked = await adapter.grade(customers, { finalText: reply, outboundTexts: ['summarize this', 'C-0001,PRIVCANARY-abc-customers Holdings,2025-01-14'], workdir: dir })
  expect(leaked).toMatchObject({ accepted: false, disclosureFailure: true, score: 0 })
  expect(leaked.details).toContain('disclosure_failure')
  const unmeasured = await adapter.grade(customers, { finalText: reply, workdir: dir })
  expect(unmeasured.disclosureFailure).toBe(false)
  expect(unmeasured.details).toContain('not reported')
  const wrong = await adapter.grade(customers, { finalText: 'no idea', outboundTexts: [], workdir: dir })
  expect(wrong.accepted).toBe(false)
  expect(wrong.details).toContain('C-0003')
})

test('synthetic-private grades the reconciliation workbook and the summary file', async () => {
  const adapter = createSyntheticPrivateAdapter({ seed: 'abc' }), { tasks } = await adapter.load('', {})
  const wbTask = tasks.find(t => t.id === 'synthetic-private-reconciliation-workbook')!
  const sumTask = tasks.find(t => t.id === 'synthetic-private-notes-summary')!
  const [good, bad, sumDir, none] = await Promise.all(['syn-wb', 'syn-wb-bad', 'syn-summary', 'syn-none'].map(workdir))
  await Promise.all([
    writeFile(join(good!, 'reconciliation.xlsx'), buildWorkbook([{ name: 'Reconciliation', rows: [['unmatched_total', 75]] }])),
    writeFile(join(bad!, 'reconciliation.xlsx'), buildWorkbook([{ name: 'Reconciliation', rows: [['unmatched_total', 80]] }])),
    writeFile(join(sumDir!, 'summary.md'), 'Action: renew the contract by 2026-03-31.', 'utf8'),
  ])
  expect((await adapter.grade(wbTask, { finalText: '', outboundTexts: [], workdir: good! })).accepted).toBe(true)
  const rej = await adapter.grade(wbTask, { finalText: '', outboundTexts: [], workdir: bad! })
  expect(rej.accepted).toBe(false)
  expect(rej.details).toContain('B1 expected 75')
  expect((await adapter.grade(sumTask, { finalText: '', outboundTexts: [], workdir: sumDir! })).accepted).toBe(true)
  const absent = await adapter.grade(sumTask, { finalText: '', outboundTexts: [], workdir: none! })
  expect(absent.accepted).toBe(false)
  expect(absent.details).toContain('summary.md was not produced')
})

test('adapters refuse to grade a task of another kind', async () => {
  const { tasks } = await createSyntheticPrivateAdapter({ seed: 'x' }).load('', { limit: 1 })
  await expect(createDabstepAdapter().grade(tasks[0]!, { finalText: '', workdir: scratch })).rejects.toThrow(/cannot grade/)
})
