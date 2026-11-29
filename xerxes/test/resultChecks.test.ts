// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import {
  parseChecksConfig, renderFindings, runResultChecks, snapshotInputs, type CheckFinding,
} from '../src/runtime/resultChecks.js'
import { createOfficeZip } from '../src/skills/powerpoint/zip.js'
import { withTempDir } from './support/tempWorkspace.js'

const codes = (f: readonly CheckFinding[]): string[] => f.map(x => x.code)
const BASE = { workspaceRoot: '/nonexistent-root', changedFiles: [] as string[] }

test('a lone ======= in a report, a docstring or a CSV is not a merge conflict; a real conflict block still is', async () => {
  await withTempDir(async workspace => {
    await writeFile(join(workspace, 'page.html'), '<pre>\nTotals\n=======\n42\n</pre>\n')
    await writeFile(join(workspace, 'report.py'), '"""Sales report.\n\nSummary\n=======\n"""\nprint("ok")\n')
    await writeFile(join(workspace, 'quoted.csv'), 'id,name,note\n1,"Smith, Jane","line one\nline two"\n')
    await writeFile(join(workspace, 'merge.html'), '<p>\n<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> main\n</p>\n')
    const findings = await runResultChecks({ workspaceRoot: workspace, changedFiles: ['page.html', 'report.py', 'quoted.csv', 'merge.html'] })
    expect(findings.map(finding => [finding.path, finding.code])).toEqual([['merge.html', 'conflict_markers']])
  })
})

test('parseChecksConfig: env wins, default warn, invalid values throw', () => {
  expect(parseChecksConfig({}, {})).toBe('warn')
  expect(parseChecksConfig({ checks: 'enforce' }, {})).toBe('enforce')
  expect(parseChecksConfig({ checks: 'enforce' }, { XERXES_RESULT_CHECKS: ' OFF ' })).toBe('off')
  expect(parseChecksConfig({ checks: null }, {})).toBe('warn')
  expect(() => parseChecksConfig({ checks: 'strict' }, {})).toThrow(ValidationError)
  expect(() => parseChecksConfig({}, { XERXES_RESULT_CHECKS: 'strict' })).toThrow('XERXES_RESULT_CHECKS')
  expect(() => parseChecksConfig({ checks: true }, {})).toThrow('checks')
})

test('xlsx: CSV text in an .xlsx is xlsx_is_text, other junk is xlsx_invalid, an incomplete zip names what is missing', () =>
  withTempDir(async dir => {
    await writeFile(join(dir, 'text.xlsx'), 'a,b\n1,2\n')
    await writeFile(join(dir, 'junk.xlsx'), new Uint8Array([0, 1, 2, 3, 255, 254]))
    await writeFile(join(dir, 'empty.xlsx'), '')
    await writeFile(join(dir, 'partial.xlsx'), createOfficeZip([{ name: 'hello.txt', data: new TextEncoder().encode('hi') }]))
    const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: ['text.xlsx', 'junk.xlsx', 'empty.xlsx', 'partial.xlsx', 'absent.xlsx'] })
    expect(findings.map(f => [f.path, f.code])).toEqual([
      ['text.xlsx', 'xlsx_is_text'], ['junk.xlsx', 'xlsx_invalid'], ['empty.xlsx', 'xlsx_invalid'], ['partial.xlsx', 'xlsx_invalid'],
    ])
    expect(findings[3]?.message).toContain('xl/workbook.xml')
    expect(findings[3]?.message).toContain('[Content_Types].xml')
    expect(findings.every(f => f.severity === 'error')).toBe(true)
  }, 'xerxes-checks-'))

test('csv: ragged rows are reported with line numbers, quoted newlines are not ragged', () =>
  withTempDir(async dir => {
    await writeFile(join(dir, 'ragged.csv'), 'id,name,city\n1,Ada,Paris\n2,Bob\n3,Cy,Rome,extra\n4,"multi\nline",Oslo\n')
    await writeFile(join(dir, 'good.csv'), 'id,name\n1,"a, b"\n2,"say ""hi"""\n')
    const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: ['ragged.csv', 'good.csv'] })
    expect(codes(findings)).toEqual(['csv_ragged'])
    expect(findings[0]?.path).toBe('ragged.csv')
    expect(findings[0]?.message).toContain('line 3 has 2')
    expect(findings[0]?.message).toContain('line 4 has 4')
    expect(findings[0]?.message).not.toContain('line 5')
  }, 'xerxes-checks-'))

test('csv: an unterminated quote is reported', () =>
  withTempDir(async dir => {
    await writeFile(join(dir, 'open.csv'), 'a,b\n1,"never closed\n2,3\n')
    const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: ['open.csv'] })
    expect(codes(findings)).toContain('csv_ragged')
    expect(findings[0]?.message).toContain('line 2')
  }, 'xerxes-checks-'))

test('csv: invalid dates in a date column and in a mostly-ISO column are csv_bad_date', () =>
  withTempDir(async dir => {
    await writeFile(join(dir, 'dates.csv'), 'id,order_date,when\n1,2026-01-05,2026-01-05\n2,2026-13-40,2026-02-30\n3,not a date,2026-03-01\n4,,2026-04-01\n')
    await writeFile(join(dir, 'fine.csv'), 'id,Date\n1,2026-02-28\n2,2024-02-29\n')
    await writeFile(join(dir, 'fine-dmy.csv'), 'id,Date\n1,31/12/2025\n2,01/02/2026\n')
    const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: ['dates.csv', 'fine.csv', 'fine-dmy.csv'] })
    expect(findings.map(f => [f.path, f.code])).toEqual([['dates.csv', 'csv_bad_date'], ['dates.csv', 'csv_bad_date']])
    for (const s of ['order_date', 'line 3', 'line 4']) expect(findings[0]?.message).toContain(s)
    expect(findings[1]?.message).toContain('"when"')
    expect(findings[1]?.message).toContain('line 3')
  }, 'xerxes-checks-'))

test('csv: non-date columns are left alone', () =>
  withTempDir(async dir => {
    await writeFile(join(dir, 'plain.csv'), 'id,name\n1,Ada\n2,Bob\n')
    expect(await runResultChecks({ workspaceRoot: dir, changedFiles: ['plain.csv'] })).toEqual([])
  }, 'xerxes-checks-'))

test('input_modified: snapshotInputs hashes, a changed or deleted input is reported, an untouched one is not', () =>
  withTempDir(async dir => {
    const [kept, edited, removed] = ['kept.csv', 'edited.csv', 'removed.csv'].map(f => join(dir, f)) as [string, string, string]
    for (const p of [kept, edited, removed]) await writeFile(p, 'a\n1\n')
    const snapshot = await snapshotInputs([kept, edited, removed, join(dir, 'never-existed.csv')])
    expect([...snapshot.keys()]).toEqual([kept, edited, removed])
    for (const hash of snapshot.values()) expect(hash).toMatch(/^[0-9a-f]{64}$/u)
    await writeFile(edited, 'a\n2\n')
    await rm(removed)
    const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: [], inputSnapshot: snapshot })
    expect(findings.map(f => [f.path, f.code, f.severity])).toEqual([[edited, 'input_modified', 'error'], [removed, 'input_modified', 'error']])
  }, 'xerxes-checks-'))

test('unverified_claim: a claim with no check after the last write is flagged', async () => {
  const flagged = await runResultChecks({ ...BASE, finalText: 'Done. I validated the output.', toolRuns: [{ name: 'WriteFile', ok: true }] })
  expect(codes(flagged)).toEqual(['unverified_claim'])
  expect(flagged[0]?.severity).toBe('warn')
  for (const req of [
    { finalText: 'All tests pass.' },
    { finalText: 'Everything is verified.', toolRuns: [{ name: 'exec_command', command: 'bun test', ok: true }, { name: 'FileEditTool', ok: true }] },
    { finalText: 'Tests passed.', toolRuns: [{ name: 'exec_command', command: 'bun test', ok: false }] },
  ]) expect(codes(await runResultChecks({ ...BASE, ...req }))).toEqual(['unverified_claim'])
})

test('unverified_claim: a real check after the write, a read-back, a negation, or no claim is not flagged', async () => {
  for (const req of [
    { finalText: 'All tests pass.', toolRuns: [{ name: 'WriteFile', ok: true }, { name: 'exec_command', command: 'bun test ./x.test.ts', ok: true }] },
    { finalText: 'I verified the workbook.', toolRuns: [{ name: 'XlsxWriter', ok: true }, { name: 'XlsxReader', ok: true }] },
    { finalText: 'I did not run the tests, so this is not verified.', toolRuns: [{ name: 'WriteFile', ok: true }] },
    { finalText: 'I wrote the file.', toolRuns: [{ name: 'WriteFile', ok: true }] },
    { finalText: 'Validated.', toolRuns: [{ name: 'WriteFile', ok: true }, { name: 'ReadFile', ok: true }, { name: 'JSONProcessor', command: 'query', ok: true }] },
    { finalText: 'Validated.', toolRuns: [{ name: 'JSONProcessor', command: 'save', ok: true }, { name: 'JSONProcessor', command: 'load', ok: true }] },
  ]) expect(await runResultChecks({ ...BASE, ...req })).toEqual([])
  for (const toolRuns of [
    [{ name: 'CSVProcessor', command: 'write', ok: true }],
    [{ name: 'JSONProcessor', command: 'save', ok: true }],
    [{ name: 'JSONProcessor', command: 'save', ok: true }, { name: 'JSONProcessor', command: 'query', ok: true }],
    ...['copy_file', 'move_file', 'delete_file', 'find_and_replace'].map(name => [{ name: 'ReadFile', ok: true }, { name, ok: true }]),
  ]) expect(await runResultChecks({ ...BASE, finalText: 'Validated.', toolRuns })).toHaveLength(1)
})

test('renderFindings lists one line per finding and states the clean case', () => {
  expect(renderFindings([])).toContain('no problems')
  const text = renderFindings([
    { code: 'csv_ragged', severity: 'error', path: 'a.csv', message: 'bad rows' },
    { code: 'unverified_claim', severity: 'warn', message: 'no check' },
  ])
  for (const s of ['2 problems', '- [error] csv_ragged a.csv: bad rows', '- [warn] unverified_claim: no check']) expect(text).toContain(s)
})

test('unverified_claim: test runners from other ecosystems count as checks; plain commands do not', async () => {
  for (const command of [
    'make test', 'mvn test', './gradlew test', 'dotnet test', 'bundle exec rspec', 'phpunit', 'ctest',
    'npx playwright test', 'deno test', 'swift test', 'mix test', 'go vet ./...', 'cargo clippy', 'python -m unittest', 'tox',
  ]) {
    expect(await runResultChecks({ ...BASE, finalText: 'All tests pass.', toolRuns: [{ name: 'WriteFile', ok: true }, { name: 'exec_command', command, ok: true }] })).toEqual([])
  }
  for (const run of [{ command: 'make build', ok: true }, { command: 'mvn test', ok: false }]) {
    expect(codes(await runResultChecks({ ...BASE, finalText: 'All tests pass.', toolRuns: [{ name: 'WriteFile', ok: true }, { name: 'exec_command', ...run }] }))).toEqual(['unverified_claim'])
  }
})
