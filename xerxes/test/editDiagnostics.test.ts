// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { CommandResult, CommandRunner } from '../src/runtime/changeGuard.js'
import {
  EditDiagnostics, detectChecker, diagnosticKey, editDiagnosticsFor,
  formatEditDiagnostics, parseDiagnostics, resetEditDiagnostics,
} from '../src/runtime/editDiagnostics.js'

const CWD = '/workspace'
const TSC = { source: 'tsc', command: ['tsc', '--noEmit'] } as const

function scriptedRunner(outputs: readonly string[], gitStatus = '') {
  const calls: string[][] = []
  let i = 0
  const runner: CommandRunner = (args): CommandResult => {
    calls.push([...args])
    if (args[1] === 'rev-parse') return { exitCode: 0, stdout: CWD + '\n' }
    if (args[0] === 'git') return { exitCode: 0, stdout: gitStatus }
    const stdout = outputs[Math.min(i++, outputs.length - 1)] ?? ''
    return { exitCode: stdout ? 2 : 0, stdout }
  }
  return { calls, runner }
}

test('checker detection follows workspace markers and honors an override', () => {
  for (const [marker, source] of [['tsconfig.json', 'tsc'], ['pyproject.toml', 'ruff'], ['Cargo.toml', 'cargo']] as const) {
    expect(detectChecker(CWD, p => p.endsWith(marker))).toMatchObject({ source })
  }
  expect(detectChecker(CWD, () => false)).toBeUndefined()
  expect(detectChecker(CWD, () => true)).toMatchObject({ source: 'tsc' })
  expect(new EditDiagnostics(CWD, { checker: { source: 'ruff', command: ['ruff', 'check'] }, fileExists: () => true }).checker)
    .toMatchObject({ source: 'ruff', command: ['ruff', 'check'] })
})

test('diagnostics parse per source into path-keyed identity tuples', () => {
  const tsc = parseDiagnostics(
    'src/a.ts(12,5): error TS2345: Argument of type string is not assignable.\n'
    + 'src/a.ts(12,5): error TS2345: Argument of type string is not assignable.\n'
    + 'src/b.ts(3,1): warning TS6133: Unused local.\nerror TS18003: No inputs were found in config file.\n', 'tsc', CWD,
  )
  expect(tsc.get('/workspace/src/a.ts')?.size).toBe(1)
  expect([...(tsc.get('/workspace/src/b.ts') ?? new Map()).values()][0])
    .toMatchObject({ severity: 'warning', source: 'tsc', code: 'TS6133', range: { startLine: 3, startColumn: 1, endLine: 3, endColumn: 1 } })
  expect(tsc.size).toBe(2)
  const ruff = [...(parseDiagnostics('pkg/mod.py:4:1: F401 [*] `os` imported but unused\npkg/mod.py:9:80: W505 doc line too long\n', 'ruff', CWD).get('/workspace/pkg/mod.py') ?? new Map()).values()]
  expect(ruff.map(e => e.severity)).toEqual(['error', 'warning'])
  expect(ruff[0]?.message).toBe('`os` imported but unused')
  expect([...(parseDiagnostics('src/main.rs:2:5: error[E0425]: cannot find value `x`\n', 'cargo', CWD).get('/workspace/src/main.rs') ?? new Map()).values()][0])
    .toMatchObject({ code: 'E0425', message: 'cannot find value `x`', severity: 'error' })
  expect(parseDiagnostics('src/a.ts(1,1): error TS1: x', 'unknown-checker', CWD).size).toBe(0)
  expect(diagnosticKey({ severity: 'error', source: 'tsc', code: 'TS1', range: { startLine: 1, startColumn: 2, endLine: 1, endColumn: 2 }, message: 'boom' }).split('\u001f'))
    .toEqual(['error', 'tsc', 'TS1', '1:2-1:2', 'boom'])
})

test('only new diagnostics in baselined paths reach the report, and baselines refresh after it', async () => {
  const base = 'src/tracked.ts(1,1): error TS1000: pre-existing\nsrc/untouched.ts(1,1): error TS1001: unrelated pre-existing\n'
  const after = base + 'src/tracked.ts(9,3): error TS2345: fresh breakage\nsrc/untouched.ts(4,4): error TS2322: someone else broke this\n'
  const diag = new EditDiagnostics(CWD, { checker: TSC, commandRunner: scriptedRunner([base, after, after]).runner, includeWorkspaceRisk: false })
  await diag.noteFileWillChange('src/tracked.ts')
  expect(diag.trackedPaths).toEqual(['/workspace/src/tracked.ts'])
  const rep = await diag.report()
  expect(rep.files).toHaveLength(1)
  expect(rep.files[0]?.path).toBe('/workspace/src/tracked.ts')
  expect(rep.files[0]?.diagnostics.map(e => e.code)).toEqual(['TS2345'])
  expect(rep.text).toContain('src/tracked.ts:9:3 error TS2345: fresh breakage')
  expect(rep.text).not.toContain('pre-existing')
  expect(rep.text).not.toContain('untouched.ts')
  await diag.noteFileWillChange('src/tracked.ts')
  expect((await diag.report()).text).toBe('')
})

test('report stays silent without a baseline, without a checker, and when the checker cannot run', async () => {
  const { runner, calls } = scriptedRunner(['src/a.ts(1,1): error TS1: boom\n'])
  expect((await new EditDiagnostics(CWD, { checker: TSC, commandRunner: runner }).report()).text).toBe('')
  expect(calls).toHaveLength(0)
  const noChecker = new EditDiagnostics(CWD, { commandRunner: runner, fileExists: () => false })
  noChecker.begin(); await noChecker.noteFileWillChange('src/a.ts')
  expect((await noChecker.report()).text).toBe('')
  const missing = new EditDiagnostics(CWD, { checker: TSC, commandRunner: () => { throw new Error('tsc: command not found') } })
  await missing.noteFileWillChange('src/a.ts')
  expect((await missing.report()).text).toBe('')
})

test('unannounced edits are recovered from git status and risky changes ride along as a fact', async () => {
  const after = 'src/daemon/server.ts(4,2): error TS2554: expected 1 argument\n'
  const { runner, calls } = scriptedRunner(['', after, after], ' M src/daemon/server.ts\n D xerxes/test/regression.test.ts\n')
  const diag = new EditDiagnostics(CWD, { checker: TSC, commandRunner: runner })
  diag.begin()
  const rep = await diag.report()
  expect(rep.text).toContain('src/daemon/server.ts:4:2 error TS2554: expected 1 argument')
  expect(rep.text).toContain('tracked test file(s) were deleted')
  expect(rep.text).not.toContain('No recent Bun test')
  expect(calls.some(c => c[0] === 'git' && c.includes('--untracked-files=all'))).toBe(true)
})

test('reports are hard bounded by file count, per-file count, and total characters', () => {
  const files = Array.from({ length: 12 }, (_, fi) => ({
    path: `/workspace/src/file${fi}.ts`,
    diagnostics: Array.from({ length: 9 }, (_, i) => ({
      severity: 'error' as const, source: 'tsc', code: `TS${1000 + i}`,
      range: { startLine: i + 1, startColumn: 1, endLine: i + 1, endColumn: 1 }, message: 'x'.repeat(400),
    })),
  }))
  const bounded = formatEditDiagnostics(files, { cwd: CWD, source: 'tsc' })
  expect(bounded.truncated).toBe(true)
  expect(bounded.text.length).toBeLessThanOrEqual(3000)
  expect(bounded.text).toContain('108 new problem(s) in 12 file(s)')
  const single = formatEditDiagnostics([{
    path: '/workspace/src/one.ts',
    diagnostics: [{ severity: 'warning', source: 'tsc', code: 'TS6133', range: { startLine: 2, startColumn: 4, endLine: 2, endColumn: 4 }, message: 'unused' }],
  }], { cwd: CWD, source: 'tsc', suffix: 'Risky workspace changes detected:' })
  expect(single.truncated).toBe(false)
  expect(single.text).toContain('src/one.ts:2:4 warning TS6133: unused')
  expect(single.text).toContain('Risky workspace changes detected:')
  expect(formatEditDiagnostics([], { cwd: CWD, source: 'tsc' })).toEqual({ text: '', truncated: false })
})

test('the per-workspace instance is shared so the mutation site and the turn boundary agree', () => {
  resetEditDiagnostics()
  const first = editDiagnosticsFor(CWD, { checker: TSC, fileExists: () => false })
  expect(editDiagnosticsFor('/workspace/')).toBe(first)
  expect(editDiagnosticsFor('/other-workspace', { fileExists: () => false })).not.toBe(first)
  resetEditDiagnostics(CWD)
  expect(editDiagnosticsFor(CWD, { fileExists: () => false })).not.toBe(first)
  resetEditDiagnostics()
})
