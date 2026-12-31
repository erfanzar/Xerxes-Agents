// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import {
  FACTORY_COMMAND_LENGTH, FACTORY_MAX_CHECKS, FACTORY_WINDOWS, checkFolder, factoryArgv, parseFactoryBrief, parseFactoryRun,
  type FactoryAction, type FactoryRun,
} from '../src/client/factory.js'
import { briefFormat, checkReceipt, hostFacts, needsLocalAccess, plannerAnswer, plannerProposal, unavailableFactoryCheck } from '../src/daemon/factoryChecks.js'
import { withTempWorkspace } from './support/tempWorkspace.js'

const check = { description: 'Exercise the new control', command: 'bun test test/control.test.ts' }
const brief = { outcome: 'Add a control', scope: 'Control and its tests', constraints: 'Keep existing shortcuts', checks: [check] }
const initial: FactoryRun = {
  id: 'run', sessionId: 'owner', revision: 1, request: 'Add a control', model: 'offline', stage: 'brief', status: 'ready',
  message: 'Review your brief', updatedAt: 123, repairs: 0, brief, evidence: [], activity: ['Brief ready'], conversation: [],
}

test('Factory decodes editable briefs and rejects empty, duplicate or unsafe checks', () => {
  expect(parseFactoryBrief(brief)).toEqual(brief)
  for (const checks of [[], [check, check], [{ ...check, command: '' }], [{ ...check, command: 'bun test && git push' }],
    [{ ...check, command: 'bun test ../other' }], [{ ...check, command: 'sh -c whoami' }], [{ ...check, command: 'bun install' }]]) {
    expect(parseFactoryBrief({ ...brief, checks })).toBeUndefined()
  }
})

test('Brief and run parsers normalize optional constraints without mutating input', () => {
  const { constraints: _, ...minimal } = brief
  for (const input of [minimal, { ...brief, constraints: '' }, { ...brief, constraints: '  \n' }]) {
    expect(parseFactoryBrief(input)).toEqual({ ...brief, constraints: '' })
    expect(parseFactoryRun({ ...initial, brief: input })?.brief?.constraints).toBe('')
    expect(plannerAnswer(JSON.stringify(input)).brief.constraints).toBe('')
  }
  expect('constraints' in minimal).toBe(false)
  for (const constraints of [null, 0, false, {}, '\0', ' '.repeat(4001)]) {
    expect(parseFactoryRun({ ...initial, brief: { ...brief, constraints } })).toBeUndefined()
  }
  expect(parseFactoryRun({ ...initial, brief: undefined })).toBeUndefined()
  const { brief: _brief, ...state } = initial
  expect(parseFactoryRun({ ...state, status: 'running' })).toEqual({ ...state, status: 'running' })
})

test('Open is an explicit choice, not another numeric budget; continuations cannot grant handoff', () => {
  const open: FactoryAction = { action: 'start', brief, window: 'open' }
  expect(parseFactoryRun({ ...initial, window: open.window })?.window).toBe('open')
  expect(FACTORY_WINDOWS).toEqual({ standard: { minutes: 30, calls: 100, repairs: 2 }, extended: { minutes: 120, calls: 400, repairs: 8 } })
  const actions: FactoryAction[] = [{ action: 'start', brief, window: 'extended' }, { action: 'continue' },
    { action: 'continue', window: 'standard' }, { action: 'inspect' }, { action: 'editChecks' }]
  expect(actions.map(action => action.action)).toEqual(['start', 'continue', 'continue', 'inspect', 'editChecks'])
  const blocked = { ...initial, status: 'blocked', stage: 'verify', repairs: 10, window: 'extended' }
  for (const continuation of ['budget', 'repair', 'verify', 'review', 'plan'] as const) {
    for (const status of ['blocked', 'running']) expect(parseFactoryRun({ ...blocked, status, continuation })?.continuation).toBe(continuation)
    for (const status of ['ready', 'stopped', 'paused', 'applying', 'applied']) expect(parseFactoryRun({ ...initial, status, continuation })).toBeUndefined()
  }
  for (const invalid of ['constructor', 'unlimited', null, [], {}, 0, true]) {
    expect(parseFactoryRun({ ...blocked, window: invalid })).toBeUndefined()
    expect(parseFactoryRun({ ...blocked, continuation: invalid })).toBeUndefined()
  }
})

const cases = [{ kind: 'success', description: 'Control works' }, { kind: 'negative', description: 'Reject invalid input' }] as const

test('Only a bounded non-executable proposal with both scout cases can replace the ready brief', () => {
  const { brief: _brief, ...state } = initial
  const proposal = { ...brief, checks: [{ ...check, command: '' }] }
  const ready = { ...state, proposal, cases }
  expect(parseFactoryRun(ready)).toEqual(ready)
  expect(parseFactoryRun({ ...ready, proposal: { ...proposal, checks: [] } })?.proposal?.checks).toEqual([])
  const inherited = { __proto__: { scope: proposal.scope }, outcome: proposal.outcome, constraints: '', checks: [], extra: 'raw' }
  for (const change of [{ brief }, { cases: undefined }, { cases: [cases[0]] }, { cases: [cases[0], cases[0]] },
    { stage: 'verify', status: 'running' }, { proposal: brief }, { proposal: null }, { proposal: {} }, { proposal: inherited }]) {
    expect(parseFactoryRun({ ...ready, ...change })).toBeUndefined()
  }
  for (const change of [{ outcome: 'a'.repeat(4001) }, { scope: null }, { constraints: 'bad\0' }, { extra: 'raw' },
    { checks: [null] }, { checks: Array(25).fill(check) }, { checks: [{ ...check, command: 'a'.repeat(2049) }] },
    { checks: [{ ...check, description: 'a'.repeat(601) }] }, { checks: [{ command: '', description: '', extra: 'raw' }] },
    { checks: [{ command: 'bad\u202e', description: 'description' }] }, { checks: [{ description: 'no command field' }] }]) {
    expect(parseFactoryRun({ ...ready, proposal: { ...proposal, ...change } })).toBeUndefined()
  }
})

test('An unavailable check index must name a valid check in the brief stage', () => {
  const ready = { ...initial, brief: { ...brief, checks: [check, { ...check, command: 'bun run test:missing' }] } }
  for (const problemCheck of [0, 1]) expect(parseFactoryRun({ ...ready, problemCheck })?.problemCheck).toBe(problemCheck)
  for (const problemCheck of [-1, 0.5, 2, NaN, Infinity, null, '0', false]) {
    expect(parseFactoryRun({ ...ready, problemCheck })).toBeUndefined()
  }
  const { brief: _brief, ...state } = initial
  expect(parseFactoryRun({ ...initial, stage: 'build', status: 'running', problemCheck: 0 })).toBeUndefined()
  expect(parseFactoryRun({ ...state, status: 'blocked', problemCheck: 0 })).toBeUndefined()
  expect(parseFactoryRun({ ...state, cases, proposal: { ...brief, scope: '' }, problemCheck: 0 })).toBeUndefined()
})

test('Retry roles cannot escape the brief', () => {
  for (const retryWorker of ['scout', 'planner'] as const) {
    expect(parseFactoryRun({ ...initial, retryWorker })?.retryWorker).toBe(retryWorker)
    expect(parseFactoryRun({ ...initial, status: 'blocked', stage: 'build', retryWorker })).toBeUndefined()
  }
  for (const value of ['builder', null, [], false]) expect(parseFactoryRun({ ...initial, retryWorker: value })).toBeUndefined()
})

test('Malformed progress is refused', () => {
  for (const value of ['builder', null, [], false]) {
    expect(parseFactoryRun({ ...initial, progress: value })).toBeUndefined()
  }
})

test('Up to 24 exact checks and 2048 characters per command survive a verified handoff', () => {
  expect(FACTORY_MAX_CHECKS).toBe(24)
  expect(FACTORY_COMMAND_LENGTH).toBe(2048)
  const checks = Array.from({ length: 24 }, (_, i) => ({ ...check, command: `bun test test${i}`.padEnd(2048, 'a') }))
  const evidence = checks.map(c => ({ ...c, exitCode: 0, output: '1 pass' }))
  const handoff: FactoryRun = { ...initial, stage: 'handoff', brief: { ...brief, checks }, workspaceId: 'ws', reviewId: 'a'.repeat(64),
    destinationState: 'b'.repeat(64), diff: 'changes', review: 'accepted', evidence, window: 'standard', repairs: 3 }
  expect(parseFactoryRun(handoff)).toEqual(handoff)
  for (const status of ['ready', 'applying', 'applied', 'blocked', 'running']) {
    expect(parseFactoryRun({ ...handoff, status, continuation: 'review' })).toBeUndefined()
  }
  expect(parseFactoryRun({ ...handoff, evidence: evidence.toReversed() })).toBeUndefined()
  expect(parseFactoryRun({ ...handoff, evidence: [...evidence, evidence[0]], status: 'blocked' })).toBeUndefined()
  expect(parseFactoryBrief({ ...brief, checks: [...checks, check] })).toBeUndefined()
  expect(factoryArgv(`${checks[0]!.command}x`)).toBeUndefined()
  expect(briefFormat).toContain('24')
  expect(briefFormat).toContain('2048')
})

test('Private run titles are optional for legacy checkpoints and bounded plain text on the wire', () => {
  expect(parseFactoryRun(initial)).toEqual(initial)
  const titled = { ...initial, title: 'Keyboard controls' }
  expect(parseFactoryRun(titled)).toEqual(titled)
  for (const title of [false, null, {}, '', ' ', 'a'.repeat(61), 'two\nlines', 'a\0b', 'a\u202eb', '<b>Title</b>', '[link](url)']) {
    expect(parseFactoryRun({ ...initial, title })).toBeUndefined()
  }
})

test('Planner titles never gate an otherwise valid brief and fall back only to a safe outcome summary', () => {
  for (const title of [undefined, null, 1, {}, ' ', 'a'.repeat(500), 'a\0b', 'a\u202eb', '<img src=x>', '[link](url)',
    'Update /Users/private/account', 'Fix access_token=private-value', 'Handle client_secret: private-value', 'https://example.test/']) {
    expect(plannerAnswer(JSON.stringify({ ...brief, title }))).toEqual({ brief, title: brief.outcome })
  }
  const unsafe = { ...brief, outcome: '<script>unsafe</script>' }
  expect(plannerAnswer(JSON.stringify(unsafe))).toEqual({ brief: unsafe })
  expect(() => plannerAnswer(JSON.stringify({ ...brief, title: 'Keyboard', checks: [] }))).toThrow('supported check')
})

test('Planner titles and outcome summaries redact before shortening, without changing the editable brief', () => {
  const title = '  Fix    notifications for someone@example.test.  '
  expect(plannerAnswer(JSON.stringify({ ...brief, title }))).toEqual({ brief, title: 'Fix notifications for [redacted]' })
  const outcome = `Update ${'example'.repeat(10)}@example.test preferences.\nMore detail`
  expect(plannerAnswer(JSON.stringify({ ...brief, outcome }))).toEqual({ brief: { ...brief, outcome }, title: 'Update [redacted] preferences' })
  const long = plannerAnswer(JSON.stringify({ ...brief, outcome: 'Support keyboard navigation '.repeat(20) }))
  expect(long.title).toStartWith('Support keyboard navigation')
  expect(long.title?.length).toBeLessThanOrEqual(60)
})

test('Planner keeps exact valid checks and diagnoses partial fields without making a runnable brief', () => {
  const valid = { ...brief, title: 'Keyboard', checks: [{ ...check, command: `bun  test 'control.test.ts'` }] }
  expect(plannerProposal('```json\n' + JSON.stringify(valid) + '\n```')).toEqual({ brief: { ...brief, checks: valid.checks }, title: valid.title })
  for (const [change, reason] of [
    [{ outcome: '' }, /outcome/i], [{ scope: null }, /scope/i], [{ checks: [] }, /supported check/i],
    [{ checks: [check, { command: 'make test' }] }, /describe check 2/i],
    [{ checks: [check, { description: 'Check UI' }] }, /command.*check 2/i],
    [{ checks: [check, { ...check, command: 'bun test --watch' }] }, /supported command.*check 2/i],
    [{ checks: [check, { ...check, command: 'bun  test "test/control.test.ts"' }] }, /check 2 repeats/i],
  ] as const) {
    const input = JSON.stringify({ ...brief, ...change })
    const result = plannerProposal(input)
    expect(result.error).toMatch(reason)
    expect(result.brief).toBeUndefined()
    expect(result.proposal).toBeDefined()
    expect(parseFactoryBrief(result.proposal)).toBeUndefined()
    expect(parseFactoryRun({ ...initial, brief: undefined, proposal: result.proposal, cases })?.proposal).toEqual(result.proposal)
    expect(() => plannerAnswer(input)).toThrow(result.error)
  }
})

test('Planner never echoes malformed responses or promotes sanitized, shortened, or dropped fields', () => {
  for (const input of ['', 'private-marker', '{"outcome":"private-marker"', '[]', '{}', '{"title":"private-marker"}', '{"checks":[{}]}']) {
    const result = plannerProposal(input)
    expect(Object.keys(result)).toEqual(['error'])
    expect(result.error).toMatch(/planner|brief/i)
    expect(result.error).not.toContain('private-marker')
    expect(() => plannerAnswer(input)).toThrow(result.error)
  }
  for (const change of [{ constraints: false }, { constraints: 'a'.repeat(4001) }, { scope: 'a'.repeat(4001) },
    { checks: Array.from({ length: 25 }, (_, i) => ({ ...check, command: `bun test case${i}` })) },
    { checks: [check, null] }, { checks: [{ ...check, command: 'bun test'.padEnd(2048, ' ') + ';private-marker' }] },
    { checks: [{ ...check, command: 'bun test\0' }] }]) {
    const result = plannerProposal(JSON.stringify({ ...brief, ...change }))
    expect(result.error).toBeTruthy()
    expect(result.brief).toBeUndefined()
    expect(parseFactoryBrief(result.proposal)).toBeUndefined()
    expect(JSON.stringify(result)).not.toContain('private-marker')
  }
  const { proposal, error } = plannerProposal(JSON.stringify({ ...brief, scope: 'ask user@example.test', raw: 'private-marker',
    checks: [check, { ...check, command: 'bad\u202eprivate-marker', debug: 'private-marker' }] }))
  expect(proposal).toEqual({ ...brief, scope: 'ask [redacted]', checks: [check, { ...check, command: '' }] })
  expect(error).toMatch(/command.*check 2/i)
  expect(error).not.toContain('private-marker')
})

test('Planner recovery drops sensitive assignments, without changing a supported sibling command', () => {
  const privateCheck = { description: 'Collect data', command: 'bun test && echo token=private-marker' }
  const result = plannerProposal(JSON.stringify({ ...brief, title: 'Credentials', scope: 'client_secret: private-marker', checks: [check, privateCheck] }))
  expect(result.proposal?.checks[0]).toEqual(check)
  expect(JSON.stringify(result)).not.toContain('private-marker')
  expect(parseFactoryBrief(result.proposal)).toBeUndefined()
})

test('Factory rejects malformed wire state, unbounded payloads and unproven handoffs', () => {
  for (const bad of [{ status: 'green' }, { revision: NaN }, { activity: [{}] }, { stage: 'handoff' }, { repairs: -1 }, { repairs: 1.5 }, { repairs: Number.MAX_SAFE_INTEGER + 1 },
    { evidence: [{ ...check, exitCode: '0' }] }, { conversation: [null] }, { preview: { path: 'a', content: 'a'.repeat(500_000) } }]) {
    expect(parseFactoryRun({ ...initial, ...bad })).toBeUndefined()
  }
})

test('Factory accepts real offline checks and focused runner arguments', () => {
  for (const command of [check.command, 'bun test', 'bun run check', 'bun run test:runtime', 'tsc --noEmit',
    'npm test -- test/control.test.ts', 'pnpm run test:ui src/control.test.ts', 'yarn test ./tests',
    'vitest run src/control.test.ts', 'jest run control', 'cargo check', 'cargo test --test control',
    'go test ./...', 'go test -run TestControl ./control', 'make check']) {
    expect(factoryArgv(command)).toEqual(command.split(' '))
  }
})

const focused = `  bun   test "tests/User Controls.test.ts" -t 'moves  focus' --only-failures  `
const focusedArgv = ['bun', 'test', 'tests/User Controls.test.ts', '-t', 'moves  focus', '--only-failures']

test('Factory groups quoted arguments, preserves exact evidence and rejects duplicate argv', () => {
  expect(factoryArgv(focused)).toEqual(focusedArgv)
  expect(factoryArgv(`bun test --test-name-pattern="moves focus" './UI tests/control.test.ts'`))
    .toEqual(['bun', 'test', '--test-name-pattern=moves focus', './UI tests/control.test.ts'])
  const item = { ...check, command: focused }
  const raw = { command: focusedArgv, cwd: '.', sandbox: 'bubblewrap', timedOut: false, exitCode: 0, stdout: '', stderr: '1 pass' }
  expect(checkReceipt(item, [JSON.stringify(raw)])).toEqual({ ...item, exitCode: 0, output: '1 pass' })
  for (const altered of [{ command: focused.trim().split(/ +/) }, { sandbox: 'none' }, { backgrounded: true }]) {
    expect(() => checkReceipt(item, [JSON.stringify({ ...raw, ...altered })])).toThrow('did not run')
  }
  for (const results of [[], [JSON.stringify(raw), JSON.stringify(raw)], ['not a receipt']]) expect(() => checkReceipt(item, results)).toThrow('did not run')
  // Running out of time or printing nothing is a failed check the builder can act on, never a pass or a dead end.
  expect(checkReceipt(item, [JSON.stringify({ ...raw, timedOut: true, exitCode: 0 })])).toMatchObject({ exitCode: 124, note: expect.stringContaining('ran out of time') })
  expect(checkReceipt(item, [JSON.stringify({ ...raw, stderr: '' })])).toMatchObject({ exitCode: 1, note: expect.stringContaining('without reporting any test') })
  expect(parseFactoryBrief({ ...brief, checks: [item] })?.checks).toEqual([item])
  for (const command of ['   ', `bun   test "test/control.test.ts"`, `bun test 'test/control.test.ts'`]) {
    expect(parseFactoryBrief({ ...brief, checks: [check, { ...check, command }] })).toBeUndefined()
  }
})

test('Factory accepts runner-specific offline flag combinations', () => {
  for (const command of ['bun test --test-name-pattern control --only-failures', 'bun test --bail --timeout 10000 test/control.test.ts',
    'bun test --timeout=30000 --concurrent', 'bun test --bail=1 --only-failures', 'tsc --noEmit --pretty false',
    'vitest run -t control src/control.test.ts', 'jest --ci --runInBand control',
    'npm test -- --runInBand control', 'cargo test --offline --lib control::focus', 'go test -v -count=1 -run TestControl ./...']) {
    expect(factoryArgv(command)).toEqual(command.split(' '))
  }
})

test('Preflight recognizes quoted direct Bun tests and missing project scripts without executing setup', () => withTempWorkspace(async ({ dir, write }) => {
  const preflight = (command: string) => unavailableFactoryCheck(dir, { ...brief, checks: [{ ...check, command }] })
  expect(await preflight(focused)).toBeUndefined()
  expect(await preflight('bun run test:missing')).toContain('test:missing')
  await write('package.json', JSON.stringify({ scripts: { 'test:ui': 'bun test' } }))
  expect(await preflight('bun   run test:ui "UI tests/control.test.ts"')).toBeUndefined()
  expect(await preflight('bun run test:missing')).toContain('test:missing')
}))

test('Factory rejects informational, non-executing and runner override arguments', () => {
  const invalid = [
    'bun test --help', 'bun run check -h', 'npm test --version', 'tsc --noEmit --showConfig', 'tsc --noEmit --listFilesOnly',
    'jest run --listTests', 'vitest run --passWithNoTests', 'npm test -- --pass-with-no-tests', 'go test -list .',
    'cargo test -- --list', 'cargo test --no-run', 'make check -n', 'make test --dry-run', 'pnpm run check --dryRun',
    'make test SHELL=sh', 'make check -fother', 'npm run check --script-shell=sh', 'bun test -i', 'bun test -r./setup.ts',
    'bun test --config=local.toml', 'cargo test --manifest-path=other/Cargo.toml', 'tsc --noEmit -p other',
    'bun test test/../../control.test.ts', 'bun test C:/tests', 'bun test --cwd=../other', 'go test -run ../other',
    `bun test "test cases/../outside"`, `bun test '/tmp/test.ts'`, `bun test "./a\\b"`, `bun test "foo; echo bar"`,
    `bun test "$(echo foo)"`, `bun test "foo"bar`, `bun test 'unterminated`, `bun test ''`, 'bun test\nhelp',
    'bun test -t', 'bun test -t --help', `bun test -t '.*'`, `bun test -t ' '`, 'bun test --test-name-pattern=../outside',
    'bun test --watch', 'bun test --bail=0', 'bun test --timeout=0', 'bun test --timeout=120001', 'bun test --env-file .env',
    'bun test --only-failures --pass-with-no-tests', 'bun test --only-failures --preload ./setup.ts', 'bun test --update-snapshots',
    'bun test --test-name-pattern foo -t bar', 'bun test -- --help', 'npm test -- --config other', 'npm test --if-present',
    'bun run test --dry-run', 'bun run test -- --no-run', 'jest --runInBand --listTests', 'cargo test --offline --no-run',
    'go test -v -exec runner', 'go test -count=0 ./...', 'bun test "NODE_ENV=test"', 'bun test "@args"',
  ]
  expect(invalid.filter(command => factoryArgv(command))).toEqual([])
})

function receipt(command: string, stdout: string, stderr = '', exitCode = 0) {
  return checkReceipt({ ...check, command }, [JSON.stringify({
    command: command.split(' '), cwd: '.', sandbox: 'seatbelt', timedOut: false, exitCode, stdout, stderr,
  })])
}

test('Factory rejects successful receipts that exercised no tests', () => {
  const empty = [
    ' 0 pass\n 2 skip\n 0 fail\nRan 2 tests across 1 file.', '\u001b[32m0 pass\u001b[0m\n0 fail',
    'No test files found, exiting with code 0', 'Tests: 0 total', 'Tests  2 skipped (2)', 'error: regex "focus" matched 0 tests.',
    'running 0 tests\ntest result: ok. 0 passed; 0 failed', '=== no tests ran in 0.02s ===',
    '# tests 0\n# pass 0', '  0 passing (1ms)', 'Ran 0 tests in 0.01s', 'Tests run: 0, Failures: 0',
    'No tests to run', '0 tests collected', 'collected 0 items', 'ℹ tests 3\nℹ pass 0\nℹ skipped 3',
  ]
  const none = { exitCode: 1, note: expect.stringContaining('ran no tests') }
  for (const output of empty) expect(receipt('bun run test', '', output)).toMatchObject(none)
  expect(receipt('go test ./...', '?\texample/pkg\t[no test files]\nok\texample/other\t0.01s [no tests to run]')).toMatchObject(none)
  expect(receipt('go test ./...', 'ok\texample/pkg\t0.01s [no tests to run]')).toMatchObject(none)
})

test('A silent test command is not evidence that any tests ran', () => {
  for (const command of [check.command, 'npm test', 'bun run test:ui', 'vitest run', 'make test', 'go test ./...', 'cargo test']) {
    expect(receipt(command, '', '\u001b[0m\n ')).toMatchObject({ exitCode: 1, note: expect.stringContaining('proves nothing') })
  }
  expect(receipt(check.command, '', '', 1).exitCode).toBe(1)
  expect(receipt('bun run typecheck', '').exitCode).toBe(0)
})

test('Factory preserves real successes and reports actual nonzero exit codes even with empty test output', () => {
  expect(receipt('go test ./...', '?\texample/pkg\t[no test files]\nok\texample/other\t(cached)').exitCode).toBe(0)
  expect(receipt('cargo test', 'test result: ok. 1 passed; 0 failed\nrunning 0 tests\ntest result: ok. 0 passed; 0 failed').exitCode).toBe(0)
  expect(receipt(check.command, '', ' 10 pass\n 0 fail').exitCode).toBe(0)
  expect(receipt('tsc --noEmit', '').exitCode).toBe(0)
  expect(receipt(check.command, '', 'No tests found', 7)).toEqual({ ...check, exitCode: 7, output: 'No tests found' })
})

test('a command the planner lists twice becomes one check that proves both results', () => {
  const twice = plannerProposal(JSON.stringify({ outcome: 'Works', scope: 'App', constraints: '', checks: [
    { description: 'Adds items.', command: 'bun test' }, { description: 'Types are right', command: 'bun run check' }, { description: 'Removes items', command: 'bun  test' }] }))
  expect(twice.error).toBeUndefined()
  expect(twice.brief?.checks).toEqual([{ description: 'Adds items; Removes items', command: 'bun test' }, { description: 'Types are right', command: 'bun run check' }])
})

test('a check may run in one named folder of the project, and that folder can still be missing when the brief is written', () => withTempWorkspace(async ({ dir, write }) => {
  for (const [command, folder, inner] of [
    ['swift test --package-path macos --filter AppTests', 'macos', ['swift', 'test', '--filter', 'AppTests']],
    ['cargo test --manifest-path crates/api/Cargo.toml --test server', 'crates/api', ['cargo', 'test', '--test', 'server']],
    ['npm --prefix web run test:unit', 'web', ['npm', 'run', 'test:unit']], ['pnpm --dir web test', 'web', ['pnpm', 'test']], ['yarn --cwd web test', 'web', ['yarn', 'test']],
    ['bun run --cwd web typecheck', 'web', ['bun', 'run', 'typecheck']],
  ] as const) {
    expect(factoryArgv(command)).toEqual(command.split(' '))
    expect(checkFolder(factoryArgv(command)!)).toEqual({ folder, argv: [...inner] })
  }
  for (const command of ['npm --prefix ../web test', 'npm --prefix /tmp test', 'npm --prefix .git test', 'npm --prefix web install', 'npm --prefix web --prefix api test', 'bun --cwd web test',
    'cargo test --manifest-path Cargo.toml', 'cargo test --manifest-path ../x/Cargo.toml', 'cargo run --manifest-path api/Cargo.toml', 'swift run --package-path macos']) expect(factoryArgv(command)).toBeUndefined()
  const plan = (command: string) => ({ outcome: 'x', scope: 'x', constraints: '', checks: [{ description: 'x', command }] })
  expect(await unavailableFactoryCheck(dir, plan('bun run --cwd web typecheck'))).toBeUndefined()
  await write('web/package.json', '{"scripts":{"test":"bun test"}}')
  expect(await unavailableFactoryCheck(dir, plan('bun run --cwd web typecheck'))).toContain('web/package.json')
  expect(await unavailableFactoryCheck(dir, plan('bun run --cwd web test'))).toBeUndefined()
}))

test('agents are told what this computer has', () => {
  const host = { platform: 'darwin' as const, bunExecutable: '/x/bun', which: (name: string) => ['swift', 'cargo'].includes(name) ? `/bin/${name}` : null, run: async () => 0 }
  expect(hostFacts(host)).toMatch(/^Installed on this computer: bun, cargo, swift\. Not installed: node, .*XCTest, xcodebuild/)
  expect(hostFacts({ ...host, platform: 'linux' })).not.toContain('XCTest')
})

test('only a refused port or GPU asks the owner, never a test that merely mentions one', () => {
  for (const output of ['Error: listen EPERM: operation not permitted 127.0.0.1:0', 'error: Failed to start server. Is port 0 in use?', 'listen tcp 127.0.0.1:0: bind: operation not permitted',
    '    self.socket.bind(self.server_address)\n    ~~~~~~~~~~~~~~~~^^^\nPermissionError: [Errno 1] Operation not permitted']) expect(needsLocalAccess({ exitCode: 1, output })).toBe(true)
  for (const output of ['expected 403 permission denied, got 200 for POST /connect', 'report: Permission denied (os error 13)', 'failed to open Cargo.lock: Operation not permitted (os error 1)']) expect(needsLocalAccess({ exitCode: 1, output })).toBe(false)
})

test('a check that needs a file the build may write is not refused in advance', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = (command: string, ...edits: string[]) => ({ outcome: 'x', scope: 'x', constraints: '', checks: [{ description: 'x', command }], ...(edits.length ? { edits } : {}) })
  await write('package.json', '{"scripts":{"test":"bun test"}}'); await write('Cargo.toml', '[package]\nname = "a"\n')
  expect(await unavailableFactoryCheck(dir, plan('bun run typecheck'))).toContain('typecheck')
  expect(await unavailableFactoryCheck(dir, plan('bun run typecheck', 'package.json'))).toBeUndefined()
  if (Bun.which('swift')) expect(await unavailableFactoryCheck(dir, plan('swift test'))).toContain('Package.swift')
  if (Bun.which('swift')) expect(await unavailableFactoryCheck(dir, plan('swift test', 'Package.swift'))).toBeUndefined()
  if (Bun.which('cargo')) expect(await unavailableFactoryCheck(dir, plan('cargo test'))).toContain('generate-lockfile')
}))
