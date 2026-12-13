// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { DEFAULT_TOOL_CAPABILITIES } from '../src/executors/toolRegistry.js'
import { ChangeGuardReport, analyzeStatusLines, analyzeWorkspaceChanges, changedWorkspacePaths, formatChangeGuardNotification, parsePorcelainStatus } from '../src/runtime/changeGuard.js'
import { ExecutionRegistry } from '../src/runtime/executionRegistry.js'
import { HistoryLog } from '../src/runtime/history.js'
import { buildInsightsReport, formatInsightsReport } from '../src/runtime/insights.js'
import { inspectObjectiveResponse, normalizeInteractionMode, objectiveGuardRetryLimit } from '../src/runtime/objectiveGuard.js'
import { TranscriptEntry, TranscriptStore } from '../src/runtime/transcript.js'

test('objective guard accepts verified outcomes or evidenced blockers and rejects premature objective final answers', () => {
  const pass = { inputs: { cmd: 'bun', args: ['test'] }, name: 'exec_command', permitted: true, result: JSON.stringify({ exitCode: 0, timedOut: false, stdout: '12 pass' }) }
  const fail = { inputs: { cmd: 'bun', args: ['test'] }, name: 'exec_command', permitted: true, result: JSON.stringify({ exitCode: 1, stderr: 'package not installed', timedOut: false }) }
  const write = { inputs: { file_path: 'src/answer.ts', content: 'export const answer = 42' }, name: 'WriteFile', permitted: true, result: 'Wrote src/answer.ts.' }
  const running = { inputs: { cmd: 'bun test' }, name: 'exec_command', permitted: true, result: JSON.stringify({ command: 'bun test', exit_code: null, running: true }) }

  expect(normalizeInteractionMode('goal-runner')).toBe('objective')
  expect(normalizeInteractionMode('anything', true)).toBe('plan')
  expect(objectiveGuardRetryLimit({}, { environment: { XERXES_OBJECTIVE_GUARD_MAX_RETRIES: '9' } })).toBe(9)
  expect(objectiveGuardRetryLimit({ objective_guard_max_retries: 'not-a-number' })).toBe(6)
  expect(objectiveGuardRetryLimit({ objective_guard_max_retries: 0 }, { environment: { XERXES_OBJECTIVE_GUARD_MAX_RETRIES: '8' } })).toBe(8)

  expect(inspectObjectiveResponse('', { mode: 'objective' })).toMatchObject({ shouldContinue: true, reason: 'empty assistant response' })
  expect(inspectObjectiveResponse('Verified complete: all tests pass.', { mode: 'objective' })).toMatchObject({ shouldContinue: true, reason: expect.stringContaining('without current-turn verification evidence') })
  expect(inspectObjectiveResponse('Verified complete: all tests pass.', { evidence: { verificationSignals: ['bun test completed with exit code 0'] }, mode: 'objective' }).shouldContinue).toBe(false)

  const cases: Array<[string, Parameters<typeof inspectObjectiveResponse>[1]['evidence'], boolean]> = [
    ['All tests pass.', { toolExecutions: [pass] }, false],
    ['All tests pass.', { toolExecutions: [fail] }, true],
    ['All tests pass.', { toolExecutions: [running] }, true],
    ['All checks pass.', { toolExecutions: [{ inputs: { scope: 'tests' }, name: 'CheckAgentMessages', permitted: true, result: JSON.stringify({ events: [] }) }] }, true],
    ['All tests pass.', { toolExecutions: [{ inputs: { cmd: 'echo', args: ['tests'] }, name: 'exec_command', permitted: true, result: JSON.stringify({ exitCode: 0, stdout: 'tests', timedOut: false }) }] }, true],
    ['All tests pass.', { toolExecutions: [pass, write] }, true],
    ['All tests pass.', { toolExecutions: [pass, write, pass] }, false],
    ['BLOCKED: missing dependency. Evidence: command stderr says not installed.', undefined, true],
    ['BLOCKED: missing dependency. Evidence: command stderr says not installed.', { toolExecutions: [fail] }, false],
    ['BLOCKED: command is still running. Evidence: command output is pending.', { toolExecutions: [running] }, true],
  ]
  for (const [text, evidence, expected] of cases) {
    expect(inspectObjectiveResponse(text, { mode: 'objective', ...(evidence === undefined ? {} : { evidence }) }).shouldContinue).toBe(expected)
  }
  expect(inspectObjectiveResponse('Here is the honest final state: ❌ still losing. Want me to continue?', { mode: 'objective' }))
    .toMatchObject({ shouldContinue: true, reason: expect.stringContaining('unresolved acceptance marker'), reminder: expect.stringContaining('[Objective gate]') })
  expect(inspectObjectiveResponse('still losing', { mode: 'code' }).shouldContinue).toBe(false)
})

test('change guard classifies porcelain rows, notifies only on damage, and uses an injected git runner', async () => {
  const report = analyzeStatusLines([' D xerxes/test/standaloneTools.test.ts', ' M xerxes/src/tools/standalone.ts', ' M xerxes/src/runtime/queryEngine.ts'])
  expect(report.severity).toBe('error'); expect(report.shouldNotify).toBe(true)
  expect(report.findings.map(f => f.code)).toEqual(['deleted-tests', 'runtime-critical-changed'])
  const note = formatChangeGuardNotification(report)
  expect(note).toContain('tracked test file(s) were deleted'); expect(note).not.toContain('No recent Bun test'); expect(report.fingerprint).toHaveLength(40)
  expect(parsePorcelainStatus(['R  tests/test_old.py -> tests/test_new.py'])[0]).toMatchObject({ oldPath: 'tests/test_old.py', path: 'tests/test_new.py' })

  const through = await analyzeWorkspaceChanges('/workspace', {
    commandRunner: async args => { expect(args).toEqual(['git', 'status', '--porcelain=v1', '--untracked-files=no']); return { exitCode: 0, stdout: ' M xerxes/src/security/policy.ts\n' } },
  })
  expect(through).toMatchObject({ severity: 'warning', shouldNotify: false })

  const changed = await changedWorkspacePaths('/repo/xerxes', {
    commandRunner: async args => {
      if (args[1] === 'rev-parse') return { exitCode: 0, stdout: '/repo\n' }
      expect(args).toEqual(['git', 'status', '--porcelain=v1', '--untracked-files=all'])
      return { exitCode: 0, stdout: ' M xerxes/src/kept.ts\n D xerxes/src/gone.ts\n?? xerxes/src/new.ts\n' }
    },
  })
  expect(changed).toEqual(['/repo/xerxes/src/kept.ts', '/repo/xerxes/src/new.ts'])
  expect(await changedWorkspacePaths('/repo', { commandRunner: () => ({ exitCode: 1, stdout: '' }) })).toEqual([])
  expect((await analyzeWorkspaceChanges('/workspace', { commandRunner: () => ({ exitCode: 1, stdout: '' }) })).statusAvailable).toBe(false)
  expect(await changedWorkspacePaths('/workspace', { commandRunner: () => { throw new Error('git missing') } })).toEqual([])
  expect(new ChangeGuardReport().fingerprint).toBe(new ChangeGuardReport().fingerprint)
})

test('history records immutable event snapshots with helper metadata and persistence views', () => {
  const log = new HistoryLog({ now: () => new Date('2026-07-13T10:00:00.000Z') })
  const ev = log.addToolCall('ReadFile', 'x'.repeat(220), 12.5)
  log.addError('boom', 'tool'); log.addTurn('gpt-4o', 10, 20); log.addPermission('WriteFile', false)
  expect(ev.detail).toHaveLength(200); expect(log.eventCount).toBe(4)
  expect(log.filterByKind('error')[0]).toMatchObject({ title: 'boom', detail: 'tool' })
  expect(log.last(2).map(i => i.kind)).toEqual(['turn', 'permission_denied'])
  expect(log.asMarkdown()).toContain('**tool_call**: ReadFile')
  expect(log.asDicts()[2]).toMatchObject({ model: 'gpt-4o', in_tokens: 10, out_tokens: 20 })
  expect(Object.isFrozen(log.events[0] as object)).toBe(true)
  log.clear(); expect(log.eventCount).toBe(0)
})

test('transcripts preserve message order, provider metadata, flush state, and bounded markdown previews', () => {
  const store = new TranscriptStore({ now: () => new Date('2026-07-13T11:00:00.000Z') })
  store.append('user', 'hello', { request_id: 'one' })
  store.appendEntry(new TranscriptEntry({ role: 'assistant', content: 'x'.repeat(205), timestamp: '2026-07-13T11:00:01.000Z', metadata: { tool_call_id: 'call-1' } }))
  expect(store.flushed).toBe(false); expect(store.turnCount).toBe(1); expect(store.messageCount).toBe(2); expect(store.replay()).toHaveLength(2)
  expect(store.toMessages()).toEqual([{ role: 'user', content: 'hello', request_id: 'one' }, { role: 'assistant', content: 'x'.repeat(205), tool_call_id: 'call-1' }])
  expect(store.asMarkdown()).toContain('...')

  const reserved = new TranscriptStore({ now: () => new Date('2026-07-13T11:00:02.000Z') })
  reserved.append('user', 'trusted content', { role: 'assistant', content: 'spoofed content' })
  expect(reserved.toMessages()).toEqual([{ role: 'user', content: 'trusted content' }])
  store.flush(); expect(store.flushed).toBe(true)
  store.clear(); expect(store).toMatchObject({ flushed: false, messageCount: 0 })
})

test('insights aggregate camel and Python-shaped cost events with time filtering, cache usage, and report formatting', () => {
  const report = buildInsightsReport([
    { model: 'gpt-4o', inputTokens: 200, outputTokens: 100, cacheReadTokens: 800, cacheCreationTokens: 5, costUsd: 0.02, label: 'turn', timestamp: '2026-07-13T11:00:00.000Z' },
    { model: 'claude', in_tokens: 50, out_tokens: 25, cost_usd: 0.01, label: 'turn', timestamp: '2026-07-03T12:00:00.000Z' },
  ], { days: 7, now: new Date('2026-07-13T12:00:00.000Z') })
  expect(report).toMatchObject({ totalEvents: 1, totalCostUsd: 0.02, totalInputTokens: 200, totalOutputTokens: 100, totalCacheReadTokens: 800, totalCacheCreationTokens: 5, cacheHitRate: 0.8, projectedMonthlyCost: 0.6, byLabel: { turn: 1 } })
  expect(report.byModel['gpt-4o']).toMatchObject({ events: 1, costUsd: 0.02 })
  expect(formatInsightsReport(report)).toContain('Top models')
})

test('execution registry entries project safety from a capability record instead of storing a loose flag', () => {
  const reg = new ExecutionRegistry()
  reg.registerTool('Lookup', undefined, { description: 'read a row', safe: true })
  reg.registerTool('Wipe', undefined, { description: 'delete rows', capabilities: { destructive: true, readOnly: true } })
  reg.registerTool('Plain', undefined, { description: 'unclassified' })
  expect(reg.getTool('Lookup')).toMatchObject({ safe: true })
  expect(reg.toolCapabilities('Lookup')).toMatchObject({ destructive: false, readOnly: true })
  expect(reg.getTool('Wipe')?.safe).toBe(false)
  expect(reg.listTools({ safeOnly: true }).map(e => e.name)).toEqual(['Lookup'])
  expect(reg.toolCapabilities('Plain')).toEqual(DEFAULT_TOOL_CAPABILITIES)
  expect(reg.toolCapabilities('never-registered')).toEqual(DEFAULT_TOOL_CAPABILITIES)
  reg.registerFromAgentFunctions([{ name: 'Fetch', description: 'fetch a url', category: 'network', source_hint: 'plugin:web', capabilities: { concurrencySafe: true, openWorld: true, readOnly: true, maxResultBytes: 'nonsense' } }])
  expect(reg.getTool('Fetch')).toMatchObject({ category: 'network', safe: false, sourceHint: 'plugin:web' })
  expect(reg.toolCapabilities('Fetch')).toMatchObject({ concurrencySafe: true, destructive: true, maxResultBytes: DEFAULT_TOOL_CAPABILITIES.maxResultBytes, readOnly: true })
})
