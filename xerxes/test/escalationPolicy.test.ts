// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { EscalationController, parseEscalationConfig, type EscalationConfig, type EscalationOptions } from '../src/runtime/escalationPolicy.js'
import type { CheckFinding } from '../src/runtime/resultChecks.js'

const errors = (n: number): CheckFinding[] => Array.from({ length: n }, (_, i) => ({ code: 'csv_ragged' as const, severity: 'error' as const, path: `out${i}.csv`, message: `row ${i} is ragged` }))
const warnings = (n: number): CheckFinding[] => Array.from({ length: n }, (_, i) => ({ code: 'unverified_claim' as const, severity: 'warn' as const, path: `w${i}`, message: 'claim not verified' }))
const ON: EscalationConfig = { mode: 'on', maxLocalRetries: 2, maxModelChanges: 1, maxAdvisorCalls: 2, maxUsd: 1 }
const ctrl = (o: Partial<EscalationOptions> = {}, cfg: Partial<EscalationConfig> = {}) =>
  new EscalationController({ config: { ...ON, ...cfg }, boundaryMode: 'off', touchesPrivate: false, advisorAvailable: true, alternateModelAvailable: true, ...o })

describe('parseEscalationConfig', () => {
  test('defaults to off with the documented limits', () => {
    expect(parseEscalationConfig({}, {})).toEqual({ mode: 'off', maxLocalRetries: 2, maxModelChanges: 1, maxAdvisorCalls: 2, maxUsd: 1 })
  })
  test('reads the file and lets the env var win for mode', () => {
    const rt = { escalation: { mode: 'on', max_local_retries: 4, max_usd: 2.5 } }
    expect(parseEscalationConfig(rt, {})).toMatchObject({ mode: 'on', maxLocalRetries: 4, maxUsd: 2.5 })
    expect(parseEscalationConfig(rt, { XERXES_ESCALATION: 'off' }).mode).toBe('off')
    expect(parseEscalationConfig({}, { XERXES_ESCALATION: 'ON' }).mode).toBe('on')
  })
  test('rejects bad values and unknown keys, naming the key', () => {
    for (const [rt, env, field] of [
      [{ escalation: { mode: 'maybe' } }, {}, 'escalation.mode'], [{}, { XERXES_ESCALATION: 'yes' }, 'XERXES_ESCALATION'],
      [{ escalation: { max_local_retries: 1.5 } }, {}, 'escalation.max_local_retries'], [{ escalation: { max_model_changes: -1 } }, {}, 'escalation.max_model_changes'],
      [{ escalation: { max_usd: 0 } }, {}, 'escalation.max_usd'], [{ escalation: { max_usd: '1' } }, {}, 'escalation.max_usd'],
      [{ escalation: { retries: 3 } }, {}, 'escalation.retries'], [{ escalation: 'on' }, {}, 'escalation'],
    ] as const) {
      let caught: unknown
      try { parseEscalationConfig(rt, env) } catch (e) { caught = e }
      expect(caught).toBeInstanceOf(ValidationError); expect((caught as ValidationError).field).toBe(field)
    }
  })
})

describe('EscalationController', () => {
  test('off mode never escalates: accept when clean, stop when not', () => {
    expect(ctrl({}, { mode: 'off' }).next({ findings: [] })).toEqual({ action: 'accept' })
    const failing = ctrl({}, { mode: 'off' }), step = failing.next({ findings: errors(1) })
    expect(step).toMatchObject({ action: 'stop', reason: 'escalation off' }); expect(step.action === 'stop' && step.findings).toHaveLength(1)
    expect(failing.summary()).toMatchObject({ localRetries: 0, modelChanges: 0, advisorCalls: 0 })
  })
  test('accepts clean findings', () => {
    const c = ctrl()
    expect(c.next({ findings: [], costUsd: 0.01 })).toEqual({ action: 'accept' })
    expect(c.summary()).toMatchObject({ attempts: 1, lastAction: 'accept', spentUsd: 0.01 })
  })
  test('warn-only findings are accepted, never escalated', () => { expect(ctrl().next({ findings: warnings(3) })).toEqual({ action: 'accept' }) })
  test('walks the full ladder: retry_local, change_model, ask_advisor, stop', () => {
    const c = ctrl()
    expect([6, 5, 4, 3, 2, 1].map(n => c.next({ findings: errors(n) }).action)).toEqual(['retry_local', 'retry_local', 'change_model', 'ask_advisor', 'ask_advisor', 'stop'])
    expect(c.summary()).toMatchObject({ attempts: 6, localRetries: 2, modelChanges: 1, advisorCalls: 2, lastAction: 'stop' })
  })
  test('feedback names exactly the failed checks and the advisor request carries them', () => {
    const c = ctrl({ taskSummary: 'Reconcile the ledgers.' }, { maxLocalRetries: 1, maxModelChanges: 1 })
    const retry = c.next({ findings: errors(3) }); expect(retry.action).toBe('retry_local')
    if (retry.action === 'retry_local') for (const s of ['csv_ragged', 'out0.csv', 'out2.csv']) expect(retry.feedback).toContain(s)
    const change = c.next({ findings: errors(2) }); expect(change.action).toBe('change_model')
    if (change.action === 'change_model') expect(change.feedback).toContain('out1.csv')
    const ask = c.next({ findings: errors(1) }); expect(ask.action).toBe('ask_advisor')
    if (ask.action === 'ask_advisor') { expect(ask.question.length).toBeGreaterThan(0); expect(ask.context).toContain('Reconcile the ledgers.'); expect(ask.context).toContain('out0.csv') }
  })
  test('skips change_model when no alternate model is available', () => {
    const c = ctrl({ alternateModelAvailable: false }, { maxLocalRetries: 1 })
    expect([c.next({ findings: errors(3) }).action, c.next({ findings: errors(2) }).action]).toEqual(['retry_local', 'ask_advisor'])
  })
  test('stops once cumulative spend reaches the limit', () => {
    const c = ctrl(); expect(c.next({ findings: errors(3), costUsd: 0.6 }).action).toBe('retry_local')
    const step = c.next({ findings: errors(2), costUsd: 0.6 })
    expect(step).toMatchObject({ action: 'stop', reason: expect.stringContaining('spend limit') })
    expect(c.summary().spentUsd).toBeCloseTo(1.2); expect(c.next({ findings: [] }).action).toBe('stop')
  })
  test('unknown cost counts as zero and is reported', () => {
    const c = ctrl(); c.next({ findings: errors(3) }); c.next({ findings: errors(2), costUsd: 0.25 })
    expect(c.summary()).toMatchObject({ spentUsd: 0.25, unknownCostAttempts: 1 })
  })
  test('rejects a negative or non-finite cost', () => {
    expect(() => ctrl().next({ findings: errors(1), costUsd: -1 })).toThrow(ValidationError)
    expect(() => ctrl().next({ findings: errors(1), costUsd: Number.NaN })).toThrow(ValidationError)
  })
  test('private boundary skips the advisor and the reason says why', () => {
    const c = ctrl({ boundaryMode: 'private' }, { maxLocalRetries: 1, maxModelChanges: 0 })
    expect(c.next({ findings: errors(3) }).action).toBe('retry_local')
    expect(c.next({ findings: errors(2) })).toMatchObject({ action: 'stop', reason: expect.stringContaining('data boundary is private') })
    expect(c.summary().advisorCalls).toBe(0)
  })
  test('private data under hybrid skips the advisor; with the boundary off it is allowed', () => {
    expect(ctrl({ boundaryMode: 'hybrid', touchesPrivate: true }, { maxLocalRetries: 0, maxModelChanges: 0 }).next({ findings: errors(1) })).toMatchObject({ action: 'stop', reason: expect.stringContaining('touches private data') })
    expect(ctrl({ boundaryMode: 'off', touchesPrivate: true }, { maxLocalRetries: 0, maxModelChanges: 0 }).next({ findings: errors(1) }).action).toBe('ask_advisor')
    expect(ctrl({ boundaryMode: 'hybrid', touchesPrivate: false }, { maxLocalRetries: 0, maxModelChanges: 0 }).next({ findings: errors(1) }).action).toBe('ask_advisor')
  })
  test('no advisor configured stops with that reason', () => {
    expect(ctrl({ advisorAvailable: false }, { maxLocalRetries: 0, maxModelChanges: 0 }).next({ findings: errors(1) })).toMatchObject({ action: 'stop', reason: expect.stringContaining('no advisor is configured') })
  })
  test('stops after two consecutive attempts that do not improve', () => {
    const c = ctrl({}, { maxLocalRetries: 5 })
    expect([c.next({ findings: errors(2) }).action, c.next({ findings: errors(2) }).action]).toEqual(['retry_local', 'retry_local'])
    const step = c.next({ findings: errors(2) })
    expect(step).toMatchObject({ action: 'stop', reason: 'no improvement after 3 attempts' }); expect(step.action === 'stop' && step.findings).toHaveLength(2)
  })
  test('an improvement resets the no-improvement streak', () => {
    const c = ctrl({}, { maxLocalRetries: 5 }); for (const n of [3, 3, 2, 2, 1]) expect(c.next({ findings: errors(n) }).action).toBe('retry_local')
  })
  test('fewer warnings at the same error count counts as improvement', () => {
    const c = ctrl({}, { maxLocalRetries: 5 }); for (const w of [3, 2, 1]) expect(c.next({ findings: [...errors(1), ...warnings(w)] }).action).toBe('retry_local')
  })
})
