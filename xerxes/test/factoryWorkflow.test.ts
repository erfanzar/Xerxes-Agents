// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { builderPrompt, plannerPrompt } from '../src/daemon/factoryPrompts.js'
import { expect, test } from 'bun:test'
import { factoryReviews, factoryDecision, factoryScenarios, reviewFocus } from '../src/daemon/factoryWorkflow.js'

test('risk escalates from request and actual patch and cannot remove an already required reviewer', () => {
  expect(factoryReviews('Correct decimal math in cart.ts')).toEqual(['code'])
  expect(factoryReviews('Update login form')).toEqual(['code','security','ui','ux'])
  expect(factoryReviews('diff --git a/src/auth.ts b/src/auth.ts', ['code','ui','ux'])).toEqual(['code','security','ui','ux'])
  expect(factoryReviews('diff --git a/report.tsx b/report.tsx')).toEqual(['code','ui','ux'])
  expect(factoryReviews('diff --git "a/path" "b/path"')).toHaveLength(4)
})

test('a reviewer cannot contradict a pass, substitute identity or emit an unbounded finding', () => {
  expect(factoryDecision('{"approved":true,"summary":"OK"}').decision).toBe('pass')
  for (const extra of [{ escalate:true }, { decision:'fail' }, { specialist:'ui' }, { findings:['missing'] }, { summary:' '.repeat(10) }, { summary: 'X'.repeat(8001) }]) {
    expect(() => factoryDecision(JSON.stringify({ approved:true, summary:'OK', ...extra }))).toThrow()
  }
  expect(factoryDecision('{"approved":false,"escalate":true,"summary":"Ambiguous"}').decision).toBe('escalate')
})

test('structured scout results require both success and failure cases; prose is not made into invented cases', () => {
  expect(factoryScenarios('{"success":"Save","negative":"Reject empty"}')).toEqual([{kind:'success',description:'Save'},{kind:'negative',description:'Reject empty'}])
  expect(factoryScenarios('Save')).toEqual([])
  expect(factoryScenarios('{"success":"Save","negative":"Save"}')).toEqual([])
})

test('a job with a screen is planned, built and reviewed as a design, and other jobs are not', () => {
  const brief = { title: 'Job', outcome: 'Done', scope: 'Scope', constraints: '', checks: [] }
  const prompt = (required: string[]) => builderPrompt({ run: { request: 'Job', evidence: [], workflow: { required } } as never, brief, repairing: false, revision: '', stuck: 0 }, '')
  expect(plannerPrompt('Job')).toContain('If people will see a screen')
  expect(prompt(['code', 'ui', 'ux'])).toContain('the design is part of the work')
  expect(prompt(['code'])).not.toContain('the design is part of the work')
  expect(reviewFocus.ui).toContain('Reject a screen that looks unfinished')
})
