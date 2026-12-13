// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { agentResult, resultLabel } from '../src/desktop/renderer/agentResult.js'

test('a complete structured result reads as its fields', () => {
  expect(agentResult('{"slice":"softmax_f16","measured":["probe.py","SEGMENTS 5"],"speedup":1.4}')).toEqual({ fields: { slice: 'softmax_f16', measured: ['probe.py', 'SEGMENTS 5'], speedup: 1.4 }, complete: true })
})

test('a saved excerpt keeps the fields that survived and says it is incomplete', () => {
  const whole = JSON.stringify({ slice: 'gpt2_f16', current_path: 'The whole scan is one segment.', measured: ['cd repo; python probe.py', 'SEGMENTS 5, graph_steps 3'], root_cause: 'widening' })
  const res = agentResult(`${whole.slice(0, whole.indexOf('graph_steps'))}…`)
  expect(res?.complete).toBe(false)
  expect(res?.fields).toMatchObject({ slice: 'gpt2_f16', current_path: 'The whole scan is one segment.' })
  expect(res?.fields).not.toHaveProperty('root_cause')
  expect(agentResult('{"slice":"a","root_ca…')).toEqual({ fields: { slice: 'a' }, complete: false })
})

test('a complete answer followed by prose keeps every field, uncut, and is not marked incomplete', () => {
  expect(agentResult('{"verdict":"confirmed","files":["a.ts","b.ts"],"summary":"ok"}\n\nI checked both files.')).toEqual({ fields: { verdict: 'confirmed', files: ['a.ts', 'b.ts'], summary: 'ok' }, complete: true })
  expect(agentResult('{"summary":"The bug is in x, not y"}\nDone.')).toEqual({ fields: { summary: 'The bug is in x, not y' }, complete: true })
  expect(agentResult('{"verdict":"real","summary":"The bug is in x, not y, and z is fi…')).toEqual({ fields: { verdict: 'real', summary: 'The bug is in x, not y, and z is fi' }, complete: false })
  expect(agentResult('{"verdict":"real","summary":"in x, not y","files":["a.ts","b…')).toEqual({ fields: { verdict: 'real', summary: 'in x, not y', files: ['a.ts', 'b'] }, complete: false })
})

test('prose, arrays and empty objects are not structured results', () => {
  for (const s of ['The slice is fine.', '["a","b"]', '{}', '{not json']) expect(agentResult(s)).toBeNull()
})

test('field names read as labels', () => {
  for (const [k, label] of [['root_cause', 'Root cause'], ['currentPath', 'Current path'], ['slice', 'Slice']] as const) expect(resultLabel(k)).toBe(label)
})
