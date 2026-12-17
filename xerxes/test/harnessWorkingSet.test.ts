// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { extractSweWorkingSet, parseSweWorkingSet, renderSweWorkingSet } from '../src/context/sweWorkingSet.js'

const call = (id: string, file_path: string) => ({
  role: 'assistant', content: '',
  tool_calls: [{ id, type: 'function', function: { name: 'WriteFile', arguments: { file_path, content: 'x' } } }],
})
const result = (id: string, content: string, is_error = false) => ({ role: 'tool', tool_call_id: id, name: 'WriteFile', content, is_error })

test('an edit with no tool result yet is pending, not applied; success and failure keep their status', () => {
  const ledger = extractSweWorkingSet([
    call('a', 'src/ok.ts'), result('a', 'Wrote 1 characters to src/ok.ts'),
    call('b', 'src/bad.ts'), result('b', 'Tool execution failed: permission denied', true),
    call('c', 'src/inflight.ts'),
  ])
  const status = Object.fromEntries(ledger.files.map(f => [f.path, f.status]))
  expect(status['src/ok.ts']).toBe('applied')
  expect(status['src/bad.ts']).toBe('failed')
  expect(status['src/inflight.ts']).toBe('pending')
})

test('pending survives a render and re-parse across compactions, and a later result upgrades it', () => {
  const rendered = renderSweWorkingSet(extractSweWorkingSet([call('c', 'src/inflight.ts')]))
  expect(rendered).toContain('src/inflight.ts')
  expect(rendered).toContain('pending)')
  expect(rendered).not.toContain('applied)')
  expect(parseSweWorkingSet(rendered).files.map(f => f.status)).toEqual(['pending'])
  const later = extractSweWorkingSet([call('c', 'src/inflight.ts'), result('c', 'Wrote 1 characters')], { priorSummary: rendered })
  expect(later.files.find(f => f.path === 'src/inflight.ts')?.status).toBe('applied')
})
