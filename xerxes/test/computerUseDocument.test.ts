// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { ComputerUseGate } from '../src/streaming/permissions.js'
import { ComputerUseSession, type CaptureRequest, type UIElement } from '../src/tools/computerUse/backend.js'
import { computerUse } from '../src/tools/computerUse/tool.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const named = { action: 'capture', app: 'Safari', mode: 'ax' }
const page = { ...named, element: 7, text_offset: 0 }
const preview = 'a'.repeat(500)
const document = (axLabel: string, index = 7): UIElement => ({
  index, role: 'AXStaticText', label: axLabel.slice(0, 500), attributes: { axLabel, value: 'private metadata' },
})

function fixture(elements: () => readonly UIElement[]) {
  const requests: CaptureRequest[] = []
  const unexpected = (): never => { throw new Error('Only capture is allowed') }
  const session = new ComputerUseSession({ inputActivity: () => 'stable', port: {
    isAvailable: () => true,
    capture: request => {
      requests.push(request)
      return { mode: request.mode, app: 'Safari', width: 10, height: 10, elements: elements(),
        ...(request.mode === 'som' ? { pngB64: 'iVBORw0KGgo=' } : {}) }
    },
    click: unexpected, doubleClick: unexpected, middleClick: unexpected, rightClick: unexpected, drag: unexpected,
    scroll: unexpected, type: unexpected, key: unexpected, setValue: unexpected, wait: unexpected, listApps: unexpected, focusApp: unexpected,
  } })
  const run = (inputs: JsonObject) => computerUse(inputs, { metadata: {} }, { session })
  return { requests, run, session }
}

test('named AX capture pages one long static label, reading the new snapshot on continuation without input', async () => {
  let tail = 'old tail'
  const { run, session, requests } = fixture(() => [document(preview + 'b'.repeat(3595) + '📖' + tail), document(preview + 'other body', 8)])
  const first = await run(named)
  const text = 'result' in first ? first.result : ''
  expect(text).toContain('b'.repeat(3595))
  expect(text).toContain('element=7')
  expect(text).toContain('text_offset=4095')
  expect(text).not.toContain('old tail')
  expect(text).not.toContain('other body')
  expect(text).not.toContain('private metadata')
  expect(text).not.toContain('\ud83d')
  tail = 'new tail'
  const second = await run({ ...page, text_offset: 4095, mode: 'som' })
  expect(second).toMatchObject({ _multimodal: true })
  const summary = 'text_summary' in second ? second.text_summary : ''
  expect(summary).toContain('📖new tail')
  expect(summary).not.toContain('other body')
  expect(summary).not.toContain('text_offset=')
  expect(summary).toContain('Find')
  expect(requests).toEqual([{ app: 'Safari', mode: 'ax' }, { app: 'Safari', mode: 'som' }])
  expect(session.observed).toBe(true)
  expect(session.confirmedTarget(0, () => {}).capture.elements?.[0]?.label).toBe(preview)
})

test('no extra text on unnamed, vision, short or max_elements-limited captures', async () => {
  const { run } = fixture(() => [document('Short', 1), document(preview + 'hidden body')])
  for (const args of [{ action: 'capture', mode: 'ax' }, { ...named, mode: 'vision' }, { ...named, max_elements: 1 }, { ...page, max_elements: 1 }]) {
    const result = JSON.stringify(await run(args))
    expect(result).not.toContain('hidden body')
    expect(result).not.toContain('text_offset=')
  }
})

test('protected, editable and missing targets never expose extra data or fall back to another element', async () => {
  const secret = preview + 'withheld'
  const { run } = fixture(() => [
    { ...document(secret), label: 'withheld preview', attributes: { axLabel: secret, protected: true } },
    { ...document(secret, 8), role: 'AXTextField' },
    { ...document(secret, 9), attributes: { axLabel: secret, identifier: 'password' } },
    document(preview + 'public body', 10),
  ])
  const first = JSON.stringify(await run(named))
  expect(first).not.toContain('withheld')
  expect(first).toContain('public body')
  for (const element of [7, 8, 9, 11]) {
    const result = JSON.stringify(await run({ ...page, element }))
    expect(result).not.toContain('withheld')
    expect(result).not.toContain('public body')
    expect(result).not.toContain('private metadata')
  }
})

test('revocation during a fresh text capture withholds its result', async () => {
  let enabled = true
  const gate = new ComputerUseGate(() => ({ enabled, autonomous: true, epoch: 1 }))
  const broker = gate.broker({ request: async () => 'reject' }, 'owner', () => 'allow')
  const { session } = fixture(() => { enabled = false; return [document(preview + 'body')] })
  const inputs = { ...page }
  expect(await broker.request({ requestId: 'page', description: 'Read page', inputs,
    toolCall: { id: 'page', type: 'function', function: { name: 'computer_use', arguments: inputs } },
  })).toBe('approve')
  await expect(computerUse(inputs, { sessionId: 'owner', metadata: {} }, { session, gate })).rejects.toThrow('result withheld')
})

test('past the available driver text, stop and suggest Find rather than claiming document EOF', async () => {
  const { run } = fixture(() => [document(preview)])
  const result = JSON.stringify(await run({ ...page, text_offset: 501 }))
  expect(result).toContain('Find')
  expect(result).not.toContain('text_offset=')
})

test('page parameters require a named AX/SOM capture, an index and a nonnegative safe integer offset', async () => {
  const { run, requests } = fixture(() => [])
  const invalid: JsonObject[] = [
    { action: 'scroll', element: 7, text_offset: 0 }, { ...page, mode: 'vision' }, { action: 'capture', element: 7, text_offset: 0 },
    { ...named, text_offset: 0 }, { ...named, element: 7 }, { ...page, element: 0 },
    ...[-1, 0.1, Number.MAX_SAFE_INTEGER + 1].map(text_offset => ({ ...page, text_offset })),
  ]
  for (const args of invalid) await expect(run(args)).rejects.toThrow()
  expect(requests).toEqual([])
})
