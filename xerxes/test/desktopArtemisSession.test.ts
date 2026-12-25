// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createArtemisSession, createVoiceHandoff, type ArtemisPorts } from '../src/desktop/main/artemisSession.js'

function fixture() {
  const calls: string[] = []
  const ports: ArtemisPorts = {
    activity: async () => ({ counts: { working: 0, waiting: 1, failed: 0, unavailable: 0 }, tasks: [{ id: 's1', title: 'Review', label: 'Local', cwd: '/a', scope: 'local', status: 'waiting' }] }),
    open(task) { calls.push(`open:${task.id}`) },
    workspace(command) { calls.push(`ui:${command.kind}`) },
    async startVoice() { calls.push('voice') },
    async capture(scope) { calls.push(`look:${scope}`); return 'shot' },
    async discard(id) { calls.push(`discard:${id}`) },
    async send(text, shot) { calls.push(`send:${text}:${shot ?? ''}`) },
    async stop() { calls.push('stop'); return true },
  }
  return { calls, ports }
}

test('panel and speech local routes never call capture, submit a message or approve', async () => {
  const { calls, ports } = fixture(), session = createArtemisSession(ports)
  const listed = await session.run({ kind: 'submit', text: 'What needs me?', scope: 'display' })
  expect(listed.activity?.rows[0]?.title).toBe('Review')
  await session.run({ kind: 'open', index: 0 })
  await session.run({ kind: 'submit', text: 'show me where to change the model' })
  await session.run({ kind: 'submit', text: 'open voice settings' })
  expect(calls).toEqual(['open:s1', 'ui:guide', 'ui:navigate'])
})

test('an explicit narrow intent cannot be widened by a sticky scope, no image by default', async () => {
  const { calls, ports } = fixture(), session = createArtemisSession(ports)
  await session.run({ kind: 'submit', text: 'What is latency?' })
  await session.run({ kind: 'submit', text: 'describe the window', scope: 'display' })
  expect(calls).toEqual(['send:What is latency?:', 'ui:navigate', 'look:window', 'send:describe the window:shot', 'ui:navigate'])
})

test('Stop interrupts a slow picker even if it ignores abort; no send and no stranded draft', async () => {
  const { calls, ports } = fixture(), capture = Promise.withResolvers<string>()
  const session = createArtemisSession({ ...ports, capture: async () => capture.promise })
  const pending = session.run({ kind: 'submit', text: 'describe the window' })
  await session.run({ kind: 'stop' })
  capture.resolve('stale')
  await expect(pending).rejects.toThrow()
  expect(calls).toEqual(['stop', 'discard:stale'])
})

test('a failed share is not retried as text, and failure after registration discards the draft', async () => {
  const { calls, ports } = fixture()
  const request = { kind: 'submit', text: 'describe the window' } as const
  await expect(createArtemisSession({ ...ports, capture: async () => { throw new Error('cancelled') } }).run(request)).rejects.toThrow('cancelled')
  await expect(createArtemisSession({ ...ports, send: async () => { throw new Error('model changed') } }).run(request)).rejects.toThrow('model changed')
  expect(calls).toEqual(['look:window', 'discard:shot'])
})

test('Stop during admission targets only the submitted message, not an earlier writer', async () => {
  const { calls, ports } = fixture(), waiting = Promise.withResolvers<void>()
  let submitted: string | undefined, stopped: string | undefined
  const session = createArtemisSession({ ...ports,
    async send(_text, _shot, id) { submitted = id; await waiting.promise },
    async stop(id) { stopped = id; return true },
  })
  const request = session.run({ kind: 'submit', text: 'Describe my window' })
  await Promise.resolve()
  await session.run({ kind: 'stop' })
  waiting.resolve()
  await expect(request).rejects.toThrow()
  expect(submitted).toMatch(/^[a-f0-9-]{36}$/)
  expect(stopped).toBe(submitted)
  expect(calls).toEqual(['look:window'])
})

test('voice handoff needs a mounted and accepting workspace; stale, rejected and closed requests cannot start the microphone', async () => {
  const voice = createVoiceHandoff(), controller = new AbortController()
  let id = ''
  const start = () => voice.request(controller.signal, requestId => { id = requestId })
  await expect(start()).rejects.toThrow(/loading/)
  voice.ready()
  const first = start(), oldId = id
  expect(voice.answer(id, false)).toBe(false)
  await expect(first).rejects.toThrow(/dictation/)
  const second = start()
  expect(voice.answer(oldId, true)).toBe(false)
  expect(voice.answer(id, true)).toBe(true)
  await second
  expect(voice.answer(id, true)).toBe(false)
  const third = start()
  controller.abort()
  expect(voice.answer(id, true)).toBe(false)
  await expect(third).rejects.toThrow()
  voice.reset()
  await expect(voice.request(new AbortController().signal, () => {})).rejects.toThrow(/loading/)
})
