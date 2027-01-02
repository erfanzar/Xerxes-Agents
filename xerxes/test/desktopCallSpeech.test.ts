// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { NO_CALL_SPEECH, transcribeCallClip } from '../src/desktop/main/tinyAsr.js'

const never = new AbortController().signal

test('a call clip gets silence around it, automatic language and trimmed text', async () => {
  const calls: { language: unknown; bytes: Uint8Array }[] = []
  const asr = { transcribe: async (language: unknown, bytes: Uint8Array) => { calls.push({ language, bytes }); return ' Stop! ' } }
  expect(await transcribeCallClip(asr, new Uint8Array([1, 2, 3, 4]), never)).toBe('Stop!')
  expect(calls).toHaveLength(1)
  expect(calls[0]!.language).toBe('')
  expect(calls[0]!.bytes).toHaveLength(4 + 32_000)
  expect([...calls[0]!.bytes.subarray(16_000, 16_004)]).toEqual([1, 2, 3, 4])
})

test('a build without Built-In ASR says so, and bad audio never reaches the engine', async () => {
  await expect(transcribeCallClip(null, new Uint8Array(2), never)).rejects.toThrow(NO_CALL_SPEECH)
  let heard = 0
  const asr = { transcribe: async () => { heard += 1; return 'x' } }
  for (const bytes of [undefined, 'audio', new Uint8Array(0), new Uint8Array(3), new Uint8Array(30 * 32_000 + 2)]) {
    await expect(transcribeCallClip(asr, bytes, never)).rejects.toThrow('Invalid call audio')
  }
  expect(heard).toBe(0)
})

test('another language is an answer, while a broken engine is an error', async () => {
  const message = 'This sounds like German. Choose that language or another method in Settings → Voice.'
  expect(await transcribeCallClip({ transcribe: async () => { throw new Error(message) } }, new Uint8Array(2), never)).toEqual({ otherLanguage: 'This sounds like German. Download that language in Voice settings to use it in calls.' })
  await expect(transcribeCallClip({ transcribe: async () => { throw new Error('signal 11') } }, new Uint8Array(2), never)).rejects.toThrow('signal 11')
})

test('ending the call stops recognition in progress', async () => {
  const call = new AbortController()
  const asr = { transcribe: (_language: unknown, _bytes: Uint8Array, signal: AbortSignal) => new Promise<string>((_resolve, reject) => { signal.addEventListener('abort', () => reject(new Error('stopped'))) }) }
  const text = transcribeCallClip(asr, new Uint8Array(2), call.signal)
  call.abort()
  await expect(text).rejects.toThrow('stopped')
})
