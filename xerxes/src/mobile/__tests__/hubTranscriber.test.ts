// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it, vi } from 'vitest'

import { HUB_SPEECH_MAX_BYTES, HUB_SPEECH_MEDIA_TYPE, HUB_SPEECH_PATH } from '../../client/hubSpeech.js'
import { CallStepError } from '../voice/call/protocol.js'
import { createHubTranscriber, pcm16, refusingTranscriber, SPEECH_NEEDS_DIRECT, SPEECH_OUTDATED, SPEECH_UNREACHABLE } from '../voice/hubTranscriber.js'

const sig = (): AbortSignal => new AbortController().signal
const reply = (status: number, body: unknown): Response => new Response(JSON.stringify(body), { status })
function rig(answer: () => Promise<Response>, timeoutMs?: number) {
  const fetchFn = vi.fn((_input: string, _init: RequestInit) => answer()), refresh = vi.fn(async () => ({ status: 'ok' as const, csrfToken: 'new' }))
  return { fetchFn, refresh, speech: createHubTranscriber({ csrf: () => 'token', refresh }, fetchFn, timeoutMs) }
}

describe('speech sent to the Hub', () => {
  it('sends 16-bit audio to this Hub only, with the sign-in token, and returns the text', async () => {
    const r = rig(async () => reply(200, { text: 'سلام' }))
    expect(await r.speech.transcribe(Float32Array.from([0, 1, -1, 2]), sig())).toBe('سلام')
    const [path, init] = r.fetchFn.mock.calls[0]!
    expect(path).toBe(HUB_SPEECH_PATH)
    expect(init).toMatchObject({ method: 'POST', credentials: 'same-origin', redirect: 'error', headers: { 'content-type': HUB_SPEECH_MEDIA_TYPE, 'x-xerxes-csrf': 'token' } })
    expect([...new Int16Array((init.body as Uint8Array<ArrayBuffer>).buffer)]).toEqual([0, 32_767, -32_768, 32_767])
    expect(pcm16(new Float32Array(0))).toHaveLength(0)
  })
  it('renews an expired session once', async () => {
    let calls = 0
    const r = rig(async () => (++calls === 1 ? reply(401, {}) : reply(200, { text: 'ok' })))
    expect(await r.speech.transcribe(new Float32Array(4), sig())).toBe('ok'); expect(r.refresh).toHaveBeenCalledOnce()
    const denied = rig(async () => reply(401, { message: 'Sign in to the Hub again to use voice.' }))
    await expect(denied.speech.transcribe(new Float32Array(4), sig())).rejects.toThrow('Sign in'); expect(denied.fetchFn).toHaveBeenCalledTimes(2)
  })
  it('says the Mac cannot be reached when the request fails or takes too long, and keeps the call going', async () => {
    const offline = rig(async () => { throw new TypeError('Load failed') }).speech.transcribe(new Float32Array(4), sig())
    await expect(offline).rejects.toThrow(SPEECH_UNREACHABLE); await expect(offline).rejects.toBeInstanceOf(CallStepError)
    const fetchFn = (_i: string, init: RequestInit): Promise<Response> => new Promise((_r, reject) => { init.signal!.addEventListener('abort', () => reject(new Error('aborted'))) })
    const slow = createHubTranscriber({ csrf: () => undefined, refresh: async () => ({ status: 'denied' }) }, fetchFn, 5)
    await expect(slow.transcribe(new Float32Array(4), sig())).rejects.toThrow(SPEECH_UNREACHABLE)
  })
  it('explains an old Hub, a Hub without speech and a refusal in plain words', async () => {
    await expect(rig(async () => reply(404, {})).speech.check(sig())).rejects.toThrow(SPEECH_OUTDATED)
    await expect(rig(async () => reply(200, { available: false, message: 'Needs a Mac.' })).speech.check(sig())).rejects.toThrow('Needs a Mac.')
    await expect(rig(async () => reply(503, { message: 'Your Mac is still working.' })).speech.transcribe(new Float32Array(4), sig())).rejects.toThrow('still working')
    await expect(rig(async () => reply(200, { available: true })).speech.check(sig())).resolves.toBeUndefined()
  })
  it('sends nothing that is empty or too long, and never uses a connection that cannot carry speech', async () => {
    const r = rig(async () => reply(200, { text: 'x' }))
    expect(await r.speech.transcribe(new Float32Array(0), sig())).toBe('')
    await expect(r.speech.transcribe(new Float32Array(HUB_SPEECH_MAX_BYTES / 2 + 1), sig())).rejects.toThrow('30 seconds')
    expect(r.fetchFn).not.toHaveBeenCalled()
    const relay = refusingTranscriber(SPEECH_NEEDS_DIRECT)
    await expect(relay.check(sig())).rejects.toThrow(SPEECH_NEEDS_DIRECT); await expect(relay.transcribe(new Float32Array(4), sig())).rejects.toThrow(SPEECH_NEEDS_DIRECT)
  })
})
