// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HUB_SPEECH_MAX_BYTES, HUB_SPEECH_MEDIA_TYPE, HUB_SPEECH_PATH } from '../../client/hubSpeech.js'
import { rec, str } from '../../client/wireSchema.js'
import type { HubHttp } from '../api.js'
import { linkAbort } from './call/logic.js'
import { CallStepError } from './call/protocol.js'

/** Speech recognized on the Hub's Mac. There is no other recognizer to fall back to: a failure is always reported. */
export interface HubTranscriber {
  /** Rejects with a readable reason when this Hub cannot recognize speech. */
  check(signal: AbortSignal): Promise<void>
  /** Takes up to 30 seconds of 16 kHz mono samples. */
  transcribe(samples: Float32Array, signal: AbortSignal): Promise<string>
}

export const HUB_SPEECH_TIMEOUT_MS = 20_000
export const SPEECH_UNREACHABLE = 'Could not reach your Mac. Check that it is awake and connected, then try again.'
export const SPEECH_OUTDATED = 'This Hub cannot recognize speech yet. Update Xerxes on your Mac to use voice.'
export const SPEECH_NEEDS_DIRECT = 'Voice needs a direct connection to your Mac. It does not work through the relay.'

export function pcm16(samples: Float32Array): Uint8Array<ArrayBuffer> {
  const view = new DataView(new ArrayBuffer(samples.length * 2))
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]!))
    view.setInt16(i * 2, Math.round(s * (s < 0 ? 32_768 : 32_767)), true)
  }
  return new Uint8Array(view.buffer)
}

export function createHubTranscriber(http: Pick<HubHttp, 'csrf' | 'refresh'>, fetchFn: (input: string, init: RequestInit) => Promise<Response>, timeoutMs = HUB_SPEECH_TIMEOUT_MS): HubTranscriber {
  async function request(signal: AbortSignal, body?: Uint8Array<ArrayBuffer>): Promise<Readonly<Record<string, unknown>>> {
    const child = new AbortController(), unlink = linkAbort(signal, child), timer = setTimeout(() => child.abort(), timeoutMs)
    const send = async (): Promise<{ status: number; body: Readonly<Record<string, unknown>> }> => {
      const csrf = http.csrf()
      const response = await fetchFn(HUB_SPEECH_PATH, {
        method: body ? 'POST' : 'GET', credentials: 'same-origin', cache: 'no-store', referrerPolicy: 'no-referrer', redirect: 'error', signal: child.signal,
        headers: { accept: 'application/json', ...(body ? { 'content-type': HUB_SPEECH_MEDIA_TYPE } : {}), ...(body && csrf !== undefined ? { 'x-xerxes-csrf': csrf } : {}) },
        ...(body ? { body } : {}),
      })
      return { status: response.status, body: rec(await response.json().catch(() => ({}))) }
    }
    let result: Awaited<ReturnType<typeof send>>
    try {
      result = await send()
      // The session is short-lived, so an expired one is renewed once.
      if (result.status === 401 && (await http.refresh()).status === 'ok') result = await send()
    } catch {
      if (signal.aborted) throw new Error('Call cancelled.')
      throw new CallStepError(SPEECH_UNREACHABLE)
    } finally { clearTimeout(timer); unlink() }
    if (result.status === 404) throw new CallStepError(SPEECH_OUTDATED)
    if (result.status !== 200) throw new CallStepError(str(result.body.message) ?? SPEECH_UNREACHABLE)
    return result.body
  }
  return {
    async check(signal) {
      const status = await request(signal)
      if (status.available !== true) throw new CallStepError(str(status.message) ?? SPEECH_OUTDATED)
    },
    async transcribe(samples, signal) {
      const audio = pcm16(samples)
      if (audio.length === 0) return ''
      if (audio.length > HUB_SPEECH_MAX_BYTES) throw new CallStepError('That recording is longer than 30 seconds.')
      const { text } = await request(signal, audio)
      if (typeof text !== 'string') throw new CallStepError(SPEECH_OUTDATED)
      return text
    },
  }
}

/** For connections that cannot carry speech. It gives the reason instead of trying something else. */
export const refusingTranscriber = (reason: string): HubTranscriber => ({
  check: () => Promise.reject(new CallStepError(reason)),
  transcribe: () => Promise.reject(new CallStepError(reason)),
})
