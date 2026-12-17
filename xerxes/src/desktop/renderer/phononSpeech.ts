// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject } from '../../client/wireSchema.js'
import type { CallAudio, CallModels } from '../../mobile/voice/call/protocol.js'
import { speakerId } from '../main/phononManifest.js'

type Voice = (action: string, value: Record<string, unknown>) => Promise<unknown>
const speakerKey = 'xerxes.phonon.speaker'
export function selectedSpeaker(): string {
  try { return speakerId(localStorage.getItem(speakerKey)) } catch { return speakerId(null) }
}
export async function chooseSpeaker(id: string, voice: Voice, save = (key: string) => localStorage.setItem(speakerKey, key)) {
  if (speakerId(id) !== id || await voice('speaker-check', { id }) !== true) throw new Error('Could not verify the download. Your previous voice is still selected.')
  save(id)
}

/** Cancel the producer even when playback is waiting for its next packet.
 * On failure switch to the previous desktop voice for the rest of this call. */
export function phononSpeech(voice: Voice, fallback: CallModels['synthesize'], speakerOf: () => string = selectedSpeaker): NonNullable<CallModels['streamSpeech']> {
  let unavailable: string | undefined
  return async function* (text: string, signal: AbortSignal): AsyncGenerator<CallAudio> {
    signal.throwIfAborted()
    const speaker = speakerOf()
    if (unavailable !== speaker) {
      const id = crypto.randomUUID()
      let started = false, done = false
      const cancel = () => {
        if (done) return
        done = true
        void voice('call-phonon-stop', { id }).catch(() => { /* The surface may have closed. */ })
      }
      signal.addEventListener('abort', cancel, { once: true })
      try {
        for (;;) {
          signal.throwIfAborted()
          const packet = await voice('call-phonon', started ? { id } : { id, text, speaker })
          signal.throwIfAborted()
          if (!isPlainObject(packet)) throw new Error('Local voice unavailable.')
          if (packet.done === true && started) { done = true; return }
          const samples = packet.samples
          if (!(samples instanceof Float32Array) || samples.length < 1 || samples.length > 1920) throw new Error('Invalid local voice packet.')
          started = true
          yield { sampleRate: 24_000, samples }
        }
      } catch (error) {
        if (signal.aborted) return
        unavailable = speaker
        // Never repeat a partially played sentence after a mid-stream fault.
        if (started) throw error
      } finally { signal.removeEventListener('abort', cancel); cancel() }
    }
    signal.throwIfAborted()
    yield await fallback(text, signal)
  }
}
