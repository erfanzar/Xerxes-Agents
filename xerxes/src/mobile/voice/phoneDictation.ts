// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceControl } from '../../client/voiceControl.js'
import { HUB_SPEECH_MAX_SECONDS } from '../../client/hubSpeech.js'
import { CALL_SAMPLE_RATE, CallResampler, rmsLevel } from './call/logic.js'
import { MicrophoneError } from './capture.js'
import type { HubTranscriber } from './hubTranscriber.js'
import { browserLiveCaptureDeps, type LiveCapture, type LiveCaptureDeps } from './liveCapture.js'

/** The Hub takes a limited length at once, so longer recordings are cut at a quiet moment. */
const PART_SAMPLES = HUB_SPEECH_MAX_SECONDS * CALL_SAMPLE_RATE, CUT_SEARCH_SAMPLES = 5 * CALL_SAMPLE_RATE, CUT_WINDOW_SAMPLES = CALL_SAMPLE_RATE / 10
export const MAX_DICTATION_SAMPLES = 5 * 60 * CALL_SAMPLE_RATE
const MIN_DICTATION_SAMPLES = CALL_SAMPLE_RATE / 5, SILENCE_LEVEL = 0.004

export interface PhoneDictationDeps {
  readonly capture: LiveCaptureDeps
  readonly speech: Pick<HubTranscriber, 'transcribe'>
}

interface Recording { readonly abort: AbortController; readonly chunks: Float32Array[]; length: number; capture: LiveCapture | undefined }

export function splitDictation(samples: Float32Array): readonly Float32Array[] {
  const parts: Float32Array[] = []
  let start = 0
  while (samples.length - start > PART_SAMPLES) {
    let cut = start + PART_SAMPLES, quietest = Infinity
    for (let at = start + PART_SAMPLES - CUT_SEARCH_SAMPLES; at + CUT_WINDOW_SAMPLES <= start + PART_SAMPLES; at += CUT_WINDOW_SAMPLES) {
      const level = rmsLevel(samples.subarray(at, at + CUT_WINDOW_SAMPLES))
      if (level < quietest) { quietest = level; cut = at + CUT_WINDOW_SAMPLES / 2 }
    }
    parts.push(samples.subarray(start, cut)); start = cut
  }
  parts.push(samples.subarray(start))
  return parts
}

/** Push-to-talk recorded on the phone and recognized on the Hub's Mac. When that fails, the reason is shown. */
export function createPhoneDictation({ capture: microphone, speech }: PhoneDictationDeps): VoiceControl {
  let recording: Recording | undefined, lifetime = new AbortController()

  async function start(): Promise<void> {
    if (recording !== undefined) throw new Error('A recording is already in progress.')
    const current: Recording = { abort: new AbortController(), chunks: [], length: 0, capture: undefined }
    recording = current
    try {
      const capture = await microphone.open(current.abort.signal)
      if (current.abort.signal.aborted) { capture.close(); throw new MicrophoneError('cancelled', 'The recording was cancelled.') }
      const resampler = new CallResampler(capture.sampleRate)
      current.capture = capture
      capture.onFrame(frame => {
        if (current.length >= MAX_DICTATION_SAMPLES) return
        const samples = resampler.push(frame)
        current.chunks.push(samples); current.length += samples.length
      })
    } catch (error) {
      if (recording === current) recording = undefined
      throw error
    }
  }

  async function stop(): Promise<string | undefined> {
    const current = recording
    if (current?.capture === undefined) return undefined
    recording = undefined; current.capture.close()
    const samples = new Float32Array(current.length)
    let offset = 0
    for (const chunk of current.chunks) { samples.set(chunk, offset); offset += chunk.length }
    if (samples.length < MIN_DICTATION_SAMPLES || rmsLevel(samples) < SILENCE_LEVEL) return undefined
    const { signal } = lifetime, heard: string[] = []
    for (const part of splitDictation(samples)) {
      const text = (await speech.transcribe(part, signal)).trim()
      if (text !== '') heard.push(text)
    }
    return heard.length === 0 ? undefined : heard.join(' ')
  }

  function cancel(): void {
    const current = recording
    if (current === undefined) return
    recording = undefined; current.abort.abort(); current.capture?.close()
  }

  return { start, stop, cancel, release: () => { cancel(); lifetime.abort(); lifetime = new AbortController() } }
}

export function browserPhoneDictation(speech: HubTranscriber): VoiceControl | undefined {
  const capture = browserLiveCaptureDeps()
  return capture === undefined ? undefined : createPhoneDictation({ capture, speech })
}
