// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { CallResampler, rmsLevel, VadFrames, VadSegmenter } from '../../mobile/voice/call/logic.js'
import type { LiveCapture, LiveCaptureDeps } from '../../mobile/voice/liveCapture.js'

import { wakeWordIn, type WakeName, type WakeWord } from '../wake.js'
export { wakeMatches } from '../wake.js'

/** A low-cost energy gate feeds the existing segmenter. Never recognize a
 * clipped prefix or the tail of a long utterance as a standalone command. */
export function wakeSegments(rate: number, onClip: (samples: Float32Array) => void) {
  const resample = new CallResampler(rate), frames = new VadFrames(), vad = new VadSegmenter(0.5, 0.416)
  let discard = false, silence = 0, length = 0
  return (input: Float32Array) => {
    for (const frame of frames.push(rate === 16000 ? input : resample.push(input))) {
      const voiced = rmsLevel(frame) >= 0.024
      silence = voiced ? 0 : silence + 1
      if (discard) { if (silence >= 13) discard = false; continue }
      const step = vad.push(frame, voiced ? 1 : 0, false)
      if (step.utterance) {
        // Apple Speech can miss the initial consonant without 200 ms of context.
        const missing = 3200 - step.offsets.preRollSamples
        if (!step.truncated && missing > 0) {
          const padded = new Float32Array(step.utterance.length + missing)
          padded.set(step.utterance, missing); onClip(padded)
        } else if (!step.truncated) onClip(step.utterance)
        length = 0
      }
      else if (!vad.hasSpeech) length = 0
      else if (++length > 115) { discard = true; length = 0; vad.reset() }
    }
  }
}

/** `activate` receives the single name that was heard, so the reply can use that name's voice. */
export function listenForWake(capture: LiveCaptureDeps, recognize: (clip: Float32Array) => Promise<string>, activate: (heard: WakeWord) => void, failed: (error: unknown) => void, listening?: (open: boolean) => void, name: WakeName = 'Artemis') {
  let enabled = false, device: LiveCapture | undefined, controller: AbortController | undefined, last = 0
  function stop() {
    if (device) listening?.(false)
    controller?.abort(); controller = undefined; device?.close(); device = undefined
  }
  function deviceChanged() {
    stop()
    if (!enabled) return
    const { signal } = controller = new AbortController()
    const fail = (error: unknown) => { if (!signal.aborted) { stop(); failed(error) } }
    last = Date.now()
    void capture.open(signal).then(source => {
      if (signal.aborted) { source.close(); return }
      device = source
      listening?.(true)
      let busy = false
      const push = wakeSegments(source.sampleRate, clip => {
        if (busy || signal.aborted) return
        busy = true
        void recognize(clip).then(words => {
          const heard = signal.aborted ? undefined : wakeWordIn(words, name)
          if (!heard) return
          enabled = false; stop(); activate(heard)
        }, fail).finally(() => { busy = false })
      })
      source.onInterruption?.(event => { if (!signal.aborted && event !== 'resumed') stop() })
      source.onFrame(frame => {
        if (signal.aborted) return
        const now = Date.now()
        if (now - last > 4000) { deviceChanged(); return }
        last = now; push(frame)
      })
    }).catch(fail)
  }
  return {
    enable(on: boolean) {
      if (enabled === on && (!on || (controller && (!device || Date.now() - last < 4000)))) return
      enabled = on; deviceChanged()
    },
    deviceChanged,
  }
}
