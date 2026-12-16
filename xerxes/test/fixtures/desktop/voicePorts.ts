// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CallOutput } from '../../../src/mobile/voice/call/engine.js'
import type { CallModels } from '../../../src/mobile/voice/call/protocol.js'
import type { LiveCaptureDeps } from '../../../src/mobile/voice/liveCapture.js'

// Preview-only ports. Exercise the real call engine without a microphone,
// downloads, speech playback, or a connection to a daemon.
export function browserLiveCaptureDeps(): LiveCaptureDeps {
  return { async open() {
    const lifetime = new AbortController()
    return {
      sampleRate: 16_000,
      onFrame(send) {
        window.addEventListener('fixture-pcm', event => {
          if (event instanceof CustomEvent && event.detail instanceof Float32Array) send(event.detail)
        }, { signal: lifetime.signal })
        window.addEventListener('fixture-speech', () => {
          send(new Float32Array(512 * 10).fill(0.1))
          send(new Float32Array(512 * 32))
        }, { once: true, signal: lifetime.signal })
      },
      close() { lifetime.abort(); window.dispatchEvent(new Event('fixture-hangup')) },
    }
  } }
}

export function browserCallModels(): CallModels {
  return {
    async load() { return { tier: 'standard' } },
    async vad(frame) { return frame[0] ? 1 : 0 },
    async transcribe() { return 'Check the build.' },
    async synthesize() { return { samples: new Float32Array(16_000), sampleRate: 16_000 } },
    resetVad() {}, dispose() {},
  }
}
export function browserCallOutput(): CallOutput {
  let meter: ((value: number) => void) | undefined
  return {
    async unlock() {}, onLevel(listener) { meter = listener },
    async play() { meter?.(0.75); await new Promise(resolve => setTimeout(resolve, 1250)); meter?.(0) },
    async speak() {}, flush() {}, close() {},
  }
}
