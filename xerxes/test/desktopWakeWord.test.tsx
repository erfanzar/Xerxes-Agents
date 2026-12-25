// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { preferencesKey, readVoicePreferences } from '../src/desktop/renderer/voiceInput.js'
import { listenForWake, wakeMatches, wakeSegments } from '../src/desktop/renderer/wakeWord.js'

function withSavedVoice(saved: unknown, run: () => void): void {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: (key: string) => key === preferencesKey ? JSON.stringify(saved) : null } })
  try { run() } finally {
    if (original) Object.defineProperty(globalThis, 'localStorage', original)
    else Reflect.deleteProperty(globalThis, 'localStorage')
  }
}

test('nothing listens or looks until someone turns it on, and what they chose sticks', () => {
  expect(readVoicePreferences()).toMatchObject({ wake: false, backgroundWake: false, screenLook: false, overlayCaptions: true })
  withSavedVoice({ defaultsVersion: 3 }, () => expect(readVoicePreferences()).toMatchObject({ wake: false, backgroundWake: false, screenLook: false }))
  withSavedVoice({ defaultsVersion: 3, wake: true, backgroundWake: true, screenLook: true }, () => expect(readVoicePreferences()).toMatchObject({ wake: true, backgroundWake: true, screenLook: true }))
  withSavedVoice({ defaultsVersion: 3, wake: true, backgroundWake: false, screenLook: false, overlayCaptions: true }, () => {
    expect(readVoicePreferences()).toMatchObject({ wake: true, backgroundWake: false, screenLook: false, overlayCaptions: true, defaultsVersion: 3 })
  })
  // An earlier version saved its own "on" as if someone had chosen it: that starts off once.
  withSavedVoice({ defaultsVersion: 2, wake: true, backgroundWake: true, screenLook: true, language: 'fr-FR' }, () => expect(readVoicePreferences()).toMatchObject({ wake: false, backgroundWake: false, screenLook: false, language: 'fr-FR' }))
  // Wake off silences background wake, but its own setting survives turning wake back on.
  withSavedVoice({ defaultsVersion: 3, wake: false, backgroundWake: true }, () => expect(readVoicePreferences()).toMatchObject({ wake: false, backgroundWake: false }))
  withSavedVoice({ defaultsVersion: 3, wake: true }, () => expect(readVoicePreferences()).toMatchObject({ wake: true, backgroundWake: false, screenLook: false }))
})

test('wake word accepts only the entire final utterance', () => {
  for (const words of ['Artemis.', 'Hey, ARTEMIS!', 'hey Artemis']) expect(wakeMatches(words)).toBe(true)
  for (const words of ['open Artemis', 'yes', 'hey Artemis approve', 'Artemis and friends', 'the Artemis mission', '']) expect(wakeMatches(words)).toBe(false)
})

test('all six Artemis mishearings wake alone, not inside commands', () => {
  for (const phrase of ['artimus', 'artimuses', 'art miss', 'artem is', 'artemiss', 'artemys']) {
    expect(wakeMatches(phrase)).toBe(true)
    expect(wakeMatches(`Hey, ${phrase.toUpperCase()}!`)).toBe(true)
    expect(wakeMatches(`hey ${phrase} continue`)).toBe(false)
    expect(wakeMatches(`tell ${phrase}`)).toBe(false)
  }
})

const tick = () => new Promise(resolve => setTimeout(resolve, 0))
const speech = new Float32Array(9600).fill(0.08), quiet = new Float32Array(9600)
test('a cold start supplies pre-roll even if the first frame already contains Hey', () => {
  const clips: Float32Array[] = []
  const push = wakeSegments(16000, clip => clips.push(clip))
  push(speech); push(quiet)
  expect(clips[0]?.findIndex(x => x > 0)).toBe(3200)
})
test('VAD ignores silence and long speech, emits one complete short clip', () => {
  const clips: Float32Array[] = []
  const push = wakeSegments(16000, clip => clips.push(clip))
  push(quiet); for (let i = 0; i < 10; i++) push(speech); push(quiet)
  expect(clips).toHaveLength(0)
  push(speech); push(quiet); expect(clips).toHaveLength(1)
})

test('wake off releases mic, device changes and wake from sleep invalidate stale results, only one activation', async () => {
  const frames: Array<(pcm: Float32Array) => void> = [], results: Array<ReturnType<typeof Promise.withResolvers<string>>> = []
  let closed = 0, opened = 0
  const wake = listenForWake({ async open() { return { sampleRate: 16000, close() { closed++ }, onFrame(fn) { frames.push(fn) } } } }, async () => {
    const result = Promise.withResolvers<string>(); results.push(result); return result.promise
  }, () => { opened++ }, () => { throw Error('unexpected error') })
  wake.enable(false); await tick(); expect(frames).toHaveLength(0)
  wake.enable(true); await tick()
  const talk = () => { frames.at(-1)!(speech); frames.at(-1)!(quiet) }
  talk(); wake.deviceChanged(); await tick(); expect(closed).toBe(1)
  results[0]!.resolve('Artemis'); await tick(); expect(opened).toBe(0)
  talk(); wake.enable(false); results[1]!.resolve('Artemis'); await tick(); expect(opened).toBe(0)
  wake.enable(true); await tick(); wake.deviceChanged(); await tick(); talk(); results[2]!.resolve('Hey Artemis!'); await tick()
  expect(opened).toBe(1); expect(closed).toBe(4)
  wake.enable(false)
})
