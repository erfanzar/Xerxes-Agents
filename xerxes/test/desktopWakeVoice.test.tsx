// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { PHONON_VOICES, WAKE_REPLY_VOICES, replySpeaker, speakerId } from '../src/desktop/main/phononManifest.js'
import { VoiceSettings } from '../src/desktop/renderer/VoiceSettings.js'
import { phononSpeech } from '../src/desktop/renderer/phononSpeech.js'
import { listenForWake } from '../src/desktop/renderer/wakeWord.js'
import { wakeMatches, wakeWordIn, type WakeName, type WakeWord } from '../src/desktop/wake.js'
import { withAgentControls } from './support/desktopHarness.js'

const HARPER = '4SZHfMpw-p46Ywgs', MILES = 'd9XCyhjo4JhkHF1d', ZOEY = 'NbpkqMVS3CJeq2j8', HUGH = 'YyKcxPG7iIgS3jsK'
const groupOf = (id: string) => PHONON_VOICES.find(v => v.id === id)?.group

test('the heard wake word is reported only when that name is listened for', () => {
  expect(wakeWordIn('Hey Artemis')).toBe('Artemis')
  expect(wakeWordIn('hey, art miss!', 'both')).toBe('Artemis')
  expect(wakeWordIn('Xerxes.', 'both')).toBe('Xerxes')
  expect(wakeWordIn('Hey, XERXES!', 'Xerxes')).toBe('Xerxes')
  expect(wakeWordIn('Hey Xerxes', 'Artemis')).toBeUndefined()
  expect(wakeWordIn('Hey Artemis', 'Xerxes')).toBeUndefined()
  for (const words of ['hey Artemis approve', 'Ask Xerxes', '']) expect(wakeWordIn(words, 'both')).toBeUndefined()
  for (const words of ['Artemis', 'Hey Xerxes', 'Ask Xerxes']) {
    for (const name of ['Artemis', 'Xerxes', 'both'] as const) expect(wakeMatches(words, name)).toBe(wakeWordIn(words, name) !== undefined)
  }
})

test('Artemis replies in a female voice, Xerxes in a male one, and other calls keep the selected speaker', () => {
  // Guards future edits of the single mapping constant: each name must exist and keep its gender.
  expect(PHONON_VOICES.find(v => v.name === WAKE_REPLY_VOICES.Artemis)?.group).toMatch(/· Female$/u)
  expect(PHONON_VOICES.find(v => v.name === WAKE_REPLY_VOICES.Xerxes)?.group).toMatch(/· Male$/u)
  expect(WAKE_REPLY_VOICES).toEqual({ Artemis: 'Harper', Xerxes: 'Miles' })
  expect(replySpeaker('Artemis', MILES)).toBe(HARPER)
  expect(replySpeaker('Xerxes', ZOEY)).toBe(MILES)
  expect(groupOf(replySpeaker('Artemis', null))).toBe('US · Female')
  expect(groupOf(replySpeaker('Xerxes', null))).toBe('US · Male')
  // No wake word: the Live voice button and chat calls use the Settings speaker, as before.
  expect(replySpeaker(undefined, ZOEY)).toBe(ZOEY)
  expect(replySpeaker(undefined, HUGH)).toBe(HUGH)
  expect(replySpeaker(undefined, null)).toBe(speakerId(null))
  expect(replySpeaker(undefined, '../bad')).toBe(MILES)
})

const tick = () => new Promise(resolve => setTimeout(resolve, 0))
const speech = new Float32Array(9600).fill(0.08), quiet = new Float32Array(9600)
async function heardBy(name: WakeName, words: string): Promise<WakeWord[]> {
  const frames: Array<(pcm: Float32Array) => void> = [], heard: WakeWord[] = []
  const wake = listenForWake({ async open() { return { sampleRate: 16000, close() {}, onFrame(fn) { frames.push(fn) } } } },
    async () => words, word => { heard.push(word) }, () => { throw Error('unexpected error') }, undefined, name)
  wake.enable(true); await tick()
  frames.at(-1)!(speech); frames.at(-1)!(quiet); await tick()
  wake.enable(false)
  return heard
}

test('the wake listener hands the heard name to activation', async () => {
  expect(await heardBy('both', 'Hey, Xerxes!')).toEqual(['Xerxes'])
  expect(await heardBy('both', 'Hey Artemis')).toEqual(['Artemis'])
  expect(await heardBy('Xerxes', 'Xerxes')).toEqual(['Xerxes'])
  expect(await heardBy('Artemis', 'Hey Xerxes')).toEqual([])
})

test('Phonon speaks every sentence of a call with that call\u2019s reply speaker', async () => {
  const speakers: unknown[] = []
  const samples = new Float32Array(1920).fill(0.5)
  const stream = phononSpeech(async (action, p) => {
    if (action !== 'call-phonon') return true
    if (p.text === undefined) return { done: true }
    speakers.push(p.speaker)
    return { samples }
  }, async () => { throw new Error('The fallback voice must not be used.') }, () => replySpeaker('Artemis', MILES))
  for (const text of ['Hello.', 'Done.']) {
    for await (const frame of stream(text, new AbortController().signal)) expect(frame.sampleRate).toBe(24_000)
  }
  expect(speakers).toEqual([HARPER, HARPER])
})

test('Settings names the reply voice for each wake word', () => {
  const html = withAgentControls(() => renderToStaticMarkup(<VoiceSettings />))
  expect(html).toContain('“Hey Artemis” answers as Harper')
  expect(html).toContain('“Hey Xerxes” as Miles')
})
