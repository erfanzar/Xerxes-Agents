// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceModel } from '../../client/voiceModelManifest.js'
import type { WakeWord } from '../wake.js'
import catalogue from './phononVoices.json' with { type: 'json' }

export const PHONON_VOICES = catalogue
export const PHONON_VOICE = 'miles'
const miles = catalogue.find(v => v.name.toLowerCase() === PHONON_VOICE)!
export function speakerId(id: unknown): string { return catalogue.find(v => v.id === id)?.id ?? miles.id }

/** The reply voice for each wake word, by catalogue name. Change a wake word's voice here and nowhere else.
 * “Hey Artemis” answers in a female voice and “Hey Xerxes” in a male one. Calls that no wake word
 * started (the Live voice button) keep the speaker chosen in Settings → Voice. */
export const WAKE_REPLY_VOICES: Readonly<Record<WakeWord, string>> = { Artemis: 'Harper', Xerxes: 'Miles' }

/** The Phonon speaker for a reply: the heard wake word's voice, else the selected speaker (Miles when unknown). */
export function replySpeaker(heard: WakeWord | undefined, selected: unknown): string {
  const name = heard === undefined ? undefined : WAKE_REPLY_VOICES[heard].toLowerCase()
  return catalogue.find(v => v.name.toLowerCase() === name)?.id ?? speakerId(selected)
}

export const PHONON_MODEL: VoiceModel = {
  repo: 'gradium/phonon-31m-en', revision: '0a1604157a6c659480e779361a61f809451d0d49', dtype: 'q8', license: 'Apache-2.0',
  files: [
    { path: 'config.json', size: 4634, sha256: 'b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85' },
    { path: 'tokenizer.json', size: 277967, sha256: '691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936' },
    { path: 'model.q8.gguf', size: 64512352, sha256: 'a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae' },
  ],
}

export function speakerModel(id: unknown): VoiceModel | undefined {
  const voice = catalogue.find(v => v.id === id)
  if (!voice) return undefined
  return {
    repo: 'gradium/phonon-voices', revision: 'bedb08b99d9e5470eb17fc0005b0049c7e54f748', dtype: 'fp32', license: 'Apache-2.0',
    files: [{ path: `voices/${voice.id}.safetensors`, size: voice.size, sha256: voice.sha256 }],
  }
}
export const PHONON_SPEAKER = speakerModel(miles.id)!
export const PHONON_BYTES = [...PHONON_MODEL.files, ...PHONON_SPEAKER.files].reduce((n, file) => n + file.size, 0)
