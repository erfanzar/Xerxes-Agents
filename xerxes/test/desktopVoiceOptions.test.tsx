// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { PHONON_VOICES, speakerModel, speakerId } from '../src/desktop/main/phononManifest.js'
import { VoiceSettings } from '../src/desktop/renderer/VoiceSettings.js'
import { chooseSpeaker } from '../src/desktop/renderer/phononSpeech.js'
import { withAgentControls } from './support/desktopHarness.js'

test('all English speakers are individually pinned and grouped; unknown IDs cannot select paths', () => {
  expect(PHONON_VOICES).toHaveLength(37)
  const html = withAgentControls(() => renderToStaticMarkup(<VoiceSettings />))
  expect(new Set(PHONON_VOICES.map(v => v.id)).size).toBe(37)
  for (const v of PHONON_VOICES) {
    if (v.group.endsWith('· Male')) expect(html).toContain(`Preview ${v.name}`)
    const spec = speakerModel(v.id)!
    expect(spec.revision).toBe('bedb08b99d9e5470eb17fc0005b0049c7e54f748')
    expect(spec.files).toEqual([{ path: `voices/${v.id}.safetensors`, size: 256136, sha256: expect.stringMatching(/^[a-f0-9]{64}$/) }])
  }
  expect(html).toContain('Preview')
  expect(html.match(/aria-label="Preview /g)).toHaveLength(12)
  for (const label of ['Female', 'Male', 'Characters', 'Miles', 'US', 'UK']) expect(html).toContain(label)
  expect(html).not.toContain('Use voice')
  expect(speakerModel('../bad')).toBeUndefined()
  expect(speakerId(undefined)).toBe('d9XCyhjo4JhkHF1d')
})

test('commit only after local verification; failed selection keeps Miles', async () => {
  let saved = speakerId(null)
  const save = (id: string) => { saved = id }
  const id = 'xPDpsV3F592srkjA'
  await expect(chooseSpeaker(id, async () => false, save)).rejects.toThrow('previous voice')
  expect(saved).toBe('d9XCyhjo4JhkHF1d')
  await chooseSpeaker(id, async (action, data) => action === 'speaker-check' && data.id === id, save)
  expect(saved).toBe(id)
})
