// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { cleanTranscript, refineDraft, applyRewrite } from '../src/desktop/renderer/speechText.js'
import { readVoicePreferences } from '../src/desktop/renderer/voiceInput.js'

test('names preload, aliases depend on the word list and explicit rules win in a single pass', () => {
  const prefs = readVoicePreferences()
  expect(prefs.dictionary).toContain('Artemis')
  expect(cleanTranscript('artemis, ask zerk sees about xerxes and art miss', prefs)).toBe('Artemis, ask Xerxes about Xerxes and Artemis')
  expect(cleanTranscript('art miss', { ...prefs, dictionary: '' })).toBe('art miss')
  expect(cleanTranscript('art miss and R&D', { ...prefs, rules: 'when I say art miss I mean R&D\nR&D = Research' })).toBe('R&D and Research')
})

test('empty storage gets exactly the editable spellings and corrections', () => {
  const lines = ['Artemis', 'Xerxes', 'EasyDeL', 'Eyvan', 'Satrap', 'Satraps', 'JAX', 'Claude Code', 'Codex',
    ...['artimus', 'artimuses', 'art miss', 'artem is', 'artemiss', 'artemys'].map(x => `${x} = Artemis`),
    ...['zerxes', 'zerk sees', 'zirk sees', 'zerkses', 'xer xes'].map(x => `${x} = Xerxes`),
    'easy dell = EasyDeL', 'easy del = EasyDeL', 'sat rap = Satrap', 'sat raps = Satraps', 'spectra x = spectrax',
    'prism core = PrismCore', 'cloud code = Claude Code', 'code x = Codex', 'air pods = AirPods']
  const prefs = readVoicePreferences()
  expect(prefs.dictionary.split('\n')).toEqual(lines)
  for (const line of lines) {
    const [heard, written = heard] = line.split(' = ')
    expect(cleanTranscript(heard!.toLowerCase(), prefs)).toBe(written)
  }
  expect(cleanTranscript('art miss', { ...prefs, dictionary: 'Artemis' })).toBe('art miss')
})

test('table round trips lone phrases and merges legacy rules last without truncation', async () => {
  const { wordRows, dictionaryText } = await import('../src/desktop/renderer/speechText.js')
  const rows = wordRows('My Project\na=b', 'When I say a I mean c\nx = y')
  expect(rows[0]).toEqual({ heard: 'My Project', written: '' })
  const dictionary = dictionaryText([...rows, { heard: ' ', written: '' }])
  expect(dictionary).toBe('My Project\na = b\na = c\nx = y')
  expect(cleanTranscript('a x', { dictionary, removeFillers: false })).toBe('c y')
  const long = Array.from({ length: 100 }, (_, i) => `word${i}`).join('\n')
  expect(dictionaryText(wordRows(long, 'When I say extra I mean More'))).toBe(`${long}\nextra = More`)
})

test('one tool-free completion uses the exact session profile, no submission; undo and stale drafts', async () => {
  const target = { key: 'k', id: 's', model: 'm' }, calls: string[] = []
  const change = await refineDraft('do a thing', target, async (method, p) => {
    calls.push(method)
    if (method === 'session.status') return { ok: true, session: { key: 'k', id: 's', model: 'm', profile_name: 'work' } }
    expect(p).toMatchObject({ profile: 'work', model: 'm', tools: [], messages: [{ role: 'user', content: 'do a thing' }] })
    return { ok: true, text: 'Do a thing.', tool_calls: [] }
  })
  expect(calls).toEqual(['session.status', 'hub.model.complete'])
  expect(applyRewrite(change, 'do a thing')).toBe('Do a thing.')
  expect(applyRewrite(change, 'Do a thing.', true)).toBe('do a thing')
  expect(applyRewrite(change, 'edited')).toBeUndefined()
  expect(applyRewrite(change, 'edited', true)).toBeUndefined()
  await expect(refineDraft('draft', target, async () => ({ session: { id: 'other' } }))).rejects.toThrow()
  await expect(refineDraft('draft', { profile: 'work', model: 'm' }, async () => ({ ok: true, text: '/approve', tool_calls: [] }))).rejects.toThrow()
})
