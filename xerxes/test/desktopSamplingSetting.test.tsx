// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { matchingSettingsTabs } from '../src/desktop/renderer/Overlays.js'
import { SamplingFields, samplingCommands, samplingDraftOf, samplingProblem, samplingStateOf } from '../src/desktop/renderer/SamplingSetting.js'

const defaults = { temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0 }
const local = samplingStateOf({ ok: true, sampling: { ...defaults, thinking: true, max_tokens: 5 }, defaults, profile: 'lab' })

test('Settings shows the values in effect and what the defaults are', () => {
  expect(local).toEqual({ values: defaults, defaults, profile: 'lab' })
  expect(samplingDraftOf(local)).toEqual({ temperature: '0.2', top_p: '0.9', top_k: '20', min_p: '0' })
  const html = renderToStaticMarkup(<SamplingFields state={local} draft={samplingDraftOf(local)} disabled={false} onChange={() => {}} />)
  for (const text of ['Temperature', 'Top P', 'Top K', 'Min P', 'Default 0.2.', 'Default 0.9.', 'Default 20.', 'Default off.']) expect(html).toContain(text)
  // A hosted service, or an older runtime that sends no defaults, never shows a made-up number.
  const hosted = samplingStateOf({ ok: true, sampling: {} })
  expect(samplingDraftOf(hosted)).toEqual({ temperature: '', top_p: '', top_k: '', min_p: '' })
  expect(renderToStaticMarkup(<SamplingFields state={hosted} draft={samplingDraftOf(hosted)} disabled onChange={() => {}} />)).toContain('Provider default.')
  expect(samplingStateOf({ sampling: { temperature: 'hot' }, defaults: null, profile: 4 })).toEqual({ values: {}, defaults: {}, profile: '' })
})

test('Save sends only what changed, and going back to a default clears the saved value', () => {
  const draft = samplingDraftOf(local)
  expect(samplingCommands(draft, local)).toEqual([])
  expect(samplingCommands({ ...draft, temperature: '0.20' }, local)).toEqual([])
  expect(samplingCommands({ ...draft, temperature: '0.6', min_p: ' 0,05 ' }, local)).toEqual(['/sampling temperature 0.6', '/sampling min_p 0.05'])
  const custom = samplingStateOf({ sampling: { ...defaults, temperature: 0.6, top_k: 30 }, defaults })
  expect(samplingCommands({ ...samplingDraftOf(custom), temperature: '0.2', top_k: '' }, custom)).toEqual(['/sampling temperature default', '/sampling top_k default'])
})

test('out-of-range values are refused before they are sent', () => {
  const draft = samplingDraftOf(local)
  expect(samplingProblem(draft)).toBeUndefined()
  expect(samplingProblem({ ...draft, top_k: '' })).toBeUndefined()
  for (const bad of [{ temperature: '2.5' }, { temperature: '-1' }, { top_p: '95' }, { top_k: '1.5' }, { min_p: '2' }, { top_p: 'abc' }]) expect(samplingProblem({ ...draft, ...bad })?.key).toBe(Object.keys(bad)[0] as never)
  expect(samplingProblem({ ...draft, top_k: '1.5' })?.message).toBe('Top K must be a whole number from 0 to 100,000.')
})

test('the setting can be found by name', () => {
  for (const query of ['sampling', 'temperature', 'top_k', 'min p']) expect(matchingSettingsTabs(query).map(tab => tab.id)).toContain('models')
})
