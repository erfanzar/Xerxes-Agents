// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import type { ProfileNote, ProfileSnapshot } from '../src/client/personalization.js'
import { createProfileClient, profileAvailable } from '../src/desktop/renderer/profileClient.js'
import { guardProfileNavigation } from '../src/desktop/renderer/profileNavigation.js'
import { Store } from '../src/desktop/renderer/store.js'
import { defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'

const note: ProfileNote = { id: 'one', text: 'I prefer <compact> examples.', category: 'communication', source: 'manual', scope: 'global', createdAt: 1, updatedAt: 1 }
const profile: ProfileSnapshot = {
  revision: 1, enabled: true, learning: false, chatOff: false,
  notes: [note, { ...note, id: 'two', text: 'Not recalled' }], suggestions: [{ ...note, id: 'three', text: 'Unapproved suggestion' }],
  used: [{ id: 'one', reason: 'Communication style' }],
}

test('switching and resuming restore the daemon decision; old runtimes clear capability, no notes enter snapshot', async () => {
  const disabled = new Set<string>()
  const { store, bridge, dispose } = await startDesktopStore((method, params) => {
    if (method === 'initialize') {
      const id = String(params.resume_session_id || 'a')
      return { ...defaultDesktopResponder(method), session_id: id, session: { id, key: `key-${id}`, cwd: '/repo' }, ...(id === 'old' ? {} : { personalization_supported: true }) }
    }
    if (method.startsWith('personalization.')) {
      const id = String(params.session_id)
      expect(params.session_key).toBe(`key-${id}`)
      if (method === 'personalization.update') { expect(params.mutation).toEqual({ action: 'chat', off: true }); disabled.add(id) }
      return { ok: true, profile: { ...profile, chatOff: disabled.has(id) } }
    }
    return defaultDesktopResponder(method)
  })
  try {
    const client = createProfileClient(store.getSnapshot, bridge.call.bind(bridge)), first = store.getSnapshot()
    expect(profileAvailable(first)).toBe(true)
    await client.updateProfile(first, 1, { action: 'chat', off: true })
    await store.openSession('b')
    expect((await client.getProfile(store.getSnapshot())).chatOff).toBe(false)
    await store.openSession('a')
    expect((await client.getProfile(store.getSnapshot())).chatOff).toBe(true)
    await expect(client.updateProfile(first, 1, { action: 'chat', off: false })).rejects.toThrow()
    expect(bridge.calls.filter(c => c.method === 'personalization.update')).toHaveLength(1)
    expect(JSON.stringify(store.getSnapshot())).not.toContain(note.text)
    await store.openSession('old')
    expect(profileAvailable(store.getSnapshot())).toBe(false)
  } finally { dispose() }
})

test('settings shortcuts do not silently discard a personalization draft', () => {
  const store = new Store(), release = guardProfileNavigation(() => false)
  try {
    store['patch']({ settingsOpen: true, settingsTab: 'personalization' })
    store.closeSettings(); store.setSettingsTab('general'); store.openSessionSearch()
    expect(store.getSnapshot().settingsOpen).toBe(true)
    expect(store.getSnapshot().settingsTab).toBe('personalization')
    expect(store.getSnapshot().searchOpen).toBe(false)
  } finally { release() }
  store.closeSettings()
  expect(store.getSnapshot().settingsOpen).toBe(false)
})

test('only a supported, direct composer submission opts in, never a helper or a display alias', async () => {
  for (const [supported, origin, display, expected] of [
    [true, 'composer', undefined, true],
    [false, 'composer', undefined, undefined],
    [true, undefined, undefined, undefined],
    [true, 'composer', 'Review changes', undefined],
  ] as const) {
    const { store, bridge, dispose } = await startDesktopStore(method => method === 'initialize'
      ? { ...defaultDesktopResponder(method), ...(supported ? { personalization_supported: true } : {}) }
      : defaultDesktopResponder(method))
    try {
      expect(await store.submit('Review changes in this branch.', display, [], origin)).toBe(true)
      const params = bridge.calls.find(call => call.method === 'turn.submit')!.params
      expect(params.personalization_input).toBe(expected)
      expect(params.text).toBe('Review changes in this branch.')
    } finally { dispose() }
  }
})
