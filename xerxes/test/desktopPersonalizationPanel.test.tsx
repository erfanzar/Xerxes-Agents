// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import type { ProfileNote, ProfileSnapshot } from '../src/client/personalization.js'
import { Composer } from '../src/desktop/renderer/App.js'
import { CommandPalette, matchingSettingsTabs, SettingsModal } from '../src/desktop/renderer/Overlays.js'
import { draftIsCurrent, exportProfile, ProfileOverview } from '../src/desktop/renderer/PersonalizationPanel.js'
import { createProfileClient, profileAvailable, profileKey, profileSettingsMode } from '../src/desktop/renderer/profileClient.js'
import { allowProfileNavigation, guardProfileNavigation } from '../src/desktop/renderer/profileNavigation.js'
import { readImportFiles } from '../src/desktop/renderer/profileImportFiles.js'
import { store, type Snapshot } from '../src/desktop/renderer/store.js'
import { SuperagentMemorySection } from '../src/desktop/renderer/SuperagentMemorySection.js'

const snap: Snapshot = {
  ...store.getSnapshot(), cwd: '/synthetic/demo', sessionKey: 'fixture-key', currentId: 'fixture-id', storageScope: '',
  personalizationSupported: true, settingsOpen: true, settingsTab: 'personalization', connection: 'online',
}
const old: ProfileNote = { id: 'a', scope: 'project', category: 'communication', source: 'manual', text: 'I prefer concise answers', createdAt: 123, updatedAt: 123 }
const pending = { ...old, id: 'pending', source: 'chat' as const, text: 'I prefer detailed answers', replacesId: old.id }
const profile: ProfileSnapshot = {
  revision: 3, enabled: true, learning: false, chatOff: true,
  notes: [old, { ...old, scope: 'global', id: 'b', source: 'chatgpt', text: 'I like <synthetic> diagrams' }],
  suggestions: [pending], used: [{ id: old.id, reason: 'Reason for this chat' }],
}

test('Settings and palette find personal memory and show no controls without local runtime support', () => {
  for (const q of ['personal memory', 'profile', 'ChatGPT', 'import', 'user.md', 'recall', 'Claude Code', 'Codex']) expect(matchingSettingsTabs(q).map(tab => tab.id)).toContain('personalization')
  const palette = renderToStaticMarkup(createElement(CommandPalette, { snap: { ...snap, paletteOpen: true } }))
  expect(palette).toContain('Personalization settings…')
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: { ...snap, storageScope: 'ssh:remote:' } }))
  expect(html).toContain('data-active-tab="personalization"')
  expect(html).toContain('local Xerxes window')
  expect(html).not.toContain('Add note')
})

test('Settings works from the workspace picker or without a native chat, independently of composer access', async () => {
  const global = { ...profile, chatOff: false, suggestions: [], used: [], notes: [{ ...old, scope: 'global' as const, source: 'codex' as const }] }
  const picker: Snapshot = { ...snap, currentId: '', sessionKey: '', cwd: '', personalizationSupported: false, noWorkspace: true, connection: 'offline' }
  const html = renderToStaticMarkup(createElement(SettingsModal, { snap: picker }))
  expect(html).toContain('data-profile-title')
  expect(html).not.toContain('requires a local')
  const page = renderToStaticMarkup(createElement(ProfileOverview, { profile: global, cwd: '', busy: false, open: () => {}, update: async () => false }))
  for (const phrase of ['Recall saved notes', 'Suggest new notes', 'model with your message', 'keeps learning', 'remember a workflow',
    'Add note', 'Import notes', 'project notes', 'Open a private Xerxes chat', 'Used recently in this chat', 'Codex', 'Forget']) expect(page).toContain(phrase)
  expect(page).not.toContain('This project')
  for (const local of [picker, { ...snap, currentId: '' }, { ...snap, sessionKey: '' }, { ...snap, acpBinding: { transport: 'stdio' } } as Snapshot]) {
    expect(profileAvailable(local)).toBe(false)
    expect(profileSettingsMode(local)).toBe('global')
    const calls: unknown[] = []
    const client = createProfileClient(() => local, async (method, params) => { calls.push([method, params]); return { ok: true, profile: global } })
    expect(await client.getProfile(local)).toEqual(global)
    const mutation = { action: 'configure' as const, enabled: true, learning: false }
    await client.updateProfile(local, 2, mutation)
    expect(calls).toEqual([['personalization.get', { global: true }], ['personalization.update', { global: true, revision: 2, mutation }]])
  }
  await expect(createProfileClient(() => picker, async () => ({ ok: true, profile })).getProfile(picker)).rejects.toThrow('Unrecognized')
  const remote = { ...picker, storageScope: 'ssh:remote:' }
  let called = false
  await expect(createProfileClient(() => remote, async () => { called = true }).scanProfileSources(remote)).rejects.toThrow()
  expect(called).toBe(false)
})

test('settings separate recall from learning, compare corrections and label provenance, scope and chat override', () => {
  const html = renderToStaticMarkup(createElement(ProfileOverview, { profile, busy: false, cwd: snap.cwd, open: () => {}, update: async () => false }))
  expect(html).toMatch(/role="switch" aria-checked="true" aria-label="Recall saved notes"/)
  expect(html).toMatch(/role="switch" aria-checked="false" aria-label="Suggest new notes"/)
  expect(html).toMatch(/Saved · .*This project.*Added by you.*concise answers.*Suggested change.*detailed answers.*Replace.*Edit.*Dismiss/)
  for (const phrase of ['Global', 'ChatGPT import', 'off for this chat', 'Forget', 'Add note', 'Import', 'Export JSON', '&lt;synthetic&gt;']) expect(html).toContain(phrase)
})

test('Settings can bring back a chat that was kept off and shows which notes were used', () => {
  const view = (patch: Partial<ProfileSnapshot>) => renderToStaticMarkup(createElement(ProfileOverview, {
    profile: { ...profile, ...patch }, busy: false, cwd: snap.cwd, open: () => {}, update: async () => false,
  }))
  expect(view({})).toContain('Use in this chat')
  expect(view({})).not.toContain('Reason for this chat')
  const on = view({ chatOff: false })
  expect(on).not.toContain('Use in this chat')
  expect(on).toContain('Used recently in this chat')
  expect(on).toContain('Reason for this chat')
  expect(view({ chatOff: false, enabled: false })).not.toContain('Reason for this chat')
})

test('the prompt box has no personal memory control, even where personal memory is supported', () => {
  const section = renderToStaticMarkup(createElement(SuperagentMemorySection, { snap }))
  expect(section).toContain('What XERXES remembers')
  expect(section).toContain('source sentence')
  const chat: Snapshot = { ...snap, settingsOpen: false }
  expect(profileAvailable(chat)).toBe(true)
  const html = renderToStaticMarkup(createElement(Composer, { snap: chat }))
  expect(html).toContain('<textarea')
  expect(html.toLowerCase()).not.toContain('personal memory')
  expect(html).not.toContain('What XERXES remembers')
  expect(html).not.toContain('personal-memory')
})

test('export whitelists approved notes only, never pending suggestions, chat state or extra fields', () => {
  const extra = { ...old, privateField: snap.cwd }
  expect(JSON.parse(exportProfile({ ...profile, notes: [extra] }))).toEqual({ format: 'xerxes-profile-v1', notes: [old] })
})

test('approved synthetic export reopens in the browser import path without changing scope', async () => {
  const file = new File([exportProfile(profile)], 'xerxes-profile.json', { type: 'application/json' })
  const { drafts } = await readImportFiles([file], new AbortController().signal)
  expect(drafts).toEqual(profile.notes.map(({ category, text, scope }) => ({ category, text, scope })))
})

test('dirty guard survives earlier unmount; an edit cannot rebase over a replaced or forgotten item', () => {
  const release = guardProfileNavigation(() => true)
  const releaseNext = guardProfileNavigation(() => false)
  try { release(); expect(allowProfileNavigation()).toBe(false) } finally { releaseNext() }
  expect(allowProfileNavigation()).toBe(true)
  expect(draftIsCurrent(profile, old, false)).toBe(true)
  expect(draftIsCurrent(profile, { ...old, text: 'Obsolete' }, false)).toBe(false)
  expect(draftIsCurrent(profile, { ...old, scope: 'global' }, false)).toBe(false)
  expect(draftIsCurrent(profile, pending, true)).toBe(true)
  expect(draftIsCurrent(profile, { ...pending, replacesId: 'b' }, true)).toBe(false)
  expect(draftIsCurrent({ ...profile, suggestions: [] }, pending, true)).toBe(false)
})

test('unavailable bindings cannot read, import or write, even through stale callbacks', async () => {
  expect(profileAvailable(snap)).toBe(true)
  let calls = 0
  for (const patch of [
    { personalizationSupported: false }, { storageScope: 'ssh:remote:' }, { currentId: '' }, { sessionKey: '' },
    { acpBinding: { transport: 'stdio' } }, { savedAcpBinding: { transport: 'stdio' } }, { acpConnecting: true },
    { noWorkspace: true }, { connection: 'connecting' }, { navigating: 'fresh' },
  ]) {
    const unavailable = { ...snap, ...patch } as Snapshot
    expect(profileAvailable(unavailable)).toBe(false)
    const client = createProfileClient(() => unavailable, async () => { calls++ })
    await expect(client.readLegacyProfile(unavailable)).rejects.toThrow()
    await expect(client.updateProfile(snap, 3, { action: 'dismiss', id: pending.id })).rejects.toThrow()
  }
  expect(calls).toBe(0)
})

test('RPC binds both identifiers, rejects stale loads and writes after even same-key session changes', async () => {
  let live = snap
  const calls: unknown[] = []
  const client = createProfileClient(() => live, async (method, params) => {
    calls.push([method, params]); return { ok: true, profile, text: 'I prefer short examples' }
  })
  expect(await client.getProfile(snap)).toEqual(profile)
  expect(await client.readLegacyProfile(snap)).toBe('I prefer short examples')
  const mutation = { action: 'chat' as const, off: true }
  expect(await client.updateProfile(snap, 2, mutation)).toEqual(profile)
  const session = { session_key: snap.sessionKey, session_id: snap.currentId }
  expect(calls).toEqual([['personalization.get', session], ['personalization.legacy', session], ['personalization.update', { ...session, revision: 2, mutation }]])
  for (const patch of [{ currentId: 'other' }, { cwd: '/synthetic/other' }, { sessionOpenRevision: snap.sessionOpenRevision + 1 }]) {
    live = snap
    const read = client.getProfile(snap), update = client.updateProfile(snap, 2, mutation)
    live = { ...snap, ...patch }
    expect(profileKey(snap)).not.toBe(profileKey(live))
    expect((await Promise.allSettled([read, update])).map(result => result.status)).toEqual(['rejected', 'rejected'])
  }
})

test('reject malformed RPC snapshots and avoid relaying raw daemon error strings', async () => {
  for (const raw of [{ enabled: false }, { ...profile, used: [{ id: 'missing', reason: 'not saved' }] }, { ...profile, notes: [old, old] }, { ...profile, suggestions: [{ ...pending, scope: 'unknown' }] }]) {
    const client = createProfileClient(() => snap, async () => ({ ok: true, profile: raw }))
    await expect(client.getProfile(snap)).rejects.toThrow('Unrecognized')
  }
  const client = createProfileClient(() => snap, async () => ({ ok: false, error: 'private local data', code: 'stale' }))
  await expect(client.updateProfile(snap, 3, { action: 'forget', id: old.id })).rejects.toThrow(/^Your profile changed\. Refresh and review the changes before saving\.$/)
})
