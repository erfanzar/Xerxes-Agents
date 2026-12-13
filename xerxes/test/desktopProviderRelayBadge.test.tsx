// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { RelayBadge, relaySummary } from '../src/desktop/renderer/RelayBadge.js'
import { localMachineLabel, localMachineNoun } from '../src/desktop/renderer/runModeView.js'
import { providerRelayView, providerRowState, Store } from '../src/desktop/renderer/store.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

afterEach(() => { delete (globalThis as { window?: unknown }).window })

const activity = { ok: true, bound: true, live: true, destination: 'softnu-local', profile: 'codex', model: 'gpt-6.1-sol', requests: 3, inFlight: 1, lastAt: 1_791_000_000_000, expiresAt: 1_791_028_800_000 }

test('only a conversation bound to this computer produces a badge', () => {
  expect(providerRelayView({ ok: true, bound: false })).toBeNull()
  expect(providerRelayView({ ok: false })).toBeNull()
  expect(providerRelayView(activity)).toEqual({ bound: true, live: true, destination: 'softnu-local', profile: 'codex', model: 'gpt-6.1-sol', requests: 3, inFlight: 1, lastAt: 1_791_000_000_000, expiresAt: 1_791_028_800_000 })
  expect(providerRelayView({ ok: true, bound: true, requests: -1, inFlight: 'x', profile: '' })).toEqual({ bound: true, live: false, requests: 0, inFlight: 0 })
})

test("a task on the host's own sign-in names the host, never \"via this Mac\"", () => {
  const view = providerRelayView({ ok: true, bound: false, destination: 'tpu-host', onHost: { profile: 'claude-code', model: 'claude-code/opus' } })!
  expect(view.onHost).toEqual({ profile: 'claude-code', model: 'claude-code/opus' })
  const markup = renderToStaticMarkup(createElement(RelayBadge, { relay: view }))
  expectMarkupContainsAll(markup, ['data-state="host"', 'via tpu-host'])
  expect(markup).not.toContain(`via ${localMachineLabel()}`)
  expect(relaySummary(view)).toContain('run on tpu-host with its own claude-code (claude-code/opus) sign-in, not through this computer')
  expect(providerRelayView({ ok: true, bound: false, onHost: { profile: 'claude-code' } })).toBeNull()
})

test('the badge says where prompts run, pulses while one is in flight, and warns when access ended', () => {
  const machine = localMachineLabel(), machineNoun = localMachineNoun(true), live = providerRelayView(activity)!
  expectMarkupContainsAll(relaySummary(live, 1_791_000_000_000), ['run on this computer through codex (gpt-6.1-sol), not on softnu-local', '3 requests carried by this window · 1 in flight'])
  expectMarkupContainsAll(renderToStaticMarkup(createElement(RelayBadge, { relay: live })), ['data-state="busy"', `via ${machine}`, 'relaybadge__dot'])
  const idle = renderToStaticMarkup(createElement(RelayBadge, { relay: { ...live, inFlight: 0 } }))
  expect(idle).toContain('data-state="live"'); expect(idle).not.toContain('relaybadge__dot')
  const ended = { ...live, live: false, inFlight: 0, lastError: 'grant_expired' }
  expectMarkupContainsAll(renderToStaticMarkup(createElement(RelayBadge, { relay: ended })), ['data-state="ended"', `${machineNoun} not connected`])
  expectMarkupContainsAll(relaySummary(ended), ['which is not connected to it right now. It continues once this window reconnects.', 'Last error: grant_expired.'])
  const restoring = { ...ended, reconnecting: true, lastFailure: 'The conversation changed or is working.' }
  expectMarkupContainsAll(renderToStaticMarkup(createElement(RelayBadge, { relay: restoring })), ['data-state="reconnecting"', `Reconnecting to ${machine}…`, 'relaybadge__dot'])
  expect(relaySummary(restoring)).toContain('this window is restoring it and retries until it is back')
  expect(relaySummary({ ...restoring, profile: undefined })).toContain('runs through its provider on this computer')
})

function desktopWindow(scope: string, answer: unknown) {
  const asked: string[] = []; let push: (() => void) | undefined
  ;(globalThis as { window?: unknown }).window = { xerxes: { onEvent: () => () => {}, call: () => new Promise(() => {}), getWorkspace: () => Promise.resolve(null), getContextScope: () => Promise.resolve(scope), remote: (a: string) => { asked.push(a); return Promise.resolve(answer) }, onProviderRelay: (h: () => void) => { push = h; return () => {} } } }
  return { asked, push: () => push?.() }
}

test('an SSH window shows the badge when this computer reports carrying its prompts', async () => {
  const desktop = desktopWindow('ssh:softnu-local', activity), store = new Store()
  store.start(); await Bun.sleep(5); desktop.push(); await Bun.sleep(5)
  expect(desktop.asked).toContain('provider-activity')
  expect(store.getSnapshot().providerRelay).toMatchObject({ live: true, profile: 'codex', inFlight: 1 })
})

test('a local window never asks and never shows the badge', async () => {
  const desktop = desktopWindow('local', activity), store = new Store()
  store.start(); await Bun.sleep(5); desktop.push(); await Bun.sleep(5)
  expect(desktop.asked).not.toContain('provider-activity')
  expect(store.getSnapshot().providerRelay).toBeNull()
})

test('Settings rows say which provider an SSH task really uses', () => {
  const ssh = { storageScope: 'ssh:softnu-local:' }, relay = { bound: true, live: true, profile: 'codex', requests: 1, inFlight: 0 }
  expect(providerRowState({ ...ssh, providerRelay: relay }, { name: 'codex', active: false, signsIn: true })).toEqual({ inUse: true, viaMac: true, chip: 'via this Mac', status: 'in use' })
  expect(providerRowState({ ...ssh, providerRelay: relay }, { name: 'zai', active: true, signsIn: false })).toEqual({ inUse: false, viaMac: false, chip: 'host default', status: 'saved' })
  expect(providerRowState({ ...ssh, providerRelay: { ...relay, live: false } }, { name: 'codex', active: false, signsIn: true })).toMatchObject({ inUse: true, chip: 'Mac not connected' })
  expect(providerRowState({ ...ssh, providerRelay: { ...relay, live: false, reconnecting: true } }, { name: 'codex', active: false, signsIn: true })).toMatchObject({ inUse: true, chip: 'reconnecting' })
  expect(providerRowState({ ...ssh, providerRelay: null }, { name: 'kimi', active: true, signsIn: false })).toEqual({ inUse: true, viaMac: false, chip: 'active', status: 'in use' })
  expect(providerRowState({ ...ssh, providerRelay: null }, { name: 'claude-code', active: false, signsIn: true })).toEqual({ inUse: false, viaMac: true, chip: null, status: 'runs on this Mac' })
  expect(providerRowState({ storageScope: '', providerRelay: null }, { name: 'codex', active: true, signsIn: true })).toEqual({ inUse: true, viaMac: false, chip: 'active', status: 'in use' })
})
