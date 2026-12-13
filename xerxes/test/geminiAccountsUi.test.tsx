// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createBridge } from '../src/desktop/bridgeApi.js'
import {
  ACCOUNT_PROVIDER_OPTIONS, AccountRecordedUsage, agyQuickTransferSource,
  GeminiAccountForm, ProviderAccountsCenter, type AgyStatusView,
} from '../src/desktop/renderer/ProviderAccountsCenter.js'

const render = <P extends object>(component: ComponentType<P>, props: P) => renderToStaticMarkup(createElement(component, props))

test('the account center offers Gemini Subscription (Antigravity) and Gemini API keys, not native Gemini OAuth', () => {
  const html = render(ProviderAccountsCenter, { accounts: async () => ({ accounts: [] }), sessionKey: 's1', turnActive: false, changed: () => {} })
  for (const s of ['aria-label="Account provider"', 'aria-haspopup="listbox"', 'Gemini is API-key only', 'no Gemini OAuth']) expect(html).toContain(s)
  expect(ACCOUNT_PROVIDER_OPTIONS).toContainEqual({ value: 'gemini_subscription', label: 'Gemini Subscription (Antigravity)' })
  expect(ACCOUNT_PROVIDER_OPTIONS).toContainEqual({ value: 'gemini', label: 'Gemini (API key)' })
  expect(ACCOUNT_PROVIDER_OPTIONS.some(opt => opt.value.includes('oauth'))).toBe(false)
})

test('Gemini key entry is masked, never prefilled, and explicitly local until reviewed for SSH', () => {
  const html = render(GeminiAccountForm, { busy: false, save: async () => {} })
  for (const s of ['type="password"', 'aria-label="Gemini API key"', 'autoComplete="off"', 'Save Gemini account', 'Stored only on this computer', 'Sync to SSH']) expect(html).toContain(s)
  expect(html).not.toContain('fixture-gemini-secret')
})

test('recorded consumption renders separately from quotas with unknown pricing left unknown', () => {
  const html = render(AccountRecordedUsage, { report: { status: 'available', profile: 'gemini-Work', since: null, calls: 3, input_tokens: 100, output_tokens: 20, cache_read_tokens: 7, cache_write_tokens: 2 } })
  for (const text of ['Recorded on this workspace', '3 calls', '100 input', '20 output', '7 cache read', '2 cache write', 'Price unavailable']) expect(html).toContain(text)
  expect(html).not.toContain('$0')
  expect(html).not.toContain('remaining')
  const unavailable = render(AccountRecordedUsage, { report: { status: 'unavailable', profile: 'gemini-Work' } })
  expect(unavailable).toContain('Recorded usage unavailable')
  expect(unavailable).not.toContain('0 calls')
})

test('the bridge forwards only explicit Gemini creation input and rejects unknown actions', async () => {
  const calls: unknown[][] = []
  const bridge = createBridge({ invoke: async (...args) => { calls.push(args); return { ok: true, account: { id: 'api:gemini-Work' } } }, on: () => () => {}, setZoomFactor: () => {} })
  const result = await bridge.accounts('create-gemini', { label: 'Work', apiKey: 'fixture-gemini-secret', model: 'gemini-2.5-flash' })
  expect(calls).toEqual([['desktop:accounts', 'create-gemini', { label: 'Work', apiKey: 'fixture-gemini-secret', model: 'gemini-2.5-flash' }]])
  expect(JSON.stringify(result)).not.toContain('fixture-gemini-secret')
  await expect(bridge.accounts('gemini-oauth', {})).rejects.toThrow('Unknown provider account action')
})

test('desktop account IPC validates Gemini fields without coercion and dispatches only to the account owner', async () => {
  const main = await Bun.file(new URL('../src/desktop/main.ts', import.meta.url)).text()
  for (const s of ["if (action === 'create-gemini')", "typeof params.apiKey !== 'string'", 'accounts.createGemini(params.label, params.apiKey, params.model)']) expect(main).toContain(s)
})

test('one-click agy transfer never picks the Antigravity sign-in, even if a status still recommends it', () => {
  const src = (mode: 'keyring' | 'adc' | 'gemini_api_key', available: boolean) => ({ mode, label: mode, available, detail: '', headlessSafe: mode !== 'keyring' })
  const st = (sources: AgyStatusView['sources'], recommendedMode: unknown, canSync = true): AgyStatusView =>
    ({ agyInstalled: true, sources, recommendedMode: recommendedMode as AgyStatusView['recommendedMode'], canSync, destination: 'user@host', syncedDestination: null, syncedMode: null })
  expect(agyQuickTransferSource(st([src('keyring', true)], 'keyring'))).toBeNull()
  expect(agyQuickTransferSource(st([src('keyring', true), src('gemini_api_key', true)], 'keyring'))?.mode).toBe('gemini_api_key')
  expect(agyQuickTransferSource(st([src('adc', true), src('gemini_api_key', true)], 'gemini_api_key'))?.mode).toBe('gemini_api_key')
  expect(agyQuickTransferSource(st([src('adc', true)], 'adc', false))).toBeNull()
})
