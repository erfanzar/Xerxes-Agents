// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createBridge } from '../src/desktop/bridgeApi.js'
import { providerAccountUsageWire } from '../src/desktop/main/globalProviderAccounts.js'
import { ActionDialog } from '../src/desktop/renderer/ActionDialog.js'
import { AccountRecordedUsage, ProviderAccountsCenter, ProviderLoginLink, formatAccountUsageWindow } from '../src/desktop/renderer/ProviderAccountsCenter.js'
import { localMachineLabel } from '../src/desktop/renderer/runModeView.js'

test('the global provider account center is available on Mac and SSH', () => {
  const html = renderToStaticMarkup(createElement(ProviderAccountsCenter, { accounts: async () => ({ accounts: [] }), sessionKey: 's1', turnActive: false, changed: () => {} }))
  for (const s of ['Provider accounts', `One account center for ${localMachineLabel()} and every SSH workspace`, 'Claude', 'Codex', 'Sign in']) expect(html).toContain(s)
})

test('recorded account usage identifies profile-name aggregation, not credential identity', () => {
  const html = renderToStaticMarkup(createElement(AccountRecordedUsage, { report: { status: 'available', profile: 'gemini-Work', calls: 1, input_tokens: 2, output_tokens: 3, cache_read_tokens: 0, cache_write_tokens: 0 } }))
  for (const s of ['for profile gemini-Work', 'by profile name, not credential']) expect(html).toContain(s)
})

test('the sign-in URL stays visible and copyable while OAuth is unfinished', () => {
  const url = 'https://auth.example.com/authorize?state=public-state'
  const html = renderToStaticMarkup(createElement(ProviderLoginLink, { url, busy: true }))
  for (const s of ['Copy sign-in link', `value="${url}"`, 'Nothing is registered until sign-in completes']) expect(html).toContain(s)
})

test('OAuth usage is normalized and malformed percentages never render NaN', () => {
  expect(providerAccountUsageWire({ provider: 'claude', fetchedAt: Date.UTC(2026, 10, 10), windows: [{ label: '5-hour', usedPercent: 42.4, resetsAt: Date.UTC(2026, 10, 10, 12) }] }))
    .toMatchObject({ status: 'available', windows: [{ label: '5-hour', used_percent: 42.4, resets_at: '2026-11-10T12:00:00.000Z' }] })
  expect(formatAccountUsageWindow({ label: '5-hour', used_percent: Number.NaN, resets_at: null, detail: null })).toBe('5-hour: usage unavailable')
  expect(providerAccountUsageWire({ windows: [] })).toMatchObject({ status: 'unknown' })
  expect(() => providerAccountUsageWire({ windows: [{ label: 'weekly', usedPercent: Number.NaN }] })).toThrow('Invalid provider usage window')
})

test('account cards fit narrow grids and wrap their content without hiding actions', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  const grid = css.match(/& \.provgrid\{([^}]*)\}/)?.[1] ?? ''
  const title = css.match(/& \.provcard__title\{([^}]*)\}/)?.[1] ?? ''
  const row = css.match(/^\.atelier \.provider-account \.provcard__main\{([^}]*)\}/m)?.[1] ?? ''
  const actions = css.match(/^\.atelier \.provider-account \.provcard__tools\{([^}]*)\}/m)?.[1] ?? ''
  const usage = css.match(/^\.atelier \.provider-account__usage\{([^}]*)\}/m)?.[1] ?? ''

  expect(grid).toContain('grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr))')
  for (const rule of [title, row, actions]) expect(rule).toContain('flex-wrap:wrap')
  expect(actions).toContain('position:static')
  for (const rule of [grid, title, row, actions]) expect(rule).not.toMatch(/(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden|overflow(?:-[xy])?\s*:\s*(?:hidden|clip))\b/)
  for (const s of ['display:flex', 'flex-direction:column', 'overflow-wrap:anywhere']) expect(usage).toContain(s)
})

test('credential-transfer confirmation is a named modal with visible progress and errors', () => {
  const html = renderToStaticMarkup(createElement(ActionDialog, {
    title: 'Sync Personal to SSH', confirmLabel: 'Confirm sync', busyLabel: 'Syncing…', busy: true, onConfirm: () => {}, onCancel: () => {},
    error: 'Transfer failed. Nothing was acknowledged.', children: createElement('p', null, 'Transfer Personal to the training host?'),
  }))
  for (const s of ['role="dialog"', 'aria-modal="true"', 'aria-busy="true"', 'Syncing…', 'role="alert"', 'Transfer Personal to the training host?']) expect(html).toContain(s)
})

test('the preload forwards global account actions without exposing credentials', async () => {
  const calls: unknown[][] = [], actions = ['list', 'login', 'copy-login-link', 'activate', 'usage', 'sync-review', 'sync', 'remove'] as const
  const bridge = createBridge({ invoke: async (...args) => { calls.push(args); return { ok: true, accounts: [] } }, on: () => () => {}, setZoomFactor: () => {} })
  for (const a of actions) await bridge.accounts(a, a === 'activate' ? { sessionKey: 's1' } : {})
  expect(calls.map(c => c[1])).toEqual([...actions]); expect(calls.every(c => c[0] === 'desktop:accounts')).toBe(true)
})

test('the preload forwards authorize URLs without waiting for OAuth completion', () => {
  const handlers = new Map<string, (v: unknown) => void>(), urls: string[] = []
  const bridge = createBridge({ invoke: async () => ({ ok: true }), on: (ch, h) => { handlers.set(ch, h); return () => handlers.delete(ch) }, setZoomFactor: () => {} })
  bridge.onAccountLogin?.(e => { if (e.type === 'authorization_url') urls.push(e.url) })
  handlers.get('desktop:account-login')?.({ type: 'authorization_url', login_id: 'login-1', url: 'https://auth.example.com/authorize' })
  expect(urls).toEqual(['https://auth.example.com/authorize'])
})
