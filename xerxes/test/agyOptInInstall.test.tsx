// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { AgyCredentialCard, AGY_TERMS_URL as RENDERER_AGY_TERMS_URL, type AgyStatusView } from '../src/desktop/renderer/ProviderAccountsCenter.js'
import { RemoteProviders } from '../src/desktop/renderer/RemoteProviders.js'
import { AGY_TERMS_URL } from '../src/runtime/companionInstall.js'

const missingHost = (onEnsure: () => void) => new DaemonAcpBridgeHost({
  discoverAgents: () => [{ id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: false, command: 'agy', args: ['acp'] }],
  resolveBinary: () => undefined,
  ensureAgy: async () => { onEnsure(); throw new Error('must never auto-install agy') },
})

test('acp.connect never auto-installs agy when missing and returns an actionable opt-in error with Terms link', async () => {
  let called = false
  const result = await missingHost(() => { called = true }).connect({ sessionId: 'sess-agy-missing', agentId: 'antigravity', cwd: process.cwd() })
  expect(called).toBe(false)
  expect(result.ok).toBe(false)
  if (!result.ok) {
    expect(result.error).toContain('xerxes install --agy')
    expect(result.error).toContain(AGY_TERMS_URL)
    expect(result.install_hint).toContain(AGY_TERMS_URL)
  }
})

test('acp.login (startAgyLogin) never auto-installs agy when missing and links Terms of Service', async () => {
  let called = false
  const result = await missingHost(() => { called = true }).startAgyLogin({ cwd: process.cwd() })
  expect(called).toBe(false)
  expect(result.ok).toBe(false)
  expect(result.phase).toBe('error')
  expect(result.error).toContain('xerxes install --agy')
  expect(result.error).toContain(AGY_TERMS_URL)
})

test('AgyCredentialCard shows explicit opt-in Install Antigravity button and Terms link when agy is missing', () => {
  expect(RENDERER_AGY_TERMS_URL).toBe(AGY_TERMS_URL)
  const base: AgyStatusView = { agyInstalled: false, sources: [], recommendedMode: null, canSync: false, destination: null, syncedDestination: null, syncedMode: null }
  const card = (status: AgyStatusView) => renderToStaticMarkup(createElement(AgyCredentialCard, {
    status, selectedMode: '', onSelectMode: () => {}, busy: false, onSync: () => {}, onInstall: () => {},
  }))

  const missingHtml = card(base)
  expect(missingHtml).toContain('Not installed')
  expect(missingHtml).not.toContain('Auto-installs')
  expect(missingHtml).toContain('>Install Antigravity<')
  expect(missingHtml).toContain(`href="${AGY_TERMS_URL}"`)
  expect(missingHtml).toContain('Google Antigravity Terms of Service')

  const installedHtml = card({ ...base, agyInstalled: true })
  expect(installedHtml).toContain('CLI ready')
  expect(installedHtml).not.toContain('>Install Antigravity<')
})

test('RemoteProviders renders explicit SSH Antigravity install button and Terms link', () => {
  const html = renderToStaticMarkup(createElement(RemoteProviders, { remote: async () => ({ ok: true }) }))
  expect(html).toContain('>Install Antigravity on SSH host<')
  expect(html).toContain(`href="${AGY_TERMS_URL}"`)
  expect(html).toContain('Google Antigravity Terms of Service')
  expect(html).toContain('never installed automatically on SSH hosts')
})

test('desktop main process never auto-installs agy on launch or SSH connect and gates provider-setup on explicit opt-in', async () => {
  const mainSource = await Bun.file(new URL('../src/desktop/main.ts', import.meta.url)).text()
  expect(mainSource).toContain('ensureLocalProviderClis({ includeAgy: false')
  expect(mainSource).toContain('ensureRemoteProviderClis(machine, controller.signal, undefined, { includeAgy: false })')
  expect(mainSource).toContain('ensureRemoteProviderClis(remoteMachine!, new AbortController().signal, undefined, { includeAgy: false })')
  expect(mainSource).toContain("if (params.target === 'agy')")
  expect(mainSource).toContain('if (params.acceptTerms !== true)')
  expect(mainSource).toContain('installRemoteAgyCli(remoteMachine')
  expect(mainSource).toContain('installLocalAgyCli()')
})
