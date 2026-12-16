// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { qrDataUrl, type CockpitPairing, type CockpitStatus } from '../src/desktop/hubShared.js'
import { EMPTY_STATUS, HubPhoneView, healthText, type HubPhoneViewProps } from '../src/desktop/renderer/HubPhonePanel.js'
import { localMachineLabel } from '../src/desktop/renderer/runModeView.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="1" height="1"/></svg>'
const saved: CockpitStatus = { target: 'xerxes@203.0.113.10', origin: 'https://hub.example.ts.net', wsUrl: 'wss://hub.example.ts.net/api/hub/v1/ws', fingerprint: 'SHA256:abc', hubVersion: '1.2.3', linkedMachineId: null, hasSession: false }
const localBase: CockpitStatus = { mode: 'local', target: null, origin: 'http://127.0.0.1:8737', wsUrl: 'ws://127.0.0.1:8737/api/hub/v1/ws', fingerprint: 'SHA256:local', hubVersion: '1.2.3', linkedMachineId: 'm_local', hasSession: true, relayOrigin: null, tailscaleOrigin: null }
const render = (patch: Partial<HubPhoneViewProps> = {}): string => renderToStaticMarkup(createElement(HubPhoneView, {
  available: true, status: EMPTY_STATUS, address: '', onAddress: noop, saving: false, onSave: noop, onForget: noop,
  link: { phase: 'idle' }, onLink: noop, machines: { phase: 'idle', machines: [] }, onRefreshMachines: noop,
  pair: { phase: 'idle' }, onPair: noop, onConfirm: noop, ...patch,
}))
const pairing = (patch: Partial<CockpitPairing> = {}): CockpitPairing => ({
  pairingId: 'pair-1', url: 'https://hub.example.ts.net/pair#abc', comparisonCode: '123-456',
  expiresAt: '2026-10-22T12:00:00Z', confirmRequired: true, qrDataUrl: qrDataUrl(SVG) ?? null, ...patch,
})
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }

test('no address: one SSH field with the example, a save button, and no link or pair controls', () => {
  const machine = localMachineLabel(), html = render()
  expectMarkupContainsAll(html, ['Hub &amp; phone', 'Hub SSH address', 'Example: xerxes@203.0.113.10', `No Hub is saved on ${machine} yet`])
  expect(html).not.toContain('placeholder=')
  expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Save and connect</)
  notContainsAll(html, [`Link ${machine}`, 'Pair a phone', 'type="url"'])
})

test('the field never asks for a web address: the origin is learned and only displayed', () => {
  const html = render({ status: saved, address: saved.target! })
  expect(html).not.toContain('https://hub.example.ts.net"')
  expectMarkupContainsAll(html, ['hub.example.ts.net', '1.2.3', 'SHA256:abc', 'Forget this Hub'])
})

test('outside the desktop app the panel says so and shows no form', () => {
  const html = render({ available: false })
  expect(html).toContain('only available in the Xerxes desktop app')
  expect(html).not.toContain('<input')
})

test('saving shows progress and disables the field; a save error is announced', () => {
  const saving = render({ status: saved, address: 'x@y', saving: true })
  expect(saving).toContain('Checking the Hub…')
  expect(saving).toMatch(/<input[^>]*disabled=""/)
  expectMarkupContainsAll(render({ status: EMPTY_STATUS, address: 'x@y', saveError: 'That Hub has not published a web address yet.' }), ['role="alert"', 'That Hub has not published a web address yet.'])
})

test('saved but not linked: Link this Mac is offered; no machine list yet', () => {
  const html = render({ status: saved, address: saved.target! })
  expectMarkupContainsAll(html, [`>Link ${localMachineLabel()}<`, 'Not linked yet'])
  expect(html).not.toContain('Machines and projects')
})

test('linking shows progress lines and disables the button; a failure shows its message', () => {
  const running = render({ status: saved, link: { phase: 'running', lines: ['registering machine…', 'enrolling key'] } })
  expectMarkupContainsAll(running, ['Linking…', 'registering machine…', 'enrolling key'])
  expect(running).toMatch(/<button[^>]*disabled=""[^>]*>Linking…</)
  expect(render({ status: saved, link: { phase: 'running', lines: [] } })).toContain('Starting…')
  expectMarkupContainsAll(render({ status: saved, link: { phase: 'error', message: 'ssh: connect refused' } }), ['role="alert"', 'ssh: connect refused'])
})

test('linked: the machine and its projects show with their health', () => {
  const html = render({
    status: { ...saved, linkedMachineId: 'm1' },
    machines: { phase: 'ready', machines: [{ id: 'm1', label: 'Erfan Mac', endpointKind: 'local', discover: true, projects: [{ workspaceId: 'w1', projectDir: '/a', label: 'Erfan Mac · app', health: 'online' }, { workspaceId: 'w2', projectDir: '/b', label: 'Erfan Mac · docs', health: 'offline' }] }] },
  })
  expectMarkupContainsAll(html, ['Linked to the Hub as m1', `Link ${localMachineLabel()} again`, 'Erfan Mac · all projects', 'Erfan Mac · app', '>Online<', '>Offline<', 'hubphone__health--offline'])
})

test('a project list that could not load says why, and an empty machine explains itself', () => {
  expect(render({ status: { ...saved, linkedMachineId: 'm1' }, machines: { phase: 'error', machines: [], error: 'The Hub sent a machine list this app cannot read.' } })).toContain('The Hub sent a machine list this app cannot read.')
  expect(render({ status: { ...saved, linkedMachineId: 'm1' }, machines: { phase: 'ready', machines: [{ id: 'm1', label: 'Mac', endpointKind: 'local', discover: true, projects: [] }] } })).toContain('No projects found yet')
})

test('pairing: the QR renders as an inert data-URL image, with the link, the code and the confirm button', () => {
  const html = render({ status: saved, pair: { phase: 'ready', pairing: pairing(), confirming: false } })
  expect(html).toMatch(/<img[^>]*class="hubphone__qr"[^>]*src="data:image\/svg\+xml;base64,[A-Za-z0-9+/=]+"/)
  expect(html).not.toContain('<svg')
  expectMarkupContainsAll(html, ['value="https://hub.example.ts.net/pair#abc"', '123-456', '>Confirm code 123-456 matches<', 'New pairing link'])
})

test('pairing without a QR falls back to the link; confirming and an error are shown; no-confirm hubs skip the button', () => {
  const noQr = render({ status: saved, pair: { phase: 'ready', pairing: pairing({ qrDataUrl: null }), confirming: false } })
  expect(noQr).not.toContain('<img')
  expect(noQr).toContain('No QR code was made')
  const confirming = render({ status: saved, pair: { phase: 'ready', pairing: pairing(), confirming: true, error: 'The code did not match.' } })
  expect(confirming).toMatch(/<button[^>]*disabled=""[^>]*>Confirming…</)
  expect(confirming).toContain('The code did not match.')
  const auto = render({ status: saved, pair: { phase: 'ready', pairing: pairing({ confirmRequired: false }), confirming: false } })
  expect(auto).not.toContain('Confirm code')
  expect(auto).toContain('No confirmation is needed')
})

test('pairing states: creating, confirmed and failed', () => {
  expect(render({ status: saved, pair: { phase: 'creating' } })).toContain('Creating link…')
  expect(render({ status: saved, pair: { phase: 'confirmed', deviceId: 'd1' } })).toContain('Phone paired')
  expectMarkupContainsAll(render({ status: saved, pair: { phase: 'error', message: 'ssh: timed out' } }), ['role="alert"', 'ssh: timed out'])
})

test('health labels are plain words', () => {
  expect(healthText('needs_operator')).toBe('Needs attention')
  expect(healthText('stale')).toBe('Not responding')
  expect(healthText('weird')).toBe('Unknown')
})

test('paired devices list, custom device label, and open web app action render without inline svg', () => {
  const html = render({
    status: { ...saved, linkedMachineId: 'm1' }, deviceLabel: 'Work iPhone', onDeviceLabel: noop, onOpenWeb: noop, onRefreshDevices: noop, onRevokeDevice: noop,
    devices: { phase: 'ready', devices: [
      { id: 'dev_1', userId: 'usr_1', displayName: 'Erfan', label: 'Work iPhone', status: 'active', createdAt: '2026-10-20T00:00:00Z', lastSeenAt: '2026-10-21T11:55:00Z', revokedAt: null },
      { id: 'dev_2', userId: 'usr_1', displayName: 'Erfan', label: 'Old Phone', status: 'revoked', createdAt: '2026-10-10T00:00:00Z', lastSeenAt: null, revokedAt: '2026-10-12T00:00:00Z' },
    ] },
  })
  expectMarkupContainsAll(html, ['Paired devices', '1 active', 'Work iPhone', 'Open Hub web app', '>Revoke<'])
  notContainsAll(html, ['Old Phone', '<svg', 'https://hub.example.ts.net"'])
})

test('local Hub setup view offers optional Cloudflare Worker URL without type="url" or SSH input', () => {
  const html = render({ selectedMode: 'local', onSelectMode: noop, relayUrl: 'https://xerxes-rc.example.workers.dev', onRelayUrl: noop, onSetupLocal: noop })
  expectMarkupContainsAll(html, ['This computer', 'Remote server (SSH)', 'E2EE Cloudflare Worker URL (optional)', 'Start local Hub'])
  notContainsAll(html, ['Hub SSH address', 'type="url"', '<svg'])
})

test('connected local Hub with E2EE Relay and Dual-mode remote Hub render relay controls and transport toggle', () => {
  const relayOrigin = 'https://xerxes-rc.example.workers.dev'
  const relayHandlers = { onSelectMode: noop, relayUrl: relayOrigin, onRelayUrl: noop, onRelayEnable: noop, onRelayDisable: noop, onRelayRotate: noop }
  const localRelayHtml = render({
    ...relayHandlers, selectedMode: 'local', status: { ...localBase, relayOrigin }, localStatus: { running: true, pid: 99, httpReady: true, workspaceCount: 1 },
    onLocalStop: noop, relay: { phase: 'ready', status: { enabled: true, relayOrigin, roomId: 'room-xyz', tailscaleOrigin: null, dualMode: false } },
  })
  expectMarkupContainsAll(localRelayHtml, ['127.0.0.1:8737', 'aria-checked="true" aria-label="Local Hub on ', 'aria-checked="true" aria-label="E2EE Cloudflare Relay"', 'Room room-xyz', 'Via E2EE Relay', 'Rotate E2EE keys'])
  expect(localRelayHtml).not.toContain('<svg')

  const dualHtml = render({
    ...relayHandlers, status: { ...saved, mode: 'remote', relayOrigin, tailscaleOrigin: saved.origin }, address: saved.target!,
    pairTransport: 'relay', onPairTransport: noop, relay: { phase: 'ready', status: { enabled: true, relayOrigin, roomId: 'room-dual', tailscaleOrigin: saved.origin, dualMode: true } },
  })
  expectMarkupContainsAll(dualHtml, ['Dual mode', '>Tailscale<', '>E2EE Relay<'])
  expect(dualHtml).not.toContain('<svg')
})

test('local Hub without Relay or Tailscale disables phone pairing until a transport is configured', () => {
  const html = render({ selectedMode: 'local', onSelectMode: noop, status: localBase, localStatus: { running: false, pid: null, httpReady: false, workspaceCount: 0 }, onLocalStart: noop })
  expectMarkupContainsAll(html, ['>Stopped<', 'aria-checked="false" aria-label="Local Hub on ', 'In Phone access, turn on Tailscale or add a Cloudflare relay before pairing.'])
  expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Pair a phone</)
  const tsApprovalHtml = render({
    selectedMode: 'local', onSelectMode: noop, status: { ...localBase, tailscaleOrigin: 'https://mac.tail1.ts.net' }, onTailscaleDisable: noop, onOpenWeb: noop,
    tailscaleApprovalUrl: 'https://login.tailscale.com/f/serve?node=abc', tailscaleNote: 'Tailscale Serve needs a one-time approval in your browser.',
  })
  expectMarkupContainsAll(tsApprovalHtml, ['aria-checked="true" aria-label="Tailscale"', 'Approve Tailscale Serve'])
})
