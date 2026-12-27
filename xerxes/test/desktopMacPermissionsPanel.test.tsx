// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import type { MacPermissionsState } from '../src/desktop/macPermissionsShared.js'
import { createMacPermissions, type MacPermissionsPort, type MediaAccessAnswer } from '../src/desktop/main/macPermissions.js'
import { SUPERAGENT_IN_APP } from '../src/desktop/superagentSwitch.js'
import { MacPermissionsView, type MacPermissionsViewProps } from '../src/desktop/renderer/MacPermissionsPanel.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const stateOf = (p: { trusted?: boolean; driverScreen?: boolean; screen?: MediaAccessAnswer; microphone?: MediaAccessAnswer; dismissed?: boolean; platform?: string } = {}): Promise<MacPermissionsState> => createMacPermissions({
  platform: p.platform ?? 'darwin', appLabel: 'Xerxes Agents', openDriverSetup: async () => {},
  readDriverGrants: async () => ({ accessibility: p.trusted ?? true, screen: p.driverScreen ?? true }),
  getMediaAccessStatus: m => (m === 'screen' ? p.screen ?? 'granted' : p.microphone ?? 'granted'),
  askForMicrophone: async () => true, requestScreenCapture: async () => {}, openExternal: async () => {},
  relaunch: noop, readDismissed: () => p.dismissed ?? false, writeDismissed: noop, now: () => Date.UTC(2026, 9, 25, 12),
} satisfies MacPermissionsPort).refresh()
const GRANTED = await stateOf()
const view = (p: Partial<MacPermissionsViewProps> = {}) => renderToStaticMarkup(createElement(MacPermissionsView, { screenControl: true, available: true, state: GRANTED, busy: null, onOpen: noop, onRequest: noop, onRecheck: noop, onRemind: noop, onRelaunch: noop, ...p }))

test('the settings page groups permissions by owner, with one status and one action each', async () => {
  const html = view({ state: await stateOf({ trusted: false, driverScreen: false, screen: 'not-determined', microphone: 'denied' }) })
  expectMarkupContainsAll(html, ['macOS permissions', 'Screen control', 'Set up Accessibility for Cua Driver', 'Set up Screen Recording for Cua Driver', 'Allow Screen Recording for Xerxes Agents', 'Automation', 'App Management', 'Microphone', 'Full Disk Access', 'data-permission="accessibility"', 'Not asked yet', 'Can&#x27;t be checked', 'Dictation and live voice', 'Re-check', 'Relaunch Xerxes Agents', 'Desktop, VS Code and the terminal', 'only to a new launch', 'without asking another app'])
  expect(html.match(/>Set up</g)).toHaveLength(2)
  expect(html.match(/>Allow</g)).toHaveLength(1)
  expect(html.match(/>Open Settings</g)).toHaveLength(4)
  expect(html).not.toContain('x-apple.systempreferences')
})

test('without Superagent nothing uses Cua Driver, so its permissions are not asked for', async () => {
  const html = view({ screenControl: SUPERAGENT_IN_APP, state: await stateOf({ trusted: false, driverScreen: false }) })
  expect(html.includes('Cua Driver')).toBe(SUPERAGENT_IN_APP)
  expect(html).toContain('Microphone')
})

test('all granted: nothing to set up and no relaunch hint', () => {
  const html = view()
  for (const text of ['>Set up<', '>Allow<', 'only to a new launch']) expect(html).not.toContain(text)
  expect(html.match(/>On</g)?.length).toBe(4)
})

test('the startup switch follows the saved choice', async () => {
  const startup = /aria-checked="(true|false)"[^>]*aria-label="Show setup when Xerxes starts"/
  expect(view().match(startup)?.[1]).toBe('true')
  expect(view({ state: await stateOf({ dismissed: true }) }).match(startup)?.[1]).toBe('false')
})

test('outside the desktop app, before the first answer, and off macOS', async () => {
  expect(view({ available: false })).toContain('only checked in the Xerxes desktop app')
  expect(view({ state: undefined })).toContain('Checking permissions…')
  const other = view({ state: await stateOf({ platform: 'linux' }) })
  expect(other).toContain('only exist on macOS'); expect(other).not.toContain('Open Settings')
})

test('busy disables the buttons; an error is announced', async () => {
  const html = view({ state: await stateOf({ trusted: false }), busy: 'recheck', error: 'LaunchServices said no' })
  expectMarkupContainsAll(html, ['Checking…', 'role="alert"', 'LaunchServices said no'])
  expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Open Settings</)
  expect(html).toMatch(/<button[^>]*role="switch"[^>]*disabled=""/)
  expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Relaunch Xerxes Agents</)
})
