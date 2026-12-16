// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import type { MacPermissionsState } from '../src/desktop/macPermissionsShared.js'
import { createMacPermissions, type MacPermissionsPort, type MediaAccessAnswer } from '../src/desktop/main/macPermissions.js'
import { MacPermissionsNoticeView, MacPermissionsView, macPermissionsNoticeVisible, type MacPermissionsNoticeProps, type MacPermissionsViewProps } from '../src/desktop/renderer/MacPermissionsPanel.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const stateOf = (p: { trusted?: boolean; screen?: MediaAccessAnswer; microphone?: MediaAccessAnswer; dismissed?: boolean; platform?: string } = {}): MacPermissionsState => createMacPermissions({
  platform: p.platform ?? 'darwin', appLabel: 'Xerxes Agents', isTrustedAccessibilityClient: () => p.trusted ?? true,
  getMediaAccessStatus: m => (m === 'screen' ? p.screen ?? 'granted' : p.microphone ?? 'granted'),
  askForMicrophone: async () => true, requestScreenCapture: async () => {}, openExternal: async () => {},
  relaunch: noop, readDismissed: () => p.dismissed ?? false, writeDismissed: noop, now: () => Date.UTC(2026, 9, 25, 12),
} satisfies MacPermissionsPort).check()
const view = (p: Partial<MacPermissionsViewProps> = {}) => renderToStaticMarkup(createElement(MacPermissionsView, { available: true, state: stateOf(), busy: null, onOpen: noop, onRequest: noop, onRecheck: noop, onRemind: noop, onRelaunch: noop, ...p }))
const notice = (p: Partial<MacPermissionsNoticeProps> = {}) => renderToStaticMarkup(createElement(MacPermissionsNoticeView, { state: stateOf(), hidden: false, onOpen: noop, onLater: noop, onDismiss: noop, onRelaunch: noop, onDetails: noop, ...p }))

test('the settings section lists every permission with its status, purpose and actions', () => {
  const html = view({ state: stateOf({ trusted: false, screen: 'not-determined', microphone: 'denied' }) })
  expectMarkupContainsAll(html, ['macOS permissions', 'Accessibility', 'Screen Recording', 'Automation', 'App Management', 'Microphone', 'Full Disk Access', 'data-permission="accessibility"', 'Not asked yet', 'Cannot be checked', 'Composer dictation and live voice with XERXES.', 'Re-check', 'Relaunch Xerxes Agents', 'VS Code needs them instead', 'only after Xerxes Agents relaunches', 'without asking another app'])
  expect(html.match(/>Open System Settings</g)).toHaveLength(6)
  expect(html.match(/>Request</g)).toHaveLength(2)
  expect(html).not.toContain('x-apple.systempreferences')
})

test('all granted: no Request buttons and no relaunch note', () => {
  const html = view()
  expect(html).not.toContain('>Request<'); expect(html).not.toContain('only after Xerxes Agents relaunches')
  expect(html.match(/>On</g)?.length).toBe(3)
})

test('outside the desktop app, before the first answer, and off macOS', () => {
  expect(view({ available: false })).toContain('only checked in the Xerxes desktop app')
  expect(view({ state: undefined })).toContain('Checking permissions…')
  const other = view({ state: stateOf({ platform: 'linux' }) })
  expect(other).toContain('only exist on macOS'); expect(other).not.toContain('Open System Settings')
})

test('busy disables the buttons; an error is announced', () => {
  const html = view({ state: stateOf({ trusted: false }), busy: 'recheck', error: 'LaunchServices said no' })
  expectMarkupContainsAll(html, ['Checking…', 'role="alert"', 'LaunchServices said no'])
  expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Open System Settings</)
})

test('the notice shows when Accessibility or Screen Recording is off and offers the pane, relaunch and opt-out', () => {
  expectMarkupContainsAll(notice({ state: stateOf({ trusted: false, screen: 'denied' }) }), ['Computer use needs Accessibility and Screen Recording for Xerxes Agents', 'Accessibility and Screen Recording are off', 'Open settings', 'Open Screen Recording', 'Relaunch now', 'relaunched after Screen Recording', 'Don&#x27;t remind me', 'Not now'])
  const acc = notice({ state: stateOf({ trusted: false }) })
  expect(acc).toContain('Accessibility is off'); expect(acc).not.toContain('Relaunch now')
})

test('the notice hides when granted, dismissed, closed for now, or off macOS', () => {
  for (const p of [{}, { state: stateOf({ trusted: false, dismissed: true }) }, { state: stateOf({ trusted: false }), hidden: true }, { state: stateOf({ trusted: false, platform: 'linux' }) }, { state: undefined }] as const) {
    expect(notice(p)).toBe('')
  }
  expect(macPermissionsNoticeVisible(stateOf({ microphone: 'denied' }), false)).toBe(false)
  expect(macPermissionsNoticeVisible(stateOf({ screen: 'not-determined' }), false)).toBe(true)
})
