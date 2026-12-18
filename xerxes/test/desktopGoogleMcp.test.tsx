// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { GoogleMcpCatalogView, googleMcpAllowed, parseGoogleMcpStatus, runGoogleMcpAction, type GoogleMcpStatus } from '../src/desktop/renderer/GoogleMcpCatalog.js'

const disconnected: GoogleMcpStatus = { ok: true, configured: false, gmail: 'disconnected', calendar: 'disconnected' }
const noop = () => {}
const render = (status: GoogleMcpStatus | null, extra: { unavailable?: string; busy?: boolean; error?: string } = {}) => renderToStaticMarkup(
  <GoogleMcpCatalogView status={status} busy={false} error="" unavailable="" onAction={noop} onConfigure={noop} {...extra} />,
)

describe('Google MCP catalog', () => {
  test('shows service-specific scopes, setup guide and native-agent boundary before configuration', () => {
    const html = render(disconnected)
    expect(html).toContain('Gmail')
    expect(html).toContain('Google Calendar')
    for (const scope of ['gmail.readonly', 'gmail.compose', 'calendar.events.owned']) expect(html).toContain(`https://www.googleapis.com/auth/${scope}`)
    expect(html).not.toContain('https://www.googleapis.com/auth/calendar.events</code>')
    expect(html).toContain('primary calendar')
    expect(html).toContain('Desktop app')
    expect(html).toContain('test user')
    expect(html).toContain('7 days')
    expect(html).toContain('private local native Xerxes Desktop chats only')
    expect(html).toContain('not external Claude Code or Codex')
    expect(html).toContain('Client ID')
    expect(html).toContain('Client secret (optional)')
    expect(html).toContain('type="password"')
    expect(html).toContain('Save your Google Desktop client first')
    expect((html.match(/>Set client ID first</g) ?? []).length).toBe(2)
    expect(html).toContain('white-space:normal')
    expect(html).toContain('overflow:visible')
    expect(html).toContain('overflow-wrap:anywhere')
  })

  test('configured credentials are not rendered again; connected and expired services have recovery actions', () => {
    const html = render({ ...disconnected, configured: true, gmail: 'connected', calendar: 'expired' })
    expect(html).not.toContain('name="client_secret"')
    expect(html).toContain('Connected')
    expect(html).toContain('Expired')
    expect(html).toContain('Sign in again')
    expect((html.match(/>Sign out</g) ?? []).length).toBe(2)
    expect(html).toContain('Google may also revoke access for the other service')
    expect(html).toContain('Sign out of both Gmail and Google Calendar before changing the Desktop client')
    expect(html).toContain('<details class="google-setup">')
    expect(html).not.toMatch(/<details[^>]*open=""/)
  })

  test('client configuration can be changed only after both grants are signed out', () => {
    const signedOut = render({ ...disconnected, configured: true })
    expect(signedOut).toContain('Change Google client')
    expect(signedOut).toContain('name="client_id"')
    for (const service of ['gmail', 'calendar'] as const) {
      for (const state of ['connected', 'expired'] as const) {
        expect(render({ ...disconnected, configured: true, [service]: state })).not.toContain('name="client_id"')
      }
    }
    expect(render({ ...disconnected, configured: true, pending: 'gmail' })).not.toContain('name="client_id"')
  })

  test('pending sign-in and errors remain visible', () => {
    const html = render({ ...disconnected, configured: true, pending: 'gmail', error: 'Consent was denied' }, { busy: true })
    expect(html).toContain('Complete sign-in in your browser')
    expect(html).toContain('Consent was denied')
    expect(html).toContain('role="alert"')
    expect(html).toContain('disabled=""')
  })

  test('unavailable hosts do not render credential fields or enabled actions', () => {
    const html = render(null, { unavailable: 'Available only in local macOS Desktop' })
    expect(html).toContain('Available only in local macOS Desktop')
    expect(html).not.toContain('name="client_id"')
    expect(html).toContain('disabled=""')
  })

  test('a failed poll can be retried even when the last known state was pending', () => {
    const html = render({ ...disconnected, configured: true, pending: 'gmail' }, { error: 'Connection lost' })
    expect(html).toContain('Connection lost')
    expect(html).toContain('class="btn btn--ghost">Refresh Google connections</button>')
  })

  test('host eligibility fails closed for remote, unknown, offline and VS Code hosts', () => {
    expect(googleMcpAllowed({ storageScope: '', connection: 'online' }, true, false)).toBe(true)
    expect(googleMcpAllowed({ storageScope: 'ssh:host', connection: 'online' }, true, false)).toBe(false)
    expect(googleMcpAllowed({ connection: 'online' }, true, false)).toBe(false)
    expect(googleMcpAllowed({ storageScope: '', connection: 'online' }, true, true)).toBe(false)
    expect(googleMcpAllowed({ storageScope: '', connection: 'online' }, false, false)).toBe(false)
    expect(googleMcpAllowed({ storageScope: '', connection: 'offline' }, true, false)).toBe(false)
  })

  test('validates successful and failed wire responses', () => {
    expect(parseGoogleMcpStatus(disconnected)).toEqual(disconnected)
    expect(() => parseGoogleMcpStatus({ ok: false, error: 'Update the daemon' })).toThrow('Update the daemon')
    for (const bad of [null, {}, { ...disconnected, gmail: 'unknown' }, { ...disconnected, pending: 'other' }, { ...disconnected, configured: 'true' }]) {
      expect(() => parseGoogleMcpStatus(bad)).toThrow('Invalid Google connection response')
    }
  })

  test('sign-in polls status until pending clears and surfaces the final error', async () => {
    const calls: unknown[] = [], updates: GoogleMcpStatus[] = []
    const responses = [{ ...disconnected, configured: true, pending: 'gmail' }, { ...disconnected, configured: true, pending: 'gmail' }, { ...disconnected, configured: true, error: 'Consent denied' }]
    await runGoogleMcpAction(async params => { calls.push(params); return responses.shift() }, { action: 'signin', service: 'gmail' }, new AbortController().signal, status => updates.push(status), async () => {})
    expect(calls).toEqual([{ action: 'signin', service: 'gmail' }, { action: 'status' }, { action: 'status' }])
    expect(updates.at(-1)?.error).toBe('Consent denied')
  })

  test('unmount cancellation stops polling and late responses cannot update the view', async () => {
    const controller = new AbortController(), updates: GoogleMcpStatus[] = []
    let calls = 0
    await runGoogleMcpAction(async () => { calls++; controller.abort(); return disconnected }, { action: 'status' }, controller.signal, status => updates.push(status))
    expect(calls).toBe(1)
    expect(updates).toEqual([])
  })

  test('transport and daemon failures propagate instead of reporting success', async () => {
    await expect(runGoogleMcpAction(async () => ({ ok: false, error: 'Unavailable' }), { action: 'status' }, new AbortController().signal, noop)).rejects.toThrow('Unavailable')
  })
})
