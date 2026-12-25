// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'
import { expect, test } from 'bun:test'

import { createBridge } from '../src/desktop/bridgeApi.js'
import { MAC_PERMISSION_SETTINGS_URLS, asMacPermissionsState, macPermissionNoticeNeeded, type MacPermissionsResult, type MacPermissionsState } from '../src/desktop/macPermissionsShared.js'
import { FOCUS_RECHECK_MS, createMacPermissions, macPermissionsChannels, readPermissionsDismissed, registerMacPermissionsIpc, writePermissionsDismissed, type MacPermissionsPort, type MediaAccessAnswer } from '../src/desktop/main/macPermissions.js'
import { parseDriverGrants } from '../src/runtime/cuaDriverInstall.js'
import { withTempDir } from './support/tempWorkspace.js'

interface FakePort extends MacPermissionsPort {
  /** CuaDriver's own grants; `screen` below is this app's. */
  trusted: boolean; driverScreen: boolean; driverMissing: boolean; driverReads: number; screen: MediaAccessAnswer; microphone: MediaAccessAnswer; dismissed: boolean
  clock: number; readonly opened: string[]; readonly prompts: string[]; relaunched: number; screenRequestFails: boolean
}

function fakePort(patch: Partial<Pick<FakePort, 'trusted' | 'driverScreen' | 'screen' | 'microphone' | 'dismissed' | 'platform'>> = {}): FakePort {
  const port: FakePort = {
    platform: patch.platform ?? 'darwin', appLabel: 'Xerxes Agents', trusted: patch.trusted ?? true,
    driverScreen: patch.driverScreen ?? true, driverMissing: false, driverReads: 0,
    screen: patch.screen ?? 'granted', microphone: patch.microphone ?? 'granted', dismissed: patch.dismissed ?? false,
    clock: 1_000_000, opened: [], prompts: [], relaunched: 0, screenRequestFails: false,
    readDriverGrants: async () => { port.driverReads += 1; return port.driverMissing ? 'missing' : { accessibility: port.trusted, screen: port.driverScreen } },
    openDriverSetup: async () => { port.prompts.push('setup') },
    getMediaAccessStatus: media => (media === 'screen' ? port.screen : port.microphone),
    askForMicrophone: async () => { port.prompts.push('microphone'); port.microphone = 'granted'; return true },
    requestScreenCapture: async () => { port.prompts.push('screen'); if (port.screenRequestFails) throw new Error('capturer refused'); port.screen = 'denied' },
    openExternal: async url => { port.opened.push(url) }, relaunch: () => { port.relaunched += 1 },
    readDismissed: () => port.dismissed, writeDismissed: v => { port.dismissed = v }, now: () => port.clock,
  }
  return port
}

const statusOf = (state: MacPermissionsState, id: string) => state.items.find(i => i.id === id)

test('the startup check never starts CuaDriver and never claims its permissions are off', () => {
  const port = fakePort({ trusted: false, driverScreen: false }), state = createMacPermissions(port).check()
  expect(port.driverReads).toBe(0); expect(state.notice).toBe(false)
  for (const id of ['accessibility', 'screen']) expect(statusOf(state, id)?.status).toBe('unknown')
})

test('only a complete CuaDriver answer counts', () => {
  expect(parseDriverGrants('{"accessibility":true,"screen_recording":true,"screen_recording_capturable":null}')).toEqual({ accessibility: true, screen: true })
  expect(parseDriverGrants('{"accessibility":true,"screen_recording":true,"screen_recording_capturable":false}')).toEqual({ accessibility: true, screen: false })
  for (const bad of ['', 'not json', '{"status":"unknown"}', '{"accessibility":true}', '[]']) expect(parseDriverGrants(bad)).toBe('unknown')
})

test('CuaDriver and Electron answers map onto one status each, and a check never prompts', async () => {
  const port = fakePort({ trusted: false, driverScreen: false, screen: 'not-determined', microphone: 'restricted' }), permissions = createMacPermissions(port), state = await permissions.refresh()
  expect(state.platform).toBe('darwin')
  expect(statusOf(state, 'accessibility')?.status).toBe('denied')
  expect(statusOf(state, 'screen')?.status).toBe('denied')
  expect(statusOf(state, 'app_screen')?.status).toBe('not_determined')
  expect(statusOf(state, 'microphone')?.status).toBe('denied')
  expect(port.prompts).toEqual([]); expect(port.opened).toEqual([])
  port.trusted = true; port.driverScreen = true; port.screen = 'granted'; port.microphone = 'unknown'
  const later = await permissions.refresh()
  expect(statusOf(later, 'accessibility')?.status).toBe('granted')
  expect(statusOf(later, 'screen')?.status).toBe('granted')
  expect(statusOf(later, 'app_screen')?.status).toBe('granted')
  expect(statusOf(later, 'microphone')?.status).toBe('unknown')
  port.screen = 'denied'
  const own = permissions.check()
  expect(statusOf(own, 'app_screen')?.status).toBe('denied'); expect(statusOf(own, 'screen')?.status).toBe('granted')
})

test('automation, app management and full disk are unknown with a reason, never probed', () => {
  const state = createMacPermissions(fakePort()).check()
  for (const id of ['automation', 'app_management', 'full_disk']) {
    const item = statusOf(state, id)!
    expect(item.status).toBe('unknown'); expect(item.can_request).toBe(false); expect(item.detail).toBeString(); expect(item.detail!.length).toBeGreaterThan(20)
  }
  expect(statusOf(state, 'automation')?.detail).toContain('without asking another app')
  expect(statusOf(state, 'full_disk')?.detail).toContain('protected file')
  for (const item of state.items) expect(item.settings_url).toBe(MAC_PERMISSION_SETTINGS_URLS[item.id])
  expect(MAC_PERMISSION_SETTINGS_URLS.app_management).toBe('x-apple.systempreferences:com.apple.preference.security?Privacy_AppBundles')
})

test('a throwing read reports unknown instead of failing the whole check', async () => {
  const port = fakePort(); port.getMediaAccessStatus = () => { throw new Error('boom') }
  const permissions = createMacPermissions(port), state = await permissions.refresh()
  expect(statusOf(state, 'app_screen')?.status).toBe('unknown')
  expect(statusOf(state, 'accessibility')?.status).toBe('granted')
  port.readDriverGrants = async () => { throw new Error('boom') }
  expect(statusOf(await permissions.refresh(), 'accessibility')?.status).toBe('unknown')
})

test('off macOS every item is not_applicable, nothing is requestable, and actions are refused', async () => {
  const port = fakePort({ platform: 'linux', trusted: false, screen: 'denied' }), permissions = createMacPermissions(port), state = await permissions.refresh()
  expect(state.platform).toBe('other'); expect(state.notice).toBe(false); expect(port.driverReads).toBe(0)
  expect(state.items.every(i => i.status === 'not_applicable' && !i.can_request)).toBe(true)
  expect(await permissions.handle('open', { id: 'screen' })).toMatchObject({ ok: false, code: 'unsupported' })
  expect(port.opened).toEqual([])
})

test('the notice shows when CuaDriver lacks Accessibility or Screen Recording, hides when granted or dismissed', async () => {
  const port = fakePort({ trusted: false }), permissions = createMacPermissions(port)
  expect((await permissions.refresh()).notice).toBe(true)
  port.trusted = true; port.driverScreen = false; expect((await permissions.refresh()).notice).toBe(true)
  port.driverScreen = true; port.screen = 'denied'; port.microphone = 'denied'; expect((await permissions.refresh()).notice).toBe(false)
  port.trusted = false; await permissions.refresh()
  expect(await permissions.handle('dismiss', {})).toMatchObject({ ok: true, state: { dismissed: true, notice: false } })
  expect(port.dismissed).toBe(true)
  expect(await permissions.handle('remind', {})).toMatchObject({ ok: true, state: { dismissed: false, notice: true } })
  expect(macPermissionNoticeNeeded([{ id: 'screen', label: 'Screen Recording', status: 'unknown', required_for: 'x', settings_url: MAC_PERMISSION_SETTINGS_URLS.screen, can_request: false, detail: null }], false)).toBe(false)
})

test('focus re-checks are throttled, ask CuaDriver only until it is ready, and announce only real changes', async () => {
  const port = fakePort({ trusted: false }), permissions = createMacPermissions(port), heard: MacPermissionsState[] = []
  permissions.onChange(s => heard.push(s))
  await permissions.refresh(); expect(heard).toHaveLength(1)
  port.trusted = true; port.clock += 1_000
  expect(permissions.recheckOnFocus()).toBeNull(); expect(heard).toHaveLength(1)
  port.clock += FOCUS_RECHECK_MS
  expect(permissions.recheckOnFocus()).not.toBeNull()
  expect((await permissions.refresh()).notice).toBe(false); expect(heard).toHaveLength(2); expect(port.driverReads).toBe(2)
  port.clock += FOCUS_RECHECK_MS
  expect(permissions.recheckOnFocus()).not.toBeNull(); expect(heard).toHaveLength(2); expect(port.driverReads).toBe(2)
})

test('opening a granted driver pane rechecks for revocation on return, even inside the usual focus throttle', async () => {
  const port = fakePort(), permissions = createMacPermissions(port)
  await permissions.refresh(); await permissions.handle('open', { id: 'screen' })
  port.driverScreen = false; permissions.recheckOnFocus()
  await Bun.sleep(1)
  expect(statusOf(permissions.current(), 'screen')).toMatchObject({ status: 'denied', can_request: true })
  expect(port.driverReads).toBe(2)
})

test('open reaches only the allowlisted pane; unknown ids, extra keys and unknown actions are refused', async () => {
  const port = fakePort(), permissions = createMacPermissions(port)
  expect(await permissions.handle('open', { id: 'screen' })).toMatchObject({ ok: true, opened_settings: true })
  expect(port.opened).toEqual([MAC_PERMISSION_SETTINGS_URLS.screen])
  for (const [act, payload, code] of [['open', { id: 'camera' }, 'unknown_permission'], ['open', { id: 'screen', url: 'https://evil.example' }, 'invalid_request'], ['open', { url: 'x-apple.systempreferences:anything' }, 'invalid_request'], ['open', 'screen', 'invalid_request'], ['erase', {}, 'unknown_action']] as const) {
    expect(await permissions.handle(act, payload)).toMatchObject({ ok: false, code })
  }
  expect(port.opened).toEqual([MAC_PERMISSION_SETTINGS_URLS.screen])
})

test('request opens the setup window or a macOS prompt, and falls back to the pane once answered', async () => {
  const port = fakePort({ trusted: false, driverScreen: false, screen: 'not-determined', microphone: 'not-determined' }), permissions = createMacPermissions(port), first = await permissions.refresh()
  for (const id of ['accessibility', 'screen', 'app_screen', 'microphone']) expect(statusOf(first, id)?.can_request).toBe(true)
  for (const id of ['accessibility', 'microphone', 'app_screen']) await permissions.handle('request', { id })
  expect(port.prompts).toEqual(['setup', 'microphone', 'screen']); expect(port.opened).toEqual([])
  expect(await permissions.handle('request', { id: 'app_screen' })).toMatchObject({ ok: true, opened_settings: true })
  expect(port.opened).toEqual([MAC_PERMISSION_SETTINGS_URLS.app_screen])
  port.trusted = true; port.driverScreen = true
  expect(await permissions.handle('request', { id: 'screen' })).toMatchObject({ ok: true })
  expect(port.prompts).toEqual(['setup', 'microphone', 'screen'])
  port.driverMissing = true
  const missing = await permissions.handle('request', { id: 'screen' })
  expect(!missing.ok && missing.message).toContain('not installed yet'); expect(port.prompts).toHaveLength(3)
  for (const id of ['automation', 'full_disk']) expect(await permissions.handle('request', { id })).toMatchObject({ ok: false, code: 'unsupported' })
})

test('a failed screen request opens the pane instead', async () => {
  const port = fakePort({ screen: 'not-determined' }); port.screenRequestFails = true
  expect(await createMacPermissions(port).handle('request', { id: 'app_screen' })).toMatchObject({ ok: true, opened_settings: true })
  expect(port.opened).toEqual([MAC_PERMISSION_SETTINGS_URLS.screen])
})

test('relaunch happens only when the action is called', async () => {
  const port = fakePort({ screen: 'denied' }), permissions = createMacPermissions(port)
  permissions.check(); permissions.recheckOnFocus(); expect(port.relaunched).toBe(0)
  expect(await permissions.handle('relaunch', {})).toMatchObject({ ok: true }); expect(port.relaunched).toBe(1)
})

test('IPC: one channel per action, failures come back as { ok: false }', async () => {
  const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>(), port = fakePort()
  port.openExternal = async () => { throw new Error('LaunchServices said no') }
  registerMacPermissionsIpc({ handle: (ch, l) => { handlers.set(ch, l) } }, createMacPermissions(port))
  expect([...handlers.keys()].sort()).toEqual([...macPermissionsChannels()].sort())
  for (const ch of ['permissions:status', 'permissions:open', 'permissions:request']) expect([...handlers.keys()]).toContain(ch)
  expect((await handlers.get('permissions:status')!({}, undefined) as MacPermissionsResult).ok).toBe(true)
  const failed = await handlers.get('permissions:open')!({}, { id: 'screen' }) as MacPermissionsResult
  expect(failed).toMatchObject({ ok: false, code: 'failed' })
  expect(!failed.ok && failed.message).toContain('LaunchServices said no')
  expect(await handlers.get('permissions:open')!({}, { id: 'nope' })).toMatchObject({ ok: false, code: 'unknown_permission' })
})

test('bridge: unknown actions never reach the host, pushed states are validated', async () => {
  const invoked: Array<[string, unknown[]]> = [], listeners = new Map<string, (value: unknown) => void>()
  const bridge = createBridge({ invoke: async (ch, ...args) => { invoked.push([ch, args]); return { ok: true } }, on: (ch, l) => { listeners.set(ch, l); return () => listeners.delete(ch) }, setZoomFactor: () => {} })
  await expect(bridge.macPermissions('shell', {})).rejects.toThrow('Unknown permissions action')
  await expect(bridge.macPermissions('open', 'screen')).rejects.toThrow()
  await bridge.macPermissions('open', { id: 'screen' })
  expect(invoked).toEqual([['permissions:open', [{ id: 'screen' }]]])
  const seen: MacPermissionsState[] = []
  bridge.onMacPermissions((s: MacPermissionsState) => seen.push(s))
  const push = listeners.get('permissions:state')!, good = createMacPermissions(fakePort({ trusted: false })).check()
  push(good)
  push({ ...good, items: good.items.map(i => i.id === 'screen' ? { ...i, settings_url: 'https://evil.example' } : i) })
  push('garbage')
  expect(seen).toHaveLength(1)
  expect(asMacPermissionsState(JSON.parse(JSON.stringify(good)))).toEqual(good)
})

test('turning off the startup setup persists in its own settings file and survives a bad file', () => withTempDir(async directory => {
  const file = join(directory, 'desktop-permissions.json')
  expect(readPermissionsDismissed(file)).toBe(false)
  writePermissionsDismissed(file, true); expect(readPermissionsDismissed(file)).toBe(true)
  writePermissionsDismissed(file, false); expect(readPermissionsDismissed(file)).toBe(false)
  await Bun.write(file, '{not json'); expect(readPermissionsDismissed(file)).toBe(false)
}, 'xerxes-macperm-'))
