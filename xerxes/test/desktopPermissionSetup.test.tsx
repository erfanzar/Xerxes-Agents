// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { createMacPermissions } from '../src/desktop/main/macPermissions.js'
import { createPermissionSetup, SETUP_WATCH_MS } from '../src/desktop/main/permissionSetup.js'
import { asSetupState, isSetupAction, type SetupState } from '../src/desktop/permissionSetup.js'
import { PermissionSetupView } from '../src/desktop/renderer/permissionSetupView.js'
import { autoSetupCuaDriver, checkedCuaDriverPath, DEFAULT_CUA_DRIVER } from '../src/runtime/cuaDriverConfig.js'
import { askDesktopForSetup, openPermissionSetupInbox, permissionSetupInbox } from '../src/runtime/permissionSetupInbox.js'
import { withTempDir } from './support/tempWorkspace.js'

function fixture(options: { readonly dismissed?: boolean; readonly start?: (signal: AbortSignal) => Promise<void>; readonly show?: (canPresent: () => boolean) => Promise<void>; readonly pane?: () => Promise<void> } = {}) {
  const grants = { accessibility: false, screen: false }, log: string[] = [], sent: SetupState[] = []
  const f = { clock: 0, failStart: false, unreadable: false, grants, log, sent, timer: undefined as (() => void) | undefined }
  const permissions = createMacPermissions({
    platform: 'darwin', appLabel: 'Xerxes Agents', openDriverSetup: async () => {},
    readDriverGrants: async () => f.unreadable ? 'unknown' : { ...grants },
    getMediaAccessStatus: () => 'granted', askForMicrophone: async () => true, requestScreenCapture: async () => {},
    openExternal: async () => {}, relaunch: () => {}, readDismissed: () => options.dismissed ?? false, writeDismissed: () => {}, now: () => f.clock,
  })
  const setup = createPermissionSetup({
    permissions,
    startDriver: async signal => { if (f.failStart) throw new Error('driver is missing'); log.push('driver'); await options.start?.(signal) },
    openPane: async id => { log.push(`pane:${id}`); await options.pane?.() },
    show: (focus, canPresent) => { log.push(focus ? 'show:focus' : 'show'); return options.show?.(canPresent) }, hide: () => { log.push('hide') }, send: state => { sent.push(state) },
    schedule: run => { f.timer = run; return () => { if (f.timer === run) f.timer = undefined } }, now: () => f.clock,
  })
  /** Fire the pending check and let it finish. */
  const poll = async (): Promise<void> => { const run = f.timer; f.timer = undefined; run?.(); await Bun.sleep(1) }
  return Object.assign(f, { setup, poll })
}

test('the window opens without touching macOS, then follows both switches to the end', async () => {
  const f = fixture()
  await f.setup.request('startup')
  expect(f.log).toEqual(['show'])
  expect(await f.setup.run('state')).toEqual({ accessibility: false, screen: false, waiting: false })
  expect((await f.setup.run('start')).waiting).toBe(true)
  expect(f.log).toEqual(['show', 'driver', 'pane:accessibility'])
  await f.poll(); expect(f.log).toHaveLength(3)
  f.grants.accessibility = true; await f.poll()
  expect(f.log.at(-1)).toBe('pane:screen'); expect(f.sent.at(-1)).toMatchObject({ accessibility: true, screen: false })
  f.unreadable = true; await f.poll()
  expect(await f.setup.run('state')).toMatchObject({ accessibility: true }) // a missed answer never unticks a step
  f.unreadable = false; f.grants.screen = true; await f.poll()
  expect(f.sent.at(-1)).toMatchObject({ accessibility: true, screen: true }); expect(f.timer).toBeUndefined()
  expect(f.log.filter(entry => entry.startsWith('pane'))).toEqual(['pane:accessibility', 'pane:screen'])
})

test('startup offers setup once and respects the saved choice; an agent or the user can still open it', async () => {
  const f = fixture()
  await f.setup.request('startup'); await f.setup.run('close')
  expect(f.log).toEqual(['show', 'hide']); expect(f.timer).toBeUndefined()
  await f.setup.request('startup'); expect(f.log).toHaveLength(2)
  await f.setup.request('use'); expect(f.log.at(-1)).toBe('show')
  const off = fixture({ dismissed: true })
  await off.setup.request('startup'); expect(off.log).toEqual([])
  await off.setup.request('user'); expect(off.log).toEqual(['show:focus'])
})

test('nothing opens when both switches are already on', async () => {
  const f = fixture(); f.grants.accessibility = true; f.grants.screen = true
  await f.setup.request('startup'); await f.setup.request('use')
  expect(f.log).toEqual([])
})

test('a failed start is shown and can be retried; checking stops after a while', async () => {
  const f = fixture(); f.failStart = true
  await f.setup.request('use')
  expect(await f.setup.run('start')).toMatchObject({ waiting: false, problem: 'Could not open System Settings: driver is missing' })
  f.failStart = false
  expect((await f.setup.run('start')).problem).toBeUndefined()
  f.clock += SETUP_WATCH_MS; await f.poll()
  expect(f.timer).toBeUndefined()
})

test('closing while starting cancels pending pane navigation even if the sheet reopens', async () => {
  const start = Promise.withResolvers<void>(), f = fixture({ start: () => start.promise })
  await f.setup.request('use')
  const first = f.setup.run('start'), duplicate = f.setup.run('start')
  await f.setup.run('close'); await f.setup.request('user')
  start.resolve(); await Promise.all([first, duplicate])
  expect(f.log).toEqual(['show', 'driver', 'hide', 'show:focus'])
  expect((await f.setup.run('state')).waiting).toBe(false)
  f.setup.dispose()
})

test('an in-flight startup refresh cannot resurrect a disposed window', async () => {
  const f = fixture(), request = f.setup.request('startup')
  f.setup.dispose(); await request
  expect(f.log).toEqual(['hide']); expect(f.timer).toBeUndefined()
})

test('a withdrawn runtime request cannot open a sheet after refresh', async () => {
  const f = fixture()
  let live = true
  const pending = f.setup.request('use', () => live)
  live = false; await pending
  expect(f.log).toEqual([]); expect(f.timer).toBeUndefined()
  f.setup.dispose()
})

test.each([false, true])('a request withdrawn while loading only presents for another live caller: %s', async another => {
  const loading = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
  let live = true, shown = false
  const f = fixture({ show: async canPresent => {
    loading.resolve(); await finish.promise
    if (canPresent()) shown = true
  } })
  const first = f.setup.request('use', () => live)
  await loading.promise
  const second = another ? f.setup.request('user') : undefined
  live = false; finish.resolve()
  await Promise.all([first, second])
  expect(shown).toBe(another)
  expect(Boolean(f.timer)).toBe(another)
  if (!another) {
    expect(f.log.at(-1)).toBe('hide')
    await f.setup.request('startup'); expect(shown).toBe(true)
  }
  f.setup.dispose()
})

test.each(['close', 'timeout', 'complete', 'pane error'] as const)('grant helper is cancelled on %s and a retry gets a fresh signal', async reason => {
  const signals: AbortSignal[] = []
  const f = fixture({ start: async signal => { signals.push(signal) }, pane: async () => {
    if (reason === 'pane error' && signals.length === 1) throw new Error('pane failed')
  } })
  await f.setup.request('use'); await f.setup.run('start')
  if (reason === 'close') { await f.setup.run('close'); await f.setup.request('user') }
  if (reason === 'timeout') { f.clock += SETUP_WATCH_MS; await f.poll() }
  if (reason === 'complete') { f.grants.accessibility = true; f.grants.screen = true; await f.poll() }
  expect(signals[0]?.aborted).toBe(true)
  if (reason !== 'complete') {
    expect((await f.setup.run('start')).waiting).toBe(true)
    expect(signals[1]?.aborted).toBe(false)
  }
  f.setup.dispose()
  expect(signals.every(s => s.aborted)).toBe(true)
})

test('a failed window load is reported, not counted as an offer, and can be retried', async () => {
  let attempts = 0
  const f = fixture({ show: async () => { if (++attempts === 1) throw new Error('load failed') } })
  await expect(f.setup.request('startup')).rejects.toThrow('load failed')
  expect(f.timer).toBeUndefined()
  await f.setup.request('startup'); expect(attempts).toBe(2)
  f.setup.dispose()
})

test('a fresh unknown status is not reported as Off or inherited from a previously complete setup', async () => {
  const f = fixture(); f.grants.accessibility = true; f.grants.screen = true
  await f.setup.request('use')
  f.unreadable = true; await f.setup.request('use')
  expect(f.log).toEqual(['show'])
  const state = await f.setup.run('state')
  const html = renderToStaticMarkup(createElement(PermissionSetupView, { state, busy: false, onAction: () => {} }))
  expect(html).toContain('Re-check'); expect(html).not.toContain('All set'); expect(html).not.toContain('>Off<')
  f.unreadable = false; f.grants.screen = false; await f.setup.run('start')
  expect(f.log).toEqual(['show']); expect(await f.setup.run('state')).toMatchObject({ accessibility: true, screen: false })
  await f.setup.run('start'); expect(f.log.at(-1)).toBe('pane:screen')
})

test('when polling expires the sheet explains how to resume instead of silently waiting', async () => {
  const f = fixture(); await f.setup.request('use'); await f.setup.run('start')
  f.clock += SETUP_WATCH_MS; await f.poll()
  expect(await f.setup.run('state')).toMatchObject({ waiting: false, problem: expect.stringMatching(/check/i) })
  expect(f.sent.at(-1)?.waiting).toBe(false); expect(f.timer).toBeUndefined()
})

test('the window accepts only its own actions and well-formed states', () => {
  expect(isSetupAction('start')).toBe(true)
  for (const bad of ['open', '', undefined, { action: 'start' }]) expect(isSetupAction(bad)).toBe(false)
  expect(asSetupState({ accessibility: true, screen: false, waiting: true, extra: 1 })).toEqual({ accessibility: true, screen: false, waiting: true })
  for (const bad of [null, {}, { accessibility: 1, screen: false, waiting: false }, { accessibility: true, screen: true, waiting: false, problem: 'x'.repeat(301) }]) expect(asSetupState(bad)).toBeUndefined()
})

test('each state shows one next step', () => {
  const view = (state: Partial<SetupState> = {}) => renderToStaticMarkup(createElement(PermissionSetupView, { state: { accessibility: false, screen: false, waiting: false, ...state }, busy: false, onAction: () => {} }))
  const first = view()
  expect(first).toContain('>Open System Settings<'); expect(first).toContain('Not now'); expect(first).not.toContain('turn on</p>')
  expect(view({ waiting: true })).toContain('In <b>Accessibility</b>, turn on')
  const second = view({ accessibility: true, waiting: true })
  expect(second).toContain('In <b>Screen &amp; System Audio Recording</b>, turn on'); expect(second.match(/aria-current="step"/g)).toHaveLength(1)
  const done = view({ accessibility: true, screen: true, waiting: true })
  expect(done).toContain('All set'); expect(done).toContain('Superagent › Controls › Safety'); expect(done).toContain('>Done<'); expect(done).not.toContain('Open System Settings')
  expect(view({ problem: 'driver is missing' })).toContain('role="alert"')
  expect(view({ screen: true })).not.toContain('Turn on two switches')
  expect(first).toContain('Screen control'); expect(first).toContain('Cua Driver')
  expect(first).not.toContain('only do this once')
})

test('Desktop and daemon skip automatic setup for fully local mode, overrides and disabled computer use', () => {
  expect(autoSetupCuaDriver({}, {})).toBe(true)
  expect(autoSetupCuaDriver({ local_only: true }, {})).toBe(false)
  expect(autoSetupCuaDriver({}, { XERXES_LOCAL_ONLY: ' YES ' })).toBe(false)
  expect(autoSetupCuaDriver({ local_only: true }, { XERXES_LOCAL_ONLY: 'off' })).toBe(true)
  expect(autoSetupCuaDriver({ computer_use_enabled: false }, {})).toBe(false)
  expect(autoSetupCuaDriver({}, { XERXES_COMPUTER_USE: ' NO ' })).toBe(false)
  expect(autoSetupCuaDriver({ computer_use_cua_driver: '/configured' }, {})).toBe(false)
  expect(autoSetupCuaDriver({}, { XERXES_CUA_DRIVER: '' })).toBe(false)
})

test('Desktop checks the selected driver before probing or starting the managed app', async () => {
  const checks: string[][] = []
  const verify = async (args: string[]) => { checks.push(args); throw new Error('wrong publisher') }
  await expect(checkedCuaDriverPath({}, {}, verify)).rejects.toThrow('wrong publisher')
  expect(checks[0]?.join(' ')).toContain('YCK386LBJ7')
  const config = { computer_use_cua_driver: '/configured' }
  expect(await checkedCuaDriverPath(config, {}, verify)).toBe('/configured')
  expect(await checkedCuaDriverPath(config, { XERXES_CUA_DRIVER: '/override' }, verify)).toBe('/override')
  await expect(checkedCuaDriverPath(config, { XERXES_CUA_DRIVER: DEFAULT_CUA_DRIVER }, verify)).rejects.toThrow('wrong publisher')
  await expect(checkedCuaDriverPath({}, { XERXES_CUA_DRIVER: './driver' }, verify)).rejects.toThrow('absolute')
  expect(checks).toHaveLength(2)
})

test('a handoff cannot report success before presentation or address a different executable', () => withTempDir(async home => {
  const inbox = permissionSetupInbox(home), presenting = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
  const close = openPermissionSetupInbox(inbox, async () => { presenting.resolve(); await finish.promise })
  try {
    expect(await askDesktopForSetup(permissionSetupInbox(home, '/custom'), 'use', 100)).toBe(false)
    const abort = new AbortController()
    const answer = askDesktopForSetup(inbox, 'use', 500, abort.signal)
    await presenting.promise; abort.abort()
    await expect(answer).rejects.toThrow(/abort/i)
    expect(await readdir(inbox)).toEqual([])
  } finally { finish.resolve(); close() }
}))

test('revocation withdraws an on-demand request while Desktop is still checking the grants', () => withTempDir(async home => {
  const inbox = permissionSetupInbox(home), claimed = Promise.withResolvers<() => boolean>(), finish = Promise.withResolvers<void>()
  const close = openPermissionSetupInbox(inbox, async (_reason, current) => { claimed.resolve(current); await finish.promise })
  let live = true
  try {
    const answer = askDesktopForSetup(inbox, 'use', 1_000, undefined, () => { if (!live) throw new Error('consent revoked') })
    const current = await claimed.promise
    expect(current()).toBe(true)
    live = false
    await expect(answer).rejects.toThrow('consent revoked')
    expect(current()).toBe(false); expect(await readdir(inbox)).toEqual([])
  } finally { finish.resolve(); close() }
}))

test('concurrent startup and on-demand setup cannot overwrite each other or erase unrelated files', () => withTempDir(async home => {
  const inbox = permissionSetupInbox(home), heard: string[] = []
  await mkdir(inbox); await writeFile(`${inbox}/keep`, 'unrelated')
  const close = openPermissionSetupInbox(inbox, reason => { heard.push(reason) })
  try {
    expect(await Promise.all([askDesktopForSetup(inbox, 'startup'), askDesktopForSetup(inbox, 'use')])).toEqual([true, true])
    expect(heard.sort()).toEqual(['startup', 'use'])
  } finally { close() }
  expect(await readFile(`${inbox}/keep`, 'utf8')).toBe('unrelated')
}))

test('the runtime hands setup to a running Desktop app and takes it back otherwise', () => withTempDir(async home => {
  const inbox = permissionSetupInbox(home), heard: string[] = []
  expect(await askDesktopForSetup(inbox, 'use')).toBe(false)
  const close = openPermissionSetupInbox(inbox, reason => { heard.push(reason) })
  expect(await askDesktopForSetup(inbox, 'use')).toBe(true); expect(await askDesktopForSetup(inbox, 'startup')).toBe(true)
  expect(heard).toEqual(['use', 'startup'])
  close(); expect(existsSync(inbox)).toBe(false); expect(await askDesktopForSetup(inbox, 'use')).toBe(false)
  await mkdir(inbox) // left behind by a crash: nobody answers
  expect(await askDesktopForSetup(inbox, 'use', 120)).toBe(false); expect(await readdir(inbox)).toEqual([])
}))
