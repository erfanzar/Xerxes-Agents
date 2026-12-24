// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { ActionService, actionToWire, SupervisorDenied, type ActionRecord, type ActionTurnInfo } from '../src/hub/supervisor/actions.js'
import { createProductionRiskHost } from '../src/hub/supervisor/abilities/riskHost.js'
import { ComputerUseConsentStore, SuperagentComputerUseTarget, parseComputerUseStep, parseComputerUseTarget } from '../src/daemon/superagentComputerUse.js'
import { ComputerUseSession, type ComputerUsePort, type UIElement } from '../src/tools/computerUse/backend.js'
import { inputActivityStamp } from '../src/tools/computerUse/inputSafety.js'
import { CuaBackend } from '../src/tools/computerUse/cuaBackend.js'
import { MacOSComputerUseHost } from '../src/tools/computerUse/host.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld } from './hubSupervisorHarness.js'

const LIVE: ActionTurnInfo = { privateOwnerMessage: true, othersInContext: false }
/** The owner's own spoken message in their private thread: the runner marks it live and also attaches `voice`. */
const SPOKEN: ActionTurnInfo = { ...LIVE, voice: { signal: new AbortController().signal } }
/** A real 1x1 PNG, so the native session accepts the capture and the test proves XERXES drops valid pixels. */
const PNG_1PX = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=='
const dirs: string[] = []
afterEach(async () => { disposeAll(); for (const d of dirs.splice(0)) await rm(d, { recursive: true, force: true }) })

/** Fake native port: records calls, never touches the real screen. Captures always carry a PNG to prove it is dropped. */
function fakePort(state: { app: string; elements: UIElement[]; calls: string[]; onCapture?: () => void; onInput: () => void }): ComputerUsePort {
  const ok = (action: string) => { state.calls.push(action); state.onInput(); return { ok: true, action } }
  return {
    isAvailable: () => true,
    capture: req => { state.calls.push(`capture:${req.mode}:${req.app}`); state.onCapture?.(); return { app: state.app, mode: req.mode, width: 10, height: 10, elements: state.elements, pngB64: PNG_1PX, windowTitle: 'Doc' } },
    click: () => ok('click'), doubleClick: () => ok('double_click'), rightClick: () => ok('right_click'), middleClick: () => ok('middle_click'),
    drag: () => ok('drag'), scroll: () => ok('scroll'), type: () => ok('type'), key: () => ok('key'), setValue: () => ok('set_value'),
    wait: () => ok('wait'), listApps: () => ok('list_apps'), focusApp: () => ok('focus_app'),
    stop: () => { state.calls.push('stop') },
  }
}

const newNote: UIElement = { index: 1, role: 'AXButton', label: 'New Note', pid: 42, windowId: 7, bounds: [1, 2, 3, 4] }
const body: UIElement = { index: 2, role: 'AXTextArea', label: 'Body', pid: 42, windowId: 7, bounds: [2, 3, 4, 5] }
async function setup(opts: { enabled?: boolean; session?: false | ComputerUseSession; autonomous?: boolean; wrapSignal?: boolean; port?: ComputerUsePort } = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-cu-')); dirs.push(dir)
  const consent = new ComputerUseConsentStore(join(dir, 'superagent-computer-use.json'))
  if (opts.enabled !== false) consent.set(true)
  if (opts.autonomous === true) consent.setAutonomous(true)
  const screen = { app: 'Notes', onCapture: () => {}, onInput: () => {}, elements: [newNote, body], calls: [] as string[] }
  const counts = new Map([[10, 1]]), times = new Map<number, number>()
  const event = (type: number, age = 0) => { counts.set(type, (counts.get(type) ?? 0) + 1); times.set(type, performance.now() - age) }
  const session = new ComputerUseSession({ port: opts.port ?? fakePort(screen), inputActivity: () => inputActivityStamp((_source, type) => counts.get(type) ?? 0),
    lastHidEventAt: type => times.get(type) ?? NaN })
  const control = new AbortController()
  const target = new SuperagentComputerUseTarget({ consent, session: () => (opts.session === false ? undefined : opts.session ?? session), now: () => 1_000 })
  const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner)
  const host = createProductionRiskHost({ resolveWorkspaceRoot: () => undefined, computerUse: target })
  let isOwner = true
  const service = new ActionService({
    ...world, dispatchSignal: () => control.signal, execute: async () => { throw new Error('generic executor must not run') },
    access: (id, principal) => { world.threads.access(id, principal) }, risk: {
      ...host, isOwner: id => isOwner && id === owner.id,
      execute: (action, user, signal) => host.execute(action, user, opts.wrapSignal ? control.signal : signal),
    },
  })
  const propose = (details: Record<string, unknown>, app = 'Notes', turn: ActionTurnInfo | null = LIVE) => service.createIntent({
    threadId: thread.id, tool: 'risk.execute', requester: owner, reader: world.reader('owner', thread.id), ...(turn ? { turn } : {}),
    args: { workspace_id: 'w1', operation: 'computer.use', target: `computer:${app}`, details: JSON.stringify(details) },
  })
  const confirm = (id: string) => service.respond(world.identity.context('owner'), { confirmation_id: id, decision: 'confirm' })
  const local = { ...world.identity.context('owner'), principal: { ...owner, deviceId: 'local-daemon' }, origin: 'local', browserSessionId: 'local-daemon' }
  const localConfirm = (id: string) => service.respond(local, { confirmation_id: id, decision: 'confirm' })
  return { dir, consent, screen, target, world, propose, confirm, service, owner, thread, host, takeover: () => event(10), control, event, localConfirm, loseOwner: () => { isOwner = false } }
}

/** A record that claims it was auto-run, for checking that the hosts refuse it on their own. */
const autoRecord = (operation: string, target: string): ActionRecord => ({
  id: 'act-auto', threadId: 'private-owner', tool: 'risk.execute', workspaceId: 'w1',
  args: { workspace_id: 'w1', operation, target, expected_revision: 'rev', details: '{"action":"observe"}' },
  argsHash: 'hash', summary: 'auto', targets: [], requestedBy: 'owner', requestedByName: 'OWNER', idempotencyKey: 'key',
  state: 'confirming', createdAt: 0, expiresAt: 1, updatedAt: 0, auto: true,
})

describe('XERXES computer use (mocked native port)', () => {
  test.each(['missing name', 'bundle', 'helper', 'other app', 'no proof', 'wrong window', 'duplicate', 'renamed'] as const)('computer:Discord observe via Cua: %s', async variant => {
    const calls: string[] = []
    const discord = { name: variant === 'renamed' ? 'Discord Canary' : 'Discord', bundle_id: 'com.hnc.Discord', pid: 7, active: false }
    const window = { pid: 7, window_id: 91, bounds: { width: 900, height: 600 }, is_on_screen: true }
    const state: JsonObject = { elements: [{ role: 'AXButton', label: 'Inbox', element_index: 0 }] }
    if (variant !== 'no proof') Object.assign(state, { pid: 7, window_id: variant === 'wrong window' ? 99 : 91 })
    if (variant === 'bundle') state.app_name = discord.bundle_id
    if (variant === 'helper') state.app_name = 'Discord Helper'
    if (variant === 'other app') state.app_name = 'Mail'
    const port = new CuaBackend({ isAvailable: () => true, callTool(name, args) {
      calls.push(name)
      const structuredContent: JsonObject = name === 'check_permissions' ? { accessibility: true, screen_recording: true }
        : name === 'list_apps' ? { apps: [{ name: 'Mail', active: true, pid: 4 }, discord, ...(variant === 'duplicate' ? [{ ...discord, pid: 8 }] : [])] }
        : name === 'list_windows' ? { windows: [{ ...window, window_id: 90, is_on_screen: false }, window] } : state
      if (name === 'get_window_state') expect(args).toMatchObject({ pid: 7, window_id: 91, include_screenshot: false })
      return { content: [], structuredContent }
    } })
    const s = await setup({ port, autonomous: true })
    const done = await s.propose({ action: 'observe' }, 'Discord')
    const success = variant === 'missing name' || variant === 'bundle'
    expect(done.state, done.errorMessage).toBe(success ? 'accepted' : 'rejected')
    expect(JSON.stringify(done.outcome).includes('Inbox')).toBe(success)
    if (!success) expect(done.errorMessage).toContain('Discord')
    if (variant === 'duplicate' || variant === 'renamed') expect(calls).not.toContain('get_window_state')
    expect(calls.every(name => ['check_permissions', 'list_apps', 'list_windows', 'get_window_state'].includes(name))).toBe(true)
  })

  test.each(['observe', 'between axes', 'after dispatch', 'unchanged'] as const)('Superagent checks the production driver boundary: %s', async variant => {
    const calls: string[] = []
    let revoke: () => void
    const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => 'stable', createDriver: () => ({
      isAvailable: () => true,
      async callTool(name, args) {
        calls.push(name === 'scroll' ? `scroll:${args.direction}` : name)
        if (name === 'list_apps' && variant === 'observe') revoke()
        if (name === 'scroll' && variant !== 'unchanged') revoke()
        const structuredContent: JsonObject = name === 'check_permissions' ? { accessibility: true, screen_recording: true }
          : name === 'list_apps' ? { apps: [{ name: 'Notes', pid: 7, active: true }] }
          : name === 'list_windows' ? { windows: [{ pid: 7, window_id: 91, bounds: { width: 900, height: 600 }, is_on_screen: true }] }
          : name === 'get_window_state' ? { app_name: 'Notes', window_title: 'Doc', pid: 7, window_id: 91, elements: [
            { role: 'AXScrollArea', element_index: 0, element_token: 'snapshot:0', frame: { x: 1, y: 1, w: 200, h: 400 } },
          ] } : { success: true, effect: 'confirmed' }
        return { content: [], structuredContent }
      },
    }) })
    try {
      const session = host.toolOptions({}, {})?.session
      if (!session) throw new Error('Missing native session')
      const s = await setup({ session, autonomous: true })
      revoke = () => { s.consent.set(false); s.consent.set(true) }
      const observed = await s.propose({ action: 'observe' })
      if (variant === 'observe') {
        expect(observed.state).toBe('rejected')
        expect(calls).toEqual(['check_permissions', 'list_apps'])
        return
      }
      expect(observed.state, observed.errorMessage).toBe('accepted')
      calls.length = 0
      const result = await s.propose({ action: 'scroll', element: 1, dy: 10, dx: variant === 'between axes' ? 10 : 0 })
      const before = ['list_apps', 'list_windows', 'get_window_state', 'scroll:down']
      expect(calls).toEqual(variant === 'unchanged' ? [...before, 'list_apps', 'list_windows', 'get_window_state'] : before)
      expect(result.state).toBe(variant === 'unchanged' ? 'accepted' : 'unknown')
      if (variant === 'after dispatch') expect(result.outcome).toMatchObject({ result: { dispatch: 'acknowledged', outcome: 'unknown', ok: false } })
    } finally { await host.dispose() }
  })

  test('a wrong app from a modular port gives a safe recovery message, not its contents', async () => {
    const s = await setup()
    s.screen.app = 'Mail'
    const done = await s.confirm((await s.propose({ action: 'observe' }, 'Discord')).id)
    expect(done.state).toBe('rejected')
    expect(done.errorMessage).toMatch(/Discord.*Mail.*again/)
    expect(JSON.stringify(done.outcome)).not.toContain('New Note')
  })

  test('off by default: no card while the owner switch is off, and the consent file is owner-only', async () => {
    const s = await setup({ enabled: false })
    await expect(s.propose({ action: 'observe' })).rejects.toThrow(/Screen control for XERXES is off.*Superagent.*Controls.*Safety/)
    expect(s.consent.read()).toEqual({ enabled: false, autonomous: false, epoch: 0, updatedAt: 0 })
    s.consent.set(true)
    expect(((await stat(join(s.dir, 'superagent-computer-use.json'))).mode & 0o777).toString(8)).toBe('600')
    expect(s.screen.calls).toEqual([])
  })

  test('observe needs a fresh Confirm and returns accessibility text only, never pixels', async () => {
    const s = await setup()
    const card = await s.propose({ action: 'observe' })
    expect(card.state).toBe('pending')
    expect(s.screen.calls).toEqual([])
    const done = await s.confirm(card.id)
    expect(done.state).toBe('accepted')
    expect(s.screen.calls).toEqual(['capture:ax:Notes'])
    const text = JSON.stringify(done.outcome)
    expect(text).toContain('New Note')
    expect(text).toContain('untrusted')
    expect(text).not.toContain('iVBOR')
    expect(text).not.toContain(PNG_1PX.slice(20, 60))
    expect(text.toLowerCase()).not.toContain('png')
  })

  test('observe returns plain labels, never private AX values or protected field contents', async () => {
    const s = await setup()
    s.screen.elements = [newNote, { ...body, label: 'Body — value: private memo', attributes: { axLabel: 'Body', value: 'private memo' } },
      { ...body, index: 3, role: 'AXSecureTextField', label: 'private login' },
      { ...body, index: 4, label: 'Password — value: private passphrase' }]
    const result = await s.confirm((await s.propose({ action: 'observe' })).id)
    expect(result.state).toBe('accepted')
    const text = JSON.stringify(result.outcome)
    expect(text).toContain('Body'); expect(text).not.toMatch(/private|value:|Password/)
    await expect(s.propose({ action: 'type', element: 4, text: 'hello' })).rejects.toThrow()
  })

  test('input binds to the observed element and is refused when the element or frontmost app drifts', async () => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const click = await s.propose({ action: 'click', element: 1 })
    const dispatched = await s.confirm(click.id)
    expect(dispatched.state).toBe('unknown')
    expect(dispatched.outcome).toMatchObject({ result: { ok: false, dispatch: 'acknowledged', outcome: 'unknown' } })
    expect(actionToWire(dispatched)).toMatchObject({ state: 'failed' })
    expect((await s.confirm(click.id)).state).toBe('unknown')
    expect(s.screen.calls.slice(-3)).toEqual(['capture:ax:Notes', 'click', 'capture:ax:Notes'])
    // The observation is consumed by an input step: the next input needs a new observe.
    await expect(s.propose({ action: 'click', element: 1 })).rejects.toThrow('Observe Notes first')
    // Element drift between proposal and Confirm.
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const typeCard = await s.propose({ action: 'type', element: 2, text: 'hello' })
    s.screen.elements = [newNote, { ...body, role: 'AXButton', label: 'Delete All' }]
    const drift = await s.confirm(typeCard.id)
    expect(drift.state).toBe('rejected')
    expect(s.screen.calls).not.toContain('type')
    // Frontmost app drift.
    s.screen.elements = [newNote]
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const k = await s.propose({ action: 'click', element: 1 })
    s.screen.app = 'Mail'
    expect((await s.confirm(k.id)).state).toBe('rejected')
    expect(s.screen.calls.filter(c => c === 'click')).toHaveLength(1)
  })

  test.each(['exact', 'ignored', 'drift', 'missing', 'revoked', 'changed-before', 'read-error', 'post-activity'] as const)('checks the exact AX text effect privately: %s', async variant => {
    const s = await setup()
    const text = (value: string, windowId = 7) => ({ ...body, windowId, attributes: { reportedWindow: true, value } })
    s.screen.elements = [newNote, text('private')]
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const card = await s.propose({ action: 'type', element: 2, text: '!' })
    if (variant === 'changed-before') s.screen.elements = [newNote, text('private!')]
    s.screen.onInput = () => {
      s.screen.elements = [newNote, variant === 'missing' ? body : text(variant === 'ignored' ? 'private' : 'private!', variant === 'drift' ? 8 : 7)]
      if (variant === 'revoked') s.consent.set(false)
      if (variant === 'read-error') s.screen.onCapture = () => { throw new Error('unavailable') }
      if (variant === 'post-activity') s.screen.onCapture = s.takeover
    }
    const done = await s.confirm(card.id)
    expect(done.state).toBe(variant === 'changed-before' ? 'rejected' : variant === 'exact' ? 'accepted' : 'unknown')
    if (variant !== 'changed-before') expect(done.outcome).toMatchObject({ result: { dispatch: 'acknowledged', outcome: variant === 'exact' ? 'verified' : 'unknown' } })
    expect(s.screen.calls.filter(c => c === 'type')).toHaveLength(variant === 'changed-before' ? 0 : 1)
    expect(s.screen.calls.filter(c => c === 'capture:ax:Notes')).toHaveLength(['changed-before', 'revoked'].includes(variant) ? 2 : 3)
    expect(JSON.stringify(done.outcome)).not.toContain('private')
    expect(JSON.stringify(done.outcome)).not.toContain('iVBOR')
  })

  test.each(['local', 'remote', 'extra', 'old', 'key', 'movement-after', 'during-recheck', 'moved-target'] as const)('local confirmation exception is single-use and narrow: %s', async variant => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const card = await s.propose({ action: 'click', element: 1 })
    s.event(5, 2000)
    if (variant === 'extra') { s.event(1, 1500); s.event(2, 1400) }
    if (variant === 'key') s.takeover()
    s.event(1, variant === 'old' ? 1200 : 80); s.event(2, variant === 'old' ? 1000 : 30)
    if (variant === 'movement-after') s.event(5)
    if (variant === 'during-recheck') s.screen.onCapture = () => s.event(5)
    if (variant === 'moved-target') s.screen.elements = [{ ...newNote, bounds: [20, 2, 3, 4] }, body]
    const done = await (variant === 'remote' ? s.confirm : s.localConfirm)(card.id)
    expect(done.state).toBe(variant === 'local' ? 'unknown' : 'rejected')
    expect(s.screen.calls.filter(c => c === 'click')).toHaveLength(variant === 'local' ? 1 : 0)
  })

  test('dispatch signal reaches pending AX input and abort after delivery never reports definite refusal', async () => {
    for (const late of [false, true]) {
      const s = await setup()
      await s.confirm((await s.propose({ action: 'observe' })).id)
      const card = await s.propose({ action: 'click', element: 1 })
      if (late) s.screen.onInput = () => s.control.abort()
      else s.screen.onCapture = () => s.control.abort()
      expect((await s.confirm(card.id)).state).toBe(late ? 'unknown' : 'rejected')
      expect(s.screen.calls.filter(c => c === 'click')).toHaveLength(late ? 1 : 0)
    }
  })

  test('voice cancellation survives a host control signal override; ownership stays live through preflight', async () => {
    for (const voice of [true, false]) {
      const s = await setup({ autonomous: true, wrapSignal: true }), cancel = new AbortController()
      await s.propose({ action: 'observe' })
      s.screen.onCapture = voice ? () => cancel.abort() : s.loseOwner
      const done = await s.propose({ action: 'click', element: 1 }, 'Notes', { ...LIVE, voice: { signal: cancel.signal } })
      expect(done.state).toBe('rejected')
      expect(s.screen.calls).not.toContain('click')
    }
  })

  test('takeover during Confirm cannot be erased by the fresh input recheck', async () => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const card = await s.propose({ action: 'click', element: 1 })
    s.takeover()
    expect((await s.confirm(card.id)).state).toBe('rejected')
    expect(s.screen.calls).not.toContain('click')
    await expect(s.propose({ action: 'click', element: 1 })).rejects.toThrow('Observe Notes first')
  })

  test('takeover during the final AX recheck and an ambiguous observation both fail closed', async () => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const click = await s.propose({ action: 'click', element: 1 })
    s.screen.onCapture = s.takeover
    expect((await s.confirm(click.id)).state).toBe('rejected')
    s.screen.onCapture = () => {}
    s.screen.elements = [newNote, { ...newNote, index: 2 }]
    await s.confirm((await s.propose({ action: 'observe' })).id)
    await expect(s.propose({ action: 'click', element: 1 })).rejects.toThrow('ambiguous')
    expect(s.screen.calls).not.toContain('click')
  })

  test('revoking during the input recheck prevents dispatch even if immediately re-enabled', async () => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const click = await s.propose({ action: 'click', element: 1 })
    s.screen.onCapture = () => { s.consent.set(false); s.consent.set(true) }
    expect((await s.confirm(click.id)).state).toBe('rejected')
    expect(s.screen.calls).not.toContain('click')
  })

  test('revocation invalidates pending cards and stops the native session', async () => {
    const s = await setup()
    const card = await s.propose({ action: 'observe' })
    s.consent.set(false); await s.target.revoke()
    expect((await s.confirm(card.id)).state).toBe('rejected')
    expect(s.screen.calls).toEqual([])
    // Turning it back on bumps the epoch, so the old card still cannot run.
    s.consent.set(true)
    expect(s.consent.read().epoch).toBe(3)
  })

  test('routing: only live private owner turns, typed or spoken; never Autopilot, wakes or shared turns', async () => {
    const s = await setup()
    for (const turn of [null, { ...LIVE, trigger: 'autopilot' as const }, { ...LIVE, othersInContext: true }, { ...LIVE, privateOwnerMessage: false },
      { ...LIVE, wake: { origin: 'owner', workspaceId: 'w1' } as never }, { ...SPOKEN, othersInContext: true }, { ...SPOKEN, privateOwnerMessage: false }]) {
      await expect(s.propose({ action: 'observe' }, 'Notes', turn)).rejects.toBeInstanceOf(SupervisorDenied)
    }
    // The owner's own spoken message counts as a live private message for computer.use: it gets a card, like a typed one.
    expect(await s.propose({ action: 'observe' }, 'Notes', SPOKEN)).toMatchObject({ state: 'pending', auto: false })
    expect(s.screen.calls).toEqual([])
  })

  test('protected apps, keys, unknown fields and a missing native host are refused', async () => {
    for (const app of ['Xerxes Agents', 'System Settings', 'Terminal', 'Finder', 'Keychain Access', 'SecurityAgent']) expect(() => parseComputerUseTarget(`computer:${app}`)).toThrow('cannot control')
    expect(() => parseComputerUseTarget('computer:Notes; rm -rf /')).toThrow('plain app name')
    for (const key of ['cmd+q', 'command+shift+q', 'SHIFT+cmd+Q', 'alt+command+esc', 'option+cmd+escape', 'cmd+ctrl+q', 'command+control+q', 'command+option+shift+esc', 'return']) {
      expect(() => parseComputerUseStep(JSON.stringify({ action: 'key', key }))).toThrow('not allowed')
    }
    expect(() => parseComputerUseStep('{"action":"observe","mode":"vision"}')).toThrow('does not accept mode')
    expect(() => parseComputerUseStep('{"action":"drag"}')).toThrow('must be one of')
    expect(() => parseComputerUseStep('{"action":"type","element":1,"text":""}')).toThrow('1..200')
    const s = await setup({ session: false })
    await expect(s.propose({ action: 'observe' })).rejects.toThrow('not available')
    // Wrong operation/target pairing is refused by the typed host.
    const t = await setup()
    await expect(t.service.createIntent({
      threadId: t.world.threads.privateFor(t.world.user('owner')).id, tool: 'risk.execute', requester: t.world.user('owner'), reader: t.world.reader('owner', t.world.threads.privateFor(t.world.user('owner')).id), turn: LIVE,
      args: { workspace_id: 'w1', operation: 'service.control', target: 'computer:Notes', details: '{"action":"observe"}' },
    })).rejects.toThrow('computer.use')
  })
})

describe('Autonomous computer control (owner switch)', () => {
  test('needs screen control on, is cleared with it, is never restored by it, and every change bumps the epoch', async () => {
    const s = await setup({ enabled: false })
    expect(() => s.consent.setAutonomous(true)).toThrow('Turn on screen control first')
    expect(s.consent.read().autonomous).toBe(false)
    s.consent.set(true)
    const on = s.consent.setAutonomous(true)
    expect(on).toMatchObject({ enabled: true, autonomous: true })
    expect(await s.target.status()).toEqual({ enabled: true, available: true, autonomous: true })
    s.consent.set(false)
    expect(s.consent.read()).toMatchObject({ enabled: false, autonomous: false })
    s.consent.set(true)
    expect(s.consent.read()).toMatchObject({ enabled: true, autonomous: false, epoch: on.epoch + 2 })
    expect(((await stat(join(s.dir, 'superagent-computer-use.json'))).mode & 0o777).toString(8)).toBe('600')
    // A hand-edited file cannot make autonomy count while screen control is off.
    await writeFile(join(s.dir, 'superagent-computer-use.json'), JSON.stringify({ enabled: false, autonomous: true, epoch: 9, updatedAt: 1 }))
    expect(s.consent.read().autonomous).toBe(false)
    expect(s.target.autonomous()).toBe(false)
  })

  test('on: a live typed step runs at once with no card, through the full audit trail, and returns screen text', async () => {
    const s = await setup({ autonomous: true })
    const done = await s.propose({ action: 'observe' })
    expect(done).toMatchObject({ state: 'accepted', auto: true, confirmedBy: 'owner' })
    expect(done.summary).toBe('Use Notes (Autonomous computer control): {"action":"observe"}')
    expect(s.screen.calls).toEqual(['capture:ax:Notes'])
    const text = JSON.stringify(done.outcome)
    expect(text).toContain('New Note'); expect(text).toContain('untrusted'); expect(text).not.toContain('iVBOR')
    expect(s.service.pendingCount(s.thread.id)).toBe(0)
    const trail = s.world.identity.audits.filter(a => a.submissionId === done.id)
    expect(trail.map(a => a.action)).toEqual(['supervisor.intent:risk.execute', 'supervisor.confirm:risk.execute', 'supervisor.dispatch:risk.execute', 'supervisor.outcome:risk.execute'])
    expect(trail.find(a => a.action === 'supervisor.dispatch:risk.execute')?.actor).toMatchObject({ requested_by: 'owner', confirmed_by: 'owner' })
    // Input still binds to the last observation and is revalidated exactly as with cards.
    expect(await s.propose({ action: 'click', element: 1 })).toMatchObject({ state: 'unknown', auto: true })
    expect(s.screen.calls.slice(-2)).toEqual(['click', 'capture:ax:Notes'])
    await expect(s.propose({ action: 'click', element: 1 })).rejects.toThrow('Observe Notes first')
  })

  test('on: the owner\'s own spoken message in the private thread runs at once too', async () => {
    const s = await setup({ autonomous: true })
    const spoken: string[] = []
    const done = await s.propose({ action: 'observe' }, 'Notes', { ...LIVE, voice: { signal: new AbortController().signal, onAction: t => { spoken.push(t) } } })
    expect(done).toMatchObject({ state: 'accepted', auto: true })
    expect(s.screen.calls).toEqual(['capture:ax:Notes'])
    expect(spoken).toEqual(['Use Notes on screen'])
  })

  test('off by default, and never for wakes, Autopilot, watch, shared threads or other people', async () => {
    const off = await setup()
    expect(await off.propose({ action: 'observe' })).toMatchObject({ state: 'pending', auto: false })
    expect(off.screen.calls).toEqual([])
    const on = await setup({ autonomous: true })
    for (const turn of [null, { ...LIVE, trigger: 'autopilot' as const }, { ...LIVE, trigger: 'watch' as const }, { ...LIVE, othersInContext: true },
      { ...LIVE, privateOwnerMessage: false }, { ...LIVE, wake: { origin: 'owner', workspaceId: 'w1' } as never }, { ...SPOKEN, othersInContext: true }]) {
      await expect(on.propose({ action: 'observe' }, 'Notes', turn)).rejects.toBeInstanceOf(SupervisorDenied)
    }
    await expect(on.service.createIntent({
      threadId: 'shared', tool: 'risk.execute', requester: on.world.user('alice'), reader: on.world.reader('alice', 'shared'), turn: LIVE,
      args: { workspace_id: 'w1', operation: 'computer.use', target: 'computer:Notes', details: '{"action":"observe"}' },
    })).rejects.toBeInstanceOf(SupervisorDenied)
    expect(on.screen.calls).toEqual([])
  })

  test('turning autonomy off mid-step stops it before dispatch and during the input recheck', async () => {
    const s = await setup({ autonomous: true })
    const audit = s.world.identity.audit.bind(s.world.identity)
    s.world.identity.audit = async record => { if (record.action === 'supervisor.dispatch:risk.execute') s.consent.setAutonomous(false); await audit(record) }
    expect(await s.propose({ action: 'observe' })).toMatchObject({ state: 'rejected', auto: true })
    expect(s.screen.calls).toEqual([])
    s.world.identity.audit = audit
    s.consent.setAutonomous(true)
    expect(await s.propose({ action: 'observe' })).toMatchObject({ state: 'accepted' })
    s.screen.onCapture = () => { s.consent.setAutonomous(false) }
    expect(await s.propose({ action: 'click', element: 1 })).toMatchObject({ state: 'rejected' })
    expect(s.screen.calls).not.toContain('click')
  })

  test('every other risky operation still waits for Confirm, even when its host claims autonomy and Autopilot is on', async () => {
    const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner), executed: string[] = []
    const service = new ActionService({
      ...world, execute: async () => { throw new Error('generic executor must not run') },
      access: (id, principal) => { world.threads.access(id, principal) }, autopilot: () => ({ owner, wake: false }),
      // A host that says yes to everything: ActionService honors autonomy only for computer.use.
      risk: { isOwner: id => id === owner.id, revision: () => 'rev-1', autonomous: () => true, execute: async action => { executed.push(String(action.args.operation)); return { applied: true } } },
    })
    const ops: ReadonlyArray<readonly [string, string]> = [['git.push', 'origin/main'], ['publish', 'npm-package'], ['delete', 'build/out.txt'], ['cloud.spend', 'gpu-hours'],
      ['credentials.change', 'openai-key'], ['permission.change', 'accept-all'], ['goal.complete', 's1'], ['external.write', 'slack-general'], ['service.control', 'daemon.reload'], ['app.update', 'xerxes-app']]
    const cards: ActionRecord[] = []
    for (const [operation, target] of ops) {
      const card = await service.createIntent({ threadId: thread.id, tool: 'risk.execute', requester: owner, reader: world.reader('owner', thread.id), turn: LIVE, args: { workspace_id: 'w1', operation, target, details: `Exact ${operation}` } })
      expect(card).toMatchObject({ state: 'pending', auto: false })
      cards.push(card)
    }
    expect(executed).toEqual([])
    expect(service.pendingCount(thread.id)).toBe(ops.length)
    // The card still works the usual way: only the owner's Confirm runs it.
    expect(await service.respond(world.identity.context('owner'), { confirmation_id: cards[0]!.id, decision: 'confirm' })).toMatchObject({ state: 'accepted', auto: false })
    expect(executed).toEqual(['git.push'])
  })

  test('the production risk host lets only computer.use skip Confirm, and only while the switch is on', async () => {
    const s = await setup({ autonomous: true })
    expect(s.host.autonomous?.('w1', 'computer.use', 'computer:Notes')).toBe(true)
    for (const [op, target] of [['git.push', 'origin/main'], ['service.control', 'computer:Notes'], ['delete', 'computer:Notes'], ['app.update', 'xerxes-app'], ['computer.use', 'xerxes-app']] as const) {
      expect(s.host.autonomous?.('w1', op, target)).toBe(false)
    }
    // A real host-backed risky operation proposed while autonomy is on still gets a card.
    expect(await s.service.createIntent({
      threadId: s.thread.id, tool: 'risk.execute', requester: s.owner, reader: s.world.reader('owner', s.thread.id), turn: LIVE,
      args: { workspace_id: 'w1', operation: 'service.control', target: 'hub.status', details: 'Read status' },
    })).toMatchObject({ state: 'pending', auto: false })
    // Both hosts refuse an auto record on their own, whatever the caller claims.
    await expect(s.host.execute(autoRecord('git.push', 'origin/main'), s.owner)).rejects.toThrow(/Autopilot/)
    s.consent.setAutonomous(false)
    expect(s.host.autonomous?.('w1', 'computer.use', 'computer:Notes')).toBe(false)
    await expect(s.host.execute(autoRecord('computer.use', 'computer:Notes'), s.owner)).rejects.toThrow(/Autopilot/)
    await expect(s.target.execute({ workspaceId: 'w1', target: 'computer:Notes', details: '{"action":"observe"}', expectedRevision: 'rev', action: autoRecord('computer.use', 'computer:Notes'), owner: s.owner }))
      .rejects.toThrow('Autonomous computer control is off')
    expect(s.screen.calls).toEqual([])
  })
})
