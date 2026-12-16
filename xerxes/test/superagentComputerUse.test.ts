// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { ActionService, SupervisorDenied, type ActionTurnInfo } from '../src/hub/supervisor/actions.js'
import { createProductionRiskHost } from '../src/hub/supervisor/abilities/riskHost.js'
import { ComputerUseConsentStore, SuperagentComputerUseTarget, parseComputerUseStep, parseComputerUseTarget } from '../src/daemon/superagentComputerUse.js'
import { ComputerUseSession, type ComputerUsePort, type UIElement } from '../src/tools/computerUse/backend.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld } from './hubSupervisorHarness.js'

const LIVE: ActionTurnInfo = { privateOwnerMessage: true, othersInContext: false }
/** A real 1x1 PNG, so the native session accepts the capture and the test proves XERXES drops valid pixels. */
const PNG_1PX = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=='
const dirs: string[] = []
afterEach(async () => { disposeAll(); for (const d of dirs.splice(0)) await rm(d, { recursive: true, force: true }) })

/** Fake native port: records calls, never touches the real screen. Captures always carry a PNG to prove it is dropped. */
function fakePort(state: { app: string; elements: UIElement[]; calls: string[]; onCapture?: () => void }): ComputerUsePort {
  const ok = (action: string) => { state.calls.push(action); return { ok: true, action } }
  return {
    isAvailable: () => true,
    capture: req => { state.calls.push(`capture:${req.mode}:${req.app}`); state.onCapture?.(); return { app: state.app, mode: req.mode, width: 10, height: 10, elements: state.elements, pngB64: PNG_1PX, windowTitle: 'Doc' } },
    click: () => ok('click'), doubleClick: () => ok('double_click'), rightClick: () => ok('right_click'), middleClick: () => ok('middle_click'),
    drag: () => ok('drag'), scroll: () => ok('scroll'), type: () => ok('type'), key: () => ok('key'), setValue: () => ok('set_value'),
    wait: () => ok('wait'), listApps: () => ok('list_apps'), focusApp: () => ok('focus_app'),
    stop: () => { state.calls.push('stop') },
  }
}

async function setup(opts: { enabled?: boolean; session?: boolean } = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-cu-')); dirs.push(dir)
  const consent = new ComputerUseConsentStore(join(dir, 'superagent-computer-use.json'))
  if (opts.enabled !== false) consent.set(true)
  const screen = { app: 'Notes', onCapture: () => {}, elements: [{ index: 1, role: 'AXButton', label: 'New Note', pid: 42 }, { index: 2, role: 'AXTextArea', label: 'Body', pid: 42 }] as UIElement[], calls: [] as string[] }
  const session = new ComputerUseSession({ port: fakePort(screen) })
  const target = new SuperagentComputerUseTarget({ consent, session: () => (opts.session === false ? undefined : session), now: () => 1_000 })
  const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner)
  const host = createProductionRiskHost({ resolveWorkspaceRoot: () => undefined, computerUse: target })
  const service = new ActionService({
    ...world, execute: async () => { throw new Error('generic executor must not run') },
    access: (id, principal) => { world.threads.access(id, principal) }, risk: { isOwner: id => id === owner.id, ...host },
  })
  const propose = (details: Record<string, unknown>, app = 'Notes', turn: ActionTurnInfo | null = LIVE) => service.createIntent({
    threadId: thread.id, tool: 'risk.execute', requester: owner, reader: world.reader('owner', thread.id), ...(turn ? { turn } : {}),
    args: { workspace_id: 'w1', operation: 'computer.use', target: `computer:${app}`, details: JSON.stringify(details) },
  })
  const confirm = (id: string) => service.respond(world.identity.context('owner'), { confirmation_id: id, decision: 'confirm' })
  return { dir, consent, screen, target, world, propose, confirm, service }
}

describe('XERXES computer use (mocked native port)', () => {
  test('off by default: no card while the owner switch is off, and the consent file is owner-only', async () => {
    const s = await setup({ enabled: false })
    await expect(s.propose({ action: 'observe' })).rejects.toThrow('Screen control for XERXES is off')
    expect(s.consent.read()).toEqual({ enabled: false, epoch: 0, updatedAt: 0 })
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

  test('input binds to the observed element and is refused when the element or frontmost app drifts', async () => {
    const s = await setup()
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const click = await s.propose({ action: 'click', element: 1 })
    expect((await s.confirm(click.id)).state).toBe('accepted')
    expect(s.screen.calls.at(-1)).toBe('click')
    // The observation is consumed by an input step: the next input needs a new observe.
    await expect(s.propose({ action: 'click', element: 1 })).rejects.toThrow('Observe Notes first')
    // Element drift between proposal and Confirm.
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const typeCard = await s.propose({ action: 'type', element: 2, text: 'hello' })
    s.screen.elements = [{ index: 1, role: 'AXButton', label: 'New Note', pid: 42 }, { index: 2, role: 'AXButton', label: 'Delete All', pid: 42 }]
    const drift = await s.confirm(typeCard.id)
    expect(drift.state).toBe('rejected')
    expect(s.screen.calls).not.toContain('type')
    // Frontmost app drift.
    s.screen.elements = [{ index: 1, role: 'AXButton', label: 'New Note', pid: 42 }]
    await s.confirm((await s.propose({ action: 'observe' })).id)
    const k = await s.propose({ action: 'click', element: 1 })
    s.screen.app = 'Mail'
    expect((await s.confirm(k.id)).state).toBe('rejected')
    expect(s.screen.calls.filter(c => c === 'click')).toHaveLength(1)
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

  test('routing: only live private owner text turns; never Autopilot, wakes, voice or shared turns', async () => {
    const s = await setup()
    for (const turn of [null, { ...LIVE, trigger: 'autopilot' as const }, { ...LIVE, othersInContext: true }, { ...LIVE, privateOwnerMessage: false },
      { ...LIVE, wake: { origin: 'owner', workspaceId: 'w1' } as never }, { ...LIVE, voice: { signal: new AbortController().signal } as never }]) {
      await expect(s.propose({ action: 'observe' }, 'Notes', turn)).rejects.toBeInstanceOf(SupervisorDenied)
    }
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
