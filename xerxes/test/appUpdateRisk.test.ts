// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { ActionService, SupervisorDenied, type ActionTurnInfo } from '../src/hub/supervisor/actions.js'
import { createProductionRiskHost } from '../src/hub/supervisor/abilities/riskHost.js'
import { AppUpdateTarget, type AppUpdatePorts } from '../src/update/appUpdateTarget.js'
import type { SwapJournal } from '../src/update/swapTransaction.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld } from './hubSupervisorHarness.js'
import { CANDIDATE, fakeProbe, locations, pair, type FakeBundle } from './support/appUpdateFakes.js'

afterEach(disposeAll)

const LIVE: ActionTurnInfo = { privateOwnerMessage: true, othersInContext: false }

function setup(opts: { bundles?: Map<string, FakeBundle>; busy?: string[] } = {}) {
  const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner)
  const bundles = opts.bundles ?? pair()
  let probe = fakeProbe(bundles), tick = 1_000, journal: SwapJournal | undefined
  const log = { helpers: [] as string[], quits: [] as string[], flushes: 0, busy: opts.busy ?? [] as string[] }
  const ports: AppUpdatePorts = {
    locations: () => locations(), get probe() { return probe },
    journal: { begin: async j => { journal = j }, read: async () => journal, write: async j => { journal = j } },
    busy: async () => log.busy, flush: async () => { log.flushes++ }, helperAlive: async () => false,
    launchHelper: async (j, sha) => { log.helpers.push(`${j.id}:${sha}`) }, requestQuit: id => { log.quits.push(id) },
    now: () => (tick += 1), newId: () => 'tx-00000001',
  }
  const target = new AppUpdateTarget(ports)
  const host = createProductionRiskHost({ resolveWorkspaceRoot: () => undefined, appUpdate: target })
  const service = new ActionService({
    ...world, execute: async () => { throw new Error('generic executor must not run') },
    access: (id, principal) => { world.threads.access(id, principal) }, risk: { isOwner: id => id === owner.id, ...host },
  })
  const args = { workspace_id: 'w1', operation: 'app.update', target: 'xerxes-app', details: 'Update & Restart to the staged build' }
  // null = no turn info at all (a default parameter would turn `undefined` back into LIVE).
  const propose = (turn: ActionTurnInfo | null = LIVE, a: Record<string, unknown> = args, who = 'owner', threadId = thread.id) =>
    service.createIntent({ threadId, tool: 'risk.execute', args: a as never, requester: world.user(who), reader: world.reader(who, threadId), ...(turn ? { turn } : {}) })
  const respond = (id: string, decision: 'confirm' | 'cancel' = 'confirm') => service.respond(world.identity.context('owner'), { confirmation_id: id, decision })
  const retamper = (over: Partial<FakeBundle>) => { bundles.set(CANDIDATE, { ...bundles.get(CANDIDATE)!, ...over }); probe = fakeProbe(bundles) }
  return { world, owner, thread, propose, respond, log, retamper, journal: () => journal, target }
}

describe('app.update through the owner-confirmed risk path', () => {
  test('happy path: card binds the digest revision; Confirm flushes, writes the journal, starts the helper and asks the app to quit', async () => {
    const s = setup()
    const card = await s.propose()
    expect(card.state).toBe('pending')
    expect(String(card.args.expected_revision)).toMatch(/^appupd:[a-f0-9]{40}$/)
    expect(s.target.preview(String(card.args.expected_revision))).toMatchObject({ from: { version: '0.10.4' }, to: { version: '0.10.5' }, trust: { same_identity: true } })
    expect(s.log.helpers).toEqual([])
    const done = await s.respond(card.id)
    expect(done.state).toBe('accepted')
    expect(done.outcome).toMatchObject({ result: { operation: 'app.update', scheduled: true, transaction: 'tx-00000001' } })
    expect(s.log).toMatchObject({ flushes: 1, quits: ['tx-00000001'] })
    expect(s.log.helpers).toHaveLength(1)
    expect(s.journal()).toMatchObject({ phase: 'prepared', revision: card.args.expected_revision, candidatePath: CANDIDATE })
    // Replay of the same confirmation does not start a second helper.
    await s.respond(card.id).catch(() => undefined)
    expect(s.log.helpers).toHaveLength(1)
  })

  test('only a live private owner text turn may propose it: wakes, Autopilot, voice, shared threads and missing turns are refused', async () => {
    const s = setup()
    for (const turn of [null, { ...LIVE, trigger: 'autopilot' as const }, { ...LIVE, privateOwnerMessage: false }, { ...LIVE, othersInContext: true },
      { ...LIVE, wake: { origin: 'owner', workspaceId: 'w1' } as never }, { ...LIVE, voice: { signal: new AbortController().signal } as never }]) {
      await expect(s.propose(turn)).rejects.toBeInstanceOf(SupervisorDenied)
    }
    await expect(s.propose(LIVE, undefined, 'alice', 'shared')).rejects.toBeInstanceOf(SupervisorDenied)
    expect(s.log.helpers).toEqual([])
  })

  test('typed target binding: wrong target or operation pairing is refused', async () => {
    const s = setup()
    const base = { workspace_id: 'w1', details: 'x' }
    await expect(s.propose(LIVE, { ...base, operation: 'app.update', target: '/Applications/Evil.app' })).rejects.toThrow('target')
    await expect(s.propose(LIVE, { ...base, operation: 'service.control', target: 'xerxes-app' })).rejects.toThrow('app.update')
    await expect(s.propose(LIVE, { ...base, operation: 'app.update', target: 'xerxes-app', expected_revision: 'appupd:forged' })).rejects.toThrow('stale')
  })

  test('Gatekeeper-untrusted signer is reported as the blocker and no card is created', async () => {
    const s = setup({ bundles: pair({ gatekeeper: false }, { gatekeeper: false }) })
    await expect(s.propose()).rejects.toThrow('Gatekeeper')
    expect(s.world.events.filter(e => e.type === 'supervisor.confirmation')).toHaveLength(0)
  })

  test('tamper or drift after proposal rejects at Confirm; nothing is scheduled', async () => {
    const s = setup()
    const card = await s.propose()
    s.retamper({ cli: 'swapped-after-proposal' })
    const r = await s.respond(card.id)
    expect(r.state).toBe('rejected')
    expect(s.log.helpers).toEqual([])
    expect(s.journal()).toBeUndefined()
  })

  test('busy runtime: Confirm reports Later and changes nothing', async () => {
    const s = setup({ busy: ['Work in “Release notes”'] })
    const card = await s.propose()
    const r = await s.respond(card.id)
    expect(r.state).toBe('rejected')
    expect(r.errorMessage).toContain('Later')
    expect(s.log).toMatchObject({ helpers: [], quits: [], flushes: 0 })
  })

  test('cancel (Later) and denial leave everything untouched', async () => {
    const s = setup()
    const card = await s.propose()
    expect((await s.respond(card.id, 'cancel')).state).toBe('cancelled')
    expect(s.log.helpers).toEqual([])
    const card2 = await s.propose()
    await expect(s.world.actions.respond(s.world.identity.context('alice'), { confirmation_id: card2.id, decision: 'confirm' })).rejects.toThrow()
    expect(s.log.helpers).toEqual([])
  })
})
