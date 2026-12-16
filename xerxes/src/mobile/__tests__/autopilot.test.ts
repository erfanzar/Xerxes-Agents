// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { AUTOPILOT_COMPOSER_HINT, autoCardNote, autopilotChipText, autopilotExpiresAt, autopilotExpiryOptions, defaultAutopilotExpiry, effectiveExpiryChoice, isExpiryLapsed } from '../../client/autopilot.js'
import { createHubController } from '../../client/hubController.js'
import { parseAutopilotRow, parseAutopilotView, parseConfirmation } from '../../client/hubParsers.js'
import { activeAutopilotRows, createHubStore, initialHubState, reduceHub } from '../../client/hubStore.js'
import { settle, type FakeSocket, type Reply } from './fakes.js'
import { createLiveMobileHarness, makeAutopilotRowWire, makeFakeConnection } from './support/mobileHarness.js'

const ROW = makeAutopilotRowWire(), IDLE_ROW = { workspace_id: 'w2', label: 'Server · api', enabled: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null, active: false }, VIEW = { can_edit: true, workspaces: [ROW, IDLE_ROW] }
type HMap = Record<string, (p: Record<string, unknown>, s: FakeSocket) => Reply>
const liveAuto = (handlers: HMap = {}) => createLiveMobileHarness(undefined, { start: true, handlers })
const startFake = () => { const fake = makeFakeConnection(), store = createHubStore(); createHubController({ connection: fake.connection, store }).start(); return { fake, store } }

describe('autopilot parsers', () => {
  it('reads a full row and a never-configured row', () => {
    expect([parseAutopilotRow(ROW), parseAutopilotRow(IDLE_ROW)]).toEqual([
      { workspaceId: 'w1', label: 'Mac · app', enabled: true, instruction: 'Keep going', expiresAt: '2026-10-25T00:00:00.000Z', enabledBy: { id: 'u1', name: 'Ann' }, updatedAt: '2026-10-24T10:00:00.000Z', active: true, mode: 'auto' },
      { workspaceId: 'w2', label: 'Server · api', enabled: false, instruction: '', expiresAt: null, enabledBy: null, updatedAt: null, active: false, mode: 'auto' },
    ])
    expect([parseAutopilotRow({ ...ROW, mode: 'observe' })?.mode, parseAutopilotRow({ ...ROW, mode: 'auto' })?.mode, parseAutopilotRow({ ...ROW, mode: 'yolo' })]).toEqual(['observe', 'auto', undefined])
  })
  it('rejects a row with a missing or wrongly typed field instead of guessing', () => {
    for (const key of ['workspace_id', 'label', 'enabled', 'instruction', 'expires_at', 'enabled_by', 'updated_at', 'active']) {
      const copy: Record<string, unknown> = { ...ROW }; delete copy[key]; expect(parseAutopilotRow(copy), `missing ${key}`).toBeUndefined()
    }
    for (const bad of [{ ...ROW, enabled: 'yes' }, { ...ROW, active: 1 }, { ...ROW, instruction: null }, { ...ROW, expires_at: 'tomorrow' }, { ...ROW, expires_at: 12 }, { ...ROW, updated_at: 'nope' }, { ...ROW, enabled_by: { id: 'u1' } }, { ...ROW, enabled_by: 'Ann' }, null, [ROW], 'junk']) expect(parseAutopilotRow(bad)).toBeUndefined()
  })
  it('reads the get answer and rejects it whole when anything in it is malformed', () => {
    const view = parseAutopilotView(VIEW)
    expect([view?.canEdit, view?.workspaces.map(r => r.workspaceId), parseAutopilotView({ can_edit: false, workspaces: [] })]).toEqual([true, ['w1', 'w2'], { canEdit: false, workspaces: [] }])
    for (const bad of [{ workspaces: [] }, { can_edit: 'yes', workspaces: [] }, { can_edit: true }, { can_edit: true, workspaces: [ROW, { ...ROW, active: 'x' }] }, { can_edit: true, workspaces: [ROW, ROW] }, undefined]) expect(parseAutopilotView(bad)).toBeUndefined()
  })
  it('reads auto and confirmed_by on a confirmation card, and leaves ordinary cards unmarked', () => {
    expect(parseConfirmation({ id: 'a1', tool: 'task.steer', summary: 'Steer', state: 'confirmed', auto: true, confirmed_by: 'Ann' })).toMatchObject({ id: 'a1', auto: true, confirmedBy: 'Ann', state: 'confirmed' })
    const plain = parseConfirmation({ id: 'a2', tool: 'task.stop', summary: 'Stop', state: 'pending' })
    expect([plain?.auto, plain?.confirmedBy, parseConfirmation({ id: 'a3', auto: 'true' })?.auto]).toEqual([undefined, undefined, undefined])
  })
})

describe('autopilot helpers', () => {
  const now = Date.parse('2026-10-24T12:00:00.000Z')
  it('turns expiry choices into the wire value: keep omits, none clears, durations are ISO in the future', () => {
    expect([autopilotExpiresAt('keep', now), autopilotExpiresAt('none', now), autopilotExpiresAt('1h', now), autopilotExpiresAt('8h', now), autopilotExpiresAt('24h', now), autopilotExpiresAt('7d', now)])
      .toEqual([undefined, null, '2026-10-24T13:00:00.000Z', '2026-10-24T20:00:00.000Z', '2026-10-25T12:00:00.000Z', '2026-10-31T12:00:00.000Z'])
  })
  it('offers "keep current expiry" only while a row has one', () => {
    expect(autopilotExpiryOptions({ expiresAt: null }, now).map(o => o.label)).toEqual(['No expiry', '1 hour', '8 hours', '24 hours', '7 days'])
    expect([autopilotExpiryOptions({ expiresAt: '2026-10-25T00:00:00.000Z' }, now)[0], defaultAutopilotExpiry({ expiresAt: null }, now), defaultAutopilotExpiry({ expiresAt: '2026-10-25T00:00:00.000Z' }, now)])
      .toEqual([{ value: 'keep', label: 'Keep current expiry' }, 'none', 'keep'])
  })
  it('does not offer "keep" once the expiry has passed, and starts on a new short expiry instead', () => {
    const lapsed = { expiresAt: '2026-10-24T11:00:00.000Z' }
    expect([isExpiryLapsed(lapsed.expiresAt, now), isExpiryLapsed(null, now), autopilotExpiryOptions(lapsed, now).map(o => o.value), defaultAutopilotExpiry(lapsed, now), effectiveExpiryChoice('keep', lapsed, now), effectiveExpiryChoice('keep', { expiresAt: '2026-10-25T00:00:00.000Z' }, now), effectiveExpiryChoice('8h', lapsed, now)])
      .toEqual([true, false, ['none', '1h', '8h', '24h', '7d'], '24h', '24h', 'keep', '8h'])
  })
  it('words the chip, the composer hint and the auto-card note', () => {
    const rows = [parseAutopilotRow(ROW)!, parseAutopilotRow(IDLE_ROW)!]
    expect([autopilotChipText(rows), autopilotChipText([rows[0]!, { ...rows[0]!, workspaceId: 'w3' }]), autopilotChipText([{ ...rows[0]!, active: false }]), autopilotChipText([]), autoCardNote('Ann'), autoCardNote(undefined)])
      .toEqual(['Autopilot: Auto · 1 workspace', 'Autopilot: Auto · 2 workspaces', undefined, undefined, 'Done automatically on behalf of Ann.', 'Done automatically by Autopilot.'])
    expect(AUTOPILOT_COMPOSER_HINT).toContain('acts for you at once'); expect(AUTOPILOT_COMPOSER_HINT).toContain('wait for Confirm')
  })
})

describe('autopilot reducer', () => {
  it('starts empty, read-only and supported', () => { expect(initialHubState().autopilot).toEqual({ phase: 'idle', canEdit: false, rows: [], unsupported: false }) })
  it('a view replaces every row and clears errors; a row updates or appends one', () => {
    let s = reduceHub(reduceHub(initialHubState(), { type: 'autopilot', patch: { phase: 'error', error: 'boom' } }), { type: 'autopilot', patch: { saveError: 'nope' } })
    s = reduceHub(s, { type: 'autopilotView', view: parseAutopilotView(VIEW)! })
    expect(s.autopilot).toMatchObject({ phase: 'ready', canEdit: true }); expect([s.autopilot.error, s.autopilot.saveError, s.autopilot.rows.length]).toEqual([undefined, undefined, 2])
    s = reduceHub(s, { type: 'autopilotRow', row: parseAutopilotRow({ ...ROW, active: false, enabled: false })! })
    expect([s.autopilot.rows.map(r => [r.workspaceId, r.active]), activeAutopilotRows(s)]).toEqual([[['w1', false], ['w2', false]], []])
    s = reduceHub(s, { type: 'autopilotRow', row: parseAutopilotRow({ ...ROW, workspace_id: 'w9' })! })
    expect([s.autopilot.rows.map(r => r.workspaceId), activeAutopilotRows(s).map(r => r.workspaceId)]).toEqual([['w1', 'w2', 'w9'], ['w9']])
  })
  it('tracks which workspace is saving and ends the save explicitly', () => {
    const s = reduceHub(reduceHub(initialHubState(), { type: 'autopilot', patch: { saveError: 'old' } }), { type: 'autopilot', patch: { savingId: 'w1' } })
    expect([s.autopilot.savingId, s.autopilot.saveError, 'savingId' in reduceHub(s, { type: 'autopilot', patch: { savingId: undefined } }).autopilot]).toEqual(['w1', undefined, false])
  })
})

describe('autopilot controller', () => {
  it('loads the rows from supervisor.autopilot.get', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.get': () => VIEW }); await h.controller.loadAutopilot()
    expect(h.hub.all('supervisor.autopilot.get')[0]?.params).toEqual({})
    expect(h.store.getSnapshot().autopilot).toMatchObject({ phase: 'ready', canEdit: true, unsupported: false })
    expect(h.store.getSnapshot().autopilot.rows.map(r => r.workspaceId)).toEqual(['w1', 'w2'])
  })
  it('opening the supervisor thread also loads Autopilot', async () => {
    const h = await liveAuto({ 'supervisor.thread.open': () => ({ thread_id: 't1', messages: [], confirmations: [] }), 'supervisor.config.get': () => ({ status: 'unconfigured', can_edit: true }), 'supervisor.autopilot.get': () => ({ can_edit: false, workspaces: [ROW] }) })
    await h.controller.supervisorOpen(); await settle()
    expect(h.hub.all('supervisor.autopilot.get')).toHaveLength(1); expect(h.store.getSnapshot().autopilot).toMatchObject({ phase: 'ready', canEdit: false })
  })
  it('saves with the exact wire arguments and applies the returned row', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.get': () => VIEW, 'supervisor.autopilot.set': () => ({ workspace: { ...IDLE_ROW, enabled: true, active: true, instruction: 'Be bold', expires_at: '2026-10-24T13:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T12:00:00.000Z' } }) })
    await h.controller.loadAutopilot()
    expect(await h.controller.setAutopilot({ workspaceId: 'w2', enabled: true, instruction: 'Be bold', expiresAt: '2026-10-24T13:00:00.000Z' })).toBe(true)
    expect(h.hub.all('supervisor.autopilot.set')[0]?.params).toEqual({ workspace_id: 'w2', enabled: true, instruction: 'Be bold', expires_at: '2026-10-24T13:00:00.000Z' })
    expect(h.store.getSnapshot().autopilot.rows.find(r => r.workspaceId === 'w2')).toMatchObject({ enabled: true, active: true, instruction: 'Be bold' })
    expect('savingId' in h.store.getSnapshot().autopilot).toBe(false)
  })
  it('omits instruction and expires_at when they are not given, and sends null to clear the expiry', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.set': () => ({ workspace: ROW }) })
    await h.controller.setAutopilot({ workspaceId: 'w1', enabled: false }); await h.controller.setAutopilot({ workspaceId: 'w1', enabled: true, expiresAt: null })
    expect(h.hub.all('supervisor.autopilot.set').map(f => f.params)).toEqual([{ workspace_id: 'w1', enabled: false }, { workspace_id: 'w1', enabled: true, expires_at: null }])
  })
  it('keeps a refused save visible and never reports success', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.set': () => ({ __error: { code: 'forbidden', message: 'Only the Hub owner can do this.' } }) })
    expect([await h.controller.setAutopilot({ workspaceId: 'w1', enabled: true }), h.store.getSnapshot().autopilot.saveError, 'savingId' in h.store.getSnapshot().autopilot]).toEqual([false, 'Only the Hub owner can do this.', false])
  })
  it('refuses an over-long instruction locally and sends nothing', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.set': () => ({ workspace: ROW }) })
    expect([await h.controller.setAutopilot({ workspaceId: 'w1', enabled: true, instruction: 'x'.repeat(2001) }), h.hub.all('supervisor.autopilot.set').length]).toEqual([false, 0])
    expect(h.store.getSnapshot().autopilot.saveError).toContain('2000')
  })
  it('does not trust an unreadable save answer: it reads back what the Hub holds', async () => {
    const h = await liveAuto({ 'supervisor.autopilot.set': () => ({ workspace: { workspace_id: 'w1' } }), 'supervisor.autopilot.get': () => VIEW })
    expect(await h.controller.setAutopilot({ workspaceId: 'w1', enabled: true })).toBe(false); await settle()
    expect([h.hub.all('supervisor.autopilot.get').length, h.store.getSnapshot().autopilot.rows.length]).toEqual([1, 2])
  })
  it('hides the control on a Hub that does not know Autopilot, and shows a real error otherwise', async () => {
    const old = await liveAuto({ 'supervisor.autopilot.get': () => ({ __error: { code: 'invalid_request', message: 'unknown hub method' } }) })
    await old.controller.loadAutopilot(); expect(old.store.getSnapshot().autopilot).toMatchObject({ phase: 'ready', unsupported: true, rows: [] })
    const broken = await liveAuto({ 'supervisor.autopilot.get': () => ({ can_edit: true, workspaces: [{ workspace_id: 'w1' }] }) })
    await broken.controller.loadAutopilot(); expect(broken.store.getSnapshot().autopilot).toMatchObject({ phase: 'error', rows: [] })
  })
  it('updates one row on supervisor.autopilot_changed without asking again', () => {
    const { fake, store } = startFake(); store.dispatch({ type: 'autopilotView', view: parseAutopilotView(VIEW)! })
    fake.notice('supervisor.autopilot_changed', { workspace: { ...ROW, active: false, enabled: false } })
    expect([store.getSnapshot().autopilot.rows.map(r => [r.workspaceId, r.active]), store.getSnapshot().autopilot.canEdit, fake.requests]).toEqual([[['w1', false], ['w2', false]], true, []])
  })
  it('asks the Hub again when a supervisor.autopilot_changed payload is unreadable', () => {
    const { fake } = startFake(); fake.notice('supervisor.autopilot_changed', { workspace: { workspace_id: 'w1', active: 'maybe' } })
    expect(fake.requests).toEqual(['supervisor.autopilot.get'])
  })
  it('shows an Autopilot card as automatic from a thread event, without a pending state', () => {
    const { fake, store } = startFake()
    fake.notice('supervisor.thread_event', { confirmation: { id: 'c1', tool: 'task.steer', summary: 'Steer', state: 'confirmed', auto: true, confirmed_by: 'Ann' } })
    expect(store.getSnapshot().supervisor.confirmations[0]).toMatchObject({ id: 'c1', auto: true, confirmedBy: 'Ann', state: 'confirmed' })
  })
})
