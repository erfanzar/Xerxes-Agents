// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { UNCONFIGURED_PROMPT, createHubController } from '../../client/hubController.js'
import { parseMachines, parseSupervisorConfig, parseSupervisorOptions } from '../../client/hubParsers.js'
import { createHubStore, initialHubState, reduceHub } from '../../client/hubStore.js'
import { harness, settle } from './fakes.js'
import { createLiveMobileHarness, makeFakeConnection } from './support/mobileHarness.js'

const CONFIGURED = { status: 'configured', can_edit: true, config: { machine_id: 'm1', machine_label: 'Mac', profile: 'work', model: 'sonnet', effort: 'high' } }
const startFake = () => { const fake = makeFakeConnection(), store = createHubStore(); createHubController({ connection: fake.connection, store }).start(); return { fake, store } }

describe('machine and supervisor config parsers', () => {
  it('reads machines, drops unreadable rows and repeated ids, and defaults safely', () => {
    const machines = parseMachines({ machines: [{ id: 'm1', label: 'Mac', health: 'online', read_only: false, models_supported: true, workspace_ids: ['w1', 7, '', 'w2'] }, { id: 'm1', label: 'duplicate' }, { label: 'no id' }, 'junk', { id: 'm2', health: 'bogus' }] })
    expect(machines.map(m => m.id)).toEqual(['m1', 'm2'])
    expect(machines[0]).toMatchObject({ label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: ['w1', 'w2'] })
    expect(machines[1]).toMatchObject({ label: 'm2', health: 'stale', readOnly: false, modelsSupported: false, workspaceIds: [] })
    expect(parseMachines({ machines: 'nope' })).toEqual([])
  })
  it('reads a configured answer and keeps the effort null when none is set', () => {
    expect(parseSupervisorConfig(CONFIGURED)).toEqual({ status: 'configured', canEdit: true, config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'sonnet', effort: 'high' } })
    expect(parseSupervisorConfig({ ...CONFIGURED, config: { ...CONFIGURED.config, effort: null } }).config?.effort).toBeNull()
  })
  it('treats an unknown status as invalid, never grants editing by default, and ignores a half-written config', () => {
    expect(parseSupervisorConfig({ status: 'weird', can_edit: 'yes' })).toEqual({ status: 'invalid', canEdit: false })
    expect(parseSupervisorConfig(undefined)).toEqual({ status: 'invalid', canEdit: false })
    const partial = parseSupervisorConfig({ status: 'configured', config: { machine_id: 'm1', profile: 'work' }, message: 'm' })
    expect([partial.config, partial.message]).toEqual([undefined, 'm'])
  })
  it('reads options, dedupes, accepts plain-string efforts and rejects an answer without a machine', () => {
    const options = parseSupervisorOptions({
      machine_id: 'm1', profile: 'work', model: 'sonnet', default_effort: 'low',
      profiles: [{ name: 'work', label: 'Work', provider: 'anthropic', default_model: 'sonnet' }, { name: 'work' }, { label: 'no name' }],
      models: [{ id: 'sonnet', label: 'Sonnet' }, { id: 'sonnet' }, { id: 'opus' }, 3],
      efforts: [{ effort: 'low', description: 'Fast' }, 'high', { effort: 'low' }, {}],
    })
    expect(options).toEqual({ machineId: 'm1', profile: 'work', model: 'sonnet', defaultEffort: 'low', profiles: [{ name: 'work', label: 'Work', provider: 'anthropic', defaultModel: 'sonnet' }], models: [{ id: 'sonnet', label: 'Sonnet' }, { id: 'opus', label: 'opus' }], efforts: [{ effort: 'low', description: 'Fast' }, { effort: 'high' }] })
    expect(parseSupervisorOptions({ profiles: [] })).toBeUndefined()
    expect(parseSupervisorOptions({ machine_id: 'm1' })).toMatchObject({ profiles: [], models: [], efforts: [], defaultEffort: null })
  })
})

describe('supervisor config reducer', () => {
  it('applies a config_changed view and clears stale errors', () => {
    let s = reduceHub(reduceHub(initialHubState(), { type: 'supervisorConfig', patch: { phase: 'error', error: 'boom' } }), { type: 'supervisorConfig', patch: { saveError: 'nope' } })
    s = reduceHub(s, { type: 'supervisorConfigView', view: parseSupervisorConfig(CONFIGURED) })
    expect(s.supervisorConfig).toMatchObject({ phase: 'ready', status: 'configured', canEdit: true, saving: false })
    expect([s.supervisorConfig.config?.model, s.supervisorConfig.error, s.supervisorConfig.saveError]).toEqual(['sonnet', undefined, undefined])
    s = reduceHub(s, { type: 'supervisorConfigView', view: parseSupervisorConfig({ status: 'unconfigured', can_edit: false }) })
    expect([s.supervisorConfig.status, s.supervisorConfig.config, s.supervisorConfig.canEdit]).toEqual(['unconfigured', undefined, false])
  })
  it('keeps option lists when only the loading state changes', () => {
    const options = parseSupervisorOptions({ machine_id: 'm1', profiles: [{ name: 'work' }] })!
    const s = reduceHub(reduceHub(initialHubState(), { type: 'supervisorConfigOptions', state: { phase: 'ready', options } }), { type: 'supervisorConfig', patch: { saving: true } })
    expect(s.supervisorConfig.options.options).toBe(options); expect(s.supervisorConfig.saving).toBe(true)
  })
})

describe('supervisor config controller', () => {
  it('handles the supervisor.config_changed event without asking again', () => {
    const { fake, store } = startFake(); fake.notice('supervisor.config_changed', CONFIGURED)
    expect(store.getSnapshot().supervisorConfig).toMatchObject({ status: 'configured', canEdit: true })
    expect(store.getSnapshot().supervisorConfig.config?.machineLabel).toBe('Mac'); expect(fake.requests).toEqual([])
  })
  it('XERXES stays "working" from the Hub\'s activity event until it says idle or the reply lands', () => {
    const { fake, store } = startFake(), working = () => store.getSnapshot().supervisor.working
    expect(working()).toBeFalsy()
    fake.notice('supervisor.thread_event', { activity: 'working' }); expect(working()).toBe(true)
    fake.notice('supervisor.thread_event', { message: { id: 'u1', role: 'user', text: 'hi', at: new Date().toISOString() } }); expect(working()).toBe(true)
    fake.notice('supervisor.thread_event', { message: { id: 'x1', role: 'xerxes', text: 'hello', at: new Date().toISOString() } }); expect(working()).toBe(false)
    fake.notice('supervisor.thread_event', { activity: 'working' }); fake.notice('supervisor.thread_event', { activity: 'idle' }); expect(working()).toBe(false)
    fake.notice('supervisor.thread_event', { activity: 'working' })
    fake.notice('supervisor.thread_event', { message: { id: 's1', role: 'system', text: 'XERXES stopped: provider failed', at: new Date().toISOString() } }); expect(working()).toBe(false)
  })
  it('asks the Hub again when a config_changed payload is unreadable', () => {
    const { fake } = startFake(); fake.notice('supervisor.config_changed', { status: 'weird' }); expect(fake.requests).toEqual(['supervisor.config.get'])
  })
  it('loads machines, config and options and saves a choice with the exact wire arguments', async () => {
    const h = harness()
    h.hub.handlers.set('hub.workspaces.list', () => ({ workspaces: [] }))
    h.hub.handlers.set('hub.machines.list', () => ({ machines: [{ id: 'm1', label: 'Mac', health: 'online', models_supported: true, workspace_ids: ['w1'] }] }))
    h.hub.handlers.set('supervisor.config.get', () => ({ status: 'unconfigured', can_edit: true }))
    h.hub.handlers.set('supervisor.config.options', () => ({ machine_id: 'm1', profiles: [{ name: 'work', default_model: 'sonnet' }], models: [{ id: 'sonnet' }], efforts: [{ effort: 'high' }], default_effort: null }))
    h.hub.handlers.set('supervisor.config.set', () => CONFIGURED)
    const store = createHubStore(), controller = createHubController({ connection: h.conn, store })
    controller.start(); await settle(); h.hub.socket(0).open(); await settle()
    expect(store.getSnapshot().machines).toMatchObject({ phase: 'ready', list: [{ id: 'm1', label: 'Mac' }] })
    await controller.supervisorConfigGet(); expect(store.getSnapshot().supervisorConfig).toMatchObject({ status: 'unconfigured', canEdit: true, phase: 'ready' })
    await controller.supervisorConfigOptions({ machineId: 'm1', profile: 'work' })
    expect(h.hub.all('supervisor.config.options')[0]?.params).toEqual({ machine_id: 'm1', profile: 'work' })
    expect(store.getSnapshot().supervisorConfig.options.options?.profiles[0]?.name).toBe('work')
    expect(await controller.supervisorConfigSet({ machineId: 'm1', profile: 'work', model: 'sonnet', effort: 'high' })).toBe(true)
    expect(h.hub.all('supervisor.config.set')[0]?.params).toEqual({ machine_id: 'm1', profile: 'work', model: 'sonnet', effort: 'high' })
    expect(store.getSnapshot().supervisorConfig).toMatchObject({ status: 'configured', saving: false })
  })
  it('keeps a refused save visible and never reports success', async () => {
    const h = await createLiveMobileHarness(hub => { hub.handlers.set('supervisor.config.set', () => ({ __error: { code: 'forbidden', message: 'Only the owner can do this.' } })) }, { start: true })
    expect(await h.controller.supervisorConfigSet({ machineId: 'm1', profile: 'work', model: 'sonnet', effort: null })).toBe(false)
    expect(h.store.getSnapshot().supervisorConfig).toMatchObject({ saving: false, saveError: 'Only the owner can do this.' })
  })
  it('treats an older Hub without these methods as "ungrouped, nothing to edit"', async () => {
    const h = await createLiveMobileHarness(hub => { hub.handlers.set('hub.machines.list', () => ({ __error: { code: 'invalid_request', message: 'unknown hub method' } })) }, { start: true })
    await h.controller.machinesList(); expect(h.store.getSnapshot().machines).toEqual({ phase: 'ready', list: [] })
  })
  it("shows an 'unconfigured' submit error as a prompt to choose a model", async () => {
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('supervisor.thread.open', () => ({ thread_id: 't1', messages: [], confirmations: [], config_status: 'unconfigured' }))
      hub.handlers.set('supervisor.config.get', () => ({ status: 'unconfigured', can_edit: true }))
      hub.handlers.set('supervisor.message.submit', () => ({ __error: { code: 'unconfigured', message: "Choose XERXES's model in XERXES settings" } }))
    }, { start: true })
    await h.controller.supervisorOpen(); await settle(); expect(h.store.getSnapshot().supervisorConfig.status).toBe('unconfigured')
    expect(await h.controller.supervisorSend('hello')).toBe(false)
    const { supervisor, supervisorConfig } = h.store.getSnapshot()
    expect([supervisor.error, supervisor.busy, supervisorConfig.status]).toEqual([UNCONFIGURED_PROMPT, false, 'unconfigured'])
  })
})
