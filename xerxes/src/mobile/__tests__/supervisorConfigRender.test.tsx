// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { UNCONFIGURED_PROMPT } from '../../client/hubController.js'
import type { HubState } from '../../client/hubStore.js'
import { ModelChooser } from '../components/ModelChooser.js'
import { ServicesProvider } from '../context.js'
import { OPTIONS, liveState, machine, summary, withSupervisorConfig, workspace } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'

const MACHINES = { phase: 'ready' as const, list: [machine('m1', 'Mac', ['w1']), machine('m2', 'Build server', ['w2'], { health: 'offline' })] }
const CHOICE = { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'opus', effort: 'high' }
const owner = (patch: Parameters<typeof withSupervisorConfig>[1] = {}): HubState =>
  ({ ...withSupervisorConfig(liveState(), { status: 'configured', canEdit: true, config: CHOICE, options: { phase: 'ready', options: { ...OPTIONS, model: 'opus' } }, ...patch }), machines: MACHINES })
const renderSheet = (state: HubState) => renderEl(<ServicesProvider services={makeServices(state, '/xerxes')}><ModelChooser /></ServicesProvider>)

describe('Xerxes tab model chooser', () => {
  it('shows <model> · <effort> under the Xerxes title', () => {
    expect(plain(render(owner(), '/xerxes'))).toContain('>opus · high<')
    expect(plain(render(owner({ config: { ...CHOICE, effort: null } }), '/xerxes'))).toContain('>opus · default effort<')
  })
  it('shows one step to the model page when unconfigured, and nothing that cannot work yet', () => {
    const html = plain(render(owner({ status: 'unconfigured' as const, config: undefined as never }), '/xerxes'))
    expect(html).toContain('Choose a model to start'); expect(html).toMatch(/<a href="\/model"[^>]*>Choose a model</)
    for (const s of ['<select', 'aria-label="Message to Xerxes"', 'What needs me right now?']) expect(html).not.toContain(s)
  })
  it('has machine, profile, model and effort selects, and no env-var text', () => {
    const html = plain(renderSheet(owner({ status: 'unconfigured' as const, config: undefined as never })))
    for (const s of ['<span>Machine</span>', '<span>Provider profile</span>', '<span>Model</span>', '<span>Thinking effort</span>', '>Save<', 'Work · anthropic', '>Opus<', 'Default (low)']) expect(html).toContain(s)
    expect(html.match(/<select/g)).toHaveLength(4); expect(html).not.toContain('XERXES_HUB_SUPERVISOR'); expect(html).not.toContain('Set these on the Hub machine')
  })
  it('does not show env-var instructions when the hub does not offer the supervisor', () => {
    const html = plain(render({ ...liveState(), supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } }, '/xerxes'))
    expect(html).toContain('Supervisor not available on this hub'); expect(html).not.toContain('XERXES_HUB_SUPERVISOR')
  })
  it('opens the same chooser on its own page, filled from the options and disabled Save until a model is picked', () => {
    const html = renderSheet(owner())
    for (const s of ['Xerxes model', '>Mac<', '>Sonnet<', '>Opus<']) expect(html).toContain(s)
    expect(html).toMatch(/<option value="opus" selected/); expect(html).toMatch(/<option value="high"/); expect(html).not.toMatch(/<button type="submit"[^>]*disabled/)
    expect(renderSheet(owner({ status: 'unconfigured', config: undefined as never, options: { phase: 'loading' } }))).toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('shows save errors and an options error with a retry', () => {
    const html = plain(renderSheet(owner({ status: 'unconfigured' as const, config: undefined as never, saveError: 'The model is not available.', options: { phase: 'error', error: 'daemon offline' } })))
    for (const s of ['The model is not available.', 'Could not load the choices: daemon offline', 'Try again']) expect(html).toContain(s)
  })
  it('is read-only for non-owners: shows the current choice, no selects, no Save', () => {
    const html = plain(render(owner({ canEdit: false }), '/xerxes'))
    expect(html).not.toContain('<select'); expect(html).not.toContain('>Save<')
    const sheet = renderSheet(owner({ canEdit: false }))
    expect(sheet).toContain('Only the Hub owner can change'); expect(sheet).not.toContain('<select')
    for (const text of ['Mac', 'work', 'opus', 'high']) expect(sheet).toContain(`<dd>${text}</dd>`)
  })
  it('tells a non-owner that Xerxes has no model yet', () => {
    const html = plain(render(owner({ status: 'unconfigured' as const, config: undefined as never, canEdit: false }), '/xerxes'))
    expect(html).toContain('The Hub owner chooses it'); expect(html).not.toContain('<select'); expect(html).not.toContain('>Save<')
  })
  it('points at the desktop app when no machine can run the model', () => {
    expect(plain(renderSheet({ ...owner({ status: 'unconfigured' as const, config: undefined as never }), machines: { phase: 'ready', list: [machine('m1', 'Mac', ['w1'], { modelsSupported: false })] } }))).toContain('link a machine')
  })
  it("turns an 'unconfigured' submit refusal into a prompt, beside the way to the model page", () => {
    const state = owner({ status: 'unconfigured' as const, config: undefined as never })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, error: UNCONFIGURED_PROMPT } }, '/xerxes'))
    expect(html).toContain("Choose Xerxes's model first"); expect(html).toContain('<a href="/model"')
  })
})

describe('grouping by machine', () => {
  const tasks = [summary({ id: 'a', title: 'Mac task', workspaceId: 'w1' }), summary({ id: 'b', title: 'Server task', workspaceId: 'w2' }), summary({ id: 'c', title: 'Loose task', workspaceId: 'w3' })]
  const spaces = [workspace('w1', 'Mac · app'), workspace('w2', 'Build server · api'), workspace('w3', 'Orphan')]
  it('names the workspace and machine on each row in Tasks', () => {
    const html = plain(render({ ...liveState(tasks, spaces), machines: MACHINES }, '/tasks'))
    for (const s of ['</span> · Mac · app</span>', '</span> · Build server · api</span>', '</span> · Orphan</span>']) expect(html).toContain(s)
  })
  it('groups the wide-screen list by machine when there is more than one, with leftovers last', () => {
    const html = plain(render({ ...liveState(tasks, spaces), machines: MACHINES }, '/'))
    for (const s of ['class="rail-group-title">Mac<', 'class="rail-group-title">Build server<', '>Other workspaces<']) expect(html).toContain(s)
    expect(html.indexOf('rail-group-title">Mac<')).toBeLessThan(html.indexOf('Other workspaces'))
  })
  it('does not group with one machine or with none', () => {
    expect(plain(render({ ...liveState(tasks, spaces), machines: { phase: 'ready', list: [machine('m1', 'Mac', ['w1', 'w2', 'w3'])] } }, '/'))).not.toContain('rail-group-title')
    expect(plain(render(liveState(tasks, spaces), '/'))).not.toContain('rail-group-title')
  })
})
