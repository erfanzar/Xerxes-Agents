// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { UNCONFIGURED_PROMPT } from '../../client/hubController.js'
import type { HubState } from '../../client/hubStore.js'
import { ModelSheet } from '../components/ModelChooser.js'
import { ServicesProvider } from '../context.js'
import { OPTIONS, liveState, machine, summary, withSupervisorConfig, workspace } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'

const MACHINES = { phase: 'ready' as const, list: [machine('m1', 'Mac', ['w1']), machine('m2', 'Build server', ['w2'], { health: 'offline' })] }
const CHOICE = { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'opus', effort: 'high' }
const owner = (patch: Parameters<typeof withSupervisorConfig>[1] = {}): HubState =>
  ({ ...withSupervisorConfig(liveState(), { status: 'configured', canEdit: true, config: CHOICE, options: { phase: 'ready', options: { ...OPTIONS, model: 'opus' } }, ...patch }), machines: MACHINES })
const renderSheet = (state: HubState) => renderEl(<ServicesProvider services={makeServices(state, '/xerxes')}><ModelSheet onClose={() => undefined} /></ServicesProvider>)

describe('Xerxes tab model chooser', () => {
  it('shows XERXES · <model> · <effort> in the header', () => {
    expect(plain(render(owner(), '/xerxes'))).toContain('XERXES · opus · high')
    expect(plain(render(owner({ config: { ...CHOICE, effort: null } }), '/xerxes'))).toContain('XERXES · opus · default effort')
  })
  it('shows the chooser inline when unconfigured, with machine, profile, model and effort selects, and no env-var text', () => {
    const html = plain(render(owner({ status: 'unconfigured' as const, config: undefined as never }), '/xerxes'))
    for (const s of ["Choose XERXES's model", '<span>Machine</span>', '<span>Provider profile</span>', '<span>Model</span>', '<span>Thinking effort</span>', '>Save<', 'Work · anthropic', '>Opus<', 'Default (low)']) expect(html).toContain(s)
    expect(html.match(/<select/g)).toHaveLength(4); expect(html).not.toContain('XERXES_HUB_SUPERVISOR'); expect(html).not.toContain('Set these on the Hub machine')
  })
  it('does not show env-var instructions when the hub does not offer the supervisor', () => {
    const html = plain(render({ ...liveState(), supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } }, '/xerxes'))
    expect(html).toContain('Supervisor not available on this hub'); expect(html).not.toContain('XERXES_HUB_SUPERVISOR')
  })
  it('opens the same chooser in a sheet, filled from the options and disabled Save until a model is picked', () => {
    const html = renderSheet(owner())
    for (const s of ['role="dialog"', 'XERXES model', '>Mac<', '>Sonnet<', '>Opus<']) expect(html).toContain(s)
    expect(html).toMatch(/<option value="opus" selected/); expect(html).toMatch(/<option value="high"/); expect(html).not.toMatch(/<button type="submit"[^>]*disabled/)
    expect(renderSheet(owner({ status: 'unconfigured', config: undefined as never, options: { phase: 'loading' } }))).toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('shows save errors and an options error with a retry', () => {
    const html = plain(render(owner({ status: 'unconfigured' as const, config: undefined as never, saveError: 'The model is not available.', options: { phase: 'error', error: 'daemon offline' } }), '/xerxes'))
    for (const s of ['The model is not available.', 'Could not load the choices: daemon offline', 'Try again']) expect(html).toContain(s)
  })
  it('is read-only for non-owners: shows the current choice, no selects, no Save', () => {
    const html = plain(render(owner({ canEdit: false }), '/xerxes'))
    expect(html).toContain('Model (view)'); expect(html).not.toContain('<select'); expect(html).not.toContain('>Save<')
    const sheet = renderSheet(owner({ canEdit: false }))
    expect(sheet).toContain('Only the Hub owner can change'); expect(sheet).not.toContain('<select')
    for (const text of ['Mac', 'work', 'opus', 'high']) expect(sheet).toContain(`<dd>${text}</dd>`)
  })
  it('tells a non-owner that XERXES has no model yet', () => {
    const html = plain(render(owner({ status: 'unconfigured' as const, config: undefined as never, canEdit: false }), '/xerxes'))
    expect(html).toContain('The Hub owner chooses it'); expect(html).not.toContain('<select'); expect(html).not.toContain('>Save<')
  })
  it('points at the desktop app when no machine can run the model', () => {
    expect(plain(render({ ...owner({ status: 'unconfigured' as const, config: undefined as never }), machines: { phase: 'ready', list: [machine('m1', 'Mac', ['w1'], { modelsSupported: false })] } }, '/xerxes'))).toContain('link a machine')
  })
  it("turns an 'unconfigured' submit refusal into a prompt, beside the chooser", () => {
    const state = owner({ status: 'unconfigured' as const, config: undefined as never })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, error: UNCONFIGURED_PROMPT } }, '/xerxes'))
    expect(html).toContain("Choose XERXES's model first"); expect(html).toContain('<select')
  })
})

describe('Inbox machine grouping', () => {
  const tasks = [summary({ id: 'a', title: 'Mac task', workspaceId: 'w1' }), summary({ id: 'b', title: 'Server task', workspaceId: 'w2' }), summary({ id: 'c', title: 'Loose task', workspaceId: 'w3' })]
  const spaces = [workspace('w1', 'Mac · app'), workspace('w2', 'Build server · api'), workspace('w3', 'Orphan')]
  it('groups by machine when there is more than one, with leftovers last', () => {
    const html = plain(render({ ...liveState(tasks, spaces), machines: MACHINES }, '/'))
    for (const s of ['aria-label="Machine Mac"', 'aria-label="Machine Build server"', '>Other workspaces<']) expect(html).toContain(s)
    expect(html.indexOf('Machine Mac')).toBeLessThan(html.indexOf('Other workspaces'))
  })
  it('does not group with one machine or with none', () => {
    expect(plain(render({ ...liveState(tasks, spaces), machines: { phase: 'ready', list: [machine('m1', 'Mac', ['w1', 'w2', 'w3'])] } }, '/'))).not.toContain('aria-label="Machine')
    expect(plain(render(liveState(tasks, spaces), '/'))).not.toContain('aria-label="Machine')
  })
})
