// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { AUTOPILOT_COMPOSER_HINT, AUTOPILOT_EXPLANATION, AUTOPILOT_READ_ONLY_NOTE } from '../../client/autopilot.js'
import { parseAutopilotRow } from '../../client/hubParsers.js'
import type { AutopilotState, HubState } from '../../client/hubStore.js'
import type { AutopilotRow } from '../../client/hubTypes.js'
import { AutopilotSheet } from '../components/AutopilotSheet.js'
import { ServicesProvider } from '../context.js'
import { liveState, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'
import { makeAutopilotRowWire } from './support/mobileHarness.js'

const row = (patch: Record<string, unknown> = {}): AutopilotRow => parseAutopilotRow(makeAutopilotRowWire({ expires_at: '2099-01-01T00:00:00.000Z', ...patch }))!
const withAutopilot = (patch: Partial<AutopilotState>, base: HubState = withSupervisorConfig(liveState(), { status: 'configured', canEdit: true })): HubState =>
  ({ ...base, autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false, ...patch } })
const sheet = (state: HubState) => renderEl(<ServicesProvider services={makeServices(state, '/xerxes')}><AutopilotSheet onClose={() => undefined} /></ServicesProvider>)

describe('Xerxes tab Autopilot', () => {
  it('offers an Autopilot button and no chip while nothing is active', () => {
    const html = plain(render(withAutopilot({ rows: [row({ active: false })] }), '/xerxes'))
    expect(html).toContain('>Autopilot<'); expect(html).not.toContain('Autopilot: '); expect(html).not.toContain(AUTOPILOT_COMPOSER_HINT)
  })
  it('shows "Autopilot: Auto · N workspaces" and the no-confirmation note when any workspace is active', () => {
    const html = plain(render(withAutopilot({ rows: [row(), row({ workspace_id: 'w2', label: 'Server' }), row({ workspace_id: 'w3', active: false })] }), '/xerxes'))
    for (const s of ['Autopilot: Auto · 2 workspaces', 'Permissions stay human-only except for eligible Plan ready cards', 'risky actions always need the owner’s Confirm']) expect(html).toContain(s)
    expect(plain(render(withAutopilot({ rows: [row()] }), '/xerxes'))).toContain('Autopilot: Auto · 1 workspace<')
  })
  it('labels the button "(view)" for a non-owner and hides it on a Hub without Autopilot', () => {
    expect(plain(render(withAutopilot({ canEdit: false, rows: [row()] }), '/xerxes'))).toContain('Autopilot (view)')
    const old = plain(render(withAutopilot({ unsupported: true }), '/xerxes'))
    expect(old).not.toContain('>Autopilot<'); expect(old).not.toContain('Autopilot (view)')
  })
  it('renders an auto card as done, with who it acted for and no Confirm or Cancel', () => {
    const state = withAutopilot({ rows: [row()] })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'a1', tool: 'task.steer', summary: 'Steer the task: focus on tests', targets: ['One / First task'], state: 'confirmed', auto: true, confirmedBy: 'Ann' }] } }, '/xerxes'))
    expect(html).toContain('XERXES did: task.steer: Steer the task: focus on tests')
    for (const s of ['Done automatically on behalf of Ann.', '>Confirm<', '>Cancel<', 'Nothing runs until you confirm']) expect(html).not.toContain(s)
    expect(plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'p1', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'pending' }] } }, '/xerxes'))).toContain('>Confirm<')
  })
  it('an auto card that failed says so instead of "done"', () => {
    const state = withAutopilot({ rows: [row()] })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'a2', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'failed', auto: true, confirmedBy: 'Ann', message: 'The task was already gone.' }] } }, '/xerxes'))
    expect(html).toContain('XERXES failed: task.stop: Stop it (The task was already gone.)'); expect(html).not.toContain('XERXES did:'); expect(html).not.toContain('Done automatically')
  })
})

describe('Autopilot sheet', () => {
  it('lets the owner switch each workspace, write an instruction (max 2000) and pick an expiry', () => {
    const html = sheet(withAutopilot({ rows: [row(), row({ workspace_id: 'w2', label: 'Server', enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null })] }))
    for (const s of ['role="dialog"', AUTOPILOT_EXPLANATION, 'Only people can decide permission requests other than eligible Plan ready cards', 'World Watcher, Satrap, retried and unverified wakes also ask.', 'maxLength="2000"', 'placeholder="Keep going until the goal is done; take the recommended option"', '>Keep current expiry<', '<strong>Mac · app</strong><span class="block-meta">Auto · until', '<strong>Server</strong><span class="block-meta">Off</span>']) expect(html).toContain(s)
    for (const re of [/role="switch"/g, /<details class="ap-settings"/g, /<textarea/g]) expect(html.match(re)).toHaveLength(2)
    for (const label of ['No expiry', '1 hour', '8 hours', '24 hours', '7 days']) expect(html).toContain(`>${label}<`)
    expect(html).not.toContain(AUTOPILOT_READ_ONLY_NOTE); expect(html).not.toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('is read-only for a non-owner: the rows and the reason, no inputs, no Save', () => {
    const html = sheet(withAutopilot({ canEdit: false, rows: [row()] }))
    for (const s of [AUTOPILOT_READ_ONLY_NOTE, '<strong>Mac · app</strong><span class="block-meta">Auto · until', 'Turned on by Ann.', 'Keep going']) expect(html).toContain(s)
    for (const s of ['<textarea', 'role="switch"', '<select', '>Save<']) expect(html).not.toContain(s)
  })
  it('reads Off, never Auto, when nobody turned it on although the saved mode is auto', () => {
    const off = { enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null, mode: 'auto' }
    const html = sheet(withAutopilot({ all: row({ ...off, workspace_id: '*', label: 'All workspaces' }), rows: [row(off)] }))
    expect(html.match(/<option value="off" selected="">/g)).toHaveLength(2); expect(html).not.toContain('<option value="auto" selected="">')
    expect(html.match(/<span class="block-meta">Off<\/span>/g)).toHaveLength(2)
    expect(sheet(withAutopilot({ rows: [row({ mode: 'observe', expires_at: null })] }))).toContain('<span class="block-meta">Watch only · ')
  })
  it('says "Off" for a row that is enabled but no longer active', () => {
    expect(sheet(withAutopilot({ canEdit: false, rows: [row({ active: false })] }))).toContain('Off (expired or the owner changed)')
  })
  it('disables Save while offline and while that workspace is saving', () => {
    expect(sheet({ ...withAutopilot({ rows: [row()] }), connection: { state: 'reconnecting' } as HubState['connection'] })).toMatch(/<button type="submit"[^>]*disabled/)
    const saving = sheet(withAutopilot({ rows: [row()], savingId: 'w1' }))
    expect(saving).toContain('Saving…'); expect(saving).toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('shows loading, a retryable error and a save error', () => {
    expect(sheet(withAutopilot({ phase: 'loading' }))).toContain('Reading Autopilot settings')
    const error = sheet(withAutopilot({ phase: 'error', error: 'timed out' }))
    expect(error).toContain('Could not read Autopilot: timed out'); expect(error).toContain('Try again')
    expect(sheet(withAutopilot({ rows: [row()], saveError: 'Only the Hub owner can do this.' }))).toContain('Only the Hub owner can do this.')
  })
  it('puts All workspaces on top with its own switch', () => {
    const all = row({ workspace_id: '*', label: 'All workspaces', instruction: '', expires_at: null })
    const html = sheet(withAutopilot({ all, rows: [row({ enabled: false, instruction: '', expires_at: null, enabled_by: null, via_all: true })] }))
    expect(html).toContain('aria-label="Turn off Autopilot for All workspaces"'); expect(html).toContain('Auto · all workspaces')
    expect(html.indexOf('All workspaces')).toBeLessThan(html.indexOf('Mac · app'))
  })
  it('says so when no workspace is linked', () => { expect(sheet(withAutopilot({ rows: [] }))).toContain('No workspace is linked to this Hub yet.') })
})
