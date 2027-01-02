// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { describe, expect, it } from 'vitest'

import { AUTOPILOT_COMPOSER_HINT, AUTOPILOT_READ_ONLY_NOTE } from '../../client/autopilot.js'
import { parseAutopilotRow } from '../../client/hubParsers.js'
import type { AutopilotState, HubState } from '../../client/hubStore.js'
import type { AutopilotRow } from '../../client/hubTypes.js'
import { AutopilotBody, AutopilotEditor } from '../components/AutopilotSheet.js'
import { ServicesProvider } from '../context.js'
import { liveState, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'
import { makeAutopilotRowWire } from './support/mobileHarness.js'

const row = (patch: Record<string, unknown> = {}): AutopilotRow => parseAutopilotRow(makeAutopilotRowWire({ expires_at: '2099-01-01T00:00:00.000Z', ...patch }))!
const withAutopilot = (patch: Partial<AutopilotState>, base: HubState = withSupervisorConfig(liveState(), { status: 'configured', canEdit: true })): HubState =>
  ({ ...base, autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false, ...patch } })
const inApp = (state: HubState, element: ReactElement): string => plain(renderEl(<ServicesProvider services={makeServices(state, '/autopilot')}>{element}</ServicesProvider>))
const list = (state: HubState): string => inApp(state, <AutopilotBody />)
const editor = (r: AutopilotRow, state: HubState = withAutopilot({ rows: [r] })): string => inApp(state, <AutopilotEditor row={r} label={r.label} onClose={() => undefined} />)
const OFF = { enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null }

describe('Xerxes tab Autopilot', () => {
  it('lists Autopilot under You and says Off while nothing is active', () => {
    const html = plain(render(withAutopilot({ rows: [row({ active: false })] }), '/you'))
    expect(html).toContain('>Autopilot</span><span class="row-sub">Off<'); expect(html).not.toContain(AUTOPILOT_COMPOSER_HINT)
  })
  it('shows "Auto · N workspaces" when any workspace is active', () => {
    expect(plain(render(withAutopilot({ rows: [row(), row({ workspace_id: 'w2', label: 'Server' }), row({ workspace_id: 'w3', active: false })] }), '/you'))).toContain('>Auto · 2 workspaces<')
    expect(plain(render(withAutopilot({ rows: [row()] }), '/you'))).toContain('>Auto · 1 workspace<')
  })
  it('opens read-only for a non-owner and is hidden on a Hub without Autopilot', () => {
    expect(plain(render(withAutopilot({ canEdit: false, rows: [row()] }), '/autopilot'))).toContain(AUTOPILOT_READ_ONLY_NOTE)
    expect(plain(render(withAutopilot({ unsupported: true }), '/you'))).not.toContain('>Autopilot<')
  })
  it('renders an auto card as done, with who it acted for and no Confirm or Cancel', () => {
    const state = withAutopilot({ rows: [row()] })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'a1', tool: 'task.steer', summary: 'Steer the task: focus on tests', targets: ['One / First task'], state: 'confirmed', auto: true, confirmedBy: 'Ann' }] } }, '/xerxes'))
    expect(html).toContain('Xerxes did: task.steer: Steer the task: focus on tests')
    for (const s of ['Done automatically on behalf of Ann.', '>Confirm<', '>Cancel<', 'Nothing runs until you confirm']) expect(html).not.toContain(s)
    expect(plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'p1', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'pending' }] } }, '/xerxes'))).toContain('>Confirm<')
  })
  it('an auto card that failed says so instead of "done"', () => {
    const state = withAutopilot({ rows: [row()] })
    const html = plain(render({ ...state, supervisor: { ...state.supervisor, confirmations: [{ id: 'a2', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'failed', auto: true, confirmedBy: 'Ann', message: 'The task was already gone.' }] } }, '/xerxes'))
    expect(html).toContain('Xerxes failed: task.stop: Stop it (The task was already gone.)'); expect(html).not.toContain('Xerxes did:'); expect(html).not.toContain('Done automatically')
  })
})

describe('Autopilot page', () => {
  it('lists each workspace with its mode, and switches nothing on from the list itself', () => {
    const html = list(withAutopilot({ rows: [row(), row({ ...OFF, workspace_id: 'w2', label: 'Server' })] }))
    for (const s of ['>Mac · app</span><span class="row-sub">Auto · until ', '>Server</span><span class="row-sub">Off</span>']) expect(html).toContain(s)
    expect(html.match(/<button[^>]*aria-haspopup="dialog"/g)).toHaveLength(2)
    for (const s of ['role="switch"', '<textarea', '<select', AUTOPILOT_READ_ONLY_NOTE]) expect(html).not.toContain(s)
  })
  it('says what still needs a person, permissions first', () => {
    const html = list(withAutopilot({ rows: [row()] }))
    for (const s of ['What still needs you', 'Permission requests. Only people decide them', 'Risky actions. They always wait for your Confirm.', 'another workspace, Antigravity or a swarm', 'replacing a goal']) expect(html).toContain(s)
  })
  it('is read-only for a non-owner: the rows and the reason, nothing to open', () => {
    const html = list(withAutopilot({ canEdit: false, rows: [row()] }))
    for (const s of [AUTOPILOT_READ_ONLY_NOTE, '>Mac · app</span><span class="row-sub">Auto · until ', 'Turned on by Ann.', 'Keep going']) expect(html).toContain(s)
    expect(html).not.toContain('<button')
  })
  it('says "Off" for a row that is enabled but no longer active', () => {
    expect(list(withAutopilot({ rows: [row({ active: false })] }))).toContain('Off (expired or the owner changed)')
  })
  it('shows loading and a retryable error', () => {
    expect(list(withAutopilot({ phase: 'loading' }))).toContain('Reading Autopilot settings')
    const error = list(withAutopilot({ phase: 'error', error: 'timed out' }))
    expect(error).toContain('Could not read Autopilot: timed out'); expect(error).toContain('Try again')
  })
  it('puts All workspaces on top', () => {
    const all = row({ workspace_id: '*', label: 'All workspaces', instruction: '', expires_at: null })
    const html = list(withAutopilot({ all, rows: [row({ enabled: false, instruction: '', expires_at: null, enabled_by: null, via_all: true })] }))
    expect(html).toContain('Auto · all workspaces'); expect(html.indexOf('>All workspaces<')).toBeLessThan(html.indexOf('>Mac · app<'))
  })
  it('says so when no workspace is linked', () => { expect(list(withAutopilot({ rows: [] }))).toContain('No workspace is linked to this Hub yet.') })
})

describe('Autopilot editor', () => {
  it('shows mode, end time and instruction (max 2000) before anything is saved', () => {
    const html = editor(row())
    for (const s of ['maxLength="2000"', 'placeholder="Keep going until the goal is done; take the recommended option"', '>Keep current expiry<', 'runs commands and edits files without asking', 'Turned on by Ann.']) expect(html).toContain(s)
    for (const label of ['No expiry', '1 hour', '8 hours', '24 hours', '7 days']) expect(html).toContain(`>${label}<`)
    expect(html).toMatch(/aria-pressed="true"[^>]*><span>Auto</); expect(html).not.toMatch(/<button type="submit"[^>]*disabled/)
  })
  it('reads Off, never Auto, when nobody turned it on although the saved mode is auto', () => {
    const html = editor(row({ ...OFF, mode: 'auto' }))
    expect(html).toMatch(/aria-pressed="true"[^>]*><span>Off</); expect(html.match(/aria-pressed="true"/g)).toHaveLength(1)
    expect(editor(row({ mode: 'observe', expires_at: null }))).toMatch(/aria-pressed="true"[^>]*><span>Watch only</)
  })
  it('cannot switch one workspace off while All workspaces covers it', () => {
    const html = editor(row({ via_all: true }))
    expect(html).toContain('Turn off All workspaces first'); expect(html).toMatch(/<button[^>]*disabled[^>]*><span>Off</)
  })
  it('disables Save while offline and while that workspace is saving', () => {
    expect(editor(row(), { ...withAutopilot({ rows: [row()] }), connection: { state: 'reconnecting' } as HubState['connection'] })).toMatch(/<button type="submit"[^>]*disabled/)
    const saving = editor(row(), withAutopilot({ rows: [row()], savingId: 'w1' }))
    expect(saving).toContain('Saving…'); expect(saving).toMatch(/<button type="submit"[^>]*disabled/)
  })
})
