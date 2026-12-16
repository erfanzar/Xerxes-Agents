// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { AUTOPILOT_COMPOSER_HINT, AUTOPILOT_EXPLANATION, AUTOPILOT_READ_ONLY_NOTE, autopilotStatusInput, autopilotSummary } from '../src/client/autopilot.js'
import { parseAutopilotRow } from '../src/client/hubParsers.js'
import { initialHubState, initialSupervisorConfig, type AutopilotState, type HubState } from '../src/client/hubStore.js'
import type { AutopilotRow } from '../src/client/hubTypes.js'
import { ActionConfirmationCard } from '../src/desktop/renderer/ActionConfirmationCard.js'
import { AutopilotEditor } from '../src/desktop/renderer/AutopilotPanel.js'
import { SupervisorView, type SupervisorViewProps } from '../src/desktop/renderer/SupervisorPage.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }
const row = (patch: Record<string, unknown> = {}): AutopilotRow => {
  const parsed = parseAutopilotRow({ workspace_id: 'w1', label: 'One · app', enabled: true, instruction: 'Keep going', expires_at: '2099-01-01T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T10:00:00.000Z', active: true, ...patch })
  if (!parsed) throw new Error('fixture row is malformed')
  return parsed
}
const editorHtml = (r: AutopilotRow, o: { live?: boolean; saving?: boolean } = {}) =>
  renderToStaticMarkup(createElement(AutopilotEditor, { row: r, live: o.live ?? true, saving: o.saving ?? false, onSave: async () => true, onDone: noop }))
const state = (autopilot: Partial<AutopilotState> = {}, patch: Partial<HubState> = {}): HubState => ({
  ...initialHubState(), connection: { state: 'live' }, supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] },
  supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'configured', canEdit: true, config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'model-a', effort: 'high' } },
  autopilot: { phase: 'ready', canEdit: true, rows: [], unsupported: false, ...autopilot }, ...patch,
})
const view = (hub: HubState, extra: Partial<SupervisorViewProps> = {}) => renderToStaticMarkup(createElement(SupervisorView, {
  state: hub, hubLabel: 'hub.example.ts.net', now: Date.now(), onSend: async () => true, onRespond: noop, onReopen: noop,
  onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
  autopilotOpen: false, onAutopilotChange: noop, onSaveAutopilot: async () => true, onRetryAutopilot: noop, ...extra,
}))

test('the header has an Autopilot button beside Model, and no chip while nothing is active', () => {
  const html = view(state({ rows: [row({ active: false })] }))
  expect(html).toMatch(/<button[^>]*class="xpill"[^>]*aria-haspopup="dialog"[^>]*aria-expanded="false"[^>]*title="Autopilot: Off"/)
  expectMarkupContainsAll(html, ['<span class="xpill__name">Autopilot</span>', '>Model<', 'Private voice requests and background work need Auto to run without Confirm. Open Autopilot to choose a workspace.'])
  notContainsAll(html, ['Auto · ', AUTOPILOT_COMPOSER_HINT])
})

test('the page exposes the workspace switch directly and never guesses a workspace or offers it to viewers', () => {
  const off = row({ enabled: false, active: false, expires_at: null })
  expect(view(state({ rows: [off] }))).toMatch(/role="switch" aria-checked="false" aria-label="Turn on Autopilot for One · app"/)
  expect(view(state({ rows: [row()] }))).toMatch(/role="switch" aria-checked="true" aria-label="Turn off Autopilot for One · app"/)
  expect(view(state({ rows: [off], canEdit: false }))).not.toContain('role="switch"')
  const multi = view(state({ rows: [off, row({ workspace_id: 'two', active: false, enabled: false })] }))
  expect(multi).not.toContain('role="switch"')
  expect(multi).toContain('Off · Choose workspace')
  expect(view(state({ rows: [off], savingId: 'w1' }))).toMatch(/role="switch"[^>]*disabled/)
})

test('the chip counts only workspaces the Hub reports as active', () => {
  const one = view(state({ rows: [row(), row({ workspace_id: 'w2', active: false })] }))
  expect(one).toContain('title="Autopilot: Auto · 1 workspace"')
  expect(one).toMatch(/class="xpill" data-tone="on"[^>]*title="Autopilot: /)
  expect(view(state({ rows: [row(), row({ workspace_id: 'w2' })] }))).toContain('title="Autopilot: Auto · 2 workspaces"')
})

test('while Autopilot is on the composer hint says XERXES acts at once, except while another person is in the thread', () => {
  expect(view(state({ rows: [row()] }))).toContain(AUTOPILOT_COMPOSER_HINT)
  expectMarkupContainsAll(AUTOPILOT_COMPOSER_HINT, ['acts for you at once', 'another person'])
})

test('the owner gets a toggle, a 2000-character instruction box and the expiry choices per workspace', () => {
  const html = view(state({ rows: [row(), row({ workspace_id: 'w2', label: 'Two · api', enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null })] }), { autopilotOpen: true })
  expectMarkupContainsAll(html, ['aria-label="Autopilot"', AUTOPILOT_EXPLANATION, 'Only people can decide permission requests', 'World Watcher, Satrap, retried and unverified wakes also ask.', 'run commands', 'role="dialog"', 'aria-label="XERXES controls"', '<span>Model</span>', 'aria-label="Turn off Autopilot for One · app"', 'aria-label="Turn on Autopilot for Two · api"', 'One · app', 'Two · api', 'aria-expanded="true"'])
  expect(html).toMatch(/class="mtab xcontrols__tab is-on"[^>]*aria-current="page"><span>Autopilot</)
  notContainsAll(html, ['<span>Watch</span>', AUTOPILOT_READ_ONLY_NOTE])
  expect(html.match(/role="switch"/g)).toHaveLength(2)
  expect(html.match(/>Edit</g)).toHaveLength(2)
  const editor = editorHtml(row())
  expectMarkupContainsAll(editor, ['role="radiogroup"', '>Watch only<', '>Auto<', 'placeholder="Keep going until the goal is done; take the recommended option"', ...['No expiry', '1 hour', '8 hours', '24 hours', '7 days'].map(l => `>${l}<`)])
  expect(editor.match(/<textarea[^>]*maxLength="2000"/g)).toHaveLength(1)
  expect(editor).not.toMatch(/<button[^>]*disabled=""[^>]*>Save</)
})

test('closed, the controls dialog is not rendered and the conversation is untouched', () => {
  notContainsAll(view(state({ rows: [row()] })), ['role="dialog"', 'aria-label="XERXES controls"'])
})

test('a non-owner sees the rows and the reason, with no inputs and no Save', () => {
  const html = view(state({ canEdit: false, rows: [row()] }), { autopilotOpen: true })
  expectMarkupContainsAll(html, [AUTOPILOT_READ_ONLY_NOTE, 'Turned on by Ann.', 'Keep going'])
  const panel = /<section class="xap"[\s\S]*?<\/section>/.exec(html)?.[0] ?? ''
  expect(panel).toContain('Turned on by Ann.')
  notContainsAll(panel, ['<textarea', 'role="switch"', '<select', '>Save<'])
})

test('All workspaces sits on top with its own switch, and a row on only through it says so', () => {
  const all = row({ workspace_id: '*', label: 'All workspaces', instruction: '', expires_at: null })
  const html = view(state({ all, rows: [row({ enabled: false, instruction: '', expires_at: null, enabled_by: null, via_all: true })] }), { autopilotOpen: true })
  expectMarkupContainsAll(html, ['aria-label="Turn off Autopilot for All workspaces"', 'including ones you link later', 'Auto · all workspaces', 'title="Autopilot: Auto · all workspaces"'])
  expect(html.indexOf('All workspaces')).toBeLessThan(html.indexOf('One · app'))
})

const checkedRadio = (html: string): string[] => [...html.matchAll(/role="radio" aria-checked="true"[^>]*>([^<]+)</g)].map(m => m[1]!)
/** What the Hub sends for a workspace nobody configured: off, with the default saved mode. */
const untouched = (patch: Record<string, unknown> = {}) => row({ enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null, mode: 'auto', ...patch })

test('Autopilot that was never turned on reads Off everywhere, although the saved mode is auto', () => {
  const off = state({ all: untouched({ workspace_id: '*', label: 'All workspaces' }), rows: [untouched()] })
  const panel = /<section class="xap"[\s\S]*?<\/section>/.exec(view(off, { autopilotOpen: true }))![0]
  expect(checkedRadio(panel)).toEqual(['Off'])
  expect(panel).toContain('<span class="xap__meta">Off</span>')
  const header = view(off)
  expect(header).toContain('title="Autopilot: Off"')
  expect(header).toContain('<span>One · app</span>Off<button')
  expect(header).not.toMatch(/>Auto</)
})

test('Off, Auto and Watch only are told apart for All, each row, the header and the editor', () => {
  for (const [mode, label] of [['auto', 'Auto'], ['observe', 'Watch only']] as const) {
    const all = row({ workspace_id: '*', label: 'All workspaces', instruction: '', expires_at: null, mode })
    const html = view(state({ all, rows: [untouched({ active: true, via_all: true, mode })] }), { autopilotOpen: true })
    expect(checkedRadio(html)).toEqual([label])
    expectMarkupContainsAll(html, [`title="Autopilot: ${label} · all workspaces"`, `<span class="xap__meta">${label} · all workspaces</span>`])
    expect(checkedRadio(editorHtml(row({ mode, expires_at: null })))[0]).toBe(label)
  }
  expect(checkedRadio(editorHtml(untouched()))[0]).toBe('Off')
})

test('choosing a mode turns Autopilot on, and Off keeps the saved mode', () => {
  const now = Date.parse('2026-12-15T12:00:00.000Z'), all = untouched({ workspace_id: '*' })
  expect(autopilotStatusInput(all, 'auto', now)).toEqual({ workspaceId: '*', enabled: true, mode: 'auto', expiresAt: null })
  expect(autopilotStatusInput(untouched({ expires_at: '2026-12-01T00:00:00.000Z' }), 'observe', now)).toEqual({ workspaceId: 'w1', enabled: true, mode: 'observe', expiresAt: null })
  expect(autopilotStatusInput(row(), 'observe', now)).toEqual({ workspaceId: 'w1', enabled: true, mode: 'observe' })
  expect(autopilotStatusInput(row(), 'off', now)).toEqual({ workspaceId: 'w1', enabled: false })
})

test('the summary names a workspace whose own mode differs from All workspaces', () => {
  const all = row({ workspace_id: '*', mode: 'auto' })
  expect(autopilotSummary([row({ mode: 'observe' }), row({ workspace_id: 'w2', via_all: true })], all)).toBe('Auto · all workspaces, Watch only · 1 workspace')
  expect(autopilotSummary([row()], { ...all, mode: 'observe' })).toBe('Watch only · all workspaces, Auto · 1 workspace')
  expect(autopilotSummary([untouched()], untouched({ workspace_id: '*' }))).toBeUndefined()
})

test('a row that is enabled but not active reads as Off, never On', () => {
  const html = view(state({ canEdit: false, rows: [row({ active: false })] }), { autopilotOpen: true })
  expect(html).toContain('Off (expired or the owner changed)')
  expect(html).not.toContain('Auto · ')
})

test('Save is disabled while offline or while that workspace saves', () => {
  expect(editorHtml(row(), { live: false })).toMatch(/<button[^>]*disabled=""[^>]*>Save</)
  expect(editorHtml(row(), { saving: true })).toMatch(/<button[^>]*disabled=""[^>]*>Saving…</)
  expect(view(state({ rows: [row()] }, { connection: { state: 'reconnecting', attempt: 1 } as HubState['connection'] }), { autopilotOpen: true })).toMatch(/<button[^>]*role="switch"[^>]*disabled=""/)
})

test('loading, a retryable read error, a save error and an empty list are all stated', () => {
  expect(view(state({ phase: 'loading', rows: [] }), { autopilotOpen: true })).toContain('Reading Autopilot settings')
  expectMarkupContainsAll(view(state({ phase: 'error', error: 'timed out' }), { autopilotOpen: true }), ['Could not read Autopilot: timed out', '>Try again<'])
  expect(view(state({ rows: [row()], saveError: 'Only the Hub owner can do this.' }), { autopilotOpen: true })).toContain('Only the Hub owner can do this.')
  expect(view(state({ rows: [] }), { autopilotOpen: true })).toContain('No workspace is linked to this Hub yet.')
})

test('a Hub without Autopilot has no Autopilot control at all', () => {
  notContainsAll(view(state({ unsupported: true }), { autopilotOpen: true }), ['>Autopilot<', 'aria-label="Autopilot"'])
})

test('an auto card is a record: done on behalf of the owner, no Confirm or Cancel', () => {
  const item = { id: 'a1', tool: 'task.steer', summary: 'Steer the task: focus on tests', targets: ['One / First task'], state: 'confirmed' as const, auto: true, confirmedBy: 'Ann' }
  const html = renderToStaticMarkup(createElement(ActionConfirmationCard, { item, canAct: true, onRespond: noop }))
  expectMarkupContainsAll(html, ['XERXES did: task.steer', 'Done automatically on behalf of Ann.', 'data-auto="true"'])
  notContainsAll(html, ['>Confirm<', '>Cancel<', 'Nothing runs until you confirm'])
  expect(renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { ...item, confirmedBy: undefined } as never, canAct: true, onRespond: noop }))).toContain('Done automatically by Autopilot.')
})

test('an auto card that failed shows the error, not "done"', () => {
  const html = renderToStaticMarkup(createElement(ActionConfirmationCard, { item: { id: 'a2', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'failed' as const, auto: true, confirmedBy: 'Ann', message: 'The task was already gone.' }, canAct: true, onRespond: noop }))
  expectMarkupContainsAll(html, ['role="alert"', 'The task was already gone.'])
  expect(html).not.toContain('Done automatically')
})

test('an ordinary pending card still asks for Confirm, even while Autopilot is on', () => {
  expectMarkupContainsAll(view(state({ rows: [row()] }, { supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [{ id: 'p1', tool: 'task.stop', summary: 'Stop it', targets: [], state: 'pending' }] } })), ['>Confirm<', '>Cancel<'])
})
