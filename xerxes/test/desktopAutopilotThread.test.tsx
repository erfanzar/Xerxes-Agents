// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { parseAutopilotRow } from '../src/client/hubParsers.js'
import { autopilotPendingCount, autopilotThreadAvailable, initialHubState, initialSupervisorConfig, type AutopilotThreadState, type HubState } from '../src/client/hubStore.js'
import type { AutopilotRow } from '../src/client/hubTypes.js'
import { AutopilotEditor } from '../src/desktop/renderer/AutopilotPanel.js'
import { SupervisorView, type SupervisorViewProps } from '../src/desktop/renderer/SupervisorPage.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const row = (patch: Record<string, unknown> = {}): AutopilotRow => {
  const p = parseAutopilotRow({ workspace_id: 'w1', label: 'One · app', enabled: true, instruction: '', expires_at: '2099-01-01T00:00:00.000Z', enabled_by: { id: 'u1', name: 'Ann' }, updated_at: '2026-10-24T10:00:00.000Z', active: true, ...patch })
  if (!p) throw new Error('fixture row is malformed')
  return p
}
const PENDING = { id: 'p1', tool: 'task.start', summary: 'Start a task', targets: [] as string[], state: 'pending' as const }
const AUTO = { id: 'a1', tool: 'task.steer', summary: 'Steer it', targets: [] as string[], state: 'confirmed' as const, auto: true, confirmedBy: 'Ann' }
const hub = (o: { canEdit?: boolean; rows?: AutopilotRow[]; thread?: Partial<AutopilotThreadState>; self?: string | undefined } = {}): HubState => ({
  ...initialHubState(), connection: { state: 'live' },
  ...('self' in o ? (o.self === undefined ? {} : { selfUserId: o.self }) : { selfUserId: 'u1' }),
  supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [] },
  supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'configured', canEdit: true, config: { machineId: 'm1', machineLabel: 'Mac', profile: 'work', model: 'model-a', effort: 'high' } },
  autopilot: { phase: 'ready', canEdit: o.canEdit ?? true, rows: o.rows ?? [row()], unsupported: false },
  autopilotThread: { phase: 'ready', messages: [], confirmations: [PENDING, AUTO], ...o.thread },
})
const view = (state: HubState, extra: Partial<SupervisorViewProps> = {}) => renderToStaticMarkup(createElement(SupervisorView, {
  state, hubLabel: 'hub.example.ts.net', now: Date.now(), onSend: async () => true, onRespond: noop, onReopen: noop,
  onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
  autopilotOpen: false, onAutopilotChange: noop, onSaveAutopilot: async () => true, onRetryAutopilot: noop,
  autopilotThreadOpen: false, onAutopilotThreadChange: noop, onRespondAutopilot: noop, ...extra,
}))

test('the owner with an active workspace gets an Autopilot thread switch with the pending-card badge', () => {
  expectMarkupContainsAll(view(hub()), ['aria-label="Superagent view"', 'aria-label="1 waiting for you"', 'aria-label="Message to Superagent"'])
  expect(autopilotPendingCount(hub())).toBe(1)
})

test('open, the thread shows pending cards with Confirm/Cancel and auto cards as done, in place of the shared chat', () => {
  const html = view(hub({ thread: { messages: [{ id: 'm1', role: 'system', text: 'Autopilot: woke for a question in “Fix tests”.', at: new Date().toISOString(), source: 'text' }] } }), { autopilotThreadOpen: true })
  expectMarkupContainsAll(html, ['aria-label="Autopilot activity"', 'class="xevent" data-tone="autopilot"', 'Autopilot: woke for a question', '>Confirm<', '>Cancel<', 'Task update sent automatically', 'Steer it', '<button type="button" aria-pressed="false">Chat</button>'])
  expect(html).not.toContain('Done automatically on behalf of Ann.')
  expect(html).not.toContain('aria-label="Message to Superagent"')
  expect(html.match(/<article class="action-card/g)).toHaveLength(1)
  expect(html).toMatch(/<button type="button" aria-pressed="true">Activity/)
})

test('a non-owner never gets the view', () => {
  const state = hub({ canEdit: false }), html = view(state, { autopilotThreadOpen: true })
  expect(autopilotThreadAvailable(state)).toBe(false)
  expect(html).not.toContain('aria-label="Superagent view"'); expect(html).not.toContain('waiting for you')
  expect(html).toContain('aria-label="Message to Superagent"')
})

test('no view without a known signed-in user, without an active workspace, or after the Hub said not_found', () => {
  for (const s of [hub({ self: undefined }), hub({ rows: [row({ active: false })], thread: { confirmations: [] } }), hub({ thread: { phase: 'hidden' } })]) {
    expect(autopilotThreadAvailable(s)).toBe(false)
  }
  expect(view(hub({ thread: { phase: 'hidden' } }), { autopilotThreadOpen: true })).not.toContain('aria-label="Superagent view"')
  expect(autopilotThreadAvailable(hub({ rows: [row({ active: false })] }))).toBe(true)
})

test('an expiry that has passed is not offered as "Keep current expiry" and says so', () => {
  const editor = (r: AutopilotRow) => renderToStaticMarkup(createElement(AutopilotEditor, { row: r, live: true, saving: false, onSave: async () => true, onDone: noop }))
  const html = editor(row({ expires_at: '2020-01-01T00:00:00.000Z', active: false }))
  expect(html).not.toContain('>Keep current expiry<')
  expectMarkupContainsAll(html, ['The previous expiry has passed', '>No expiry<', '>1 hour<', '>7 days<'])
  const live = editor(row())
  expect(live).toContain('>Keep current expiry<'); expect(live).not.toContain('The previous expiry has passed')
})
