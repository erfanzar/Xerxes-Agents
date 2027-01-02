// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { parseSupervisorMessage, type SupervisorStep } from '../src/client/hubParsers.js'
import { initialHubState, initialSupervisorConfig, type HubState } from '../src/client/hubStore.js'
import { isoOr } from '../src/client/parse.js'
import { createLocalSuperagentSession, type DesktopDotEntry, type DesktopInboxEntry, type DesktopJobEntry, type DesktopMemoryEntry, type DesktopWatchEntry, type LocalDaemonBridge } from '../src/desktop/renderer/localSuperagentClient.js'
import { SuperagentAgentsPanel, SuperagentInboxPanel, SuperagentJobsPanel, SuperagentWatchesPanel } from '../src/desktop/renderer/SuperagentPanels.js'
import { SupervisorView, type SuperagentExtras } from '../src/desktop/renderer/SupervisorPage.js'
import { LiveSteps, ThreadMessages } from '../src/desktop/renderer/SupervisorThread.js'
import { panelAttachments, panelDraft } from '../src/desktop/renderer/panelDrafts.js'
import { supervisorSelection, type AttachmentResult } from '../src/desktop/superagentDrop.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const noop = (): void => {}
const plain = (html: string): string => html.replaceAll('<!-- -->', '')
const DOT_WIRE = { id: 'dot-1', name: 'demo-project-watcher', role: 'Monitor DemoProject releases', status: 'active', depth: 1, cadence_cron: '0 */2 * * *', silent_ticks: 3, wake_count: 5, memory_count: 2, created_at: '2026-12-08T20:00:00.000Z' }

function makeFakeBridge() {
  const calls: Array<{ method: string; params: Record<string, unknown> | undefined }> = []
  const listeners = new Set<(event: { type: string; payload: Record<string, unknown> }) => void>()
  const listByKind: Record<string, Record<string, unknown>> = {
    run_preview: { ok: true, kind: 'script', preview: 'echo first\\necho last', cwd: 'assets' },
    inbox: { ok: true, unread_count: 1, items: [{ id: 'inb-1', source_kind: 'dot', source_name: 'demo-project-watcher', kind: 'briefing', priority: 'normal', title: 'DemoProject v0.3.0 released', body: 'New tag detected.', read: false, created_at: '2026-12-08T21:10:00.000Z' }] },
    watches: { ok: true, watches: [{ id: 'w-1', name: 'DemoProject Releases', kind: 'github', target: 'demo-account/DemoProject#releases', cadence_seconds: 600, enabled: true, check_count: 4, change_count: 1 }] },
    memory: { ok: true, entries: [{ key: 'runtime', value: 'Bun only', scope: 'global' }] },
    schedules: { ok: true, schedules: [{ id: 'sc-1', cron: '0 9 * * *', prompt: 'Morning briefing', enabled: true }] },
    jobs: { ok: true, jobs: [{ id: 'job-1', title: 'Ship v0.8.73', status: 'running', workspace_label: 'Demo Workspace' }] },
    dots: { ok: true, dots: [] },
  }
  const bridge: LocalDaemonBridge = {
    async call(method, params) {
      calls.push({ method, params })
      if (method === 'superagent.open') return {
        ok: true, hostname: 'demo-host', config: { profile: 'anthropic', model: 'claude-sonnet-4-6', effort: 'high' },
        messages: [{ id: 'm1', role: 'xerxes', text: 'Ready locally.', at: '2026-12-08T21:00:00.000Z', source: 'text' }],
        confirmations: [], working: false, steps: [], workspaces: [{ id: 'ws1', label: 'Demo Workspace', session_count: 2 }],
        dots: [DOT_WIRE], inbox_unread: 2, active_dot: params?.dot_id === 'dot-1' ? DOT_WIRE : null,
        autopilot: { enabled: true, mode: 'auto' }, control: { revision: 1, paused: false, killed: false, usage: { actions: 2, wakes: 1, model_calls: 4, tokens: 1200, usd: null } },
      }
      if (method === 'superagent.send') return { ok: true, accepted: true, message_id: 'm2' }
      if (method === 'superagent.list') return listByKind[String(params?.kind)] ?? { ok: true }
      if (method === 'superagent.control') return { ok: true, unread_count: 0 }
      if (method === 'provider.list') return { ok: true, profiles: [{ name: 'anthropic', provider: 'anthropic', model: 'claude-sonnet-4-6' }] }
      if (method === 'model.catalog') return { ok: true, models: [{ id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6', supports_thinking: true }] }
      return { ok: true }
    },
    onEvent: handler => { listeners.add(handler); return () => { listeners.delete(handler) } },
  }
  return { bridge, calls, emit: (type: string, payload: Record<string, unknown>) => { for (const l of listeners) l({ type, payload }) } }
}

test('panel drafts survive navigation and a late failure preserves newer typing only in the original conversation', () => {
  const original = panelDraft('first')
  original.write('one')
  expect(panelDraft('first').read()).toBe('one')
  original.write('')
  panelDraft('second').write('two')
  panelDraft('first').write('three')
  original.restore('one')
  expect(panelDraft('first').read()).toBe('one\n\nthree')
  expect(panelDraft('second').read()).toBe('two')
  original.write('')
  panelDraft('second').write('')
})

test('refresh errors keep results, a failed read stays unread, and a retry clears only its panel error', async () => {
  const { bridge } = makeFakeBridge()
  let offline = false
  const session = createLocalSuperagentSession({ ...bridge, call: (method, params) => offline
    ? Promise.resolve({ ok: false, error: 'Offline' }) : bridge.call(method, params) })
  await Promise.all([session.loadInbox(), session.loadJobs(), session.loadWatches()])
  offline = true
  await Promise.all([session.loadInbox(), session.loadJobs(), session.loadWatches(), session.loadDots()])
  await session.markInboxRead('all')
  const s = session.getSnapshot()
  expect(s.inbox[0]?.read).toBe(false)
  expect(s.inboxUnread).toBe(1)
  expect(s.jobs).toHaveLength(1)
  expect(s.watches).toHaveLength(1)
  expect(s.panelErrors).toEqual({ dots: 'Offline', jobs: 'Offline', inbox: 'Offline', watches: 'Offline' })
  const html = renderToStaticMarkup(createElement(SuperagentInboxPanel, {
    items: [], error: 'Offline', unreadCount: 0, loading: false, now: 0,
    onMarkRead: noop, onGenerateBriefing: noop, onRefresh: noop,
  }))
  expect(html).toContain('role="alert"')
  expect(html).not.toContain('Your inbox is clear')
  offline = false
  await session.loadInbox()
  expect(session.getSnapshot().panelErrors.inbox).toBeUndefined()
  expect(session.getSnapshot().panelErrors.jobs).toBe('Offline')
  session.dispose()
})

test('events arriving during inbox refresh and mark all read stay visible and unread', async () => {
  const { bridge, emit } = makeFakeBridge()
  const list = Promise.withResolvers<unknown>(), mark = Promise.withResolvers<unknown>()
  const session = createLocalSuperagentSession({ ...bridge, call: method => method === 'superagent.list' ? list.promise : mark.promise })
  const incoming = (id: string, count: number) => emit('superagent_event', { kind: 'inbox', unread_count: count, item: { id, title: id, read: false } })
  const refresh = session.loadInbox()
  incoming('first', 1)
  list.resolve({ ok: true, items: [], unread_count: 0 })
  await refresh
  expect(session.getSnapshot().inboxUnread).toBe(1)
  const marking = session.markInboxRead('all')
  incoming('second', 2)
  mark.resolve({ ok: true, unread_count: 0 })
  await marking
  expect(session.getSnapshot().inbox.map(i => [i.id, i.read])).toEqual([['second', false], ['first', true]])
  expect(session.getSnapshot().inboxUnread).toBe(1)
  session.dispose()
})

test('Desktop shows saved limits, changes them, stops Xerxes and follows a change made on the phone', async () => {
  const { bridge, emit } = makeFakeBridge(), sent: unknown[] = []
  const usage = { actions: 2, wakes: 1, modelCalls: 4, tokens: 1200, usd: null }
  let control: Record<string, unknown> = { revision: 1, paused: false, killed: false, limits: { tokens: 5000 }, usage }, stale = false
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) => {
    if (method === 'superagent.list') return { ok: true, control }
    if (method !== 'superagent.safety') return bridge.call(method, params)
    sent.push(params)
    if (stale) throw new Error('Stale control revision')
    return { ok: true, control: control = { ...control, ...params, revision: Number(control.revision) + 1 } }
  } })
  const client = session.controlClient
  await client.load()
  expect(client.getSnapshot()).toMatchObject({ phase: 'ready', data: { revision: 1, limits: { tokens: 5000 } } })
  expect(await client.save({ limits: { tokens: 9000, actions: 3 } })).toBe(true)
  expect(client.getSnapshot()).toMatchObject({ phase: 'ready', data: { revision: 2, limits: { tokens: 9000, actions: 3 } } })
  expect(await client.save({ killed: true })).toBe(true)
  expect(client.getSnapshot().data?.killed).toBe(true)
  expect(sent).toEqual([{ limits: { tokens: 9000, actions: 3 }, revision: 1 }, { killed: true, revision: 2 }])
  emit('superagent_event', { kind: 'control', control: { revision: 7, paused: true, killed: false, limits: { wakes: 4 }, usage } })
  expect(client.getSnapshot()).toMatchObject({ phase: 'ready', data: { revision: 7, paused: true, limits: { wakes: 4 } } })
  // A refused change keeps what was shown and says why.
  stale = true
  expect(await client.save({ paused: false })).toBe(false)
  expect(client.getSnapshot()).toMatchObject({ phase: 'error', error: expect.stringContaining('Stale control revision'), data: { paused: true } })
  session.dispose()
})

test('Desktop follows the list of what needs the owner, and an older runtime is not an error', async () => {
  const { bridge, emit } = makeFakeBridge(), sent: unknown[] = []
  let answer: Record<string, unknown> = { ok: true, needs: [], hidden: [] }
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) => {
    if (method === 'superagent.needs') { sent.push(params); return answer }
    const reply = await bridge.call(method, params)
    return method === 'superagent.open' ? { ...reply as object, workspaces: [{ id: 'local', label: 'repo', project_dir: '/work/repo' }, { id: 'ssh:box', label: 'far', project_dir: '/srv/far' }] } : reply
  } })
  const { needsClient } = session
  await needsClient.load()
  expect(needsClient.getSnapshot()).toMatchObject({ phase: 'ready', items: [] })
  // Something changed in the runtime, or on the phone.
  answer = { ok: true, needs: [{ id: 'n1', kind: 'failed', title: 'Build', since: '2026-12-08T21:00:00.000Z', can_dismiss: true }], hidden: [] }
  emit('superagent_event', { kind: 'needs' }); await Bun.sleep(5)
  expect(needsClient.getSnapshot().items.map(i => i.id)).toEqual(['n1'])
  await needsClient.update({ id: 'n1', action: 'snooze', minutes: 60 })
  expect(sent.at(-1)).toEqual({ id: 'n1', action: 'snooze', minutes: 60 })
  answer = { ok: false, error: 'Unknown method: superagent.needs' }
  await needsClient.load()
  expect(needsClient.getSnapshot().phase).toBe('unsupported')
  // Only folders on this computer can be opened from here.
  await session.open()
  expect(session.getSnapshot().projectDirs).toEqual({ local: '/work/repo' })
  session.dispose()
})

test('a task in a project added while the page is open can be opened from Home', async () => {
  const { bridge } = makeFakeBridge(), added = 'ws-0123456789ab'
  let workspaces = [{ id: 'local', label: 'repo', project_dir: '/work/repo' }], opens = 0, wanted = added
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) => {
    if (method === 'superagent.needs') return { ok: true, needs: [{ id: 'n1', kind: 'failed', title: 'Build', since: '2026-12-08T21:00:00.000Z', can_dismiss: true, task_id: 't1', workspace_id: wanted }], hidden: [] }
    const reply = await bridge.call(method, params)
    if (method !== 'superagent.open') return reply
    opens += 1
    return { ...reply as object, workspaces }
  } })
  await session.open()
  workspaces = [...workspaces, { id: added, label: 'new', project_dir: '/work/new' }]
  await session.needsClient.load(); await Bun.sleep(5)
  expect(session.getSnapshot().projectDirs).toEqual({ local: '/work/repo', [added]: '/work/new' })
  // A project that stays unknown is looked up once, not on every read.
  wanted = 'ws-ffffffffffff'
  for (let i = 0; i < 3; i += 1) { await session.needsClient.load(); await Bun.sleep(5) }
  expect(opens).toBe(3)
  session.dispose()
})

test('a card snoozed on the phone leaves Home but can still be answered in the chat', () => {
  const card = { id: 'c1', tool: 'workspace.run', summary: 'Run workspace command: echo hi', targets: ['repo'], state: 'pending' as const }
  const base = initialHubState()
  const state: HubState = { ...base, connection: { state: 'live' }, supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'configured' }, supervisor: { phase: 'ready', busy: false, messages: [], confirmations: [card] } }
  const need = { id: 'card:c1', kind: 'card' as const, title: 'x', since: '2026-12-08T21:00:00.000Z', canDismiss: false, cardId: 'c1' }
  const extras = (hidden: boolean): SuperagentExtras => ({
    dots: [], activeDotId: null, activeDot: null, onSelectDot: noop, onControlDot: noop, onRefreshDots: noop,
    inbox: [], inboxUnread: 0, onMarkInboxRead: noop, onGenerateBriefing: noop, onRefreshInbox: noop,
    watches: [], memory: [], schedules: [], onControlWatch: noop, onControlSchedule: noop, onRefreshWatches: noop, jobs: [], onRefreshJobs: noop,
    needs: { phase: 'ready', items: hidden ? [] : [need], hidden: hidden ? [need] : [] }, onChangeNeed: noop,
  })
  const html = (hidden: boolean) => renderToStaticMarkup(createElement(SupervisorView, {
    state, superagent: extras(hidden), hubLabel: 'This Mac', now: 0, onSend: async () => true, onRespond: noop, onReopen: noop, onOpenSettings: noop,
    chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
  }))
  expect(html(false)).toContain('action-card'); expect(html(true)).not.toContain('action-card')
  // The full card can be put off here too, not only on the phone.
  expect(html(false)).toContain('>Snooze 1 hour<')
})

test('a schedule that paused itself says so and why, unlike one a person paused', async () => {
  const { bridge } = makeFakeBridge()
  const base = { cron_expr: '0 9 * * *', timezone: 'UTC', enabled: false }
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) => method === 'superagent.list' && params?.kind === 'schedules'
    ? { ok: true, schedules: [{ ...base, id: 's-auto', name: 'Build check', last_error: 'Reading a task summary failed: no such task', auto_paused: true }, { ...base, id: 's-hand', name: 'Quiet check' }] }
    : bridge.call(method, params) })
  await session.loadWatches()
  const { schedules } = session.getSnapshot()
  expect(schedules.map(s => s.autoPaused)).toEqual([true, undefined])
  const html = (openId: string, rows: typeof schedules) => plain(renderToStaticMarkup(createElement(SuperagentWatchesPanel, {
    watches: [], memory: [], schedules: rows, loading: false, now: 0, openId, onControlWatch: noop, onControlSchedule: noop, onRefresh: noop,
  })))
  expectMarkupContainsAll(html('s-auto', schedules.slice(0, 1)), ['Build check', 'Paused after repeated failures', 'no such task', '>Resume</button>', '>Remove…</button>'])
  const byHand = html('s-hand', schedules.slice(1))
  expect(byHand).toContain('Paused'); expect(byHand).not.toContain('repeated failures')
  expect(html('s-on', [{ ...schedules[1]!, id: 's-on', enabled: true }])).toContain('>Pause</button>')
  session.dispose()
})

test('pausing or removing a schedule is shown only once the runtime confirms it', async () => {
  const { bridge } = makeFakeBridge(), sent: unknown[] = []
  let rows = [{ id: 's-1', cron_expr: '0 9 * * *', name: 'Build check', enabled: true }], older = false
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) => {
    if (method === 'superagent.list' && params?.kind === 'schedules') return { ok: true, schedules: rows }
    if (method !== 'superagent.control') return bridge.call(method, params)
    sent.push(params)
    // A runtime from before this request ignores it and still answers ok.
    if (older) return { ok: true }
    const change = params?.schedule as { action: string; enabled?: boolean }
    rows = change.action === 'remove' ? [] : rows.map(r => ({ ...r, enabled: change.enabled === true }))
    return { ok: true, schedule: { id: 's-1' } }
  } })
  await session.loadWatches()
  await session.controlSchedule('s-1', 'toggle', false)
  expect(session.getSnapshot().schedules[0]?.enabled).toBe(false)
  older = true
  await session.controlSchedule('s-1', 'remove')
  expect(session.getSnapshot().schedules).toHaveLength(1)
  expect(session.getSnapshot().panelErrors.watches).toContain('Restart Xerxes')
  older = false
  await session.controlSchedule('s-1', 'remove')
  expect(session.getSnapshot().schedules).toEqual([])
  expect(session.getSnapshot().panelErrors.watches).toBeUndefined()
  expect(sent[0]).toEqual({ schedule: { id: 's-1', action: 'toggle', enabled: false } })
  session.dispose()
})

test('Stop refuses to target a missing Satrap even with an older runtime', async () => {
  const { bridge, calls, emit } = makeFakeBridge()
  const session = createLocalSuperagentSession(bridge)
  await session.selectDot('dot-1')
  emit('superagent_event', { kind: 'dots', dots: [] })
  expect(await session.cancel()).toBe(false)
  expect(calls.some(c => c.method === 'superagent.cancel')).toBe(false)
  session.dispose()
})

test('the latest open wins even when returning to the same conversation, including live events', async () => {
  const { bridge, emit } = makeFakeBridge()
  const old = Promise.withResolvers<unknown>(), dot = Promise.withResolvers<unknown>(), current = Promise.withResolvers<unknown>()
  const queue = [old, dot, current]
  const session = createLocalSuperagentSession({ ...bridge, call: () => queue.shift()!.promise })
  const first = session.open(), second = session.selectDot('dot-1'), third = session.selectDot(null)
  emit('superagent_event', { kind: 'status', working: true, working_since: 1796763600000 })
  emit('superagent_event', { kind: 'message', message: { id: 'm2', role: 'xerxes', text: 'New', at: '2026-12-08T21:15:00Z' } })
  emit('superagent_event', { kind: 'confirmation', confirmation: { id: 'c', state: 'cancelled' } })
  current.resolve({ ok: true, messages: [{ id: 'm1', text: 'First' }], confirmations: [{ id: 'c', state: 'pending' }] })
  await third
  old.resolve({ ok: true, messages: [{ id: 'stale', text: 'Old' }] })
  dot.reject(new Error('Unrelated Satrap failed'))
  await Promise.all([first, second])
  const view = session.getSnapshot().hub.supervisor
  expect(view.phase).toBe('ready')
  expect(view.workingSince).toBe(1796763600000)
  expect(view.messages.map(m => m.id)).toEqual(['m1', 'm2'])
  expect(view.confirmations[0]?.state).toBe('cancelled')
  session.dispose()
})

test('a late send cannot put an error in another conversation or restore an already accepted message', async () => {
  const { bridge } = makeFakeBridge()
  const pending = Promise.withResolvers<unknown>()
  const session = createLocalSuperagentSession({ ...bridge, call: (m, p) => m === 'superagent.send' ? pending.promise : bridge.call(m, p) })
  await session.open()
  const sent = session.send('one')
  const next = session.selectDot('dot-1')
  expect(session.getSnapshot().activeDot?.id).toBe('dot-1')
  await next
  pending.resolve({ accepted: false, error: 'First conversation only' })
  expect(await sent).toBe(false)
  expect(session.getSnapshot().hub.supervisor.error).toBeUndefined()
  session.dispose()
  const another = createLocalSuperagentSession(bridge)
  const accepted = another.send('two')
  another.dispose()
  expect(await accepted).toBe(true)
})

test('a pending decision accepts one click, recovers on failure, and respects a live result', async () => {
  const { bridge, emit } = makeFakeBridge()
  const failure = Promise.withResolvers<unknown>(), success = Promise.withResolvers<unknown>()
  const queue = [failure, success]
  const session = createLocalSuperagentSession({ ...bridge, call: (m, p) => m === 'superagent.respond' ? queue.shift()!.promise : bridge.call(m, p) })
  await session.open()
  const send = (state: string) => emit('superagent_event', { kind: 'confirmation', confirmation: { id: 'c', state } })
  const view = () => session.getSnapshot().hub.supervisor
  send('pending')
  const first = session.respond('c', 'confirm')
  await session.respond('c', 'confirm')
  expect(queue.length).toBe(1)
  expect(view().confirmations[0]?.state).toBe('confirming')
  failure.reject(new Error('Offline'))
  await first
  expect(view().confirmations[0]?.state).toBe('pending')
  expect(view().error).toContain('Offline')
  const second = session.respond('c', 'cancel')
  send('expired')
  success.resolve({ ok: true, state: 'cancelled' })
  await second
  expect(view().confirmations[0]?.state).toBe('expired')
  session.dispose()
})

test('a command preview stays local to the pending card and cannot undo a cancellation', async () => {
  const { bridge, emit } = makeFakeBridge()
  const session = createLocalSuperagentSession(bridge)
  await session.open()
  const send = (id: string, state: string) => emit('superagent_event', { kind: 'confirmation', confirmation: {
    id, tool: 'workspace.run', state, summary: 'Run workspace script: echo…', created_at: '2026-12-13T19:00:00Z', expires_at: 1800000000000,
  } })
  send('first', 'pending')
  send('second', 'pending')
  send('second', 'cancelled')
  await Promise.resolve()
  const [first, second] = session.getSnapshot().hub.supervisor.confirmations
  expect(first?.runPreview?.text).toContain('echo last')
  expect(first?.createdAt).toBe('2026-12-13T19:00:00Z')
  expect(first?.expiresAt).toBe(new Date(1800000000000).toISOString())
  expect(second?.state).toBe('cancelled')
  expect(second?.runPreview).toBeUndefined()
  session.dispose()
})

test('local Autopilot keeps the workspace switch distinct from All and shows only confirmed changes', async () => {
  const { bridge } = makeFakeBridge(), base = bridge.call
  const row = { enabled: false, active: false, instruction: '', expires_at: null, enabled_by: null, updated_at: null, mode: 'auto' }
  const all = { ...row, workspace_id: '*', label: 'All workspaces' }
  const workspace = { ...row, workspace_id: 'ws1', label: 'Repo', enabled: true, active: true }
  const settings = { can_edit: true, all, workspaces: [workspace] }
  const session = createLocalSuperagentSession({ ...bridge, async call(method, params) {
    if (method === 'superagent.open') return { ...await base(method, params) as object, autopilot_settings: settings }
    expect(method).toBe('superagent.control')
    expect(params).toEqual({ autopilot: { workspace_id: 'ws1', enabled: false } })
    if (!workspace.enabled) return { ok: false }
    workspace.enabled = false; workspace.active = false
    return { ok: true, autopilot: { enabled: false, mode: 'auto' }, autopilot_settings: settings }
  } })
  try {
    await session.open()
    expect(session.getSnapshot().hub.autopilot).toMatchObject({ rows: [{ workspaceId: 'ws1', active: true }], all: { active: false } })
    expect(await session.saveAutopilot({ workspaceId: 'ws1', enabled: false })).toBe(true)
    expect(session.getSnapshot().hub.autopilot.rows[0]?.active).toBe(false)
    expect(await session.saveAutopilot({ workspaceId: 'ws1', enabled: false })).toBe(false)
    expect(session.getSnapshot().hub.autopilot.saveError).toContain('not confirmed')
  } finally { session.dispose() }
})

test('an Autopilot event from expiry or another window replaces what the page shows', async () => {
  const { bridge, emit } = makeFakeBridge(), base = bridge.call
  const row = { workspace_id: '*', label: 'All workspaces', enabled: true, active: true, instruction: '', expires_at: null, enabled_by: null, updated_at: null, mode: 'auto' }
  const settings = { can_edit: true, all: row, workspaces: [] }
  const session = createLocalSuperagentSession({ ...bridge, call: async (method, params) =>
    method === 'superagent.open' ? { ...await base(method, params) as object, autopilot_settings: settings } : base(method, params) })
  try {
    await session.open()
    expect(session.getSnapshot().hub.autopilot.all?.active).toBe(true)
    emit('superagent_event', { kind: 'autopilot', autopilot: { enabled: false, mode: 'auto' }, autopilot_settings: { ...settings, all: { ...row, enabled: false, active: false } } })
    expect(session.getSnapshot().hub.autopilot.all).toMatchObject({ active: false, mode: 'auto' })
    emit('superagent_event', { kind: 'autopilot', autopilot_settings: { all: 'junk' } })
    expect(session.getSnapshot().hub.autopilot).toMatchObject({ phase: 'ready', all: { active: false } })
  } finally { session.dispose() }
})

test('createLocalSuperagentSession hydrates state, handles live superagent_event, and routes dot sends', async () => {
  const { bridge, calls, emit } = makeFakeBridge()
  const session = createLocalSuperagentSession(bridge)
  await session.open()
  const snap = session.getSnapshot()
  expect(snap.hostname).toBe('demo-host')
  expect(snap.hub.supervisor.phase).toBe('ready')
  expect(snap.hub.supervisor.messages).toHaveLength(1)
  expect(snap.hub.supervisorConfig.status).toBe('configured')
  expect(snap.hub.supervisorConfig.config?.model).toBe('claude-sonnet-4-6')
  expect(snap.dots).toHaveLength(1)
  expect(snap.inboxUnread).toBe(2)

  emit('superagent_event', { kind: 'message', message: { id: 'm-live', role: 'xerxes', text: 'Live delta landed.', at: '2026-12-08T21:15:00.000Z', source: 'text' } })
  expect(session.getSnapshot().hub.supervisor.messages.map(m => m.id)).toEqual(['m1', 'm-live'])
  const sending = session.send('Quick question')
  emit('superagent_event', { kind: 'status', working: true, working_since: 1796763600000 })
  expect(session.getSnapshot().hub.supervisor.workingSince).toBe(1796763600000)
  expect(session.getSnapshot().hub.supervisor.busy).toBe(true)
  emit('superagent_event', { kind: 'status', working: false })
  await sending
  expect(session.getSnapshot().hub.supervisor.busy).toBe(false)
  expect(session.getSnapshot().hub.supervisor.working).toBe(false)
  expect(session.getSnapshot().hub.supervisor.workingSince).toBeNull()
  await session.selectDot('dot-1')
  expect(session.getSnapshot().activeDot?.name).toBe('demo-project-watcher')
  await session.send('Check releases')
  expect(calls.at(-1)).toEqual({ method: 'superagent.send', params: { text: 'Check releases', dot_id: 'dot-1' } })

  emit('superagent_event', { kind: 'status', working: false })
  expect(session.getSnapshot().hub.supervisor.busy).toBe(true)
  emit('superagent_event', { kind: 'status', dot_id: 'dot-1', working: false })
  expect(session.getSnapshot().hub.supervisor.busy).toBe(false)
  await session.loadInbox()
  expect(session.getSnapshot().inbox).toHaveLength(1)
  await session.markInboxRead('inb-1')
  expect(session.getSnapshot().inboxUnread).toBe(0)
  expect(session.getSnapshot().inbox[0]?.read).toBe(true)
  await session.loadWatches()
  expect(session.getSnapshot().watches).toHaveLength(1)
  expect(session.getSnapshot().memory).toHaveLength(1)
  expect(session.getSnapshot().schedules).toHaveLength(1)
  await session.loadJobs()
  expect(session.getSnapshot().jobs).toHaveLength(1)
  await session.loadModelOptions({ machineId: 'local' })
  expect(session.getSnapshot().hub.supervisorConfig.options.options?.profiles[0]?.name).toBe('anthropic')
  expect(session.getSnapshot().hub.supervisorConfig.options.options?.models?.[0]?.id).toBe('claude-sonnet-4-6')
  session.dispose()
})

test('SupervisorView renders Home, Satraps, the Inbox unread badge, and the active Satrap context bar', () => {
  const dot: DesktopDotEntry = { id: 'dot-1', name: 'demo-project-watcher', role: 'Tracks DemoProject releases and CI regressions', status: 'active', depth: 1, cadenceCron: '0 */2 * * *', silentTicks: 4, wakeCount: 6, memoryCount: 3, createdAt: '2026-12-08T20:00:00.000Z' }
  const superagent: SuperagentExtras = {
    dots: [dot], activeDotId: dot.id, activeDot: dot, onSelectDot: noop, onControlDot: noop, onRefreshDots: noop,
    inbox: [], inboxUnread: 3, onMarkInboxRead: noop, onGenerateBriefing: noop, onRefreshInbox: noop,
    watches: [], memory: [], schedules: [], onControlWatch: noop, onRefreshWatches: noop, jobs: [], onRefreshJobs: noop,
  }
  const state: HubState = {
    ...initialHubState(), connection: { state: 'live' },
    supervisor: { phase: 'ready', busy: false, messages: [{ id: 'm1', role: 'xerxes', text: 'All green.', at: '2026-12-08T21:00:00.000Z', source: 'text' }], confirmations: [] },
    supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', status: 'configured', canEdit: true, config: { machineId: 'local', machineLabel: 'demo-host', profile: 'anthropic', model: 'claude-sonnet-4-6', effort: 'high' } },
  }
  const html = plain(renderToStaticMarkup(createElement(SupervisorView, {
    state, superagent, onSwitchHost: noop, hubLabel: 'demo-host', now: Date.parse('2026-12-08T21:30:00.000Z'),
    onSend: async () => true, onRespond: noop, onReopen: noop, onOpenSettings: noop, chooserOpen: false, onChooserChange: noop, onChooserShown: noop, onOptions: noop, onSaveModel: async () => true,
  })))
  expectMarkupContainsAll(html, ['>Satraps<span class="supervisor__count">1</span>', '>Inbox<span class="supervisor__badge" aria-label="3 unread">3</span>', '>Home<', '>Watches<', '>Jobs<', 'Main chat</button>', 'placeholder="Message demo-project-watcher…"', '<span class="xmsg__who">demo-project-watcher</span>'])
})

test('Superagent panels render Agents, Inbox, Watches/Memory, and Jobs cleanly', () => {
  const now = Date.parse('2026-12-08T22:00:00.000Z')
  const dot: DesktopDotEntry = { id: 'd1', name: 'ci-guard', role: 'Watch CI', status: 'active', depth: 1, cadenceCron: '*/30 * * * *', silentTicks: 2, wakeCount: 3, memoryCount: 1, createdAt: '2026-12-08T20:00:00.000Z' }
  const inboxItem: DesktopInboxEntry = { id: 'i1', sourceKind: 'dot', sourceName: 'ci-guard', kind: 'alert', priority: 'high', title: 'Build green', body: 'All checks passed.', read: false, createdAt: '2026-12-08T21:55:00.000Z' }
  const watch: DesktopWatchEntry = { id: 'w1', name: 'Repo', kind: 'github', target: 'demo-account/DemoProject', cadenceSeconds: 600, enabled: true, checkCount: 5, changeCount: 1 }
  const memory: DesktopMemoryEntry = { key: 'pref:bun', value: 'Always use Bun', scope: 'global' }
  const job: DesktopJobEntry = { id: 'j1', title: 'Release v0.8.73', status: 'running', workspaceLabel: 'Demo Workspace' }

  expectMarkupContainsAll(plain(renderToStaticMarkup(createElement(SuperagentAgentsPanel, { dots: [dot], openId: 'd1', activeDotId: null, loading: false, now, onSelectDot: noop, onControlDot: noop, onRefresh: noop, onAskSpawn: noop }))), ['ci-guard', 'Every 30 minutes', '3 (2 with nothing new)', '>Check now<', '>Pause<'])
  const inboxHtml = plain(renderToStaticMarkup(createElement(SuperagentInboxPanel, { items: [inboxItem], unreadCount: 1, loading: false, now, onMarkRead: noop, onGenerateBriefing: noop, onRefresh: noop })))
  expectMarkupContainsAll(inboxHtml, ['Build green', 'aria-label="Needs review"', 'Mark all read', 'Generate briefing in chat'])
  expect(inboxHtml).not.toContain('aria-label="Already read"')
  expectMarkupContainsAll(plain(renderToStaticMarkup(createElement(SuperagentWatchesPanel, { watches: [watch], openId: 'w1', memory: [memory], schedules: [], loading: false, now, onControlWatch: noop, onRefresh: noop }))), ['demo-account/DemoProject', 'Check now', 'Always use Bun'])
  expect(plain(renderToStaticMarkup(createElement(SuperagentJobsPanel, { jobs: [job], loading: false, now, onRefresh: noop })))).toContain('Release v0.8.73')
})

test('parseSupervisorMessage and isoOr parse numeric created_at epoch ms without falling back to 1970-01-01', () => {
  const epochMs = Date.UTC(2026, 11, 10, 0, 9, 27)
  expect(isoOr(epochMs, '1970-01-01T00:00:00.000Z')).toBe('2026-12-10T00:09:27.000Z')
  expect(isoOr(Math.floor(epochMs / 1000), '1970-01-01T00:00:00.000Z')).toBe('2026-12-10T00:09:27.000Z')
  const msg = parseSupervisorMessage({ id: 'msg-1', role: 'xerxes', text: 'Briefing complete.', created_at: epochMs, source: 'text' })
  expect(msg).not.toBeNull()
  expect(msg!.at).toBe('2026-12-10T00:09:27.000Z')
  expect(msg!.at.startsWith('1970-')).toBe(false)
})

test('vibes.css unclips Desktop Inbox markdown bodies and removes phantom checkbox ::before gaps', () => {
  expectMarkupContainsAll(readFileSync(resolve(import.meta.dir, '../src/desktop/renderer/vibes.css'), 'utf8'), [
    '.super-report .md{max-height:none;overflow:visible;padding:0;background:transparent;border:0',
    '.md li.md__check::before{content:none}', '.md ul:has(>li.md__check){padding-inline-start:0;padding-left:0;list-style:none}',
  ])
})

test('a burst of tools is one disclosure in the thread with a single live status', () => {
  const mk = (id: string, text: string, state: SupervisorStep['state']): SupervisorStep => ({ id, turnId: 't1', kind: 'tool', text, state, at: '2026-12-08T22:00:00.000Z' })
  const steps = [mk('1', 'Searching the web', 'done'), mk('2', 'Fetching a web page', 'done'), mk('3', 'Fetching a web page', 'done'), mk('4', 'Reading GitHub', 'done'), mk('5', 'Fetching a web page', 'running')]
  const html = plain(renderToStaticMarkup(createElement(ThreadMessages, { messages: [], steps, now: 0, label: 'Conversation' })))
  expectMarkupContainsAll(html, ['5 steps</summary>', 'class="xstep" data-state="running"'])
  expect(html.match(/<details/g)).toHaveLength(1)
  const status = plain(renderToStaticMarkup(createElement(LiveSteps, { steps, seconds: 12 })))
  expect(status).toContain('Fetching a web page…')
  expect(status).not.toContain('Reading GitHub')
})

test('Supervisor reads real memory, schedule, watch interval and job evidence from daemon lists', async () => {
  const objective = 'Review the latest release'
  const session = createLocalSuperagentSession({
    onEvent: () => noop,
    async call(_method, params) {
      const map: Record<string, Record<string, unknown>> = {
        watches: { ok: true, watches: [{ id: 'w1', name: 'Release notes', kind: 'github', interval_seconds: 7200, last_checked_at: 1700000000000 }] },
        memory: { ok: true, entries: [{ key: 'runtime', text: 'Use Bun', kind: 'preference', workspace_hint: 'workspace' }] },
        schedules: { ok: true, schedules: [{ id: 's1', name: 'Morning check', cron_expr: '0 9 * * *', timezone: 'UTC' }] },
        jobs: { ok: true, jobs: [{ id: 'j1', objective, criteria: ['Tests pass'], attempt: 1, max_attempts: 3, status: 'verifying', evidence: [{ attempt: 1, verdict: 'retry', summary: 'One check pending' }] }] },
      }
      const res = map[String(params?.kind)]
      if (!res) throw new Error('Unexpected request')
      return res
    },
  })
  try {
    await session.loadWatches()
    await session.loadJobs()
    const { memory, schedules, jobs, watches } = session.getSnapshot()
    expect(memory[0]).toMatchObject({ value: 'Use Bun', scope: 'workspace', kind: 'preference' })
    expect(schedules[0]).toMatchObject({ prompt: 'Morning check', cron: '0 9 * * *', timezone: 'UTC' })
    expect(watches[0]).toMatchObject({ cadenceSeconds: 7200, lastCheckAt: new Date(1700000000000).toISOString() })
    expect(watches[0]?.checkCount).toBeUndefined()
    expect(jobs[0]?.criteria).toEqual(['Tests pass'])
    expect(jobs[0]?.evidence?.[0]?.summary).toBe('One check pending')
    expect(jobs[0]?.summary).toBeUndefined()
    const html = renderToStaticMarkup(createElement(SuperagentJobsPanel, { jobs, openId: 'j1', loading: false, now: 0, onRefresh: noop, onDraft: noop }))
    expect(html.split(`>${objective}<`)).toHaveLength(2)
    expectMarkupContainsAll(html, ['New job', '<dt>Attempt</dt><dd>1 of 3</dd>', 'Tests pass', 'One check pending'])
  } finally { session.dispose() }
})

test('a read report starts collapsed and opens in place; search appears once the list is long', () => {
  const item: DesktopInboxEntry = { id: 'r', title: 'Weekly review', body: '**Report** ' + 'Lots of detail. '.repeat(60) + 'Last line.', sourceKind: 'main', sourceName: 'Xerxes', priority: 'normal', kind: 'finding', read: true, createdAt: '2026-12-01T10:00:00Z' }
  const inbox = (items: readonly DesktopInboxEntry[], openId: string | null = null) => renderToStaticMarkup(createElement(SuperagentInboxPanel, { items, openId, unreadCount: 0, loading: false, now: 0, onMarkRead: noop, onGenerateBriefing: noop, onRefresh: noop }))
  const html = inbox([item])
  expectMarkupContainsAll(html, ['Weekly review', 'aria-expanded="false"'])
  for (const s of ['Last line.', 'Mark all read', 'Search inbox']) expect(html).not.toContain(s)
  expectMarkupContainsAll(inbox([item], 'r'), ['aria-expanded="true"', '<strong>Report</strong>', 'Last line.'])
  expect(inbox(Array.from({ length: 6 }, (_, i) => ({ ...item, id: 'r' + i })))).toContain('Search inbox')
})

test('blank Satraps and Watches start with editable drafts rather than creating anything', () => {
  const calls: string[] = [], draft = (t: string) => { calls.push(t) }, base = { now: 0, loading: false, onRefresh: noop }
  const agents = renderToStaticMarkup(createElement(SuperagentAgentsPanel, { ...base, dots: [], activeDotId: null, onSelectDot: noop, onControlDot: noop, onAskSpawn: draft }))
  expectMarkupContainsAll(agents, ['Repository digest', 'Satrap instructions'])
  const watches = renderToStaticMarkup(createElement(SuperagentWatchesPanel, { ...base, watches: [], schedules: [], memory: [{ key: 'no-note', value: '""', scope: 'global' }], onControlWatch: noop, onDraft: draft }))
  expectMarkupContainsAll(watches, ['Watch a source', 'No saved text'])
  for (const html of [agents, watches]) { expect(html).toContain('Review in chat'); expect(html).toMatch(/type="submit"[^>]+disabled/) }
  expect(calls).toEqual([])
})

test('trusted paste preserves text, accepts bitmaps and Finder paths, and shares the form-wide drop and picker handler', async () => {
  const calls: (string | Uint8Array)[] = []
  const image = new File(['pixels'], 'image.png', { type: 'image/png' })
  const native = ['shot.png', 'movie.mov', 'clip.mp4'].map(name => new File([], name))
  let local = true, prevented = false
  class Target {
    closest(selector: string) { return selector === 'form.supervisor__dock' ? this : null }
    hasAttribute() { return local }
    matches() { return true }
  }
  class Picker extends Target { files = native; value = 'chosen' }
  const old = Object.getOwnPropertyDescriptor(globalThis, 'Element'), oldInput = Object.getOwnPropertyDescriptor(globalThis, 'HTMLInputElement')
  Object.assign(globalThis, { Element: Target, HTMLInputElement: Picker })
  async function receive(type: string, files: File[], text = '', trusted = true) {
    prevented = false
    const target = type === 'change' ? new Picker() : new Target()
    const transfer = { files, types: files.length ? ['Files'] : ['text/plain'], getData: () => text }
    let pending: readonly Promise<AttachmentResult>[] = []
    const event = { type, target, isTrusted: trusted, preventDefault: () => { prevented = true },
      ...(type === 'paste' ? { clipboardData: transfer } : type === 'change' ? {} : { dataTransfer: transfer }) }
    supervisorSelection(event as unknown as Event, f => native.includes(f) ? '/Desktop/' + f.name : '', async source => {
      calls.push(source)
      return { ok: true, attachment: { id: 'a', name: 'shot.png', kind: 'image' } }
    }, files => { pending = files })
    if (target instanceof Picker) expect(target.value).toBe('')
    return Promise.all(pending)
  }
  try {
    expect(await receive('paste', [], '/private/forged.mov')).toEqual([])
    expect(prevented).toBe(false)
    expect(await receive('drop', native, '', false)).toEqual([])
    expect(await receive('dragover', native)).toEqual([])
    expect(prevented).toBe(true)
    await receive('paste', [image], 'Keep this text')
    expect(prevented).toBe(false)
    await receive('paste', [image])
    expect(prevented).toBe(true)
    expect(calls).toEqual([new TextEncoder().encode('pixels'), new TextEncoder().encode('pixels')])
    for (const type of ['paste', 'drop', 'change']) {
      await receive(type, native)
      expect(calls.slice(-3)).toEqual(native.map(f => '/Desktop/' + f.name))
    }
    await expect(receive('paste', [new File(['unsupported'], 'a.heic', { type: 'image/heic' })])).rejects.toThrow('HEIC')
    expect(await receive('drop', [...native, ...native])).toMatchObject([{ ok: false, error: expect.stringContaining('4') }])
    local = false
    expect(await receive('paste', native)).toMatchObject([{ ok: false, error: expect.stringContaining('Hub and Satrap') }])
    expect(calls).toHaveLength(11)
  } finally {
    if (old) Object.defineProperty(globalThis, 'Element', old)
    else Reflect.deleteProperty(globalThis, 'Element')
    if (oldInput) Object.defineProperty(globalThis, 'HTMLInputElement', oldInput)
    else Reflect.deleteProperty(globalThis, 'HTMLInputElement')
  }
})

test('attachment drafts survive failed sends, are isolated by recipient, and send only IDs', async () => {
  const { bridge, calls, emit } = makeFakeBridge()
  const session = createLocalSuperagentSession(bridge)
  await session.open()
  const draft = panelAttachments('local-media'), text = panelDraft('local-media')
  const attachment = { id: 'c'.repeat(32), kind: 'video' as const, name: 'demo.mov' }
  const result = Promise.resolve({ ok: true as const, attachment })
  const task = draft.attach([result])
  expect(draft.pending()).toBe(1)
  await task
  expect(await draft.attach([result,result,result,result])).toContain('4')
  expect(draft.read()).toEqual([attachment])
  const sent = draft.take()
  text.write('newer')
  text.restore('unsent')
  draft.restore(sent)
  expect(text.read()).toBe('unsent\n\nnewer')
  expect(panelAttachments('satrap').read()).toEqual([])
  expect(await session.send('', undefined, draft.read().map(f => f.id))).toBe(true)
  expect(calls.at(-1)).toEqual({ method: 'superagent.send', params: { text: '', attachment_ids: [attachment.id] } })
  emit('superagent_event', { kind: 'message', message: { role: 'user', id: 'sent', text: 'Watch', attachments: [attachment] } })
  const message = session.getSnapshot().hub.supervisor.messages.at(-1)!
  expect(message.attachments).toEqual([attachment])
  expect(renderToStaticMarkup(createElement(ThreadMessages, { messages: [message], now: Date.now(), label: 'Chat' }))).toContain('demo.mov')
  await session.selectDot('dot-1')
  expect(await session.send('no', undefined, [attachment.id])).toBe(false)
  draft.remove(attachment.id)
  expect(draft.read()).toEqual([])
  text.write('')
  session.dispose()
})
