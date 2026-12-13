// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { createDraftStore, draftAfterAccepted } from '../../client/drafts.js'
import { AGENTS_REFRESH_MS, AGENTS_UNSUPPORTED, TYPING_IDLE_MS } from '../../client/hubController.js'
import { foldSummaryEvent, parseHistoryPage, type SupervisorConfirmation } from '../../client/hubParsers.js'
import { reduceHub, type HubState } from '../../client/hubStore.js'
import { EMPTY_TAIL, TOOL_OUTPUT_LIMIT, foldAll, foldSessionEvent, toolDetails } from '../../client/sessionFold.js'
import { pendingDetailsUnavailable } from '../viewModel.js'
import { batch, ev, settle, type FakeHub } from './fakes.js'
import { hubEvent, liveState, summary } from './helpers.js'
import { createLiveMobileHarness, makeMemoryStorage, reconnectHarness } from './support/mobileHarness.js'

const page = (actions: readonly unknown[]) => ({ history: { actions, before: null, has_more: false } })
const msg = (id: string, role: string, content: string) => ({ id, messages: [{ role, content }], executions: [], thinking: [] })
const selectedState = (): HubState => reduceHub(liveState([summary({ id: 's1', status: 'working' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
const openTask = async (extra?: (hub: FakeHub) => void, summaries = [summary({ id: 's1', status: 'working' })]) => {
  const h = await createLiveMobileHarness(hub => {
    hub.handlers.set('hub.events.read', () => ({ watermark: 'live-edge' })); hub.handlers.set('hub.presence.update', () => ({}))
    hub.handlers.set('hub.history', () => page([msg('0:message', 'user', 'question')])); hub.handlers.set('agents.list', () => ({ agents: [] }))
    extra?.(hub)
  }, { initialState: liveState(summaries), clock: true })
  h.controller.openSession('w1', 's1'); await settle(); return h
}

describe('tool calls carry their exact arguments, diffs, output and duration', () => {
  it('shows a shell command verbatim, an edit as a diff, and other arguments as pretty JSON', () => {
    expect([toolDetails('exec_command', { cmd: 'bun', args: ['test', 'a b'] }), toolDetails('Bash', JSON.stringify({ command: 'ls -la | head' }))]).toEqual([{ args: "bun test 'a b'" }, { args: 'ls -la | head' }])
    const edit = toolDetails('FileEditTool', { file_path: 'src/a.ts', old_string: 'one', new_string: 'two', replace_all: false })
    expect([edit.diff, edit.args]).toEqual([{ path: 'src/a.ts', before: 'one', after: 'two' }, JSON.stringify({ file_path: 'src/a.ts', replace_all: false }, null, 2)])
    expect(toolDetails('WriteFile', { file_path: 'b.md', content: 'hello' }).diff).toEqual({ path: 'b.md', before: '', after: 'hello' })
    expect(toolDetails('ReadFile', { file_path: 'c.ts', limit: 10 }).args).toBe('{\n  "file_path": "c.ts",\n  "limit": 10\n}')
  })
  it('keeps full args, a long output and the duration for a live call', () => {
    let tail = foldSessionEvent(EMPTY_TAIL, { id: 'e1', type: 'tool_call', payload: { id: 'call-1', name: 'exec_command', arguments: JSON.stringify({ command: 'bun test --timeout 15000 xerxes/test/a.test.ts' }) } })
    tail = foldSessionEvent(tail, { id: 'e2', type: 'tool_result', payload: { tool_call_id: 'call-1', result: 'x'.repeat(20_000), permitted: true, duration_ms: 1234 } })
    expect(tail.blocks[0]).toMatchObject({ kind: 'tool', args: 'bun test --timeout 15000 xerxes/test/a.test.ts', state: 'done', durationMs: 1234 })
    expect(tail.blocks[0]?.kind === 'tool' ? tail.blocks[0].output?.length : 0).toBe(TOOL_OUTPUT_LIMIT)
  })
  it('folds history pages the same way, including a diff and the duration', () => {
    const parsed = parseHistoryPage(page([{ id: '1:tool:0', thinking: [], executions: [{ toolCallId: 'call-9', duration_ms: 42 }], messages: [{ role: 'assistant', content: '', tool_calls: [{ id: 'call-9', function: { name: 'FileEditTool', arguments: { file_path: 'x.ts', old_string: 'a', new_string: 'b' } } }] }, { role: 'tool', tool_call_id: 'call-9', content: 'Edited x.ts' }] }]))
    expect(parsed.blocks[0]).toMatchObject({ kind: 'tool', callId: 'call-9', diff: { path: 'x.ts', before: 'a', after: 'b' }, output: 'Edited x.ts', durationMs: 42 })
  })
})

describe('todo list', () => {
  const todos = [{ content: 'Read the code', status: 'completed' }, { content: 'Fix it', status: 'in_progress' }, { content: 'Test', status: 'bogus' }]
  it('comes from the latest live TodoWriteTool call', () => {
    const tail = foldAll(EMPTY_TAIL, [
      { id: 'a', type: 'tool_call', payload: { id: 't1', name: 'TodoWriteTool', arguments: JSON.stringify({ todos: [{ content: 'old', status: 'pending' }] }) } },
      { id: 'b', type: 'tool_call', payload: { id: 't2', name: 'todo_write', arguments: { todos } } },
    ])
    expect(tail.todos).toEqual([{ content: 'Read the code', status: 'completed' }, { content: 'Fix it', status: 'in_progress' }, { content: 'Test', status: 'pending' }])
  })
  it('comes from history when the open task has no live list', () => {
    const parsed = parseHistoryPage(page([{ id: '3:tool:0', messages: [{ role: 'assistant', content: '', tool_calls: [{ id: 't9', function: { name: 'TodoWriteTool', arguments: JSON.stringify({ todos }) } }] }], executions: [], thinking: [] }]))
    expect(parsed.todos?.map(i => i.content)).toEqual(['Read the code', 'Fix it', 'Test'])
    expect(reduceHub(selectedState(), { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parsed, throughIds: [] }).selected?.tail.todos?.[1]).toEqual({ content: 'Fix it', status: 'in_progress' })
  })
})

describe('streaming text and history reconciliation', () => {
  it('streams text_part into one assistant block and replaces it with history without a duplicate', () => {
    let state = reduceHub(selectedState(), { type: 'events', events: [hubEvent('text_part', { text: 'Here is ' }), hubEvent('text_part', { text: 'the answer.' })] })
    const live = state.selected!.tail.blocks; expect(live).toHaveLength(1); expect(live[0]).toMatchObject({ kind: 'assistant', text: 'Here is the answer.', streaming: true })
    const parsed = parseHistoryPage(page([msg('0:message', 'user', 'q'), msg('1:message', 'assistant', 'Here is the answer.')]))
    state = reduceHub(state, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parsed, throughIds: live.map(b => b.id) })
    expect([state.selected!.tail.blocks.length, state.selected!.older.filter(b => b.kind === 'assistant').length]).toEqual([0, 1])
  })
  it('drops passing notices once the turn ended and history is read (S13), keeping errors', () => {
    let state = reduceHub(selectedState(), { type: 'events', events: [hubEvent('notification', { message: 'Compacted context' }), hubEvent('turn_end', {})] })
    expect(state.selected!.tail.blocks.some(b => b.kind === 'notice')).toBe(true)
    state = reduceHub(state, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parseHistoryPage(page([msg('0:message', 'assistant', 'Final answer')])), throughIds: [] })
    expect(state.selected!.tail.blocks.some(b => b.kind === 'notice')).toBe(false)
  })
})

describe('resolutions and pending interactions', () => {
  it('Inbox: an approval_response for a count-only task clears Needs you (S4)', () => {
    expect(foldSummaryEvent('w1', summary({ id: 's1', status: 'needs_you', pendingCount: 1, interactionIds: [] }), hubEvent('approval_response', { request_id: 'r1', response: 'approve' }))).toMatchObject({ pendingCount: 0, status: 'working' })
  })
  it('Task: a question_response leaves Needs you for working when nothing else waits (S4)', () => {
    const tail = foldAll({ ...EMPTY_TAIL, status: 'needs_you' as const }, [{ id: 'q', type: 'question_request', payload: { request_id: 'r1', questions: [{ id: 'q1', question: 'Which?', options: ['a', 'b'] }] } }, { id: 'a', type: 'question_response', payload: { request_id: 'r1', answers: { q1: 'a' } } }])
    expect([tail.pending, tail.status]).toEqual([[], 'working'])
  })
  it('says the waiting details are unavailable when nothing could be recovered (S8)', () => {
    let s = reduceHub(liveState([summary({ id: 's1', status: 'needs_you', pendingCount: 1 })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    expect(pendingDetailsUnavailable(s, s.selected!)).toBe(false)
    s = reduceHub(s, { type: 'pendingRestored', workspaceId: 'w1', sessionId: 's1', pending: [] }); expect(pendingDetailsUnavailable(s, s.selected!)).toBe(true)
  })
  it('restores pending interactions served with hub.history, with no journal replay', async () => {
    const h = await openTask(hub => {
      hub.handlers.set('hub.history', () => ({ ...page([msg('0:message', 'user', 'q')]), pending_interactions: [{ type: 'approval_request', payload: { request_id: 'p1', tool_name: 'exec_command', arguments: { command: 'rm -rf build' } } }] }))
    }, [summary({ id: 's1', status: 'needs_you', pendingCount: 1 })])
    expect(h.store.getSnapshot().selected?.tail.pending.map(i => [i.id, i.command])).toEqual([['p1', 'rm -rf build']])
    expect(h.hub.all('hub.events.subscribe')).toHaveLength(1); h.controller.dispose()
  })
})

describe('command answers stay with their task (S12)', () => {
  it('ignores a send result for a task that is no longer open', () => {
    let s = reduceHub(selectedState(), { type: 'select', workspaceId: 'w1', sessionId: 's2' })
    s = reduceHub(s, { type: 'send', state: { phase: 'failed', message: 'nope' }, workspaceId: 'w1', sessionId: 's1' }); expect(s.selected?.send.phase).toBe('idle')
    expect(reduceHub(s, { type: 'send', state: { phase: 'failed', message: 'mine' }, workspaceId: 'w1', sessionId: 's2' }).selected?.send).toEqual({ phase: 'failed', message: 'mine' })
  })
})

describe('agents of the open task', () => {
  it('loads the list on open, inspects one agent, closes it', async () => {
    const h = await openTask(hub => {
      hub.handlers.set('agents.list', () => ({ agents: [{ id: 'a1', name: 'reviewer', title: 'Review cancellation', status: 'running', tool_calls: 3, started_at: '2026-10-29T10:00:00Z' }, { name: 'no id' }] }))
      hub.handlers.set('agents.inspect', p => ({ agent: { id: p.agent_id, name: 'reviewer', title: 'Review cancellation', status: 'running' }, steps: [{ kind: 'tool', name: 'exec_command', args: 'bun test', output: '3 pass', state: 'done' }, { kind: 'text', text: 'All good.' }, { kind: 'bogus' }], truncated: true }))
    })
    expect(h.hub.all('agents.list')[0]?.params).toEqual({ workspace_id: 'w1', session_id: 's1' })
    expect(h.store.getSnapshot().selected?.agents).toEqual({ phase: 'ready', rows: [{ id: 'a1', name: 'reviewer', title: 'Review cancellation', status: 'running', toolCalls: 3, startedAt: '2026-10-29T10:00:00Z' }] })
    await h.controller.inspectAgent('a1'); expect(h.hub.all('agents.inspect')[0]?.params).toMatchObject({ workspace_id: 'w1', session_id: 's1', agent_id: 'a1' })
    expect(h.store.getSnapshot().selected?.agentDetail).toMatchObject({ phase: 'ready', agentId: 'a1', truncated: true, steps: [{ kind: 'tool', name: 'exec_command', args: 'bun test', output: '3 pass', state: 'done' }, { kind: 'text', text: 'All good.' }] })
    h.controller.closeAgent(); expect(h.store.getSnapshot().selected?.agentDetail.phase).toBe('idle'); h.controller.dispose()
  })
  it('refreshes at most once per two seconds while subagent events arrive', async () => {
    const h = await openTask(), count = h.hub.all('agents.list').length
    batch(h.socket, 'sub1', [ev(1, { type: 'subagent_event', payload: { agent_id: 'a1', event: { type: 'tool_call', payload: {} } } }), ev(2, { type: 'subagent_event', payload: { event: { type: 'text_part', payload: {} } } }), ev(3, { type: 'subagent_event', payload: {} })], 'c3')
    await settle(); expect(h.hub.all('agents.list')).toHaveLength(count)
    h.timers.advance(AGENTS_REFRESH_MS); await settle(); expect(h.hub.all('agents.list')).toHaveLength(count + 1); h.controller.dispose()
  })
  it('reports a Hub without agents.list as a readable error, not an empty list', async () => {
    const h = await openTask(hub => {
      hub.handlers.set('agents.list', () => ({ __error: { code: 'invalid_request', message: 'unknown hub method "agents.list"' } }))
      hub.handlers.set('agents.inspect', () => ({ __error: { code: 'not_found', message: 'no agent' } }))
    })
    expect(h.store.getSnapshot().selected?.agents).toEqual({ phase: 'error', rows: [], error: AGENTS_UNSUPPORTED })
    await h.controller.inspectAgent('gone'); expect(h.store.getSnapshot().selected?.agentDetail).toMatchObject({ phase: 'error', agentId: 'gone', error: 'This agent is no longer known to the task.' }); h.controller.dispose()
  })
})

describe('presence', () => {
  it('leaving a task says idle and stops its subscription (S5/UI-13)', async () => {
    const h = await openTask(); h.controller.closeSession()
    expect(h.hub.all('hub.presence.update').at(-1)?.params).toEqual({ workspace_id: 'w1', session_id: 's1', state: 'idle' })
    expect(h.hub.all('hub.events.unsubscribe').some(f => f.params.subscription_id === 'sub1')).toBe(true)
    const reads = h.hub.all('hub.history').length; h.timers.advance(60_000); await settle(); expect(h.hub.all('hub.history')).toHaveLength(reads); h.controller.dispose()
  })
  it('typing falls back to viewing after a quiet spell (S14)', async () => {
    const h = await openTask(); h.controller.setPresence('typing'); h.controller.setPresence('typing')
    const states = () => h.hub.all('hub.presence.update').map(f => f.params.state)
    expect(states().filter(s => s === 'typing')).toHaveLength(1); h.timers.advance(TYPING_IDLE_MS); expect(states().at(-1)).toBe('viewing'); h.controller.dispose()
  })
})

describe('reconnects and retries', () => {
  it('re-reads the XERXES thread after a reconnect: missed replies land and working clears (S2/XT-1)', async () => {
    let opens = 0
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('supervisor.thread.open', () => (++opens === 1
        ? { thread_id: 'shared', busy: true, messages: [{ id: 'm1', role: 'user', text: 'status?', at: '2026-10-29T10:00:00Z' }], confirmations: [] }
        : { thread_id: 'shared', busy: false, messages: [{ id: 'm1', role: 'user', text: 'status?', at: '2026-10-29T10:00:00Z' }, { id: 'm2', role: 'xerxes', text: 'All green.', at: '2026-10-29T10:01:00Z' }], confirmations: [] }))
    }, { start: true, clock: true })
    await h.controller.supervisorOpen(); expect(h.store.getSnapshot().supervisor.working).toBe(true)
    await reconnectHarness(h, h.socket); await settle()
    expect([opens, h.store.getSnapshot().supervisor.messages.map(m => m.id), h.store.getSnapshot().supervisor.working]).toEqual([2, ['m1', 'm2'], false]); h.controller.dispose()
  })
  it('retries a failed Inbox subscribe instead of leaving live updates dead (S3)', async () => {
    let subs = 0
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('hub.workspaces.list', () => ({ workspaces: [{ id: 'w1', label: 'Mac', health: 'online' }] }))
      hub.handlers.set('hub.events.read', () => ({ watermark: 'W' })); hub.handlers.set('hub.snapshot', () => ({ workspaces: [{ id: 'w1', sessions: [] }] }))
      hub.handlers.set('hub.events.subscribe', () => (++subs === 1 ? { __error: { code: 'unavailable', message: 'busy' } } : { subscription_id: `sub${subs}`, watermark: 'W', oldest_cursor: 'O', reset_required: false }))
    }, { clock: true })
    await h.controller.refreshInbox(); await settle(); expect(h.store.getSnapshot().inboxError).toContain('Live updates paused')
    h.timers.advance(1_000); await settle(); await settle(); expect([subs, h.store.getSnapshot().inboxError]).toEqual([2, undefined]); h.controller.dispose()
  })
})

describe('XERXES chat', () => {
  it('a retry after an uncertain failure reuses the message id and starts no second turn (S11/XT-6)', async () => {
    let calls = 0
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('supervisor.message.submit', p => (++calls === 1 ? undefined : { thread_id: 'shared', duplicate: true, messages: [{ id: p.message_id, role: 'user', text: 'hi', at: '2026-10-29T10:00:00Z' }] }))
    }, { clock: true })
    const first = h.controller.supervisorSend('hi'); await settle(); h.timers.advance(15_000)
    expect(await first).toBe(false); expect(h.store.getSnapshot().supervisor.error).toBeDefined(); expect(await h.controller.supervisorSend('hi')).toBe(true)
    const ids = h.hub.all('supervisor.message.submit').map(f => f.params.message_id)
    expect(ids[0]).toBe(ids[1]); expect(h.store.getSnapshot().supervisor.working).not.toBe(true); expect(h.store.getSnapshot().supervisor.error).toBeUndefined(); h.controller.dispose()
  })
  it('clears a stale error banner when a new send starts (XT-5)', () => {
    expect(reduceHub(reduceHub(liveState(), { type: 'supervisor', patch: { error: 'old problem' } }), { type: 'supervisor', patch: { busy: true } }).supervisor.error).toBeUndefined()
  })
  it('gives the buttons back after a transient refusal and never marks an unknown outcome failed (XT-7)', async () => {
    let respond = 0
    const h = await createLiveMobileHarness(hub => {
      hub.handlers.set('supervisor.confirmation.respond', () => (++respond === 1 ? { __error: { code: 'unavailable', message: 'Machine offline.' } } : undefined))
      hub.handlers.set('supervisor.action.status', () => ({ __error: { code: 'unavailable', message: 'still offline' } }))
    }, { clock: true })
    const card: SupervisorConfirmation = { id: 'c1', tool: 'task.steer', summary: 'Steer', targets: [], state: 'pending' }
    h.store.dispatch({ type: 'supervisorConfirmations', confirmations: [card] })
    await h.controller.supervisorRespond('c1', 'confirm'); expect(h.store.getSnapshot().supervisor.confirmations[0]).toMatchObject({ state: 'pending' })
    const second = h.controller.supervisorRespond('c1', 'confirm'); await settle(); h.timers.advance(15_000); await second
    expect(h.store.getSnapshot().supervisor.confirmations[0]?.state).toBe('confirming'); h.controller.dispose()
  })
})

describe('drafts', () => {
  it('survive the app being evicted, stay bounded, and tolerate a full storage (S9/UI-05)', () => {
    const storage = makeMemoryStorage(), drafts = createDraftStore(2, { storage, maxLength: 10 })
    drafts.set('a', 'one'); drafts.set('b', 'a very long draft text'); drafts.set('c', 'three')
    const restored = createDraftStore(2, { storage })
    expect([restored.get('a'), restored.get('b'), restored.get('c')]).toEqual(['', 'a very lon', 'three'])
    storage.full = true; restored.set('c', 'changed'); expect(restored.get('c')).toBe('changed')
    storage.data.set('xerxes.drafts.v1', '{broken'); expect(createDraftStore(2, { storage }).get('c')).toBe('')
  })
  it('keeps text typed while a send was in flight (UI-02)', () => {
    expect([draftAfterAccepted('hello', 'hello'), draftAfterAccepted('hello and more', 'hello'), draftAfterAccepted('different', 'hello')]).toEqual(['', 'and more', 'different'])
  })
})
