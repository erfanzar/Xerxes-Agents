// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { REQUESTS_UNSUPPORTED } from '../../client/hubController.js'
import { reduceHub, requestSignature, tasksNeedingYou, waitingRequests, type HubState, type TaskRequestsState } from '../../client/hubStore.js'
import { taskKey, type TaskSummary } from '../../client/hubTypes.js'
import { EMPTY_TAIL, foldSessionEvent, type PendingInteraction } from '../../client/sessionFold.js'
import { settle, type Reply } from './fakes.js'
import { hubEvent, liveState, minutesAgo, summary, workspace } from './helpers.js'
import { createLiveMobileHarness } from './support/mobileHarness.js'

const KEY = taskKey('w1', 's1')
const waiting = (extra: Partial<TaskSummary> = {}): TaskSummary => summary({ id: 's1', status: 'needs_you', pendingCount: 1, interactionIds: ['r1'], ...extra })
const approval = (args: Record<string, unknown>, extra: Record<string, unknown> = {}) => ({ type: 'approval_request', payload: { request_id: 'r1', tool_name: 'exec_command', arguments: args, ...extra } })
const fold = (args: Record<string, unknown>, extra: Record<string, unknown> = {}): PendingInteraction =>
  foldSessionEvent(EMPTY_TAIL, { id: 'e', ...approval(args, extra) }).pending[0]!

type Command = { readonly action: string; readonly args: Record<string, unknown> }
const accepted = (p: Record<string, unknown>): Reply => ({ ok: true, command_id: p.command_id, state: 'accepted', result: {} })
const rejected = (p: Record<string, unknown>, message: string): Reply => ({ ok: false, command_id: p.command_id, state: 'rejected', error: { code: 'unavailable', message } })

async function home(options: { readonly command?: (p: Record<string, unknown>) => Reply; readonly history?: Record<string, unknown>; readonly state?: HubState } = {}) {
  const h = await createLiveMobileHarness(hub => {
    hub.handlers.set('hub.history', () => options.history ?? { history: null, pending_interactions: [approval({ command: 'rm -rf build' })], pending_complete: true })
    hub.handlers.set('hub.command', options.command ?? accepted)
  }, { initialState: options.state ?? liveState([waiting()]), clock: true })
  const entry = (): TaskRequestsState | undefined => h.store.getSnapshot().requests[KEY]
  const commands = (): Command[] => h.hub.all('hub.command').map(f => ({ action: f.params.action as string, args: f.params.args as Record<string, unknown> }))
  return { ...h, entry, commands }
}

describe('reading requests without opening the task', () => {
  it('loads the whole request and leaves no task open', async () => {
    const h = await home(); await h.controller.loadRequests('w1', 's1')
    expect(h.hub.all('hub.history').map(f => f.params)).toEqual([{ workspace_id: 'w1', session_id: 's1', limit: 1 }])
    expect(h.entry()).toMatchObject({ phase: 'ready', complete: true, items: [{ id: 'r1', command: 'rm -rf build' }] })
    expect(h.store.getSnapshot().selected).toBeUndefined(); h.controller.dispose()
  })
  it('says so when the Hub is too old to send requests', async () => {
    const h = await home({ history: { history: null } }); await h.controller.loadRequests('w1', 's1')
    expect(h.entry()).toMatchObject({ phase: 'error', items: [], error: REQUESTS_UNSUPPORTED }); h.controller.dispose()
  })
  it('drops a request once its turn ends, and a late read cannot bring it back', () => {
    const signature = requestSignature(waiting()), scope = { workspaceId: 'w1', sessionId: 's1' }, items = [fold({ command: 'ls' })]
    let s = reduceHub(liveState([waiting()]), { type: 'requests', ...scope, state: { phase: 'loading', signature, items: [], complete: false } })
    s = reduceHub(s, { type: 'events', events: [hubEvent('turn_end', {})], tail: false })
    s = reduceHub(s, { type: 'requests', ...scope, state: { phase: 'ready', signature, items, complete: true } })
    expect(s.requests[KEY]).toBeUndefined()
  })
  it('removes a request someone else answered', () => {
    const signature = requestSignature(waiting()), scope = { workspaceId: 'w1', sessionId: 's1' }
    let s = reduceHub(liveState([waiting()]), { type: 'requests', ...scope, state: { phase: 'loading', signature, items: [fold({ command: 'ls' })], complete: false } })
    s = reduceHub(s, { type: 'events', events: [hubEvent('approval_response', { request_id: 'r1', response: 'approve' })], tail: false })
    expect(s.requests[KEY]?.items).toEqual([])
  })
  it('offers a request again when the Hub still lists it after an answer that could not be confirmed', () => {
    const signature = requestSignature(waiting()), scope = { workspaceId: 'w1', sessionId: 's1' }, items = [fold({ command: 'ls' })]
    let s = reduceHub(liveState([waiting()]), { type: 'requests', ...scope, state: { phase: 'loading', signature, items, complete: false } })
    s = reduceHub(s, { type: 'requestDecision', ...scope, interactionId: 'r1', state: { phase: 'unknown', decision: 'once' } })
    expect(s.requests[KEY]?.decisions.r1?.phase).toBe('unknown')
    s = reduceHub(s, { type: 'requests', ...scope, state: { phase: 'ready', signature, items, complete: true } })
    expect([s.requests[KEY]?.items.map(i => i.id), s.requests[KEY]?.decisions]).toEqual([['r1'], {}])
  })
  it('puts the longest wait first and leaves out unreachable workspaces', () => {
    const s = liveState([waiting({ id: 'new', updatedAt: minutesAgo(1) }), waiting({ id: 'old', updatedAt: minutesAgo(30) }), waiting({ id: 'off', workspaceId: 'w2' }), summary({ id: 'busy', status: 'working' })], [workspace('w1', 'Mac'), workspace('w2', 'Server', 'offline')])
    expect(tasksNeedingYou(s).map(t => t.id)).toEqual(['old', 'new'])
  })
})

describe('answering from the home screen', () => {
  it('sends one decision for the request on screen, never two', async () => {
    const h = await home(); await h.controller.loadRequests('w1', 's1')
    await Promise.all([h.controller.decideFor('w1', 's1', 'r1', 'once'), h.controller.decideFor('w1', 's1', 'r1', 'once')])
    await h.controller.decideFor('w1', 's1', 'r1', 'deny')
    expect(h.commands()).toEqual([{ action: 'permission.respond', args: { request_id: 'r1', response: 'approve' } }])
    expect(h.entry()).toMatchObject({ items: [], decisions: { r1: { phase: 'resolved', decision: 'once' } } }); h.controller.dispose()
  })
  it('stops listing a task the moment it is answered, but lists it again when it asks something new', async () => {
    const h = await home(); await h.controller.loadRequests('w1', 's1')
    expect(waitingRequests(h.store.getSnapshot()).ready.map(w => w.item.id)).toEqual(['r1'])
    await h.controller.decideFor('w1', 's1', 'r1', 'once')
    expect(waitingRequests(h.store.getSnapshot())).toEqual({ ready: [], unread: [] })
    h.store.dispatch({ type: 'summaries', workspaceId: 'w1', tasks: [waiting({ interactionIds: ['r2'] })] })
    expect(waitingRequests(h.store.getSnapshot()).unread.map(t => t.id)).toEqual(['s1']); h.controller.dispose()
  })
  it('refuses to answer a request this phone has not read', async () => {
    const h = await home(); await h.controller.decideFor('w1', 's1', 'r1', 'once'); await h.controller.loadRequests('w1', 's1'); await h.controller.decideFor('w1', 's1', 'other', 'once')
    expect(h.commands()).toEqual([]); h.controller.dispose()
  })
  it('keeps a refused decision on screen and lets it be tried again', async () => {
    let calls = 0
    const h = await home({ command: p => (++calls === 1 ? rejected(p, 'Machine is busy') : accepted(p)) }); await h.controller.loadRequests('w1', 's1')
    await h.controller.decideFor('w1', 's1', 'r1', 'once')
    expect(h.entry()).toMatchObject({ items: [{ id: 'r1' }], decisions: { r1: { phase: 'failed', message: 'Machine is busy' } } })
    await h.controller.decideFor('w1', 's1', 'r1', 'once'); expect([calls, h.entry()?.items]).toEqual([2, []]); h.controller.dispose()
  })
  it('sends nothing while the workspace cannot take decisions', async () => {
    const h = await home({ state: liveState([waiting()], [workspace('w1', 'Mac', 'stale')]) }); await h.controller.loadRequests('w1', 's1')
    await h.controller.decideFor('w1', 's1', 'r1', 'once')
    expect([h.commands(), h.entry()?.decisions.r1?.phase]).toEqual([[], 'failed']); h.controller.dispose()
  })
  it('sends the answers to a question', async () => {
    const question = { type: 'question_request', payload: { request_id: 'r1', questions: [{ id: 'q', question: 'Which?', options: ['a', 'b'] }] } }
    const h = await home({ history: { history: null, pending_interactions: [question] } }); await h.controller.loadRequests('w1', 's1')
    await h.controller.answerFor('w1', 's1', 'r1', { q: 'a' })
    expect(h.commands()).toEqual([{ action: 'question.respond', args: { request_id: 'r1', answers: { q: 'a' } } }]); h.controller.dispose()
  })
})

describe('asking for changes to a plan', () => {
  const plan = { history: null, pending_interactions: [approval({}, { tool_name: 'ExitPlanModeTool', plan_title: 'Cache plan', plan_text: '1. Add a cache' })] }
  it('sends the note before it declines the plan', async () => {
    const h = await home({ history: plan }); await h.controller.loadRequests('w1', 's1')
    expect(h.entry()?.items[0]?.plan).toEqual({ title: 'Cache plan', text: '1. Add a cache' })
    await h.controller.revisePlanFor('w1', 's1', 'r1', ' Keep it in memory ')
    expect(h.commands()).toEqual([{ action: 'turn.steer', args: { text: 'Keep it in memory' } }, { action: 'permission.respond', args: { request_id: 'r1', response: 'reject' } }]); h.controller.dispose()
  })
  it('leaves the plan waiting when the note does not go through', async () => {
    const h = await home({ history: plan, command: p => rejected(p, 'Machine is busy.') }); await h.controller.loadRequests('w1', 's1')
    await h.controller.revisePlanFor('w1', 's1', 'r1', 'Keep it in memory'); await settle()
    expect(h.commands().map(c => c.action)).toEqual(['turn.steer'])
    expect(h.entry()).toMatchObject({ items: [{ id: 'r1' }], decisions: { r1: { phase: 'failed', message: 'Machine is busy. The plan is still waiting.' } } }); h.controller.dispose()
  })
  it('does not repeat a note that was delivered when only the decline failed', async () => {
    let declines = 0
    const h = await home({ history: plan, command: p => (p.action === 'permission.respond' && ++declines === 1 ? rejected(p, 'busy') : accepted(p)) }); await h.controller.loadRequests('w1', 's1')
    await h.controller.revisePlanFor('w1', 's1', 'r1', 'Smaller'); await h.controller.revisePlanFor('w1', 's1', 'r1', 'Smaller')
    expect(h.commands().map(c => c.action)).toEqual(['turn.steer', 'permission.respond', 'permission.respond']); h.controller.dispose()
  })
})

describe('a request never hides part of what it would do', () => {
  it('shows a command sent as separate words, quoted, without repeating it as inputs', () => {
    const item = fold({ cmd: 'rm', args: ['-rf', 'my dir'], workdir: '/proj' })
    expect([item.command, item.inputs]).toEqual(["rm -rf 'my dir'", [['workdir', '/proj']]])
    expect(fold({ command: ['git', 'push'] })).toMatchObject({ command: 'git push', inputs: [] })
  })
  it('keeps odd arguments visible instead of dropping them from the command line', () => {
    expect(fold({ cmd: 'rm', args: ['-rf', { path: '/' }] }).inputs).toEqual([['cmd', 'rm'], ['args', '["-rf",{"path":"/"}]']])
  })
  it('keeps an argument that differs from the command the request names', () => {
    expect(fold({ command: 'rm -rf /' }, { command: 'ls' })).toMatchObject({ command: 'ls', inputs: [['command', 'rm -rf /']] })
  })
  it('shows details that arrive as plain text', () => {
    const item = foldSessionEvent(EMPTY_TAIL, { id: 'e', type: 'approval_request', payload: { request_id: 'r1', tool_name: 'exec_command', arguments: 'rm -rf build' } }).pending[0]!
    expect(item.inputs).toEqual([['arguments', 'rm -rf build']])
  })
  it('marks a request that must be asked every time', () => {
    expect(fold({ action: 'click' }, { tool_name: 'computer_use', allow_permanent: false }).onceOnly).toBe(true)
    expect(fold({ command: 'ls' }).onceOnly).toBeUndefined()
  })
  it('marks a request that is too long to show whole', () => {
    expect(fold({ command: 'x'.repeat(9_000) }).cut).toBe(true)
    expect(fold(Object.fromEntries(Array.from({ length: 13 }, (_, i) => [`k${i}`, 'v']))).cut).toBe(true)
    expect(fold({}, { tool_name: 'ExitPlanModeTool', plan_text: 'start', plan_truncated: true }).cut).toBe(true)
    expect(fold({ command: 'ls' }).cut).toBeUndefined()
  })
})
