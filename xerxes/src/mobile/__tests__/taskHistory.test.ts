// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { HISTORY_REFRESH_MS } from '../../client/hubController.js'
import { parseHistoryPage } from '../../client/hubParsers.js'
import { reduceHub, type HubStore } from '../../client/hubStore.js'
import { EMPTY_TAIL, foldSessionEvent, userInputOf } from '../../client/sessionFold.js'
import { batch, ev, settle, type FakeSocket, type Reply } from './fakes.js'
import { liveState, summary } from './helpers.js'
import { createLiveMobileHarness } from './support/mobileHarness.js'

const msg = (id: string, role: string, content: string) => ({ id, messages: [{ role, content }], executions: [], thinking: [] })
const tool = (id: string, callId: string, result?: string) => ({ id, executions: [], thinking: [], messages: [{ role: 'assistant', content: '', tool_calls: [{ id: callId, function: { name: 'exec_command', arguments: { command: 'bun test' } } }] }, ...(result === undefined ? [] : [{ role: 'tool', tool_call_id: callId, content: result }])] })
const page = (actions: readonly unknown[], before: string | null = null) => ({ history: { actions, before, has_more: before !== null } })
const visible = (store: HubStore) => { const s = store.getSnapshot().selected; return [...s?.older ?? [], ...s?.tail.blocks ?? []] }
const openWith = async (history: (p: Record<string, unknown>, s: FakeSocket) => Reply, summaries = [summary({ id: 's1', status: 'working' })], settleOpen = true) => {
  const h = await createLiveMobileHarness(hub => {
    hub.handlers.set('hub.events.read', () => ({ watermark: 'live-edge' })); hub.handlers.set('hub.presence.update', () => ({})); hub.handlers.set('hub.history', history)
  }, { initialState: liveState(summaries), clock: true })
  h.controller.openSession('w1', 's1'); if (settleOpen) await settle(); return h
}

describe('task history-first controller', () => {
  it('shows loading, asks for 30 actions first, renders newest last, then subscribes at the live edge', async () => {
    const h = await openWith(() => page([msg('0:message', 'user', 'question'), msg('1:message', 'assistant', 'answer')], 'older'), undefined, false)
    expect([h.store.getSnapshot().selected?.phase, h.socket.sent.at(-2)?.method, h.hub.all('hub.events.subscribe').length, h.hub.all('hub.history')[0]?.params]).toEqual(['loading', 'hub.history', 0, { workspace_id: 'w1', session_id: 's1', limit: 30 }])
    await settle(); expect(h.store.getSnapshot().selected).toMatchObject({ phase: 'ready', hasOlder: true, olderCursor: 'older' })
    expect([visible(h.store).map(b => 'text' in b ? b.text : b.kind), h.hub.all('hub.events.subscribe').length, h.hub.all('hub.events.subscribe')[0]?.params.after_cursor]).toEqual([['question', 'answer'], 1, 'live-edge']); h.controller.dispose()
  })
  it('prepends one older page, guards overlapping loads, and stops at has_more:false', async () => {
    const h = await openWith(p => p.before === undefined ? page([msg('10:message', 'assistant', 'newest')], 'before-10') : page([msg('0:message', 'user', 'oldest'), msg('1:message', 'assistant', 'older')]))
    const count = h.hub.all('hub.history').length; await Promise.all([h.controller.loadOlder(), h.controller.loadOlder()])
    expect([h.hub.all('hub.history').length, h.hub.all('hub.history').at(-1)?.params.before, visible(h.store).map(b => 'text' in b ? b.text : '')]).toEqual([count + 1, 'before-10', ['oldest', 'older', 'newest']])
    expect(h.store.getSnapshot().selected).toMatchObject({ hasOlder: false, loadingOlder: false })
    await h.controller.loadOlder(); expect(h.hub.all('hub.history')).toHaveLength(count + 1); h.controller.dispose()
  })
  it('reads assistant text at turn_end and replaces covered live steps without duplicating tools', async () => {
    let actions: unknown[] = [msg('0:message', 'user', 'question')]; const h = await openWith(() => page(actions))
    batch(h.socket, 'sub1', [ev(1, { type: 'tool_call', payload: { id: 'call-1', name: 'exec_command' } })], 'c1'); expect(visible(h.store).filter(b => b.kind === 'tool')).toHaveLength(1)
    actions = [...actions, tool('1:tool:0', 'call-1', '2 pass'), msg('2:message', 'assistant', 'Here is the actual reply.')]
    batch(h.socket, 'sub1', [ev(2, { type: 'tool_result', payload: { tool_call_id: 'call-1', result: '2 pass', permitted: true } }), ev(3, { type: 'turn_end', payload: {} })], 'c3'); await settle()
    expect([visible(h.store).filter(b => b.kind === 'tool').length, h.store.getSnapshot().selected?.tail.blocks.length]).toEqual([1, 0])
    expect(visible(h.store).at(-1)).toMatchObject({ kind: 'assistant', text: 'Here is the actual reply.' }); h.controller.dispose()
  })
  it('coalesces busy tool activity into a four-second refresh, keeping newer in-flight tools', async () => {
    let actions: unknown[] = [msg('0:message', 'user', 'question')]; const h = await openWith(() => page(actions)), count = h.hub.all('hub.history').length
    batch(h.socket, 'sub1', [ev(1, { type: 'tool_call', payload: { id: 'call-1', name: 'exec_command' } })], 'c1')
    h.timers.advance(HISTORY_REFRESH_MS - 1); expect(h.hub.all('hub.history')).toHaveLength(count)
    actions = [...actions, tool('1:tool:0', 'call-1'), msg('2:message', 'assistant', 'Progress report')]; h.timers.advance(1)
    batch(h.socket, 'sub1', [ev(2, { type: 'tool_call', payload: { id: 'call-2', name: 'ReadFile' } })], 'c2'); await settle()
    expect([h.hub.all('hub.history').length, visible(h.store).filter(b => b.kind === 'tool').map(b => b.callId), visible(h.store).some(b => b.kind === 'assistant' && b.text === 'Progress report')]).toEqual([count + 1, ['call-1', 'call-2'], true])
    batch(h.socket, 'sub1', [ev(3, { type: 'tool_result', payload: { tool_call_id: 'call-1', permitted: false, result: 'Denied' } })], 'c3')
    expect(visible(h.store).find(b => b.kind === 'tool' && b.callId === 'call-1')).toMatchObject({ state: 'error', output: 'Denied' })
    h.controller.dispose(); h.timers.advance(HISTORY_REFRESH_MS); expect(h.hub.all('hub.history')).toHaveLength(count + 1)
  })
  it('queues a final read when turn_end arrives during an in-flight refresh', async () => {
    const h = await openWith(() => page([msg('0:message', 'user', 'question')])); h.hub.handlers.set('hub.history', () => undefined)
    batch(h.socket, 'sub1', [ev(1, { type: 'tool_call', payload: { id: 'call-1' } })], 'c1'); h.timers.advance(HISTORY_REFRESH_MS); const delayed = h.hub.all('hub.history').at(-1)!
    batch(h.socket, 'sub1', [ev(2, { type: 'turn_end', payload: {} })], 'c2')
    h.hub.handlers.set('hub.history', () => page([msg('0:message', 'user', 'question'), tool('1:tool:0', 'call-1', 'ok'), msg('2:message', 'assistant', 'Final reply')]))
    h.socket.respond(delayed.id, page([msg('0:message', 'user', 'question')])); await settle()
    expect(h.hub.all('hub.history').at(-1)?.id).not.toBe(delayed.id); expect(visible(h.store).at(-1)).toMatchObject({ kind: 'assistant', text: 'Final reply' }); h.controller.dispose()
  })
  it('makes history failures visible and ignores responses after switching tasks', async () => {
    const h = await openWith(() => ({ __error: { code: 'unavailable', message: 'History unavailable' } }))
    expect(h.store.getSnapshot().selected).toMatchObject({ phase: 'error', error: 'History unavailable' })
    h.hub.handlers.set('hub.history', () => undefined); h.controller.openSession('w1', 's1'); const old = h.hub.all('hub.history').at(-1)!
    h.hub.handlers.set('hub.history', () => page([msg('0:message', 'assistant', 'other task')])); h.controller.openSession('w1', 's2')
    h.socket.respond(old.id, page([msg('0:message', 'assistant', 'wrong task')])); await settle(); expect(visible(h.store).at(-1)).toMatchObject({ text: 'other task' }); h.controller.dispose()
  })
  it('refreshes on gaps and resumes a watermark, never a full-journal replay', async () => {
    const h = await openWith(() => page([msg('0:message', 'assistant', 'initial')]))
    h.hub.handlers.set('hub.history', () => page([msg('10:message', 'assistant', 'after gap')]))
    h.socket.event('hub.stream_gap', { subscription_id: 'sub1', reason: 'retention', watermark: 'gap-edge' }); await settle()
    expect([visible(h.store).map(b => 'text' in b ? b.text : ''), h.hub.all('hub.events.subscribe').map(f => f.params.after_cursor)]).toEqual([['after gap'], ['live-edge', 'live-edge']]); h.controller.dispose()
  })
  it('shows reset failures and refuses to resubscribe without a safe cursor', async () => {
    const h = await openWith(() => page([msg('0:message', 'assistant', 'initial')]))
    h.hub.handlers.set('hub.events.read', () => ({ __error: { code: 'unavailable', message: 'No live boundary' } }))
    h.socket.event('hub.stream_gap', { subscription_id: 'sub1', reason: 'retention' }); await settle()
    expect([h.store.getSnapshot().selected?.error, h.hub.all('hub.events.subscribe').length]).toEqual(['No live boundary', 1]); expect(visible(h.store).at(-1)).toMatchObject({ text: 'initial' }); h.controller.dispose()
  })
  it('recovers pre-existing waiting interactions separately, without replaying tools/text into the view or resurrecting live resolutions', async () => {
    const h = await openWith(() => page([msg('0:message', 'assistant', 'Latest history only')]), [summary({ id: 's1', status: 'needs_you', pendingCount: 2 })])
    expect(h.hub.all('hub.events.subscribe')).toHaveLength(2)
    batch(h.socket, 'sub1', [ev(20, { type: 'permission_resolved', payload: { request_id: 'already-done' } })], 'c20')
    batch(h.socket, 'sub2', [ev(1, { type: 'text_part', payload: { text: 'Never replay this old text' } }), ev(2, { type: 'tool_call', payload: { id: 'old-tool', name: 'Bash' } }), ev(3, { type: 'approval_request', payload: { id: 'already-done', tool_name: 'Bash' } }), ev(4, { type: 'question_request', payload: { id: 'waiting', questions: [{ id: 'q1', question: 'Choose?', options: ['yes', 'no'] }] } })], 'W'); await settle()
    expect(visible(h.store)).toHaveLength(1); expect(visible(h.store)[0]).toMatchObject({ text: 'Latest history only' })
    expect([h.store.getSnapshot().selected?.tail.pending.map(i => i.id), h.hub.all('hub.events.unsubscribe').some(f => f.params.subscription_id === 'sub2')]).toEqual([['waiting'], true]); h.controller.dispose()
  })
  it('keeps older-history errors retryable without discarding the conversation', async () => {
    const h = await openWith(p => p.before === undefined ? page([msg('10:message', 'assistant', 'newest')], 'before-10') : { __error: { code: 'unavailable', message: 'Try again later' } })
    await h.controller.loadOlder(); expect(h.store.getSnapshot().selected).toMatchObject({ hasOlder: true, loadingOlder: false, olderError: 'Try again later' }); expect(visible(h.store).at(-1)).toMatchObject({ text: 'newest' })
    h.hub.handlers.set('hub.history', () => page([msg('0:message', 'user', 'oldest')])); await h.controller.loadOlder()
    expect([h.store.getSnapshot().selected?.olderError, visible(h.store).length]).toEqual([undefined, 2]); h.controller.dispose()
  })
})

describe('authoritative history windows', () => {
  it('keeps loaded earlier pages, replaces changed action contents, and bounds memory', () => {
    let s = reduceHub(liveState(), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    const load = (actions: unknown[], before: string | null = null) => { s = reduceHub(s, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page: parseHistoryPage(page(actions, before)), throughIds: [] }) }
    load([msg('10:message', 'assistant', 'partial')], 'before-10'); s = reduceHub(s, { type: 'olderLoaded', blocks: parseHistoryPage(page([msg('0:message', 'user', 'old')])).blocks, hasMore: false })
    load([msg('10:message', 'assistant', 'complete'), msg('11:message', 'assistant', 'new')], 'before-10')
    expect([s.selected?.older.map(b => 'text' in b ? b.text : ''), s.selected?.hasOlder]).toEqual([['old', 'complete', 'new'], false])
    load(Array.from({ length: 1000 }, (_, i) => msg(`${i}:message`, 'assistant', String(i))))
    expect(s.selected?.older.length).toBeLessThanOrEqual(360); expect(s.selected?.historyActionIds.length).toBeLessThanOrEqual(360)
  })
  it('shows only what the person typed, never the model-only turn-context block', () => {
    const wrapped = '<turn-context>\nCurrent goal: ship it\n<memory-context>notes</memory-context>\n</turn-context>\n\nY'
    expect(parseHistoryPage(page([msg('0:message', 'user', wrapped)])).blocks[0]).toMatchObject({ kind: 'user', text: 'Y' })
    expect([userInputOf(wrapped).text, userInputOf([{ type: 'text', text: wrapped }]).text, userInputOf('why does <turn-context> leak?').text]).toEqual(['Y', 'Y', 'why does <turn-context> leak?'])
  })
  it('never shows a message Xerxes wrote to itself as something the person said', () => {
    const user = (id: string, content: unknown, extra: Record<string, unknown> = {}) => ({ id, messages: [{ role: 'user', content, ...extra }], executions: [], thinking: [] })
    const { blocks } = parseHistoryPage(page([
      user('0:message', 'Fix the tests'),
      user('1:message', '<hook-feedback source="tools">\nFrom hooks the user has set up.\n</hook-feedback>', { origin: 'harness' }),
      user('2:message', [{ type: 'text', text: 'Run the narrowest relevant check.' }], { origin: 'harness' }),
      user('3:message', 'Goal round 2/10 — keep going'),
      user('4:message', 'Immortals board #7 (@lint)', { origin: 'agent' }),
      user('5:message', '[steer from user]\nUse the phone size'),
      user('6:message', [{ type: 'text', text: '[image omitted: 12 KB]' }, { type: 'text', text: 'long prompt' }], { displayText: 'Look at this' }),
    ]))
    expect(blocks.map(b => [b.kind, 'text' in b ? b.text : ''])).toEqual([
      ['user', 'Fix the tests'], ['notice', 'Immortals · #7 from @lint'], ['user', 'Use the phone size'], ['user', 'Look at this'],
    ])
    expect(blocks.at(-1)).toMatchObject({ images: 1 })
    expect(parseHistoryPage(page([user('0:message', 'Long summary', { xerxes_compaction_summary: true })])).blocks).toMatchObject([{ kind: 'notice', text: 'Earlier messages were summarized' }])
  })
  it('applies the same rule to a turn that starts while the task is open', () => {
    const begin = (payload: Record<string, unknown>) => foldSessionEvent(EMPTY_TAIL, { id: 'e1', type: 'turn_begin', payload })
    expect(begin({ text: 'Keep going', origin: 'goal' })).toMatchObject({ blocks: [], status: 'working' })
    expect(begin({})).toMatchObject({ blocks: [], status: 'working' })
    expect(begin({ text: 'Continue after the runtime restart', origin: 'agent' }).blocks).toMatchObject([{ kind: 'notice', text: 'Continue after the runtime restart' }])
    expect(begin({ text: 'Fix it' }).blocks).toMatchObject([{ kind: 'user', text: 'Fix it' }])
  })
  it('rejects unreadable pages rather than treating missing history as an empty conversation', () => {
    expect(() => parseHistoryPage({ history: null })).toThrow('did not return a history page'); expect(parseHistoryPage(page([]))).toMatchObject({ blocks: [], actionIds: [], hasMore: false })
  })
  it('parses actual daemon tool-call messages with no executions and preserves full assistant text', () => {
    const text = 'answer '.repeat(2000), parsed = parseHistoryPage(page([tool('0:tool:0', 'call-1', 'Tool execution failed: bad'), msg('1:message', 'assistant', text)]))
    expect(parsed.blocks[0]).toMatchObject({ kind: 'tool', name: 'exec_command', callId: 'call-1', summary: 'bun test', state: 'error' }); expect(parsed.blocks.at(-1)).toMatchObject({ kind: 'assistant', text })
  })
})
