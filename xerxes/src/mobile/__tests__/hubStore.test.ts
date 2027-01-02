// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { parsePresence, presenceChips } from '../../client/hubParsers.js'
import { connectionBanner, createHubStore, inboxCounts, inboxTasks, orderTasks, reduceHub, type HubState } from '../../client/hubStore.js'
import { EMPTY_TAIL, TAIL_BLOCK_LIMIT, foldAll, foldSessionEvent } from '../../client/sessionFold.js'
import { mergeUsageReports, usageFromResult } from '../../client/usageMerge.js'
import { hubEvent, liveState, minutesAgo, summary, workspace } from './helpers.js'

const withSelected = (events: ReturnType<typeof hubEvent>[] = []): HubState => {
  let s = reduceHub(liveState([summary({ id: 's1', title: 'Fix bug' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
  s = reduceHub(s, { type: 'events', events })
  return reduceHub(s, { type: 'sessionReady', workspaceId: 'w1', sessionId: 's1' })
}

describe('Inbox ordering and counts', () => {
  it('puts needs_you first, then working, then failed, then idle by recency', () => {
    const state = liveState([
      summary({ id: 'idle-old', status: 'idle', updatedAt: minutesAgo(300) }), summary({ id: 'working', status: 'working', updatedAt: minutesAgo(50) }),
      summary({ id: 'needs', status: 'needs_you', pendingCount: 1, updatedAt: minutesAgo(200) }), summary({ id: 'idle-new', status: 'idle', updatedAt: minutesAgo(2) }),
      summary({ id: 'failed', status: 'failed', updatedAt: minutesAgo(30) }),
    ])
    expect(inboxTasks(state).map(t => t.id)).toEqual(['needs', 'working', 'failed', 'idle-new', 'idle-old'])
  })
  it('sinks tasks of unavailable workspaces and keeps them out of the needs-you count', () => {
    const state = liveState([summary({ id: 'a', workspaceId: 'w1', status: 'idle' }), summary({ id: 'b', workspaceId: 'w2', status: 'needs_you', pendingCount: 1 })], [workspace('w1', 'Mac'), workspace('w2', 'Server', 'offline')])
    expect(orderTasks(Object.values(state.tasks), state.workspaces).map(t => t.id)).toEqual(['a', 'b'])
    expect(inboxCounts(state)).toMatchObject({ needsYou: 0, unavailable: 1 })
  })
  it('filters by workspace and status', () => {
    const state = liveState([summary({ id: 'a', workspaceId: 'w1', status: 'working' }), summary({ id: 'b', workspaceId: 'w2', status: 'working' }), summary({ id: 'c', workspaceId: 'w1', status: 'idle' })], [workspace('w1', 'Mac'), workspace('w2', 'Server')])
    expect(inboxTasks(state, { workspaceId: 'w1', status: 'working' }).map(t => t.id)).toEqual(['a'])
  })
  it('counts a pending interaction once however often its request is replayed', () => {
    const request = hubEvent('approval_request', { id: 'r1', tool_name: 'exec_command' })
    let s = reduceHub(liveState([summary({ id: 's1', status: 'working' })]), { type: 'events', events: [request], tail: false })
    s = reduceHub(s, { type: 'events', events: [{ ...request, event_id: 'again', sequence: 99 }], tail: false })
    expect(Object.values(s.tasks)[0]).toMatchObject({ status: 'needs_you', pendingCount: 1 }); expect(inboxCounts(s).needsYou).toBe(1)
    s = reduceHub(s, { type: 'events', events: [hubEvent('approval_response', { request_id: 'r1', response: 'approve' })], tail: false })
    expect(Object.values(s.tasks)[0]?.pendingCount).toBe(0)
  })
  it('does not fold summary-only events into the open task transcript', () => {
    expect(reduceHub(withSelected(), { type: 'events', events: [hubEvent('text_part', { text: 'hello' })], tail: false }).selected?.tail.blocks).toHaveLength(0)
  })
})

describe('presence', () => {
  it('collapses several devices of one person into one chip and drops yourself', () => {
    expect(presenceChips([{ userId: 'bob', name: 'Bob', deviceId: 'd1', state: 'watching' }, { userId: 'bob', name: 'Bob', deviceId: 'd2', state: 'typing' }, { userId: 'me', name: 'Ann', deviceId: 'd3', state: 'watching' }], 'me')).toEqual([{ userId: 'bob', name: 'Bob', state: 'typing', devices: 2 }])
  })
  it('reads the Hub participants payload', () => {
    expect(parsePresence({ workspace_id: 'w1', session_id: 's1', participants: [{ principal_id: 'u2', display_name: 'Bob', state: 'typing' }, { display_name: 'no id' }] })?.entries).toEqual([{ userId: 'u2', name: 'Bob', deviceId: '', state: 'typing' }])
  })
})

describe('selected session', () => {
  it('keeps a bounded tail and says older blocks exist', () => {
    const tail = foldAll(EMPTY_TAIL, Array.from({ length: 120 }, (_, i) => ({ id: `e${i}`, type: 'tool_call', payload: { id: `t${i}`, name: 'exec_command', arguments: '{"command":"ls"}' } })))
    expect(tail.blocks).toHaveLength(TAIL_BLOCK_LIMIT); expect(tail.truncated).toBe(true); expect(tail.blocks.at(-1)).toMatchObject({ callId: 't119' })
  })
  it('streams text into one block and settles it at turn end', () => {
    let tail = foldSessionEvent(foldSessionEvent(EMPTY_TAIL, { id: 'a', type: 'text_part', payload: { text: 'Hel' } }), { id: 'b', type: 'text_part', payload: { text: 'lo' } })
    expect(tail.blocks).toHaveLength(1); expect(tail.blocks[0]).toMatchObject({ kind: 'assistant', text: 'Hello', streaming: true })
    tail = foldSessionEvent(tail, { id: 'c', type: 'turn_end', payload: {} })
    expect(tail.blocks[0]).toMatchObject({ streaming: false }); expect(tail.status).toBe('idle')
  })
  it('does not mutate the previous tail', () => {
    const before = foldSessionEvent(EMPTY_TAIL, { id: 'a', type: 'text_part', payload: { text: 'x' } }), snap = JSON.stringify(before)
    foldSessionEvent(before, { id: 'b', type: 'text_part', payload: { text: 'y' } }); expect(JSON.stringify(before)).toBe(snap)
  })
  it('holds a requested model apart from the effective one until the task reports it', () => {
    let s = withSelected([hubEvent('status_update', { model: 'model-a' })]); expect(s.selected?.model).toMatchObject({ effective: 'model-a', phase: 'idle' })
    s = reduceHub(s, { type: 'config', field: 'model', value: { requested: 'model-b', phase: 'requested' } }); expect(s.selected?.model).toMatchObject({ effective: 'model-a', requested: 'model-b', phase: 'requested' })
    s = reduceHub(s, { type: 'config', field: 'model', value: { phase: 'accepted' } }); expect(s.selected?.model).toMatchObject({ effective: 'model-a', requested: 'model-b', phase: 'accepted' })
    s = reduceHub(s, { type: 'events', events: [hubEvent('status_update', { model: 'model-b' })] })
    expect([s.selected?.model.effective, s.selected?.model.phase, s.selected?.model.requested]).toEqual(['model-b', 'idle', undefined])
  })
  it('keeps a rejected request visible with its message', () => {
    let s = reduceHub(withSelected([hubEvent('status_update', { model: 'model-a' })]), { type: 'config', field: 'model', value: { requested: 'model-b', phase: 'requested' } })
    s = reduceHub(s, { type: 'config', field: 'model', value: { phase: 'rejected', message: 'not permitted' } })
    expect(s.selected?.model).toMatchObject({ effective: 'model-a', phase: 'rejected', message: 'not permitted' })
  })
  it('tracks a pending approval with the real command and clears it when resolved by someone else', () => {
    let s = withSelected([hubEvent('approval_request', { id: 'r1', tool_name: 'exec_command', arguments: { command: 'rm -rf build', cwd: '/proj' }, cwd: '/proj' })])
    expect(s.selected?.tail.pending[0]).toMatchObject({ id: 'r1', toolName: 'exec_command', command: 'rm -rf build', workspace: '/proj' })
    s = reduceHub(s, { type: 'decision', interactionId: 'r1', state: { phase: 'sending', decision: 'once' } })
    s = reduceHub(s, { type: 'events', events: [hubEvent('approval_response', { request_id: 'r1', response: 'reject' }, { actor: { principal_kind: 'user', principal_id: 'u2', display_name: 'Bob' } })] })
    expect(s.selected?.tail.pending).toHaveLength(0); expect(s.selected?.tail.resolved.r1).toMatchObject({ by: 'Bob', decision: 'reject' })
  })
  it('does not replay a resolved interaction into the pending list', () => {
    const request = hubEvent('approval_request', { id: 'r1', tool_name: 'exec_command' })
    const s = reduceHub(withSelected([request, hubEvent('approval_response', { request_id: 'r1', response: 'approve' })]), { type: 'events', events: [{ ...request, event_id: 'dup', sequence: 500 }] })
    expect(s.selected?.tail.pending).toHaveLength(0)
  })
  it('resets the folded tail on a stream reset', () => {
    let s = withSelected([hubEvent('text_part', { text: 'hello' })]); expect(s.selected?.tail.blocks).toHaveLength(1)
    s = reduceHub(s, { type: 'sessionReset', workspaceId: 'w1', sessionId: 's1' })
    expect(s.selected).toMatchObject({ phase: 'loading', hasOlder: false }); expect(s.selected?.tail.blocks).toHaveLength(0)
  })
  it('bounds the older pages it keeps', () => {
    let s = withSelected(); const page = Array.from({ length: 300 }, (_, i) => ({ kind: 'notice' as const, id: `n${i}`, text: 't', error: false }))
    for (let i = 0; i < 3; i += 1) s = reduceHub(s, { type: 'olderLoaded', blocks: page, hasMore: true, cursor: i })
    expect(s.selected?.older.length).toBeLessThanOrEqual(400)
  })
})

describe('store', () => {
  it('notifies subscribers only when state changes and gives a stable snapshot', () => {
    const store = createHubStore(liveState()); let calls = 0; const stop = store.subscribe(() => { calls += 1 }), before = store.getSnapshot()
    store.dispatch({ type: 'inboxLoaded' }); expect(store.getSnapshot()).toBe(before); expect(calls).toBe(0)
    store.dispatch({ type: 'connection', status: { state: 'reconnecting', attempt: 1 } }); expect(calls).toBe(1)
    stop(); store.dispatch({ type: 'connection', status: { state: 'live' } }); expect(calls).toBe(1)
  })
  it('words the connection banner honestly', () => {
    expect([connectionBanner({ state: 'live' }), connectionBanner({ state: 'reconnecting', attempt: 2 })?.text, connectionBanner({ state: 'revoked', reason: 'Signed out.' })?.tone])
      .toEqual([undefined, 'Reconnecting — status may be outdated', 'problem'])
  })
})

describe('usage merge', () => {
  const profile = (fetchedAt: number) => ({ profile: 'claude-max', label: 'Claude Max', provider: 'anthropic', model: 'x', active: true, source: 'claude', status: 'ok' as const, plan: 'Max', windows: [{ label: '5-hour', usedPercent: 40 }], fetchedAt })
  it('counts a plan shared by several workspaces once, newest wins', () => {
    const merged = mergeUsageReports([{ fetchedAt: 1, profiles: [profile(100)] }, { fetchedAt: 2, profiles: [profile(200)] }])
    expect(merged.profiles).toHaveLength(1); expect(merged.profiles[0]?.fetchedAt).toBe(200)
  })
  it('counts a runtime once when its report arrives twice', () => {
    const report = { models: [{ model: 'm', calls: 2, input_tokens: 10, output_tokens: 5 }] }
    expect(usageFromResult({ reports: [{ runtime_id: 'r1', report }, { runtime_id: 'r1', report }] }).models?.[0]?.calls).toBe(2)
  })
  it('reads plan limits and the start date beside the by_model rows, counting a shared plan once', () => {
    const report = usageFromResult({ by_model: [{ model: 'm', calls: 1, input_tokens: 5, output_tokens: 1, cache_read_tokens: 7 }], models_since: 1_000, profiles: [profile(100), profile(200)] })
    expect(report).toMatchObject({ modelsSince: 1_000, profiles: [{ plan: 'Max', fetchedAt: 200 }], models: [{ cacheRead: 7 }] }); expect(report.profiles).toHaveLength(1)
  })
  it('reads the Hub by_model rows and keeps plan-paid cost labelled', () => {
    expect(usageFromResult({ by_model: [{ model: 'm', calls: 1, input_tokens: 5, output_tokens: 1, cost_usd: 2, cost_basis: 'subscription' }] }).models?.[0]).toMatchObject({ costBasis: 'subscription', costUsd: 2 })
  })
})
