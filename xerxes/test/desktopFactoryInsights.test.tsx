// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import type { FactoryBoardRow } from '../src/client/factoryBoard.js'
import type { FactoryInsightResult } from '../src/client/factoryInsights.js'
import { FactoryInsights, FactoryRecipes, requestFactoryInsights } from '../src/desktop/renderer/FactoryInsights.js'
import { DEFAULT_DESKTOP_INIT_RESULT as init, defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'

const rows: FactoryBoardRow[] = ['a', 'b'].map((id, i) => ({ id, sessionId: `job-${id}`, title: `Fix ${id}`, revision: 2, updatedAt: 100000, repairs: i,
  stage: 'handoff', status: 'applied', startedAt: 1000, handoffAt: 61000, message: 'Raw instructions', passed: 1, total: 1, reviewsDone: 1, reviewsTotal: 1,
  issues: ['runner'], stats: { elapsedMs: 100, waitMs: 0, calls: 3, inputTokens: 10, outputTokens: 5, complete: i === 0, interventions: i, checks: 1, workers: 1 } }))
const result: FactoryInsightResult = { preferences: { revision: 'a'.repeat(64), earlyPreflight: false, fullReview: false, concurrency: 2 },
  proposals: [{ recipe: 'earlyPreflight', id: 'b'.repeat(64), version: 1, count: 2, examples: rows.map(({ id, sessionId, revision }) => ({ id, sessionId, revision })) }] }
async function fixture() {
  const harness = await startDesktopStore(method => method === 'initialize' ? { ...init, session: { ...init.session, key: 'active' }, factory_supported: true, personalization_supported: true } : defaultDesktopResponder(method))
  const { store } = harness
  store.selectFactory(store.getSnapshot(), true)
  store.showFactoryBoard(store.getSnapshot(), true)
  return harness
}

test('compact private learning view labels sample, unknowns and time to handoff without inferring shipment', async () => {
  const { store, dispose } = await fixture()
  try {
    const snap = store.getSnapshot(), html = renderToStaticMarkup(<FactoryInsights snap={snap} rows={rows} truncated />)
    for (const text of ['<h1>Insights</h1>', 'First pass', '50%', '1/2', '2 jobs', 'truncated', '6 calls', '1 repair', '1 intervention', '1m', 'Median to handoff', 'Needed repair', 'Stopped', 'usage incomplete', 'pricing unavailable']) expect(html).toContain(text)
    expect(html).not.toMatch(/shipped|\$0|Raw instructions/i)
    const empty = renderToStaticMarkup(<FactoryInsights snap={snap} rows={[]} truncated={false} />)
    expect(empty).not.toMatch(/0%|\$0|NaN/)
    expect(renderToStaticMarkup(<FactoryInsights snap={{ ...snap, factory: null }} rows={rows} truncated={false} />)).toBe('')
  } finally { dispose() }
})

test('Insights uses a median of recorded handoff times, excluding long jobs not yet handed off', async () => {
  const { store, dispose } = await fixture()
  try {
    const timed = [60_000, 90_000, 480_000].map((time, i) => ({ ...rows[0]!, id: `timed${i}`, handoffAt: 1000 + time }))
    const { handoffAt: _handoff, ...untimed } = rows[1]!
    const sample: FactoryBoardRow[] = [...timed, { ...untimed, status: 'stopped', stage: 'build', updatedAt: 800_000 }]
    const html = renderToStaticMarkup(<FactoryInsights snap={store.getSnapshot()} rows={sample} truncated={false} />)
    expect(html).toMatch(/<dt>Median to handoff<\/dt><dd>1m 30s<\/dd>/)
    expect(html).toMatch(/<dt>Stopped<\/dt><dd>1<\/dd>/)
    expect(html).toMatch(/<dt>Needed repair<\/dt><dd>1<\/dd>/)
  } finally { dispose() }
})

test('recipe requires deliberate review of examples and expected behavior; rollback survives lost examples', () => {
  const props = { rows, busy: false, change: () => {}, open: () => {} }
  const html = renderToStaticMarkup(<FactoryRecipes {...props} result={result} />)
  for (const text of ['Suggested improvement', 'Project preferences', 'Parallel jobs', 'v1', 'Before', 'After', 'Test case', 'Replay', 'Fix a', 'Fix b', '2 jobs']) expect(html).toContain(text)
  expect(html).toMatch(/<details[^>]*><summary>Review suggestion<\/summary>[\s\S]*>Adopt<[\s\S]*>Dismiss<[\s\S]*<\/details>/)
  expect(html).toMatch(/<input type="radio"[^>]*\/>[\s\S]*<input type="radio"[^>]*checked=""/)
  expect(html).not.toContain('Raw instructions')
  const stale = renderToStaticMarkup(<FactoryRecipes {...props} rows={rows.slice(1)} result={result} />)
  expect(stale).toContain('Jobs changed')
  expect(stale).not.toContain('>Adopt<')
  const review = renderToStaticMarkup(<FactoryRecipes {...props} rows={rows.map(row => ({ ...row, issues: ['security'] }))}
    result={{ ...result, proposals: result.proposals.map(p => ({ ...p, recipe: 'fullReview' })) }} />)
  expect(review).toContain('Full review')
  expect(review).toContain('2 security')
  expect(review).toContain('one job')
  expect(review).not.toContain('use Replay')
  const active = renderToStaticMarkup(<FactoryRecipes {...props} rows={[]} result={{ preferences: { ...result.preferences, fullReview: true }, proposals: [] }} />)
  expect(active).toContain('Active for future jobs')
  expect(active).toContain('Roll back')
  expect(active).not.toContain('>Adopt<')
})

test('bound factory.run rejects stale buttons, delayed replies, unauthorized contexts and malformed results', async () => {
  const { store, bridge, dispose } = await fixture()
  try {
    const snap = store.getSnapshot(); let current = snap
    const request = () => requestFactoryInsights(snap, { action: 'insights' }, () => current, bridge)
    bridge.resetCalls(); bridge.respondWith(() => ({ ok: true, insights: result }))
    for (current of [{ ...snap, sessionKey: 'other' }, { ...snap, cwd: '/elsewhere' }, { ...snap, factory: null }, { ...snap, factoryBoard: null }, { ...snap, storageScope: 'ssh:host' }, { ...snap, sessionOpenRevision: snap.sessionOpenRevision + 1 }]) await expect(request()).rejects.toThrow()
    expect(bridge.calls).toHaveLength(0)
    current = snap
    expect(await request()).toEqual(result)
    expect(bridge.calls).toEqual([{ method: 'factory.run', params: { action: 'insights', session_id: init.session.id, session_key: 'active' } }])
    const update = { action: 'preference', revision: result.preferences.revision, change: { kind: 'concurrency', value: 1 } } as const
    await expect(requestFactoryInsights(snap, update, () => current, bridge)).rejects.toThrow()
    expect(bridge.calls.at(-1)?.params).toEqual({ ...update, session_id: init.session.id, session_key: 'active' })
    const delayed = request(); current = { ...snap, currentId: 'other' }
    await expect(delayed).rejects.toThrow()
    current = snap; bridge.respondWith(() => ({ ok: true, insights: { ...result, proposals: [{}] } }))
    await expect(request()).rejects.toThrow()
  } finally { dispose() }
})
