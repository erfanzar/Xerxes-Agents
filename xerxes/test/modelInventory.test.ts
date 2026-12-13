// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { modelInventory, type ModelInventoryPort } from '../src/runtime/modelInventory.js'

const profiles = [
  { name: 'local', provider: 'custom', model: 'small', active: true, api_key: 'never-return', base_url: 'secret-endpoint' },
  { name: 'second', provider: 'custom', model: 'large', active: false },
]
const port: ModelInventoryPort = {
  profiles: () => profiles,
  discover: async () => ({ models: [{ id: 'small', context_limit: 32000, context_source: 'provider' }, { id: 'large' }], source: 'remote' }),
  reasoning: async () => ({ efforts: ['low', 'high'], source: 'provider_reported', shape: 'effort' }),
}
const inv = (req: Record<string, unknown>, extra?: Partial<ModelInventoryPort>, sig?: AbortSignal) => modelInventory(extra ? { ...port, ...extra } : port, req, sig)

test('empty optional profile fields list providers instead of looking up a blank profile', async () => {
  for (const provider_profile of ['', '  ']) {
    expect(await inv({ provider_profile, include_usage: false, query: '', offset: 0, limit: 1, revision: '' })).toMatchObject({ mode: 'providers', configured_profiles: 2 })
    await expect(inv({ provider_profile, include_usage: true })).rejects.toThrow('requires provider_profile')
  }
})

test('first-page retries recover from empty, stale and different-query revisions', async () => {
  const providers = await inv({}), current = await inv({ provider_profile: 'local' })
  for (const revision of ['', 'stale', providers.revision]) {
    for (const offset of [undefined, 0]) {
      const ref = await inv({ provider_profile: 'local', query: '', include_usage: true, revision, ...(offset === undefined ? {} : { offset }) })
      expect([ref.entries, ref.revision]).toEqual([current.entries, current.revision])
    }
  }
  expect((await inv({ provider_profile: 'local', query: 'small', revision: current.revision })).entries.map(e => e.model)).toEqual(['small'])
  await expect(inv({ provider_profile: 'local', offset: 1, revision: '' })).rejects.toThrow('omit revision')
  const first = await inv({ provider_profile: 'local', limit: 1, offset: 0, revision: 'stale' })
  expect((await inv({ provider_profile: 'local', offset: first.next_offset, revision: first.revision })).entries.map(e => e.model)).toEqual(['small'])
})

test('profile inventory is bounded, counts providers and never exposes connection credentials', async () => {
  const res = await inv({ limit: 1 })
  expect(res).toMatchObject({ configured_profiles: 2, configured_providers: 1, next_offset: 1, quota: { status: 'unknown', remaining_tokens: null } })
  for (const s of ['never-return', 'secret-endpoint']) expect(JSON.stringify(res)).not.toContain(s)
  expect((await inv({ offset: 1, revision: res.revision })).entries[0]?.provider_profile).toBe('second')
  await expect(inv({ offset: 1 })).rejects.toThrow('revision')
  await expect(inv({ offset: 1, revision: res.revision }, { profiles: () => profiles.slice(0, 1) })).rejects.toThrow('changed')
})

test('model detail keeps unknown capacity separate from subscription allowance and validates paging', async () => {
  expect((await inv({ provider_profile: 'local', query: 'small' })).entries).toEqual([{
    provider_profile: 'local', provider: 'custom', model: 'small', spawn_supported: true, context_window: 32000, max_output_tokens: null,
    context_source: 'provider', output_source: 'unknown', reasoning_efforts: ['low', 'high'], reasoning_source: 'provider_reported', reasoning_shape: 'effort', default_reasoning_effort: null,
  }])
  await expect(inv({ provider_profile: 'missing' })).rejects.toThrow('Unknown')
  await expect(inv({ limit: 51 })).rejects.toThrow('limit')
})

test('cancellation and discovery failures do not masquerade as empty catalogs', async () => {
  await expect(inv({}, undefined, AbortSignal.abort(new Error('cancelled')))).rejects.toThrow('cancelled')
  await expect(inv({ provider_profile: 'local' }, { discover: async () => { throw new Error('discovery failed') } })).rejects.toThrow('discovery failed')
  const ctrl = new AbortController(); let reasoning = 0
  await expect(inv({ provider_profile: 'local' }, {
    discover: async () => { ctrl.abort(new Error('cancelled')); return { models: [{ id: 'small' }], source: 'remote' } },
    reasoning: async () => { reasoning++; return { efforts: [], source: 'unknown', shape: 'inherent' } },
  }, ctrl.signal)).rejects.toThrow('cancelled')
  expect(reasoning).toBe(0)
})

test('routing preferences are scoped and invalidate catalog pagination when changed', async () => {
  const notes = [{ provider_profile: 'local', model: '', note: 'Prefer for exploration', revision: 1 }, { provider_profile: 'local', model: 'small', note: 'Quick checks', revision: 1 }]
  const noted = { routingNotes: () => notes }
  const summary = await inv({}, noted)
  expect(JSON.stringify(summary.entries[0])).toContain('Prefer for exploration'); expect(JSON.stringify(summary.entries[0])).not.toContain('Quick checks'); expect(JSON.stringify(summary.entries[1])).not.toContain('routing_notes')
  const detail = await inv({ provider_profile: 'local' }, noted)
  expect(JSON.stringify(detail.entries.find(e => e.model === 'small'))).toContain('Quick checks'); expect(JSON.stringify(detail.entries.find(e => e.model === 'large'))).not.toContain('Quick checks')
  notes[0]!.note = ''; notes[0]!.revision++
  await expect(inv({ offset: 1, revision: summary.revision }, noted)).rejects.toThrow('changed')
  expect(JSON.stringify((await inv({}, noted)).entries)).not.toContain('routing_notes')
})

test('large UTF-8 notes paginate into intact responses within the tool byte limit', async () => {
  const names = Array.from({ length: 50 }, (_, i) => `model-${String(i).padStart(2, '0')}`)
  const extra: Partial<ModelInventoryPort> = {
    routingNotes: () => [{ provider_profile: 'local', model: '', note: '界'.repeat(2000), revision: 1 }, ...names.map(m => ({ provider_profile: 'local', model: m, note: '文'.repeat(2000), revision: 1 }))],
    discover: async () => ({ source: 'fixture', models: names.map(id => ({ id })) }),
  }
  let offset = 0, revision: string | undefined; const seen: string[] = []
  do {
    const res = await inv({ provider_profile: 'local', limit: 50, offset, ...(revision ? { revision } : {}) }, extra)
    expect(new TextEncoder().encode(JSON.stringify(res)).byteLength).toBeLessThanOrEqual(60000)
    seen.push(...res.entries.map(e => e.model as string)); revision = res.revision
    if (res.next_offset === null) break
    expect(res.next_offset).toBeGreaterThan(offset); offset = res.next_offset
  } while (offset < names.length)
  expect(seen).toEqual(names)
})

test('reasoning discovery preserves fallback provenance, control shape and unknown defaults', async () => {
  for (const source of ['bundled_catalog', 'provider_fallback', 'unknown'] as const) {
    expect((await inv({ provider_profile: 'local' }, { reasoning: async () => ({ efforts: ['off', 'on'], source, shape: 'toggle' }) })).entries[0])
      .toMatchObject({ reasoning_source: source, reasoning_shape: 'toggle', default_reasoning_effort: null })
  }
  expect((await inv({ provider_profile: 'local' }, { reasoning: async () => ({ efforts: ['low', 'high'], source: 'provider_reported', shape: 'effort', defaultEffort: 'high' }) })).entries[0]?.default_reasoning_effort).toBe('high')
})

test('pagination invalidates when reasoning metadata or discovery provenance changes', async () => {
  let effort = 'high', source = 'remote'
  const extra: Partial<ModelInventoryPort> = {
    discover: async () => ({ ...(await port.discover('local')), source }),
    reasoning: async (_p, m) => ({ efforts: ['low', m === 'large' ? effort : 'high'], defaultEffort: m === 'large' ? effort : 'high', source: 'provider_reported', shape: 'effort' }),
  }
  const first = await inv({ provider_profile: 'local', limit: 1 }, extra); expect(first.next_offset).toBe(1)
  await inv({ provider_profile: 'local', offset: 1, revision: first.revision }, extra)
  effort = 'medium'; await expect(inv({ provider_profile: 'local', offset: 1, revision: first.revision }, extra)).rejects.toThrow('changed')
  const ref = await inv({ provider_profile: 'local', limit: 1 }, extra); source = 'profile'
  await expect(inv({ provider_profile: 'local', offset: 1, revision: ref.revision }, extra)).rejects.toThrow('changed')
})

test('quota lookup is opt-in and bound to the requested provider profile', async () => {
  const reqs: string[] = [], extra: Partial<ModelInventoryPort> = { quota: async n => { reqs.push(n); return { status: 'unknown', remaining_tokens: null, reason: 'fixture unavailable' } } }
  await inv({ provider_profile: 'local' }, extra); expect(reqs).toEqual([])
  expect((await inv({ provider_profile: 'local', include_usage: true }, extra)).quota).toMatchObject({ reason: 'fixture unavailable' }); expect(reqs).toEqual(['local'])
  await expect(inv({ include_usage: true }, extra)).rejects.toThrow('requires provider_profile')
  await expect(inv({ include_usage: 'yes' }, extra)).rejects.toThrow('Invalid')
})
