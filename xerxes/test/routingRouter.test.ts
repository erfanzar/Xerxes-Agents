// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { parseRoutingConfig, type ConfiguredRoute } from '../src/routing/config.js'
import { PolicyRouter, estimateCostUsd, renderRouteDecision, type PolicyRouterOptions } from '../src/routing/router.js'
import type { RouteCandidate, RouteDecision, TaskRequirements } from '../src/routing/types.js'

const LOCAL: RouteCandidate = { id: 'local-small', profile: 'llama', model: 'bonsai-8b', trust: 'local', tier: 1, contextLimit: 8000 }
const CLOUD_MID: RouteCandidate = { id: 'cloud-mid', profile: 'hosted', model: 'mid', trust: 'cloud', tier: 2, inputUsdPerMTok: 1, outputUsdPerMTok: 5, contextLimit: 100_000 }
const CLOUD_BIG: RouteCandidate = { id: 'cloud-big', profile: 'hosted', model: 'big', trust: 'cloud', tier: 3, inputUsdPerMTok: 3, outputUsdPerMTok: 15, contextLimit: 200_000 }
const REQ: TaskRequirements = { kind: 'analysis', touchesPrivate: false, estimatedInputTokens: 1000, needsTools: false }
const router = (o: Partial<PolicyRouterOptions> = {}) => new PolicyRouter({ mode: 'rules', routes: [LOCAL, CLOUD_MID, CLOUD_BIG], boundaryMode: 'off', ...o })
const ok = (d: RouteDecision) => { if (!d.ok) throw new Error(`expected a route, got: ${d.reason}`); return d }
const no = (d: RouteDecision) => { if (d.ok) throw new Error(`expected no route, got ${d.route.id}`); return d }

describe('parseRoutingConfig', () => {
  test('defaults to off with no routes', () => expect(parseRoutingConfig({}, {})).toEqual({ mode: 'off', routes: [] }))

  test('env XERXES_ROUTING wins over the file', () => {
    expect(parseRoutingConfig({ routing: 'off' }, { XERXES_ROUTING: 'rules' }).mode).toBe('rules')
    expect(parseRoutingConfig({ routing: 'rules' }, { XERXES_ROUTING: 'off' }).mode).toBe('off')
    expect(() => parseRoutingConfig({ routing: 'learned' }, {})).toThrow(ValidationError)
    expect(parseRoutingConfig({ routing: 'rules' }, {}).mode).toBe('rules')
  })

  test('parses routes into the camel-case shape and keeps trust optional', () => {
    const cfg = parseRoutingConfig({ routing: 'rules', routing_routes: [{ id: 'a', profile: 'p', model: 'm', trust: 'local', tier: 1, input_usd_per_mtok: 0, output_usd_per_mtok: 0, context_limit: 4096 }, { id: 'b', profile: 'q', model: 'n' }] }, {})
    expect(cfg.routes).toEqual([{ id: 'a', profile: 'p', model: 'm', trust: 'local', tier: 1, inputUsdPerMTok: 0, outputUsdPerMTok: 0, contextLimit: 4096 }, { id: 'b', profile: 'q', model: 'n' }])
    expect(cfg.routes[1]).not.toHaveProperty('trust')
  })

  test('bad values throw a ValidationError naming the key', () => {
    const route = { id: 'a', profile: 'p', model: 'm' }
    const cases: Array<[Record<string, unknown>, Record<string, string | undefined>, string]> = [
      [{ routing: 'sometimes' }, {}, 'routing'], [{}, { XERXES_ROUTING: 'bogus' }, 'XERXES_ROUTING'],
      [{ routing_routes: 'nope' }, {}, 'routing_routes'], [{ routing_routes: ['x'] }, {}, 'routing_routes[0]'],
      [{ routing_routes: [{ ...route, id: '  ' }] }, {}, 'routing_routes[0].id'],
      [{ routing_routes: [{ id: 'a', model: 'm' }] }, {}, 'routing_routes[0].profile'],
      [{ routing_routes: [{ id: 'a', profile: 'p' }] }, {}, 'routing_routes[0].model'],
      [{ routing_routes: [route, { ...route }] }, {}, 'routing_routes[1].id'],
      [{ routing_routes: [{ ...route, tier: 4 }] }, {}, 'routing_routes[0].tier'],
      [{ routing_routes: [{ ...route, tier: '2' }] }, {}, 'routing_routes[0].tier'],
      [{ routing_routes: [{ ...route, trust: 'maybe' }] }, {}, 'routing_routes[0].trust'],
      [{ routing_routes: [{ ...route, input_usd_per_mtok: -1 }] }, {}, 'routing_routes[0].input_usd_per_mtok'],
      [{ routing_routes: [{ ...route, output_usd_per_mtok: 'free' }] }, {}, 'routing_routes[0].output_usd_per_mtok'],
      [{ routing_routes: [{ ...route, context_limit: 0 }] }, {}, 'routing_routes[0].context_limit'],
      [{ routing_routes: [{ ...route, context_limit: 1.5 }] }, {}, 'routing_routes[0].context_limit'],
      [{ routing_routes: [{ ...route, colour: 'red' }] }, {}, 'routing_routes[0].colour'],
    ]
    for (const [runtime, env, expected] of cases) {
      let caught: unknown
      try { parseRoutingConfig(runtime, env) } catch (e) { caught = e }
      expect(caught).toBeInstanceOf(ValidationError)
      expect((caught as ValidationError).field).toBe(expected)
    }
  })
})

describe('estimateCostUsd', () => {
  test('computes USD from both prices and never invents a missing one', () => {
    expect(estimateCostUsd(CLOUD_BIG, 1_000_000, 100_000)).toBeCloseTo(4.5)
    expect(estimateCostUsd(LOCAL, 1000, 1000)).toBeUndefined()
    expect(estimateCostUsd({ inputUsdPerMTok: 1 }, 1000, 1000)).toBeUndefined()
    expect(estimateCostUsd({ inputUsdPerMTok: 0, outputUsdPerMTok: 0 }, 1000, 1000)).toBe(0)
  })
})

describe('PolicyRouter: off', () => {
  test('returns the fixed route unchanged', () => {
    const d = ok(router({ mode: 'off' }).decide(REQ, undefined, CLOUD_BIG))
    expect(d).toMatchObject({ route: CLOUD_BIG, source: 'fixed', excluded: [] })
  })
  test('without a fixed route uses the first declared route, never reordering', () => {
    const d = ok(router({ mode: 'off', routes: [CLOUD_BIG, LOCAL] }).decide({ ...REQ, kind: 'tool_use' }))
    expect(d.route.id).toBe('cloud-big'); expect(d.source).toBe('fixed')
  })
  test('ignores budget, tier and context in off mode', () => {
    expect(ok(router({ mode: 'off' }).decide({ ...REQ, minTier: 3, estimatedInputTokens: 500_000 }, { remainingUsd: 0, remainingCalls: 0 }, LOCAL)).route).toBe(LOCAL)
  })
  test('no route at all is no_allowed_route', () => expect(no(router({ mode: 'off', routes: [] }).decide(REQ)).code).toBe('no_allowed_route'))
  test('the data boundary still refuses a cloud fixed route', () => {
    expect(no(router({ mode: 'off', boundaryMode: 'private' }).decide(REQ, undefined, CLOUD_BIG)).excluded).toEqual([{ id: 'cloud-big', reason: expect.stringContaining('private') }])
    expect(ok(router({ mode: 'off', boundaryMode: 'private' }).decide(REQ, undefined, LOCAL)).route).toBe(LOCAL)
    expect(no(router({ mode: 'off', boundaryMode: 'hybrid' }).decide({ ...REQ, touchesPrivate: true }, undefined, CLOUD_MID)).excluded).toHaveLength(1)
    expect(ok(router({ mode: 'off' }).decide({ ...REQ, touchesPrivate: true }, undefined, CLOUD_MID)).route).toBe(CLOUD_MID)
  })
  test('resolves a missing trust through trustOf and fails closed to cloud', () => {
    const routes: ConfiguredRoute[] = [{ id: 'x', profile: 'unknown-profile', model: 'm' }, { id: 'y', profile: 'loopback', model: 'm' }]
    const d = ok(router({ routes, trustOf: p => p === 'loopback' ? 'local' : undefined, boundaryMode: 'private' }).decide(REQ))
    expect(d.route).toMatchObject({ id: 'y', trust: 'local' })
    expect(d.excluded.map(i => i.id)).toEqual(['x'])
  })
  test('rejects duplicate route ids', () => expect(() => router({ routes: [LOCAL, { ...CLOUD_MID, id: LOCAL.id }] })).toThrow(ValidationError))
})

describe('PolicyRouter: allowed-route filter', () => {
  test('private boundary excludes every cloud route with the reason', () => {
    const d = ok(router({ boundaryMode: 'private' }).decide({ ...REQ, kind: 'reasoning' }))
    expect(d.route.id).toBe('local-small')
    expect(d.excluded).toEqual([{ id: 'cloud-mid', reason: expect.stringContaining('data boundary is private') }, { id: 'cloud-big', reason: expect.stringContaining('data boundary is private') }])
  })
  test('touchesPrivate under hybrid restricts to local; without it cloud is allowed', () => {
    const priv = ok(router({ boundaryMode: 'hybrid' }).decide({ ...REQ, kind: 'reasoning', touchesPrivate: true }))
    expect(priv.route.id).toBe('local-small')
    expect(priv.excluded.map(i => i.id)).toEqual(['cloud-mid', 'cloud-big'])
    expect(priv.excluded[0]?.reason).toContain('private data')
    expect(ok(router({ boundaryMode: 'hybrid' }).decide({ ...REQ, kind: 'reasoning' })).route.id).toBe('cloud-big')
  })
  test('boundary off does not restrict touchesPrivate steps', () => expect(ok(router({ boundaryMode: 'off' }).decide({ ...REQ, kind: 'reasoning', touchesPrivate: true })).route.id).toBe('cloud-big'))
  test('cloud boundary mode allows cloud routes, but a step touching private data still stays local', () => {
    const open = ok(router({ boundaryMode: 'cloud' }).decide({ ...REQ, kind: 'reasoning' }))
    expect(open.route.id).toBe('cloud-big'); expect(open.excluded).toEqual([])
    expect(ok(router({ boundaryMode: 'cloud' }).decide({ ...REQ, kind: 'reasoning', touchesPrivate: true })).route.id).toBe('local-small')
  })
  test('no allowed route reports ok:false with all exclusions listed, never a disallowed route', () => {
    const d = no(router({ routes: [CLOUD_MID, CLOUD_BIG], boundaryMode: 'private' }).decide(REQ))
    expect(d.code).toBe('no_allowed_route')
    expect(d.excluded.map(i => i.id)).toEqual(['cloud-mid', 'cloud-big'])
    expect(d.reason).toContain('2')
    expect(renderRouteDecision(d)).toContain('excluded cloud-big')
  })
  test('no configured routes is reported distinctly', () => expect(no(router({ routes: [] }).decide(REQ)).reason).toContain('no routes are configured'))
  test('placement local / cloud restricts', () => {
    expect(ok(router().decide({ ...REQ, kind: 'reasoning', placement: 'local' })).route.id).toBe('local-small')
    const cloud = ok(router().decide({ ...REQ, kind: 'tool_use', placement: 'cloud' }))
    expect(cloud.route.trust).toBe('cloud')
    expect(cloud.excluded).toEqual([{ id: 'local-small', reason: expect.stringContaining('cloud route') }])
    expect(ok(router().decide({ ...REQ, kind: 'tool_use', placement: 'either' })).route.id).toBe('local-small')
  })
  test('context limit below input + output tokens excludes a route', () => {
    const d = ok(router().decide({ ...REQ, kind: 'tool_use', estimatedInputTokens: 7500, estimatedOutputTokens: 1000 }))
    expect(d.route.id).not.toBe('local-small')
    expect(d.excluded).toEqual([{ id: 'local-small', reason: expect.stringContaining('context limit 8000') }])
    expect(ok(router().decide({ ...REQ, kind: 'tool_use', estimatedInputTokens: 7000, estimatedOutputTokens: 1000 })).route.id).toBe('local-small')
  })
  test('tier below minTier is excluded; unknown tier is excluded when a minimum is required', () => {
    const d = ok(router().decide({ ...REQ, kind: 'tool_use', minTier: 2 }))
    expect(d.route.id).toBe('cloud-mid')
    expect(d.excluded).toEqual([{ id: 'local-small', reason: expect.stringContaining('below the required tier 2') }])
    const { tier: _t, ...noTier } = CLOUD_MID
    expect(no(router({ routes: [noTier] }).decide({ ...REQ, minTier: 2 })).excluded[0]?.reason).toContain('tier is unknown')
  })
  test('estimated cost above remainingUsd excludes a route', () => {
    const d = ok(router().decide({ ...REQ, kind: 'reasoning' }, { remainingUsd: 0.002 }))
    expect(d.route.id).toBe('cloud-mid')
    expect(d.excluded).toEqual([{ id: 'cloud-big', reason: expect.stringContaining('exceeds the remaining budget') }])
    expect(no(router({ routes: [CLOUD_MID, CLOUD_BIG] }).decide(REQ, { remainingUsd: 0.0001 })).excluded.map(i => i.id)).toEqual(['cloud-mid', 'cloud-big'])
  })
  test('unknown price is not excluded by budget but the reason says so', () => {
    const d = ok(router({ routes: [{ id: 'unpriced', profile: 'p', model: 'm', trust: 'cloud', tier: 3 }] }).decide({ ...REQ, kind: 'reasoning' }, { remainingUsd: 0 }))
    expect(d).toMatchObject({ route: { id: 'unpriced' }, excluded: [] })
    expect(d.reason).toContain('price unknown')
    expect(d.estimatedCostUsd).toBeUndefined()
    expect(ok(router().decide({ ...REQ, kind: 'tool_use' }, { remainingUsd: 0 })).route.id).toBe('local-small')
  })
  test('remainingCalls 0 excludes cloud routes only', () => {
    const d = ok(router().decide({ ...REQ, kind: 'reasoning' }, { remainingCalls: 0 }))
    expect(d.route.id).toBe('local-small')
    expect(d.excluded.map(i => i.id)).toEqual(['cloud-mid', 'cloud-big'])
    expect(d.excluded[0]?.reason).toContain('no cloud calls remain')
    expect(ok(router().decide({ ...REQ, kind: 'reasoning' }, { remainingCalls: 1 })).route.id).toBe('cloud-big')
  })
})

describe('PolicyRouter: rules', () => {
  test('tool_use, summarize and analysis prefer a local route', () => {
    for (const kind of ['tool_use', 'summarize', 'analysis'] as const) {
      expect(ok(router().decide({ ...REQ, kind }))).toMatchObject({ route: { id: 'local-small' }, source: 'rules' })
    }
  })
  test('local-first kinds fall back to the cheapest allowed route when no local fits', () => {
    const d = ok(router().decide({ ...REQ, kind: 'tool_use', minTier: 2 }))
    expect(d.route.id).toBe('cloud-mid'); expect(d.reason).toContain('none is allowed')
  })
  test('reasoning, review and plan prefer the highest tier', () => {
    for (const kind of ['reasoning', 'review', 'plan'] as const) expect(ok(router().decide({ ...REQ, kind })).route.id).toBe('cloud-big')
    expect(ok(router({ boundaryMode: 'private' }).decide({ ...REQ, kind: 'plan' })).route.id).toBe('local-small')
  })
  test('ties break on lower known cost, then declared order', () => {
    const cheap: RouteCandidate = { id: 'cheap', profile: 'p', model: 'm', trust: 'cloud', tier: 3, inputUsdPerMTok: 1, outputUsdPerMTok: 1 }
    const dear: RouteCandidate = { ...cheap, id: 'dear', inputUsdPerMTok: 9, outputUsdPerMTok: 9 }
    const unknown: RouteCandidate = { id: 'unknown', profile: 'p', model: 'm', trust: 'cloud', tier: 3 }
    const twin: RouteCandidate = { ...unknown, id: 'twin' }
    expect(ok(router({ routes: [dear, cheap] }).decide({ ...REQ, kind: 'review' })).route.id).toBe('cheap')
    expect(ok(router({ routes: [unknown, dear] }).decide({ ...REQ, kind: 'review' })).route.id).toBe('dear')
    expect(ok(router({ routes: [twin, unknown] }).decide({ ...REQ, kind: 'review' })).route.id).toBe('twin')
    expect(ok(router({ routes: [unknown, twin] }).decide({ ...REQ, kind: 'review' })).route.id).toBe('unknown')
  })
  test('kinds without a preference pick the lowest known cost, then declared order', () => {
    expect(ok(router().decide({ ...REQ, kind: 'research' })).route.id).toBe('cloud-mid')
    expect(ok(router({ routes: [CLOUD_BIG, CLOUD_MID] }).decide({ ...REQ, kind: 'research' })).route.id).toBe('cloud-mid')
    const a: RouteCandidate = { id: 'a', profile: 'p', model: 'm', trust: 'cloud' }
    const b: RouteCandidate = { ...a, id: 'b' }
    expect(ok(router({ routes: [a, b] }).decide({ ...REQ, kind: 'research' })).route.id).toBe('a')
    expect(ok(router({ routes: [b, a] }).decide({ ...REQ, kind: 'research' })).route.id).toBe('b')
  })
  test('is deterministic and does not mutate its inputs', () => {
    const r = router()
    const [a, b] = [ok(r.decide({ ...REQ, kind: 'reasoning' })), ok(r.decide({ ...REQ, kind: 'reasoning' }))]
    expect(b.route).toEqual(a.route); expect(b.reason).toBe(a.reason)
  })
  test('reason is one sentence without newlines', () => expect(ok(router().decide(REQ)).reason).not.toContain('\n'))
})

describe('PolicyRouter: estimate and timing', () => {
  test('estimatedCostUsd only when both prices are known', () => {
    const priced = ok(router().decide({ ...REQ, kind: 'reasoning', estimatedInputTokens: 100_000, estimatedOutputTokens: 10_000 }))
    expect(priced.route.id).toBe('cloud-big'); expect(priced.estimatedCostUsd).toBeCloseTo(0.45)
    expect(ok(router().decide({ ...REQ, kind: 'tool_use' }))).not.toHaveProperty('estimatedCostUsd')
    expect(ok(router({ routes: [{ id: 'half', profile: 'p', model: 'm', trust: 'cloud', inputUsdPerMTok: 1 }] }).decide(REQ)).estimatedCostUsd).toBeUndefined()
  })
  test('decisionMs is measured with the injected clock', () => {
    let t = 0
    const now = () => (t += 5)
    expect(ok(router({ now }).decide(REQ)).decisionMs).toBe(5)
    expect(no(router({ now, routes: [] }).decide(REQ)).decisionMs).toBe(5)
    expect(ok(router({ now, mode: 'off' }).decide(REQ, undefined, LOCAL)).decisionMs).toBe(5)
  })
  test('default clock yields a non-negative decisionMs', () => expect(ok(router().decide(REQ)).decisionMs).toBeGreaterThanOrEqual(0))
})

describe('renderRouteDecision', () => {
  test('one line for the choice plus one per exclusion', () => {
    const lines = renderRouteDecision(router({ boundaryMode: 'private' }).decide({ ...REQ, kind: 'reasoning' })).split('\n')
    expect(lines[0]).toContain('route local-small')
    expect(lines[0]).toContain('via rules')
    expect(lines.slice(1)).toEqual([expect.stringContaining('excluded cloud-mid'), expect.stringContaining('excluded cloud-big')])
  })
  test('shows the estimated cost when known and the failure for no route', () => {
    expect(renderRouteDecision(router().decide({ ...REQ, kind: 'reasoning' }))).toContain('est. $0.0030')
    expect(renderRouteDecision(router({ routes: [CLOUD_BIG], boundaryMode: 'private' }).decide(REQ)).startsWith('no allowed route:')).toBe(true)
  })
})
