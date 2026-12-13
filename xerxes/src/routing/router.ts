// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { ConfiguredRoute } from './config.js'
import type { BudgetState, DataBoundaryMode, DataTrust, RouteCandidate, RouteDecision, RouteExclusion, RoutingMode, StepKind, TaskRequirements } from './types.js'

const LOCAL_FIRST_KINDS: ReadonlySet<StepKind> = new Set<StepKind>(['tool_use', 'summarize', 'analysis'])
const STRONG_FIRST_KINDS: ReadonlySet<StepKind> = new Set<StepKind>(['reasoning', 'review', 'plan'])

export interface PolicyRouterOptions {
  readonly mode: RoutingMode; readonly routes: readonly ConfiguredRoute[]; readonly boundaryMode: DataBoundaryMode
  readonly trustOf?: (profile: string) => DataTrust | undefined; readonly now?: () => number
}

export function estimateCostUsd(route: Pick<RouteCandidate, 'inputUsdPerMTok' | 'outputUsdPerMTok'>, inputTokens: number, outputTokens: number): number | undefined {
  const { inputUsdPerMTok: inP, outputUsdPerMTok: outP } = route
  if (inP === undefined || outP === undefined || !Number.isFinite(inP) || inP < 0 || !Number.isFinite(outP) || outP < 0
    || !Number.isFinite(inputTokens) || inputTokens < 0 || !Number.isFinite(outputTokens) || outputTokens < 0) return undefined
  const total = (inputTokens * inP + outputTokens * outP) / 1_000_000
  return Number.isFinite(total) && total >= 0 ? total : undefined
}

export function renderRouteDecision(decision: RouteDecision): string {
  const lines = [decision.ok
    ? `route ${decision.route.id} (${decision.route.profile}/${decision.route.model}, ${decision.route.trust}) via ${decision.source}: ${decision.reason}${decision.estimatedCostUsd === undefined ? '' : `, est. $${decision.estimatedCostUsd.toFixed(4)}`}`
    : `no allowed route: ${decision.reason}`]
  for (const item of decision.excluded) lines.push(`  excluded ${item.id}: ${item.reason}`)
  return lines.join('\n')
}

const compareCost = (a: number | undefined, b: number | undefined): number =>
  a !== undefined && b !== undefined ? a - b : a !== undefined ? -1 : b !== undefined ? 1 : 0

interface Scored { readonly route: RouteCandidate; readonly order: number; readonly cost: number | undefined }
interface Choice { readonly route: RouteCandidate; readonly reason: string }

export class PolicyRouter {
  private readonly mode: RoutingMode
  private readonly routes: readonly RouteCandidate[]
  private readonly boundaryMode: DataBoundaryMode
  private readonly now: () => number

  constructor(options: PolicyRouterOptions) {
    this.mode = options.mode; this.boundaryMode = options.boundaryMode; this.now = options.now ?? (() => performance.now())
    const seen = new Set<string>()
    this.routes = options.routes.map((route): RouteCandidate => {
      if (seen.has(route.id)) throw new ValidationError('routes', `duplicate route id "${route.id}"`, route.id)
      seen.add(route.id)
      return { ...route, trust: route.trust ?? options.trustOf?.(route.profile) ?? 'cloud' }
    })
  }

  decide(req: TaskRequirements, budget?: BudgetState, fixed?: RouteCandidate): RouteDecision {
    const start = this.now(), elapsed = () => Math.max(0, this.now() - start)
    if (this.mode === 'off') {
      const route = fixed ?? this.routes[0]
      if (!route) return this.noRoute([], elapsed(), 'routing is off and no route is configured')
      const refusal = this.boundaryReason(route, req)
      if (refusal !== undefined) return this.noRoute([{ id: route.id, reason: refusal }], elapsed())
      return this.chosen({ route, reason: fixed ? 'routing is off: using the configured model' : 'routing is off: using the first configured route' }, 'fixed', req, undefined, [], elapsed())
    }
    const excluded: RouteExclusion[] = [], allowed: RouteCandidate[] = []
    for (const route of this.routes) {
      const reason = this.exclusionReason(route, req, budget)
      if (reason === undefined) allowed.push(route)
      else excluded.push({ id: route.id, reason })
    }
    if (!allowed.length) return this.noRoute(excluded, elapsed(), this.routes.length === 0 ? 'no routes are configured' : undefined)
    return this.chosen(this.chooseByRules(allowed, req), 'rules', req, budget, excluded, elapsed())
  }

  private boundaryReason(route: RouteCandidate, req: TaskRequirements): string | undefined {
    if (route.trust === 'local') return undefined
    if (this.boundaryMode === 'private') return 'data boundary is private: only local routes are allowed'
    if (this.boundaryMode !== 'off' && req.touchesPrivate) return 'step touches private data: only local routes are allowed'
    return undefined
  }

  private exclusionReason(route: RouteCandidate, req: TaskRequirements, budget: BudgetState | undefined): string | undefined {
    const boundary = this.boundaryReason(route, req)
    if (boundary !== undefined) return boundary
    if (req.placement === 'local' && route.trust !== 'local') return 'placement requires a local route'
    if (req.placement === 'cloud' && route.trust === 'local') return 'placement requires a cloud route'
    const out = req.estimatedOutputTokens ?? 0
    if (!Number.isFinite(req.estimatedInputTokens) || req.estimatedInputTokens < 0 || !Number.isFinite(out) || out < 0) return 'estimated token count is invalid'
    if (route.contextLimit !== undefined && route.contextLimit < req.estimatedInputTokens + out) {
      return `context limit ${route.contextLimit} is below the estimated ${req.estimatedInputTokens + out} tokens`
    }
    if (req.minTier !== undefined) {
      if (route.tier === undefined) return `tier is unknown but the step needs tier ${req.minTier}`
      if (route.tier < req.minTier) return `tier ${route.tier} is below the required tier ${req.minTier}`
    }
    if (budget?.remainingUsd !== undefined) {
      if (!Number.isFinite(budget.remainingUsd)) return 'remaining USD budget is invalid'
      const cost = estimateCostUsd(route, req.estimatedInputTokens, out)
      if (cost !== undefined && cost > budget.remainingUsd) return `estimated $${cost.toFixed(4)} exceeds the remaining budget $${budget.remainingUsd.toFixed(4)}`
    }
    if (budget?.remainingCalls !== undefined && (!Number.isFinite(budget.remainingCalls) || budget.remainingCalls <= 0) && route.trust !== 'local') {
      return 'no cloud calls remain in the budget'
    }
    return undefined
  }

  private chooseByRules(allowed: readonly RouteCandidate[], req: TaskRequirements): Choice {
    const out = req.estimatedOutputTokens ?? 0
    const scored: Scored[] = allowed.map((route, order) => ({ route, order, cost: estimateCostUsd(route, req.estimatedInputTokens, out) }))
    const byCost = (a: Scored, b: Scored) => compareCost(a.cost, b.cost) || a.order - b.order
    if (LOCAL_FIRST_KINDS.has(req.kind)) {
      const locals = scored.filter(i => i.route.trust === 'local').sort(byCost)
      if (locals.length) return { route: locals[0]!.route, reason: `${req.kind} work prefers a local route; ${locals[0]!.route.id} is the best allowed local route` }
      const pick = [...scored].sort(byCost)[0]!
      return { route: pick.route, reason: `${req.kind} work prefers a local route but none is allowed; ${pick.route.id} is the cheapest allowed route` }
    }
    if (STRONG_FIRST_KINDS.has(req.kind)) {
      const pick = [...scored].sort((a, b) => (b.route.tier ?? 0) - (a.route.tier ?? 0) || byCost(a, b))[0]!
      const tier = pick.route.tier === undefined ? 'with no declared tier' : `at tier ${pick.route.tier}`
      return { route: pick.route, reason: `${req.kind} work prefers the highest tier; ${pick.route.id} is the strongest allowed route, ${tier}` }
    }
    const pick = [...scored].sort(byCost)[0]!
    return { route: pick.route, reason: `no placement preference for ${req.kind} work; ${pick.route.id} is the cheapest allowed route in declared order` }
  }

  private chosen(choice: Choice, source: 'fixed' | 'rules', req: TaskRequirements, budget: BudgetState | undefined, excluded: readonly RouteExclusion[], decisionMs: number): RouteDecision {
    const cost = estimateCostUsd(choice.route, req.estimatedInputTokens, req.estimatedOutputTokens ?? 0)
    const note = budget?.remainingUsd !== undefined && cost === undefined ? ` (price unknown, so the USD budget was not checked for ${choice.route.id})` : ''
    return { ok: true, route: choice.route, source, reason: `${choice.reason}${note}`, excluded, decisionMs, ...(cost === undefined ? {} : { estimatedCostUsd: cost }) }
  }

  private noRoute(excluded: readonly RouteExclusion[], decisionMs: number, detail?: string): RouteDecision {
    return { ok: false, code: 'no_allowed_route', reason: detail ?? `all ${excluded.length} configured route${excluded.length === 1 ? ' is' : 's are'} excluded`, excluded, decisionMs }
  }
}
