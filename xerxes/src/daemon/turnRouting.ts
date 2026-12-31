// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProviderProfile } from '../bridge/profiles.js'
import { contextCalibrationRatio, estimateContextTokens } from '../context/windowUsage.js'
import { isRecord } from '../core/parse.js'
import type { LlmClient } from '../llms/client.js'
import type { ProviderOverrides } from '../llms/providerRegistry.js'
import type { RequestSampling } from '../llms/samplingDefaults.js'
import { parseRoutingConfig } from '../routing/config.js'
import { PolicyRouter, renderRouteDecision } from '../routing/router.js'
import type { BudgetState, DataBoundaryMode, DataTrust, StepKind, TaskRequirements } from '../routing/types.js'
import { deriveDataTrust } from '../security/dataBoundary.js'

export interface RoutedProvider {
  readonly llm: LlmClient; readonly createLlmForModel?: (model: string) => LlmClient
  readonly providerOverrides?: ProviderOverrides
  /** A fixed window belongs only to the selected model. Some providers report it on the first reply. */
  readonly contextLimit?: number | ((model: string) => number | undefined)
  readonly maxOutputTokens?: (model: string) => number | undefined
  /** Set when this route has its own sampling; absent means the runner's. */
  readonly sampling?: RequestSampling
}
export type TurnRoute =
  | { readonly ok: true; readonly model: string; readonly routeId: string; readonly profile: string; readonly trust: DataTrust; readonly provider: RoutedProvider; readonly reason: string }
  | { readonly ok: false; readonly reason: string }
export interface TurnRoutingSession {
  readonly cwd: string; readonly messages: readonly unknown[]; readonly metadata: Record<string, unknown>
  readonly requestScaffold?: { readonly systemPrompt?: string | undefined; readonly toolSchemas?: readonly Readonly<Record<string, unknown>>[] | undefined } | undefined
}
export type TurnRouter<S extends TurnRoutingSession> = (
  session: S, model: string, text: string, fixed?: { readonly profile?: string },
) => TurnRoute | undefined
export interface TurnRouterOptions<S extends TurnRoutingSession> {
  readonly runtime: () => Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly profiles: { get(name: string): ProviderProfile | undefined }; readonly boundaryMode: (session: S) => DataBoundaryMode
  readonly touchesPrivate?: (session: S) => boolean; readonly budgetForSession?: (session: S) => BudgetState | undefined
  readonly estimatedOutputTokens?: (session: S, model: string) => number | undefined
  readonly buildProvider: (profile: ProviderProfile, model: string) => RoutedProvider
}

const KIND_HINTS: readonly (readonly [StepKind, RegExp])[] = [
  ['review', /\b(review|audit|critique|check (?:this|my))\b/i],
  ['plan', /\b(plan|design|architect|break (?:it|this) down)\b/i],
  ['research', /\b(research|search|look up|find sources|cite)\b/i],
  ['summarize', /\b(summari[sz]e|tl;?dr|recap)\b/i],
  ['reasoning', /\b(why|prove|derive|reason about|explain how)\b/i],
]

export function turnKind(text: string): StepKind {
  for (const [kind, pattern] of KIND_HINTS) if (pattern.test(text)) return kind
  return 'analysis'
}

const asContextMessage = (m: unknown): Readonly<Record<string, unknown>> =>
  isRecord(m) ? m : { role: 'user', content: typeof m === 'string' ? m : String(m ?? '') }

export function estimateTurnRoutingTokens(session: TurnRoutingSession, model: string, text: string): number {
  const messages = [...session.messages.map(asContextMessage), ...(text ? [{ role: 'user', content: text }] : [])]
  const tools = session.requestScaffold?.toolSchemas
  let history: readonly Readonly<Record<string, unknown>>[] = messages
  if (tools?.length && !isRecord(session.metadata.acp_binding)) {
    const search: typeof import('../streaming/toolSearchHistory.js') = require('../streaming/toolSearchHistory.js')
    history = search.projectToolSearchHistory(messages, tools)
  }
  const raw = estimateContextTokens(history, {
    model,
    ...(session.requestScaffold?.systemPrompt ? { systemPrompt: session.requestScaffold.systemPrompt } : {}),
    ...(tools?.length ? { toolSchemas: tools } : {}),
  })
  return Math.ceil(raw * contextCalibrationRatio(session.metadata, model))
}

export function createTurnRouter<S extends TurnRoutingSession>(options: TurnRouterOptions<S>): TurnRouter<S> {
  return (session, model, text, fixed) => {
    const routing = parseRoutingConfig(options.runtime(), options.env ?? process.env)
    if (routing.mode === 'off') return undefined
    let routes = routing.routes
    if (fixed) {
      const profileName = (name: string) => options.profiles.get(name)?.name ?? name
      const pin = fixed.profile === undefined ? undefined : profileName(fixed.profile)
      routes = routes.filter(route => route.model === model && (pin === undefined || profileName(route.profile) === pin))
      if (!routes.length) return { ok: false, reason: `no route matches the selected build model "${model}"${pin === undefined ? '' : ` and profile "${pin}"`}` }
      // Resolve identity before checking policy. A policy exclusion must not select a different profile for another worker.
      if (pin === undefined && new Set(routes.map(route => profileName(route.profile))).size > 1) {
        return { ok: false, reason: `ambiguous provider profiles for build model "${model}"; select a provider profile explicitly` }
      }
    }
    const router = new PolicyRouter({
      mode: routing.mode, routes, boundaryMode: options.boundaryMode(session),
      trustOf: name => { const found = options.profiles.get(name); return found ? deriveDataTrust(found) : undefined },
    })
    const estimatedOutput = options.estimatedOutputTokens?.(session, model)
    const request: TaskRequirements = {
      kind: fixed ? 'analysis' : turnKind(text), touchesPrivate: options.touchesPrivate?.(session) ?? false,
      estimatedInputTokens: estimateTurnRoutingTokens(session, model, text),
      ...(estimatedOutput === undefined ? {} : { estimatedOutputTokens: estimatedOutput }), needsTools: true,
    }
    const decision = router.decide(request, options.budgetForSession?.(session))
    if (!decision.ok) return { ok: false, reason: renderRouteDecision(decision) }
    const profile = options.profiles.get(decision.route.profile)
    if (!profile) return { ok: false, reason: `route ${decision.route.id} names provider profile "${decision.route.profile}", which does not exist` }
    return { ok: true, model: decision.route.model, routeId: decision.route.id, profile: profile.name, trust: decision.route.trust, provider: options.buildProvider(profile, decision.route.model), reason: renderRouteDecision(decision) }
  }
}
