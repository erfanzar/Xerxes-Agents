// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { PlanStore } from '../cortex/planStore.js'
import { parseHybridPlansConfig } from '../cortex/hybridPlan.js'
import { parseRoutingConfig } from '../routing/config.js'
import { PolicyRouter, renderRouteDecision } from '../routing/router.js'
import type { DataTrust, StepKind } from '../routing/types.js'
import { recommend, renderCalibration, type CalibrationStore } from '../runtime/calibration.js'
import { parseEscalationConfig } from '../runtime/escalationPolicy.js'
import { parseDataBoundaryConfig } from '../security/dataBoundary.js'

export interface HybridCommandResult { readonly ok: boolean; readonly report: string; readonly [key: string]: unknown }
type Env = Record<string, string | undefined>

const STEP_KINDS: readonly StepKind[] = ['plan', 'tool_use', 'analysis', 'reasoning', 'review', 'summarize', 'research']
export const ROUTE_USAGE = `Usage:\n  /route                                   routing mode, configured routes and related M2 settings\n  /route explain [kind] [--private] [--tokens N]\n                                           which route a step would take and why (kind: ${STEP_KINDS.join('|')})\nTurn routing on with runtime.routing: rules (or XERXES_ROUTING) and list routes in runtime.routing_routes.`
export const PLANS_USAGE = 'Usage: /plans [list] | /plans show <id> | /plans remove <id>'
const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export function routeCommand(
  args: string,
  ports: { readonly cwd: string; readonly runtime: Record<string, unknown>; readonly env?: Env; readonly trustOf?: (profile: string) => DataTrust | undefined },
): HybridCommandResult {
  const env = ports.env ?? process.env, words = args.trim().split(/\s+/).filter(Boolean), action = (words[0] ?? 'status').toLowerCase()
  try {
    const routing = parseRoutingConfig(ports.runtime, env), boundary = parseDataBoundaryConfig(ports.runtime, env, { root: ports.cwd })
    if (action === 'help') return { ok: true, report: ROUTE_USAGE }
    if (action === 'status') {
      const esc = parseEscalationConfig(ports.runtime, env)
      const lines = [
        `Routing: ${routing.mode.toUpperCase()}${routing.mode === 'off' ? ' (the configured model is always used)' : ''}`,
        `Data boundary: ${boundary.mode}`,
        `Escalation: ${esc.mode}${esc.mode === 'on' ? ` (local retries ${esc.maxLocalRetries}, model changes ${esc.maxModelChanges}, advisor calls ${esc.maxAdvisorCalls}, $${esc.maxUsd})` : ''}`,
        `Routes (${routing.routes.length}):`,
        ...(routing.routes.length ? routing.routes.map(r => `  ${r.id}: ${r.profile}/${r.model} trust=${r.trust ?? ports.trustOf?.(r.profile) ?? 'cloud'}${r.tier === undefined ? '' : ` tier=${r.tier}`}`) : ['  none (add runtime.routing_routes)']),
      ]
      return { ok: true, report: lines.join('\n'), mode: routing.mode }
    }
    if (action !== 'explain') return { ok: false, report: ROUTE_USAGE }
    let kind: StepKind = 'analysis', touchesPrivate = false, tokens = 4000
    for (let i = 1; i < words.length; i++) {
      const w = words[i]!
      if (w === '--private') touchesPrivate = true
      else if (w === '--tokens' && /^\d+$/.test(words[i + 1] ?? '')) tokens = Number(words[++i])
      else if ((STEP_KINDS as readonly string[]).includes(w)) kind = w as StepKind
      else return { ok: false, report: ROUTE_USAGE }
    }
    const router = new PolicyRouter({ mode: routing.mode === 'off' ? 'rules' : routing.mode, routes: routing.routes, boundaryMode: boundary.mode, ...(ports.trustOf ? { trustOf: ports.trustOf } : {}) })
    const decision = router.decide({ kind, touchesPrivate, estimatedInputTokens: tokens, needsTools: kind === 'tool_use' })
    return { ok: true, report: (routing.mode === 'off' ? 'Routing is OFF, so nothing is rerouted. With rules it would pick:\n' : '') + renderRouteDecision(decision), decision }
  } catch (error) { return { ok: false, report: `Routing settings are invalid: ${errorText(error)}` } }
}

export async function plansCommand(
  args: string,
  ports: { readonly runtime: Record<string, unknown>; readonly env?: Env; readonly store: Pick<PlanStore, 'list' | 'load' | 'remove' | 'listInvalid'> },
): Promise<HybridCommandResult> {
  const words = args.trim().split(/\s+/).filter(Boolean), action = (words[0] ?? 'list').toLowerCase()
  let enabled: boolean
  try { enabled = parseHybridPlansConfig(ports.runtime, ports.env ?? process.env) }
  catch (error) { return { ok: false, report: `hybrid_plans setting is invalid: ${errorText(error)}` } }
  const header = `Hybrid plans: ${enabled ? 'ON' : 'OFF (set runtime.hybrid_plans: on or XERXES_HYBRID_PLANS=on)'}`
  if (action === 'list' && words.length <= 1) {
    const [plans, invalid] = await Promise.all([ports.store.list(), ports.store.listInvalid()])
    return {
      ok: true, count: plans.length,
      report: [header, plans.length ? `Saved plans (${plans.length}):` : 'No saved plans.',
        ...plans.map(p => `  ${p.id}${p.name ? ` "${p.name}"` : ''}: ${p.steps} steps, ${p.reviewed ? 'reviewed' : 'not reviewed'}, ${p.savedAt} — ${p.objective.slice(0, 80)}`),
        ...invalid.map(b => `  ${b.id}: unreadable (${b.error})`)].join('\n'),
    }
  }
  const id = words[1]
  if ((action === 'show' || action === 'remove') && id && words.length === 2) {
    if (action === 'remove') return (await ports.store.remove(id)) ? { ok: true, report: `Removed plan ${id}.` } : { ok: false, report: `No saved plan ${id}.` }
    const stored = await ports.store.load(id)
    if (!stored) return { ok: false, report: `No saved plan ${id}.` }
    return { ok: true, report: [`${stored.id}${stored.name ? ` "${stored.name}"` : ''} (${stored.reviewed ? 'reviewed' : 'not reviewed'}): ${stored.plan.objective}`, ...stored.plan.steps.map(s => `  ${s.id} [${s.placement}, ${s.kind}]${s.dependencies.length ? ` after ${s.dependencies.join(', ')}` : ''}: ${s.description.slice(0, 100)}`)].join('\n') }
  }
  return { ok: false, report: PLANS_USAGE }
}

export async function calibrationCommand(
  args: string,
  ports: { readonly runtime: Record<string, unknown>; readonly env?: Env; readonly store: Pick<CalibrationStore, 'stats'>; readonly hardwareKey: () => Promise<string> },
): Promise<HybridCommandResult> {
  const workload = args.trim(), header = 'Calibration: shows outcomes stored for this machine. Xerxes does not record them yet.'
  if (!workload) return { ok: true, report: `${header}\nUsage: /calibration <workload>  (e.g. csv-reconcile)` }
  if (!/^[\w.:+-]{1,80}$/.test(workload)) return { ok: false, report: 'Workload names use letters, digits and . : + - _ (max 80).' }
  const key = await ports.hardwareKey(), stats = ports.store.stats(workload, key)
  return { ok: true, report: `${header}\nWorkload ${workload} on ${key}:\n${renderCalibration(stats, recommend(stats))}`, hardwareKey: key }
}
