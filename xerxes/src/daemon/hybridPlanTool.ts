// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProviderProfile } from '../bridge/profiles.js'
import { analyzeSplit, assignPlacements, parseHybridPlansConfig, validateHybridPlan } from '../cortex/hybridPlan.js'
import type { ExecutionPlan } from '../cortex/planner.js'
import { LOCAL_PROFILE_NAME } from '../local/command.js'
import { parseRoutingConfig } from '../routing/config.js'
import { deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'
import type { WorkflowHybridPlacement, WorkflowPlanStep } from '../tools/claudeTools/workflow.js'

export interface HybridPlacementOptions {
  readonly runtime: () => Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly cwd: () => string; readonly profiles: { get(name: string): ProviderProfile | undefined }
}

function localRoute(runtime: Record<string, unknown>, env: Record<string, string | undefined>, profiles: HybridPlacementOptions['profiles']): { readonly providerProfile: string; readonly model: string } | undefined {
  for (const r of parseRoutingConfig(runtime, env).routes) {
    const p = profiles.get(r.profile)
    if (p && (r.trust ?? deriveDataTrust(p)) === 'local') return { providerProfile: r.profile, model: r.model }
  }
  const managed = profiles.get(LOCAL_PROFILE_NAME)
  return managed && deriveDataTrust(managed) === 'local' ? { providerProfile: managed.name, model: managed.model } : undefined
}

export function createHybridPlacement(options: HybridPlacementOptions): (objective: string, steps: readonly WorkflowPlanStep[]) => WorkflowHybridPlacement | undefined {
  return (objective, steps) => {
    const runtime = options.runtime(), env = options.env ?? process.env
    if (!parseHybridPlansConfig(runtime, env)) return undefined
    const boundaryMode = parseDataBoundaryConfig(runtime, env, { root: options.cwd() }).mode
    const plan: ExecutionPlan = {
      id: 'plantool', objective, complexity: 'medium', estimatedMinutes: 0,
      steps: steps.map(s => ({ id: s.id, action: s.description, description: s.description, agentId: s.agent, arguments: {}, dependencies: [...s.depends] })),
    }
    const refused = (refusal: string): WorkflowHybridPlacement => ({ placements: new Map(), notes: [], refusal })
    let placed: ReturnType<typeof assignPlacements>
    try { placed = assignPlacements(plan, { boundaryMode, inputSensitivity: () => 'shareable' }) }
    catch (error) { return refused(`the plan could not be placed: ${error instanceof Error ? error.message : String(error)}`) }
    const valid = validateHybridPlan(placed.plan, boundaryMode)
    if (!valid.ok) return refused(valid.errors.join('; '))
    const localAgent = localRoute(runtime, env, options.profiles)
    const refusal = boundaryMode !== 'off' && placed.plan.steps.some(s => s.placement === 'local') && !localAgent
      ? 'the data boundary needs local steps to run on a local model, but none is configured (add a local entry to runtime.routing_routes or run `xerxes local setup`)'
      : undefined
    return {
      placements: new Map(placed.plan.steps.map(s => [s.id, { placement: s.placement, kind: s.kind }])),
      notes: [...placed.notes, analyzeSplit(placed.plan).reason],
      ...(localAgent ? { localAgent } : {}), ...(refusal ? { refusal } : {}),
    }
  }
}
