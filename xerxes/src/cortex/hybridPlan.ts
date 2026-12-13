// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { Placement, Sensitivity, StepKind } from '../routing/types.js'
import { DataBoundaryError, type DataBoundaryMode } from '../security/boundaryTypes.js'
import { planDependencyLayers, validateExecutionPlan, type ExecutionPlan, type PlanComplexity, type PlanStep } from './planner.js'

export interface HybridRef { readonly ref: string; readonly sensitivity: Sensitivity }
export type HybridStep = PlanStep & { readonly placement: Placement; readonly kind: StepKind; readonly inputs: readonly HybridRef[]; readonly produces: HybridRef; readonly check?: string }
export type HybridPlan = Omit<ExecutionPlan, 'steps'> & { readonly steps: readonly HybridStep[]; readonly version: 1 }

export const HYBRID_UNSPLITTABLE_REASON =
  'Cannot split without losing necessary private context: every step that needs the strongest model depends on private data. Finish locally or explain the limitation.'

const STRONG_KINDS: ReadonlySet<StepKind> = new Set<StepKind>(['reasoning', 'review', 'plan'])
const PLACEMENTS = new Set(['local', 'cloud', 'either'])
const KINDS = new Set(['plan', 'tool_use', 'analysis', 'reasoning', 'review', 'summarize', 'research'])
const SENSITIVITIES = new Set(['private', 'shareable'])
const COMPLEXITIES = new Set(['low', 'medium', 'high'])
const MAX_STEPS = 256, MAX_INPUTS = 64, MAX_TEXT = 20_000

export const stepOutputRef = (stepId: string): string => `out:${stepId.trim()}`

export function parseHybridPlansConfig(runtime: Readonly<Record<string, unknown>>, env: Readonly<Record<string, string | undefined>> = process.env): boolean {
  const fromEnv = env.XERXES_HYBRID_PLANS?.trim()
  if (fromEnv) {
    if (/^(1|true|yes|on)$/i.test(fromEnv)) return true
    if (/^(0|false|no|off)$/i.test(fromEnv)) return false
    throw new ValidationError('XERXES_HYBRID_PLANS', 'must be on or off', fromEnv)
  }
  const value = runtime.hybrid_plans
  if (value === undefined || value === null || value === false) return false
  if (value === true) return true
  if (typeof value === 'string') {
    const norm = value.trim().toLowerCase()
    if (norm === 'on') return true
    if (norm === 'off') return false
  }
  throw new ValidationError('hybrid_plans', 'must be "on" or "off"', value)
}

const stricter = (a: Sensitivity, b: Sensitivity): Sensitivity => (a === 'private' || b === 'private' ? 'private' : 'shareable')

function defaultKindOf(step: PlanStep): StepKind {
  const t = step.action.toLowerCase()
  if (/review|verify|audit/.test(t)) return 'review'
  if (/plan|decompose/.test(t)) return 'plan'
  if (/reason|decide|derive|prove/.test(t)) return 'reasoning'
  if (/summar/.test(t)) return 'summarize'
  if (/research|search|lookup/.test(t)) return 'research'
  if (/tool|exec|read|write|run|edit|fetch|file|shell/.test(t)) return 'tool_use'
  return 'analysis'
}

export interface AssignPlacementsContext {
  readonly boundaryMode: DataBoundaryMode
  readonly inputSensitivity: (ref: string) => Sensitivity
  readonly kindOf?: (step: PlanStep) => StepKind
  readonly inputsOf?: (step: PlanStep) => readonly string[]
}

export function assignPlacements(plan: ExecutionPlan, ctx: AssignPlacementsContext): { plan: HybridPlan; notes: string[] } {
  validateExecutionPlan(plan)
  const kindOf = ctx.kindOf ?? defaultKindOf
  const inputsOf = ctx.inputsOf ?? (s => (s.arguments.inputs ?? '').split(',').map(p => p.trim()).filter(Boolean))
  const notes: string[] = []
  const outputSensitivity = new Map<string, Sensitivity>()
  const built = new Map<string, HybridStep>()
  if (ctx.boundaryMode === 'private') notes.push('Boundary mode is private: every step runs locally.')
  for (const layer of planDependencyLayers(plan)) {
    for (const step of layer) {
      const stepId = step.id.trim()
      const dependencies = step.dependencies.map(d => d.trim())
      const merged = new Map<string, Sensitivity>()
      const add = (raw: string, sens: Sensitivity): void => {
        const ref = raw.trim()
        if (!ref) throw new ValidationError(`steps.${stepId}.inputs`, 'input reference cannot be empty', raw)
        merged.set(ref, stricter(merged.get(ref) ?? 'shareable', sens))
      }
      for (const raw of inputsOf(step)) add(raw, ctx.inputSensitivity(raw.trim()))
      for (const dep of dependencies) add(stepOutputRef(dep), outputSensitivity.get(dep) ?? 'private')
      const privateRefs = [...merged].filter(([, s]) => s === 'private').map(([r]) => r)
      const sensitivity: Sensitivity = privateRefs.length ? 'private' : 'shareable'
      const kind = kindOf(step)
      let placement: Placement = 'either'
      if (privateRefs.length) {
        placement = 'local'
        notes.push(`Step ${stepId} is local and its output is private: it consumes private ${privateRefs.join(', ')}.`)
      } else if (ctx.boundaryMode === 'private') placement = 'local'
      else if (kind === 'tool_use') { placement = 'local'; notes.push(`Step ${stepId} is local: tool steps act on the local machine.`) }
      outputSensitivity.set(stepId, sensitivity)
      const check = step.arguments.check?.trim()
      built.set(stepId, {
        ...step, id: stepId, dependencies, placement, kind,
        inputs: [...merged].map(([ref, s]) => ({ ref, sensitivity: s })),
        produces: { ref: stepOutputRef(stepId), sensitivity }, ...(check ? { check } : {}),
      })
    }
  }
  return {
    plan: { ...plan, steps: plan.steps.map(s => { const h = built.get(s.id.trim()); if (!h) throw new Error(`Hybrid plan lost step ${s.id}`); return h }), version: 1 },
    notes,
  }
}

export function analyzeSplit(plan: HybridPlan): { splittable: boolean; cloudSteps: string[]; reason: string } {
  const byId = new Map(plan.steps.map(s => [s.id.trim(), s] as const))
  const cloudSteps = plan.steps.filter(s => s.placement !== 'local').map(s => s.id.trim())
  const strong = plan.steps.filter(s => STRONG_KINDS.has(s.kind))
  const isPrivate = (s: HybridStep): boolean =>
    s.produces.sensitivity === 'private' || s.inputs.some(i => i.sensitivity === 'private') || s.dependencies.some(d => byId.get(d.trim())?.produces.sensitivity === 'private')
  if (strong.length && strong.every(isPrivate)) return { splittable: false, cloudSteps: [], reason: HYBRID_UNSPLITTABLE_REASON }
  if (!strong.length) return { splittable: true, cloudSteps, reason: 'No step needs the strongest model; the plan can finish locally.' }
  if (!cloudSteps.length) return { splittable: true, cloudSteps, reason: 'No step is placed for cloud execution under the current boundary.' }
  return { splittable: true, cloudSteps, reason: `Steps ${cloudSteps.join(', ')} can use a stronger model without private context.` }
}

function inspectHybridPlan(plan: HybridPlan, mode: DataBoundaryMode): { readonly structural: string[]; readonly boundary: string[] } {
  const structural: string[] = [], boundary: string[] = []
  try { validateExecutionPlan(plan) }
  catch (error) { structural.push(error instanceof Error ? error.message : String(error)); return { structural, boundary } }
  const byId = new Map(plan.steps.map(s => [s.id.trim(), s] as const))
  const producers = new Map<string, HybridStep>()
  for (const step of plan.steps) {
    const id = step.id.trim(), ref = step.produces.ref.trim()
    if (!ref) structural.push(`step ${id} has an empty output reference`)
    else if (producers.has(ref)) structural.push(`output reference ${ref} is produced by more than one step`)
    else producers.set(ref, step)
  }
  for (const step of plan.steps) {
    const id = step.id.trim()
    const depSet = new Set(step.dependencies.map(d => d.trim()))
    const effective = new Map<string, Sensitivity>()
    for (const input of step.inputs) {
      const ref = input.ref.trim()
      if (!ref) { structural.push(`step ${id} has an empty input reference`); continue }
      const prod = producers.get(ref)
      if (prod !== undefined) {
        const prodId = prod.id.trim()
        if (!depSet.has(prodId)) structural.push(`step ${id} consumes ${ref}, produced by step ${prodId}, which is not one of its dependencies`)
        if (prod.produces.sensitivity === 'private' && input.sensitivity !== 'private') {
          boundary.push(`step ${id} declares ${ref} shareable but step ${prodId} produces it as private`)
        }
      }
      effective.set(ref, stricter(effective.get(ref) ?? 'shareable', input.sensitivity))
    }
    for (const depId of depSet) {
      const dep = byId.get(depId)
      if (dep?.produces.sensitivity === 'private') effective.set(dep.produces.ref.trim(), 'private')
    }
    const privateRefs = [...effective].filter(([, s]) => s === 'private').map(([r]) => r)
    if (privateRefs.length && step.produces.sensitivity !== 'private') {
      boundary.push(`step ${id} consumes private ${privateRefs.join(', ')} but declares its output shareable`)
    }
    if (step.placement !== 'local') {
      if (step.kind === 'tool_use') structural.push(`step ${id} has kind tool_use and must be placed local, got ${step.placement}`)
      if (privateRefs.length) boundary.push(`step ${id} is placed ${step.placement} but consumes private ${privateRefs.join(', ')}`)
      if (step.produces.sensitivity === 'private') boundary.push(`step ${id} is placed ${step.placement} but produces private output`)
      if (mode === 'private') boundary.push(`step ${id} is placed ${step.placement} but boundary mode private allows only local steps`)
    }
  }
  return { structural, boundary }
}

export function validateHybridPlan(plan: HybridPlan, boundaryMode: DataBoundaryMode): { ok: true } | { ok: false; errors: string[] } {
  const { structural, boundary } = inspectHybridPlan(plan, boundaryMode)
  const errors = [...structural, ...boundary]
  return errors.length ? { ok: false, errors } : { ok: true }
}

export interface HybridExecution { readonly output: string; readonly accepted: boolean; readonly detail?: string }
export interface HybridPlanPorts {
  execute(step: HybridStep, location: 'local' | 'cloud', inputs: ReadonlyMap<string, string>, signal?: AbortSignal): Promise<HybridExecution>
  chooseLocation?(step: HybridStep): 'local' | 'cloud'
  readonly externalInputs?: Readonly<Record<string, string>>
  readonly maxParallel?: number
}
export type HybridStepStatus = 'succeeded' | 'rejected' | 'failed' | 'skipped'
export interface HybridStepResult { readonly stepId: string; readonly status: HybridStepStatus; readonly location?: 'local' | 'cloud'; readonly output?: string; readonly detail?: string }
export interface HybridRunResult { readonly accepted: boolean; readonly aborted: boolean; readonly results: readonly HybridStepResult[] }

export async function runHybridPlan(plan: HybridPlan, ports: HybridPlanPorts, signal?: AbortSignal): Promise<HybridRunResult> {
  const maxParallel = ports.maxParallel
  if (maxParallel !== undefined && maxParallel !== Number.POSITIVE_INFINITY && (!Number.isSafeInteger(maxParallel) || maxParallel < 1)) {
    throw new ValidationError('maxParallel', 'must be a positive integer', maxParallel)
  }
  const problems = inspectHybridPlan(plan, 'hybrid')
  if (problems.boundary.length) throw new DataBoundaryError('DATA_BOUNDARY_DENIED', `Hybrid plan refused: ${problems.boundary.join('; ')}`)
  if (problems.structural.length) throw new ValidationError('plan', problems.structural.join('; '), plan.id)
  const byId = new Map(plan.steps.map(s => [s.id.trim(), s] as const))
  const results = new Map<string, HybridStepResult>()
  const outputs = new Map<string, { readonly value: string; readonly sensitivity: Sensitivity }>()
  let aborted = false
  for (const layer of planDependencyLayers(plan)) {
    const steps = layer.map(item => { const s = byId.get(item.id.trim()); if (!s) throw new Error(`Hybrid plan lost step ${item.id}`); return s })
    if (signal?.aborted) {
      aborted = true
      for (const s of steps) results.set(s.id.trim(), { stepId: s.id.trim(), status: 'skipped', detail: 'aborted' })
      continue
    }
    const runnable: { step: HybridStep; stepId: string; location: 'local' | 'cloud'; inputs: Map<string, string> }[] = []
    for (const step of steps) {
      const stepId = step.id.trim()
      const blocker = step.dependencies.find(d => results.get(d.trim())?.status !== 'succeeded')
      if (blocker !== undefined) {
        const bId = blocker.trim()
        results.set(stepId, { stepId, status: 'skipped', detail: `dependency ${bId} did not succeed (${results.get(bId)?.status ?? 'unknown'})` })
        continue
      }
      const location: 'local' | 'cloud' = step.placement === 'local' ? 'local' : step.placement === 'cloud' ? 'cloud' : ports.chooseLocation?.(step) === 'cloud' ? 'cloud' : 'local'
      const privateNow = step.produces.sensitivity === 'private' || step.inputs.some(i => i.sensitivity === 'private') || step.dependencies.some(d => byId.get(d.trim())?.produces.sensitivity === 'private')
      if (location === 'cloud' && privateNow) throw new DataBoundaryError('DATA_BOUNDARY_DENIED', `Step ${stepId} would run in the cloud with private data; refused.`)
      const inputs = new Map<string, string>()
      let missing: string | undefined
      for (const input of step.inputs) {
        const ref = input.ref.trim()
        const value = outputs.get(ref)?.value ?? ports.externalInputs?.[input.ref] ?? ports.externalInputs?.[ref]
        if (value === undefined) { missing = ref; break }
        inputs.set(ref, value)
      }
      if (missing !== undefined) { results.set(stepId, { stepId, status: 'failed', detail: `missing input ${missing}` }); continue }
      runnable.push({ step, stepId, location, inputs })
    }
    const concurrency = maxParallel === undefined ? runnable.length : Math.min(runnable.length, maxParallel)
    let cursor = 0
    const worker = async (): Promise<void> => {
      while (cursor < runnable.length) {
        const entry = runnable[cursor++]
        if (!entry) continue
        const { step, stepId, location, inputs } = entry
        if (signal?.aborted) { aborted = true; results.set(stepId, { stepId, status: 'skipped', detail: 'aborted' }); continue }
        try {
          const ex = await ports.execute(step, location, inputs, signal)
          if (ex.accepted) outputs.set(step.produces.ref.trim(), { value: ex.output, sensitivity: step.produces.sensitivity })
          results.set(stepId, { stepId, status: ex.accepted ? 'succeeded' : 'rejected', location, output: ex.output, ...(ex.detail !== undefined ? { detail: ex.detail } : {}) })
        } catch (error) {
          if (error instanceof DataBoundaryError) throw error
          results.set(stepId, { stepId, status: 'failed', location, detail: signal?.aborted ? 'aborted' : error instanceof Error ? error.message : String(error) })
        }
      }
    }
    await Promise.all(Array.from({ length: concurrency }, worker))
    if (signal?.aborted) aborted = true
  }
  const ordered = plan.steps.map(s => { const id = s.id.trim(); return results.get(id) ?? { stepId: id, status: 'skipped' as const, detail: 'not run' } })
  return { accepted: !aborted && ordered.every(r => r.status === 'succeeded'), aborted, results: ordered }
}

export function externalInputRefs(plan: HybridPlan): Map<string, Sensitivity> {
  const produced = new Set(plan.steps.map(s => s.produces.ref.trim()))
  const refs = new Map<string, Sensitivity>()
  for (const step of plan.steps) {
    for (const input of step.inputs) {
      const ref = input.ref.trim()
      if (!produced.has(ref)) refs.set(ref, stricter(refs.get(ref) ?? 'shareable', input.sensitivity))
    }
  }
  return refs
}

export function rebindHybridPlan(plan: HybridPlan, bindings: ReadonlyMap<string, HybridRef>): HybridPlan {
  const producerOf = new Map(plan.steps.map(s => [s.produces.ref.trim(), s.id.trim()] as const))
  const stepById = new Map(plan.steps.map(s => [s.id.trim(), s] as const))
  const outputSensitivity = new Map<string, Sensitivity>()
  const rebuilt = new Map<string, HybridStep>()
  for (const layer of planDependencyLayers(plan)) {
    for (const item of layer) {
      const step = stepById.get(item.id.trim())
      if (!step) throw new Error(`Hybrid plan lost step ${item.id}`)
      const stepId = step.id.trim()
      const dependencies = step.dependencies.map(d => d.trim())
      const merged = new Map<string, Sensitivity>()
      const add = (r: string, s: Sensitivity): void => { merged.set(r, stricter(merged.get(r) ?? 'shareable', s)) }
      for (const input of step.inputs) {
        const ref = input.ref.trim()
        const prodId = producerOf.get(ref)
        if (prodId !== undefined) add(ref, stricter(input.sensitivity, outputSensitivity.get(prodId) ?? 'private'))
        else {
          const binding = bindings.get(input.ref) ?? bindings.get(ref)
          if (binding) {
            const rep = binding.ref.trim()
            if (!rep) throw new ValidationError('bindings', `replacement reference for ${ref} cannot be empty`, binding.ref)
            const col = producerOf.get(rep)
            if (col !== undefined) throw new ValidationError('bindings', `replacement reference ${rep} collides with step output produced by ${col}`, binding.ref)
            add(rep, stricter(input.sensitivity, binding.sensitivity))
          } else add(ref, input.sensitivity)
        }
      }
      const anyPrivate = dependencies.some(d => outputSensitivity.get(d) === 'private') || [...merged.values()].includes('private')
      const sensitivity: Sensitivity = anyPrivate || step.produces.sensitivity === 'private' ? 'private' : 'shareable'
      outputSensitivity.set(stepId, sensitivity)
      rebuilt.set(stepId, {
        ...step, id: stepId, dependencies, placement: anyPrivate ? 'local' : step.placement,
        inputs: [...merged].map(([ref, s]) => ({ ref, sensitivity: s })),
        produces: { ref: step.produces.ref.trim(), sensitivity },
      })
    }
  }
  return { ...plan, steps: plan.steps.map(s => { const n = rebuilt.get(s.id.trim()); if (!n) throw new Error(`Hybrid plan lost step ${s.id}`); return n }) }
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
function text(value: unknown, path: string, allowEmpty = false): string {
  if (typeof value !== 'string') throw new ValidationError(path, 'must be a string')
  if (value.length > MAX_TEXT) throw new ValidationError(path, `must be at most ${MAX_TEXT} characters`)
  if (!allowEmpty && !value.trim()) throw new ValidationError(path, 'cannot be empty')
  return value
}
function refOf(value: unknown, path: string): HybridRef {
  if (!isRecord(value)) throw new ValidationError(path, 'must be an object with ref and sensitivity')
  if (typeof value.sensitivity !== 'string' || !SENSITIVITIES.has(value.sensitivity)) throw new ValidationError(`${path}.sensitivity`, 'must be "private" or "shareable"', value.sensitivity)
  return { ref: text(value.ref, `${path}.ref`).trim(), sensitivity: value.sensitivity as Sensitivity }
}

export function parseHybridPlan(value: unknown): HybridPlan {
  if (!isRecord(value)) throw new ValidationError('plan', 'must be an object')
  if (value.version !== 1) throw new ValidationError('plan.version', 'unsupported hybrid plan version', value.version)
  if (typeof value.complexity !== 'string' || !COMPLEXITIES.has(value.complexity)) throw new ValidationError('plan.complexity', 'must be low, medium or high', value.complexity)
  if (typeof value.estimatedMinutes !== 'number' || !Number.isFinite(value.estimatedMinutes) || value.estimatedMinutes < 0) {
    throw new ValidationError('plan.estimatedMinutes', 'must be a non-negative number', value.estimatedMinutes)
  }
  if (!Array.isArray(value.steps) || !value.steps.length || value.steps.length > MAX_STEPS) throw new ValidationError('plan.steps', `must be an array of 1-${MAX_STEPS} steps`)
  const steps: HybridStep[] = value.steps.map((raw: unknown, i: number) => {
    const p = `plan.steps[${i}]`
    if (!isRecord(raw)) throw new ValidationError(p, 'must be an object')
    if (typeof raw.placement !== 'string' || !PLACEMENTS.has(raw.placement)) throw new ValidationError(`${p}.placement`, 'must be local, cloud or either', raw.placement)
    if (typeof raw.kind !== 'string' || !KINDS.has(raw.kind)) throw new ValidationError(`${p}.kind`, 'unknown step kind', raw.kind)
    if (!isRecord(raw.arguments)) throw new ValidationError(`${p}.arguments`, 'must be an object of strings')
    const args: Record<string, string> = {}
    for (const [k, v] of Object.entries(raw.arguments)) args[k] = text(v, `${p}.arguments.${k}`, true)
    if (!Array.isArray(raw.dependencies)) throw new ValidationError(`${p}.dependencies`, 'must be an array of step ids')
    if (!Array.isArray(raw.inputs) || raw.inputs.length > MAX_INPUTS) throw new ValidationError(`${p}.inputs`, `must be an array of at most ${MAX_INPUTS} references`)
    const agentId = raw.agentId === undefined ? undefined : text(raw.agentId, `${p}.agentId`).trim()
    const check = raw.check === undefined ? undefined : text(raw.check, `${p}.check`).trim()
    return {
      id: text(raw.id, `${p}.id`).trim(), action: text(raw.action, `${p}.action`).trim(), description: text(raw.description, `${p}.description`, true),
      arguments: args, dependencies: raw.dependencies.map((d: unknown, at: number) => text(d, `${p}.dependencies[${at}]`).trim()),
      placement: raw.placement as Placement, kind: raw.kind as StepKind,
      inputs: raw.inputs.map((inp: unknown, at: number) => refOf(inp, `${p}.inputs[${at}]`)), produces: refOf(raw.produces, `${p}.produces`),
      ...(agentId !== undefined ? { agentId } : {}), ...(check !== undefined ? { check } : {}),
    }
  })
  const plan: HybridPlan = {
    id: text(value.id, 'plan.id').trim(), objective: text(value.objective, 'plan.objective'),
    complexity: value.complexity as PlanComplexity, estimatedMinutes: value.estimatedMinutes, steps, version: 1,
  }
  const { structural, boundary } = inspectHybridPlan(plan, 'hybrid')
  const errors = [...structural, ...boundary]
  if (errors.length) throw new ValidationError('plan', errors.join('; '))
  return plan
}
