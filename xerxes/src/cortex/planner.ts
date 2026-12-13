// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dependencyLayers, stableIdentifier } from './task.js'
import { directXmlChildren, parseXmlRoot, xmlChild, xmlIdentifiers, xmlText, type XmlElement } from './xml.js'

export type PlanComplexity = 'high' | 'low' | 'medium'
export type PlanStepStatus = 'failed' | 'pending' | 'skipped' | 'succeeded'

export interface PlanStep {
  readonly action: string; readonly agentId?: string; readonly arguments: Readonly<Record<string, string>>
  readonly dependencies: readonly string[]; readonly description: string; readonly id: string
}
export interface ExecutionPlan {
  readonly complexity: PlanComplexity; readonly estimatedMinutes: number; readonly id: string
  readonly objective: string; readonly steps: readonly PlanStep[]
}
export interface PlanAgentDescription { readonly id: string; readonly role?: string; readonly summary?: string }
export interface PlanGenerationRequest { readonly agents?: readonly PlanAgentDescription[]; readonly context?: string; readonly objective: string }
export interface PlanCreationResult { readonly error?: string; readonly plan: ExecutionPlan; readonly usedFallback: boolean }
export type PlanGenerator = (request: PlanGenerationRequest) => string | Promise<string>
export interface PlanStepExecutionRequest {
  readonly arguments: Readonly<Record<string, string>>; readonly dependencyOutputs: ReadonlyMap<string, PlanStepOutput>
  readonly objective: string; readonly step: PlanStep
}
export interface PlanStepExecutionResult { readonly metadata?: Readonly<Record<string, unknown>>; readonly output: string }
export type PlanStepExecutor = (request: PlanStepExecutionRequest) => string | PlanStepExecutionResult | Promise<string | PlanStepExecutionResult>
export interface PlanStepOutput {
  readonly completedAt: Date; readonly durationMs: number; readonly error?: string; readonly metadata: Readonly<Record<string, unknown>>
  readonly output: string; readonly startedAt: Date; readonly status: Exclude<PlanStepStatus, 'pending'>; readonly stepId: string
}
export interface PlanExecutionResult { readonly outputs: readonly PlanStepOutput[]; readonly rawOutput: string }
export interface PlanExecutionOptions { readonly maxParallel?: number; readonly now?: () => Date; readonly parallel?: boolean; readonly signal?: AbortSignal }

export class PlanExecutionAbortedError extends Error {
  constructor(reason?: unknown) {
    super(reason === undefined ? 'Plan execution was cancelled' : `Plan execution was cancelled: ${errorMessage(reason)}`)
    this.name = 'PlanExecutionAbortedError'
  }
}

export function parseExecutionPlan(response: string, fallbackObjective: string): ExecutionPlan {
  const children = directXmlChildren(parseXmlRoot(response, 'plan').inner)
  const objective = xmlText(xmlChild(children, 'objective'), fallbackObjective) || fallbackObjective
  const comp = xmlText(xmlChild(children, 'complexity'), 'medium').trim().toLowerCase()
  const complexity: PlanComplexity = comp === 'low' || comp === 'medium' || comp === 'high' ? comp : 'medium'
  const mins = Number(xmlText(xmlChild(children, 'estimated_time'), '0'))
  const steps = children.filter(c => c.name === 'step').map(parsePlanStep)
  if (!steps.length) throw new Error('Execution plan must contain at least one <step>')
  const plan: ExecutionPlan = {
    id: stableIdentifier('plan', objective), objective, complexity,
    estimatedMinutes: Number.isFinite(mins) && mins >= 0 ? mins : 0, steps,
  }
  validateExecutionPlan(plan)
  return plan
}

export function fallbackExecutionPlan(objective: string, agentId?: string): ExecutionPlan {
  return {
    id: stableIdentifier('fallback-plan', objective), objective, complexity: 'low', estimatedMinutes: 0,
    steps: [{ id: '1', action: 'execute_objective', description: objective, arguments: { objective }, dependencies: [], ...(agentId ? { agentId } : {}) }],
  }
}

export const planDependencyLayers = (plan: ExecutionPlan): PlanStep[][] =>
  dependencyLayers(plan.steps, s => s.id, s => s.dependencies, 'plan step')

export function validateExecutionPlan(plan: ExecutionPlan): void {
  if (!plan.objective.trim()) throw new Error('Plan objective cannot be empty')
  if (!Number.isFinite(plan.estimatedMinutes) || plan.estimatedMinutes < 0) throw new Error('Plan estimatedMinutes must be a non-negative number')
  planDependencyLayers(plan)
}

export function getNextPlanSteps(plan: ExecutionPlan, completed: ReadonlySet<string>, failed: ReadonlySet<string> = new Set()): PlanStep[] {
  validateExecutionPlan(plan)
  const doneIds = new Set([...completed].map(id => id.trim()))
  const failIds = new Set([...failed].map(id => id.trim()))
  return plan.steps.filter(s => {
    const id = s.id.trim()
    return !doneIds.has(id) && !failIds.has(id)
      && !s.dependencies.some(d => failIds.has(d.trim()))
      && s.dependencies.every(d => doneIds.has(d.trim()))
  })
}

export function resolvePlanArguments(
  argumentsValue: Readonly<Record<string, string>>,
  outputs: ReadonlyMap<string, PlanStepOutput>,
): Readonly<Record<string, string>> {
  const resolved: Record<string, string> = {}
  for (const [key, value] of Object.entries(argumentsValue)) {
    const exact = /^result_from_step_(.+)$/.exec(value)
    resolved[key] = exact?.[1]
      ? (outputs.get(exact[1])?.output ?? outputs.get(exact[1].trim())?.output ?? value)
      : value.replace(/\{\{result_from_step_([^}]+)\}\}/g, (whole, id: string) => outputs.get(id)?.output ?? outputs.get(id.trim())?.output ?? whole)
  }
  return resolved
}

export async function executeExecutionPlan(plan: ExecutionPlan, executor: PlanStepExecutor, options: PlanExecutionOptions = {}): Promise<PlanExecutionResult> {
  validateExecutionPlan(plan)
  const now = options.now ?? (() => new Date())
  const maxParallel = options.maxParallel ?? 4
  if (maxParallel !== Number.POSITIVE_INFINITY && (!Number.isSafeInteger(maxParallel) || maxParallel < 1)) {
    throw new TypeError('maxParallel must be a positive safe integer')
  }
  const abortCheck = (): void => { if (options.signal?.aborted) throw new PlanExecutionAbortedError(options.signal.reason) }
  abortCheck()
  const states = new Map<string, PlanStepStatus>(plan.steps.map(s => [s.id.trim(), 'pending']))
  const outputs = new Map<string, PlanStepOutput>()

  while ([...states.values()].some(s => s === 'pending')) {
    abortCheck()
    let changed = false
    for (const step of plan.steps) {
      const id = step.id.trim()
      if (states.get(id) !== 'pending') continue
      if (!step.dependencies.some(d => { const st = states.get(d.trim()); return st === 'failed' || st === 'skipped' })) continue
      const t = now()
      outputs.set(id, { stepId: id, status: 'skipped', output: '', error: 'A dependency did not complete successfully', startedAt: t, completedAt: t, durationMs: 0, metadata: {} })
      states.set(id, 'skipped')
      changed = true
    }
    if (changed) continue
    const completed = new Set([...states].flatMap(([id, st]) => st === 'succeeded' ? [id] : []))
    const failed = new Set([...states].flatMap(([id, st]) => st === 'failed' ? [id] : []))
    const ready = getNextPlanSteps(plan, completed, failed).filter(s => states.get(s.id.trim()) === 'pending')
    if (!ready.length) throw new Error('No executable plan steps remain')
    const runOne = (step: PlanStep): Promise<void> => executeStep(plan, step, executor, outputs, states, now, options.signal)
    if (options.parallel) await mapConcurrent(ready, maxParallel, runOne, options.signal)
    else for (const step of ready) { abortCheck(); await runOne(step) }
  }
  abortCheck()
  const ordered = plan.steps.flatMap(s => { const o = outputs.get(s.id.trim()); return o ? [o] : [] })
  return { outputs: ordered, rawOutput: ordered.filter(o => o.status === 'succeeded').at(-1)?.output ?? '' }
}

export class CortexPlanner {
  constructor(private readonly generator: PlanGenerator | undefined = undefined) {}

  async createPlan(request: PlanGenerationRequest): Promise<PlanCreationResult> {
    if (!this.generator) return { plan: fallbackExecutionPlan(request.objective, request.agents?.[0]?.id), usedFallback: true, error: 'No plan generator was configured' }
    try { return { plan: parseExecutionPlan(await this.generator(request), request.objective), usedFallback: false } }
    catch (error) { return { plan: fallbackExecutionPlan(request.objective, request.agents?.[0]?.id), usedFallback: true, error: errorMessage(error) } }
  }

  executePlan(plan: ExecutionPlan, executor: PlanStepExecutor, options: PlanExecutionOptions = {}): Promise<PlanExecutionResult> {
    return executeExecutionPlan(plan, executor, options)
  }
}

function parsePlanStep(element: XmlElement): PlanStep {
  const id = element.attributes.id?.trim()
  if (!id) throw new Error('Every <step> requires a non-empty id attribute')
  const children = directXmlChildren(element.inner)
  const args: Record<string, string> = {}
  const argsEl = xmlChild(children, 'arguments')
  if (argsEl) {
    for (const arg of directXmlChildren(argsEl.inner)) {
      if (Object.hasOwn(args, arg.name)) throw new Error(`Duplicate argument ${arg.name} in step ${id}`)
      args[arg.name] = xmlText(arg)
    }
  }
  const action = xmlText(xmlChild(children, 'action'), 'execute') || 'execute'
  const agentId = xmlText(xmlChild(children, 'agent'))
  return {
    id, action, description: xmlText(xmlChild(children, 'description'), action) || action,
    arguments: args, dependencies: xmlIdentifiers(xmlChild(children, 'dependencies')), ...(agentId ? { agentId } : {}),
  }
}

async function executeStep(
  plan: ExecutionPlan, step: PlanStep, executor: PlanStepExecutor,
  outputs: Map<string, PlanStepOutput>, states: Map<string, PlanStepStatus>, now: () => Date, signal: AbortSignal | undefined,
): Promise<void> {
  if (signal?.aborted) throw new PlanExecutionAbortedError(signal.reason)
  const id = step.id.trim()
  const startedAt = now()
  try {
    const result = await executor({ step, objective: plan.objective, arguments: resolvePlanArguments(step.arguments, outputs), dependencyOutputs: outputs })
    if (signal?.aborted) throw new PlanExecutionAbortedError(signal.reason)
    const normalized = typeof result === 'string' ? { output: result } : result
    const completedAt = now()
    outputs.set(id, { stepId: id, status: 'succeeded', output: normalized.output, startedAt, completedAt, durationMs: Math.max(0, completedAt.getTime() - startedAt.getTime()), metadata: normalized.metadata ?? {} })
    states.set(id, 'succeeded')
  } catch (error) {
    if (signal?.aborted || error instanceof PlanExecutionAbortedError) throw new PlanExecutionAbortedError(signal?.reason ?? error)
    const completedAt = now()
    outputs.set(id, { stepId: id, status: 'failed', output: '', error: errorMessage(error), startedAt, completedAt, durationMs: Math.max(0, completedAt.getTime() - startedAt.getTime()), metadata: {} })
    states.set(id, 'failed')
  }
}

async function mapConcurrent<T>(items: readonly T[], maxParallel: number, run: (item: T) => Promise<void>, signal: AbortSignal | undefined): Promise<void> {
  let next = 0
  const worker = async (): Promise<void> => {
    while (next < items.length) {
      if (signal?.aborted) throw new PlanExecutionAbortedError(signal.reason)
      const item = items[next++]
      if (item !== undefined) await run(item)
    }
  }
  const outcomes = await Promise.allSettled(Array.from({ length: Math.min(items.length, maxParallel) }, worker))
  if (signal?.aborted) throw new PlanExecutionAbortedError(signal.reason)
  const failure = outcomes.find((o): o is PromiseRejectedResult => o.status === 'rejected')
  if (failure) throw failure.reason
}

function errorMessage(e: unknown): string { return e instanceof Error ? e.message : String(e) }
