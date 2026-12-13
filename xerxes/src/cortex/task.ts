// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { MemoryMetadata, MemorySaveOptions } from '../memory/base.js'

export type CortexTaskStatus = 'failed' | 'pending' | 'skipped' | 'succeeded'

export interface CortexTask {
  readonly agentId?: string
  readonly contextTaskIds?: readonly string[]
  readonly dependencies?: readonly string[]
  readonly description: string
  readonly expectedOutput: string
  readonly id: string
  readonly importance?: number
  readonly metadata?: Readonly<Record<string, unknown>>
  readonly runWhen?: TaskRunCondition
}

export interface CortexAgent { readonly description?: string; readonly execute?: CortexAgentExecutor; readonly id: string; readonly name?: string; readonly role?: string }
export interface TaskExecutionResult { readonly metadata?: Readonly<Record<string, unknown>>; readonly output: string }
export interface CortexTaskOutput {
  readonly agentId?: string; readonly completedAt: Date; readonly durationMs: number; readonly error?: string
  readonly metadata: Readonly<Record<string, unknown>>; readonly output: string; readonly startedAt: Date
  readonly status: Exclude<CortexTaskStatus, 'pending'>; readonly taskId: string
}
export interface TaskExecutionContext {
  readonly agent: CortexAgent | undefined; readonly context: string; readonly dependencyOutputs: ReadonlyMap<string, CortexTaskOutput>
  readonly inputs: Readonly<Record<string, unknown>>; readonly signal?: AbortSignal; readonly task: CortexTask
}
export interface TaskRunConditionContext {
  readonly inputs: Readonly<Record<string, unknown>>; readonly outputs: ReadonlyMap<string, CortexTaskOutput>; readonly task: CortexTask
}

export type CortexAgentExecutor = (context: TaskExecutionContext) => TaskExecutionResult | string | Promise<TaskExecutionResult | string>
export type CortexTaskExecutor = CortexAgentExecutor
export type TaskRunCondition = (context: TaskRunConditionContext) => boolean | Promise<boolean>
export interface CortexMemoryWriter { save(content: string, metadata?: MemoryMetadata, options?: MemorySaveOptions): unknown | Promise<unknown> }

export class TaskGraphError extends Error {
  constructor(message: string) { super(message); this.name = 'TaskGraphError' }
}

export const validateTaskGraph = (tasks: readonly CortexTask[]): void => {
  dependencyLayers(tasks, t => t.id, t => t.dependencies ?? [], 'task')
}

export const taskDependencyLayers = (tasks: readonly CortexTask[]): CortexTask[][] =>
  dependencyLayers(tasks, t => t.id, t => t.dependencies ?? [], 'task')

export function validateContextTaskReferences(tasks: readonly CortexTask[]): void {
  const layerOf = new Map<string, number>()
  taskDependencyLayers(tasks).forEach((layer, idx) => { for (const t of layer) layerOf.set(t.id.trim(), idx) })
  for (const task of tasks) {
    const id = task.id.trim()
    const taskLayer = layerOf.get(id) ?? 0
    for (const raw of task.contextTaskIds ?? []) {
      const ctxId = raw.trim()
      const ctxLayer = layerOf.get(ctxId)
      if (!ctxId || ctxLayer === undefined) throw new TaskGraphError(`task ${id} references unknown context task ${raw}`)
      if (ctxLayer >= taskLayer) {
        throw new TaskGraphError(`task ${id} references context task ${ctxId} from a concurrent or later dependency layer; declare a dependency instead`)
      }
    }
  }
}

export const topologicallyOrderTasks = (tasks: readonly CortexTask[]): CortexTask[] => taskDependencyLayers(tasks).flat()

export function taskContext(task: CortexTask, outputs: ReadonlyMap<string, CortexTaskOutput>): string {
  const ids = [...new Set([...(task.dependencies ?? []), ...(task.contextTaskIds ?? [])].map(id => id.trim()).filter(Boolean))]
  return ids.flatMap(id => {
    const out = outputs.get(id)
    return out?.status === 'succeeded' && out.output ? [`Output from task ${id}:\n${out.output}`] : []
  }).join('\n\n')
}

export function dependencyLayers<T>(
  items: readonly T[],
  idFor: (item: T) => string,
  dependenciesFor: (item: T) => readonly string[],
  label: string,
): T[][] {
  const byId = new Map<string, T>()
  for (const item of items) {
    const id = idFor(item).trim()
    if (!id) throw new TaskGraphError(`${label} id cannot be empty`)
    if (byId.has(id)) throw new TaskGraphError(`Duplicate ${label} id: ${id}`)
    byId.set(id, item)
  }
  const deps = new Map<string, Set<string>>()
  for (const item of items) {
    const id = idFor(item).trim()
    const required = new Set<string>()
    for (const raw of dependenciesFor(item)) {
      const dep = raw.trim()
      if (!dep) throw new TaskGraphError(`${label} ${id} has an empty dependency id`)
      required.add(dep)
    }
    if (required.has(id)) throw new TaskGraphError(`${label} ${id} cannot depend on itself`)
    for (const dep of required) if (!byId.has(dep)) throw new TaskGraphError(`${label} ${id} depends on unknown ${label} ${dep}`)
    deps.set(id, required)
  }
  const unresolved = new Set(byId.keys())
  const completed = new Set<string>()
  const result: T[][] = []
  while (unresolved.size > 0) {
    const ready = items.filter(item => {
      const id = idFor(item).trim()
      const req = deps.get(id)
      return unresolved.has(id) && req !== undefined && [...req].every(d => completed.has(d))
    })
    if (!ready.length) throw new TaskGraphError(`Circular ${label} dependencies: ${[...unresolved].join(', ')}`)
    result.push(ready)
    for (const item of ready) { const id = idFor(item).trim(); unresolved.delete(id); completed.add(id) }
  }
  return result
}

export function stableIdentifier(prefix: string, source: string): string {
  let hash = 2166136261
  for (const ch of source) { hash ^= ch.codePointAt(0) ?? 0; hash = Math.imul(hash, 16777619) }
  return `${prefix}-${(hash >>> 0).toString(36)}`
}
