// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject } from './wireSchema.js'

const roles = ['scout', 'planner', 'critic', 'builder', 'verifier', 'code', 'security', 'ui', 'ux', 'final'] as const
const tools = ['ReadFile', 'ListDir', 'GlobTool', 'GrepTool', 'FileOutlineTool', 'WriteFile', 'FileEditTool', 'ApplyPatchTool', 'exec_command'] as const
const events = ['started', 'responding', 'waiting', 'retrying', 'tool', 'result', 'toolError', 'denied', 'finished'] as const
const states = ['active', 'done', 'needsEdit', 'failed'] as const
export type FactoryRole = typeof roles[number]
export type FactoryTool = typeof tools[number]
export interface FactoryWorkerProgress {
  readonly state: typeof states[number]
  readonly event: typeof events[number]
  /** Coordinator time of the most recent worker event, not time of the last poll. */
  readonly at: number
  /** Dispatched tool calls, not successful results or a percent complete. */
  readonly actions: number
  readonly tool?: FactoryTool
}
export type FactoryProgress = Readonly<Partial<Record<FactoryRole, FactoryWorkerProgress>>>

export function isFactoryTool(value: unknown): value is FactoryTool { return tools.some(tool => tool === value) }

const count = (n: unknown) => typeof n === 'number' && Number.isSafeInteger(n) && n >= 0
export function validFactoryProgress(value: unknown): value is FactoryProgress {
  return isPlainObject(value) && Object.entries(value).every(([role, worker]) => roles.some(r => r === role)
    && isPlainObject(worker) && count(worker.at) && count(worker.actions)
    && events.some(e => e === worker.event) && states.some(s => s === worker.state)
    && (worker.tool === undefined || isFactoryTool(worker.tool))
    && Object.keys(worker).every(key => ['state', 'event', 'at', 'actions', 'tool'].includes(key)))
}
