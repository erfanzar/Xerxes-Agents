// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { WatchedTask, type WatchAnomalyKind, type WatchEvent } from '../watch.js'

/** Silence that counts as a stall. A running tool, such as a build, may be quiet for longer. */
export const TASK_STALL_MS = 10 * 60_000, TASK_TOOL_STALL_MS = 30 * 60_000

/** A full context is compacted, and a blocked goal has its own report. */
const TROUBLE: ReadonlySet<WatchAnomalyKind> = new Set<WatchAnomalyKind>(['loop', 'stall', 'test_fail_repeat', 'error_burst'])
/** Asking the same question again is how these wait for other work. */
const WAITING_TOOLS: ReadonlySet<string> = new Set(['check_command', 'awaitagents', 'taskoutputtool', 'tasklisttool', 'taskgettool', 'peekagent', 'taskoutput', 'bashoutput'])

export interface TaskHealthOptions {
  readonly clock: () => number
  /** True while Superagent still owes a report on this task. Other tasks are not followed. */
  readonly owed: (workspace: string, taskId: string) => boolean
  readonly working: (workspace: string, taskId: string) => boolean
  /** False for a workspace whose tasks are only seen in lists, where silence means nothing. */
  readonly streams: (workspace: string) => boolean
  /** Returns false when the alert could not be sent now, so it is tried again. */
  readonly alert: (workspace: string, taskId: string, details: readonly string[]) => boolean
  readonly onError?: (error: unknown) => void
}
interface Followed { readonly workspace: string; readonly taskId: string; readonly task: WatchedTask; readonly told: Set<WatchAnomalyKind> }

/** Notices, without a model, that a task Superagent started is stuck. Each kind of trouble is told once per task. */
export class DelegatedTaskHealth {
  private readonly followed = new Map<string, Followed>()

  constructor(private readonly options: TaskHealthOptions) {}

  observe(event: WatchEvent): void {
    const { workspace_id: workspace, session_id: taskId } = event
    if (!taskId || !this.options.streams(workspace)) return
    const key = JSON.stringify([workspace, taskId])
    if (!this.options.owed(workspace, taskId)) { this.followed.delete(key); return }
    const now = this.options.clock()
    const entry = this.followed.get(key) ?? { workspace, taskId, task: new WatchedTask(now), told: new Set<WatchAnomalyKind>() }
    this.followed.set(key, entry)
    entry.task.observe(event, now)
    this.check(entry)
  }

  tick(): void {
    for (const [key, entry] of [...this.followed]) {
      if (this.options.owed(entry.workspace, entry.taskId)) this.check(entry)
      else this.followed.delete(key)
    }
  }

  private check({ workspace, taskId, task, told }: Followed): void {
    task.evaluate(this.options.clock(), this.options.working(workspace, taskId), task.callsRunning > 0 ? TASK_TOOL_STALL_MS : TASK_STALL_MS)
    const fresh = task.anomalies().filter(a => TROUBLE.has(a.kind) && !told.has(a.kind)
      && !(a.kind === 'loop' && WAITING_TOOLS.has((task.repeated()?.name ?? '').toLowerCase())))
    if (fresh.length === 0) return
    try {
      if (this.options.alert(workspace, taskId, fresh.map(a => a.detail))) for (const a of fresh) told.add(a.kind)
    } catch (error) { this.options.onError?.(error) }
  }
}
