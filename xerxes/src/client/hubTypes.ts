// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { WorkspaceHealth } from '../hub/protocol.js'
import type { TaskActivity, TaskStatus } from './taskTypes.js'

export interface ModelChoice { readonly profile: string; readonly model: string; readonly label: string }

export interface WorkspaceView {
  readonly id: string
  readonly label: string
  readonly health: WorkspaceHealth
  readonly readOnly?: boolean
  readonly models: readonly ModelChoice[]
  readonly efforts: readonly string[]
}

export interface TaskSummary {
  readonly workspaceId: string
  readonly id: string
  readonly title: string
  readonly status: TaskStatus
  readonly model: string
  readonly goalSummary: string
  readonly pendingCount: number
  readonly interactionIds: readonly string[]
  readonly agents: { readonly total: number; readonly active: number }
  readonly updatedAt: string
  readonly stale: boolean
  readonly interrupted: boolean
  readonly activity: TaskActivity
}

export interface PresenceChip {
  readonly userId: string
  readonly name: string
  readonly state: 'watching' | 'typing'
  readonly devices: number
}

export interface MachineView {
  readonly id: string
  readonly label: string
  readonly health: WorkspaceHealth
  readonly readOnly: boolean
  readonly modelsSupported: boolean
  readonly workspaceIds: readonly string[]
}

export type SupervisorConfigStatus = 'configured' | 'unconfigured' | 'machine_offline' | 'invalid'

export interface SupervisorChoice {
  readonly machineId: string
  readonly machineLabel: string
  readonly profile: string
  readonly model: string
  readonly effort: string | null
}

export interface SupervisorConfigView {
  readonly status: SupervisorConfigStatus
  readonly config?: SupervisorChoice
  readonly canEdit: boolean
  readonly message?: string
}

export interface ProfileOption { readonly name: string; readonly label: string; readonly provider: string; readonly defaultModel: string }
export interface ModelOption { readonly id: string; readonly label: string }
export interface EffortOption { readonly effort: string; readonly label?: string; readonly description?: string }
export interface ModeOption { readonly id: string; readonly label: string; readonly description?: string }

export interface TaskOptions {
  readonly models: readonly ModelChoice[]
  readonly efforts: readonly EffortOption[]
  readonly modes: readonly ModeOption[]
  readonly effortNote?: string
  readonly effective: {
    readonly model?: string
    readonly effort?: string
    readonly mode?: string
    readonly planMode?: boolean
    readonly goal?: string
    readonly title?: string
  }
  readonly acp?: {
    readonly agentId: string
    readonly name: string
    readonly connected: boolean
    readonly currentModel?: string
    readonly currentMode?: string
    readonly thoughtLevel?: string
  }
}

export type WorkspaceDiffLineKind = 'add' | 'context' | 'del' | 'file' | 'hunk' | 'meta'

export interface WorkspaceDiffLine {
  readonly kind: WorkspaceDiffLineKind
  readonly text: string
  readonly oldLine?: number
  readonly newLine?: number
}

export interface WorkspaceDiffSummary {
  readonly files: number
  readonly insertions: number
  readonly deletions: number
  readonly lines: readonly WorkspaceDiffLine[]
  readonly truncated: boolean
  readonly untracked: readonly string[]
  readonly untrackedTruncated: boolean
}

export type WorkspaceDiffResult =
  | { readonly kind: 'clean' }
  | { readonly kind: 'error'; readonly message: string }
  | { readonly kind: 'ok'; readonly diff: WorkspaceDiffSummary }

export interface SupervisorOptions {
  readonly machineId: string
  readonly profiles: readonly ProfileOption[]
  readonly profile?: string
  readonly models: readonly ModelOption[]
  readonly model?: string
  readonly efforts: readonly EffortOption[]
  readonly defaultEffort: string | null
}

export interface AutopilotPerson { readonly id: string; readonly name: string }

export interface AutopilotRow {
  readonly workspaceId: string
  readonly label: string
  readonly enabled: boolean
  readonly instruction: string
  readonly expiresAt: string | null
  readonly enabledBy: AutopilotPerson | null
  readonly updatedAt: string | null
  readonly active: boolean
  readonly mode: 'auto' | 'observe'
  readonly viaAll?: true
}

/** Hub-wide row id: Autopilot for every workspace, including ones linked later. */
export const AUTOPILOT_ALL_ID = '*'

export interface AutopilotView {
  readonly canEdit: boolean
  readonly workspaces: readonly AutopilotRow[]
  readonly all?: AutopilotRow
}

export type WatchAnomalyKind = 'loop' | 'stall' | 'test_fail_repeat' | 'error_burst' | 'context_high' | 'goal_blocked'

export interface WatchAnomaly { readonly kind: WatchAnomalyKind; readonly since: string; readonly detail: string }

export interface WatchTests {
  readonly runs: number
  readonly passed: number
  readonly failed: number
  readonly last: 'pass' | 'fail' | null
  readonly lastFailing: readonly string[]
}

export interface WatchStats {
  readonly since: string
  readonly lastActivityAt: string | null
  readonly status: string
  readonly turns: number
  readonly toolCalls: number
  readonly toolFailures: number
  readonly errors: number
  readonly edits: number
  readonly filesTouched: number
  readonly tests: WatchTests
  readonly repeatedCall: { readonly name: string; readonly count: number } | null
  readonly contextTokens: number | null
  readonly maxContext: number | null
  readonly totalTokens: number | null
  readonly agents: { readonly running: number; readonly total: number }
  readonly anomalies: readonly WatchAnomaly[]
  readonly reviews: { readonly wakesThisHour: number; readonly lastWakeAt: string | null }
  readonly summaryLine: string
}

export interface WatchRow {
  readonly workspaceId: string
  readonly taskId: string
  readonly title: string
  readonly workspaceLabel: string
  readonly enabled: boolean
  readonly active: boolean
  readonly reviewIntervalMinutes: number | null
  readonly expiresAt: string | null
  readonly enabledBy: AutopilotPerson | null
  readonly updatedAt: string | null
  readonly stats: WatchStats | null
}

export interface WatchView { readonly canEdit: boolean; readonly watches: readonly WatchRow[] }

export interface DeviceView {
  readonly id: string
  readonly userId: string
  readonly displayName: string
  readonly label: string
  readonly status: string
  readonly createdAt: string | null
  readonly lastSeenAt: string | null
  readonly revokedAt: string | null
  readonly current: boolean
}

export function taskKey(workspaceId: string, sessionId: string): string {
  return `${workspaceId}\u001f${sessionId}`
}
