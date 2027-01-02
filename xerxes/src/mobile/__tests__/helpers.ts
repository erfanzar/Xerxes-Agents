// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// JSX-free: runtime tsconfig includes src/**/*.ts without --jsx. Render helpers live in renderHelpers.tsx.
import type { HubController } from '../../client/hubController.js'
import { createNeedsClient } from '../../client/needs.js'
import { createSuperagentControlClient } from '../../client/superagentControl.js'
import { initialHubState, initialSupervisorConfig, type HubState, type SupervisorConfigState } from '../../client/hubStore.js'
import type { MachineView, SupervisorOptions, TaskSummary, WorkspaceView } from '../../client/hubTypes.js'
import { NO_ACTIVITY } from '../../client/taskTypes.js'
import type { HubEvent, WorkspaceHealth } from '../../hub/protocol.js'

export const NOW = Date.parse('2026-10-21T12:00:00Z')
export const minutesAgo = (m: number): string => new Date(NOW - m * 60_000).toISOString()

export function stubController(overrides: Partial<HubController> = {}): HubController {
  const noop = async (): Promise<void> => {}, ok = async () => true, okObj = async () => ({ ok: true as const })
  return {
    imagesSupported: false,
    superagentControl: createSuperagentControlClient({ allowed: () => false, request: async () => { throw new Error('Control RPC is not supplied by this fixture') } }),
    needs: createNeedsClient({ allowed: () => false, request: async () => { throw new Error('The needs list is not supplied by this fixture') } }),
    start() {}, dispose() {}, refreshInbox: noop, openSession() {}, closeSession() {}, loadOlder: noop,
    loadAgents: noop, inspectAgent: noop, closeAgent() {}, resync: noop, reconnectNow() {},
    submit: ok, steer: ok, stopTurn: ok, loadRequests: noop, decideFor: noop, answerFor: noop, revisePlanFor: noop,
    setModel: noop, setEffort: noop, setMode: noop, setGoal: noop, loadTaskOptions: noop, loadWorkspaceDiff: noop,
    steerAgent: okObj, interruptAgent: okObj, renameTask: okObj, deleteTask: okObj,
    createTask: async workspaceId => ({ ok: true, workspaceId, sessionId: 'new-session' }),
    loadDevices: noop, revokeDevice: ok, loadUsage: noop, setPresence() {},
    supervisorOpen: noop, supervisorSend: ok, supervisorRespond: noop, supervisorCancel: ok,
    machinesList: noop, supervisorConfigGet: noop, supervisorConfigOptions: noop, supervisorConfigSet: ok,
    loadAutopilot: noop, setAutopilot: ok, autopilotThreadOpen: noop, autopilotThreadRespond: noop,
    loadWatches: noop, setWatch: ok, ...overrides,
  }
}

export const workspace = (id: string, label: string, health: WorkspaceHealth = 'online'): WorkspaceView =>
  ({ id, label, health, models: [], efforts: [] })

export function summary(partial: Partial<TaskSummary> & { id: string }): TaskSummary {
  return {
    workspaceId: 'w1', title: partial.id, status: 'idle', model: '', goalSummary: '', pendingCount: 0, interactionIds: [],
    agents: { total: 0, active: 0 }, updatedAt: minutesAgo(10), stale: false, interrupted: false, activity: NO_ACTIVITY, ...partial,
  }
}

export function liveState(tasks: readonly TaskSummary[] = [], workspaces: readonly WorkspaceView[] = [workspace('w1', 'Mac')]): HubState {
  const map: Record<string, WorkspaceView> = {}, taskMap: Record<string, TaskSummary> = {}
  for (const w of workspaces) map[w.id] = w
  for (const t of tasks) taskMap[`${t.workspaceId}\u001f${t.id}`] = t
  return { ...initialHubState(), connection: { state: 'live' }, workspaces: map, workspaceOrder: workspaces.map(w => w.id), tasks: taskMap, inboxLoaded: true }
}

export const machine = (id: string, label: string, workspaceIds: readonly string[], extra: Partial<MachineView> = {}): MachineView =>
  ({ id, label, health: 'online', readOnly: false, modelsSupported: true, workspaceIds, ...extra })

export const OPTIONS: SupervisorOptions = {
  machineId: 'm1', profile: 'work', model: 'sonnet', defaultEffort: 'low',
  profiles: [{ name: 'work', label: 'Work', provider: 'anthropic', defaultModel: 'sonnet' }, { name: 'home', label: 'Home', provider: 'openai', defaultModel: 'gpt' }],
  models: [{ id: 'sonnet', label: 'Sonnet' }, { id: 'opus', label: 'Opus' }],
  efforts: [{ effort: 'low' }, { effort: 'high', description: 'Slowest, most careful' }],
}

export const withSupervisorConfig = (state: HubState, patch: Partial<SupervisorConfigState>): HubState =>
  ({ ...state, supervisor: { phase: 'ready', messages: [], confirmations: [], busy: false }, supervisorConfig: { ...initialSupervisorConfig(), phase: 'ready', ...patch } })

let sequence = 0
export function hubEvent(type: string, payload: Record<string, unknown>, extra: Partial<HubEvent> = {}): HubEvent {
  sequence += 1
  return { event_id: `e${sequence}`, sequence, cursor: `c${sequence}`, workspace_id: 'w1', session_id: 's1', type, payload, occurred_at: new Date(NOW + sequence * 1000).toISOString(), ...extra }
}
