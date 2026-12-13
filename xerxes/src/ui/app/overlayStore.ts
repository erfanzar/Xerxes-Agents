// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'

import { STARTUP_SUPERAGENT } from '../config/env.js'
import type { OverlayState } from './interfaces.js'

let startupSuperagent = STARTUP_SUPERAGENT
export const releaseStartupSuperagent = () => { startupSuperagent = false }

export type OverlayFlagKey = Exclude<keyof OverlayState, 'agentsInitialHistoryIndex' | 'agentsInspectId'>

export const OVERLAY_CLOSED_VALUES: Pick<OverlayState, OverlayFlagKey> = {
  agents: false, approval: null, artifacts: false, clarify: null, confirm: null, copyPicker: null,
  diff: false, goal: false, learning: false, loops: false, schedules: false, agentSettings: false,
  lspSettings: false, mcpSettings: false, contextInspector: false, usage: false, machinePicker: false,
  customAgentEditor: false, presetEditor: false, forge: false, activity: false, monitors: false,
  runs: false, sideQuestion: false, snapshots: false, superagent: false, swarm: false, workspaces: false,
  modelPicker: false, pager: null, pluginsHub: false, reasoningPicker: false, secret: null, sessions: false,
  capabilities: false, skillsHub: false, sudo: null, terminals: false
}

export const OVERLAY_FLAG_KEYS = [
  'agents', 'approval', 'artifacts', 'clarify', 'confirm', 'copyPicker', 'diff', 'goal', 'learning',
  'loops', 'schedules', 'agentSettings', 'lspSettings', 'mcpSettings', 'contextInspector', 'usage',
  'machinePicker', 'customAgentEditor', 'presetEditor', 'forge', 'activity', 'monitors', 'runs',
  'sideQuestion', 'snapshots', 'superagent', 'swarm', 'workspaces', 'modelPicker', 'pager', 'pluginsHub',
  'reasoningPicker', 'secret', 'sessions', 'capabilities', 'skillsHub', 'sudo', 'terminals'
] as const satisfies readonly OverlayFlagKey[]

const buildOverlayState = (): OverlayState => ({
  ...OVERLAY_CLOSED_VALUES,
  agentsInitialHistoryIndex: 0,
  agentsInspectId: null,
  superagent: startupSuperagent
})

export const $overlayState = atom<OverlayState>(buildOverlayState())
export const $isBlocked = computed($overlayState, state => OVERLAY_FLAG_KEYS.some(key => Boolean(state[key])))

export const OVERLAY_BLOCKS_BACKGROUND_HOTKEYS: Record<OverlayFlagKey, boolean> = Object.fromEntries(
  OVERLAY_FLAG_KEYS.map(key => [key, key !== 'agents'])
) as Record<OverlayFlagKey, boolean>

export const overlayBlocksBackgroundHotkeys = (state: OverlayState): boolean =>
  OVERLAY_FLAG_KEYS.some(key => OVERLAY_BLOCKS_BACKGROUND_HOTKEYS[key] && Boolean(state[key]))

export const $backgroundHotkeysBlocked = computed($overlayState, overlayBlocksBackgroundHotkeys)
export const getOverlayState = () => $overlayState.get()
export const patchOverlayState = (next: Partial<OverlayState> | ((state: OverlayState) => OverlayState)) =>
  $overlayState.set(typeof next === 'function' ? next($overlayState.get()) : { ...$overlayState.get(), ...next })

export function dismissOpenOverlayPatch(state: OverlayState): null | Partial<OverlayState> {
  for (const key of OVERLAY_FLAG_KEYS) {
    if (!state[key]) continue
    if (key === 'agents') return { agents: false, agentsInspectId: null }
    return { [key]: OVERLAY_CLOSED_VALUES[key] } as Partial<OverlayState>
  }
  return null
}

export function openOverlayIfUnblocked(patch: Partial<OverlayState>): boolean {
  const current = $overlayState.get()
  if (overlayBlocksBackgroundHotkeys(current) || current.agents) return false
  patchOverlayState(patch)
  return true
}

const clearOverlayByRequestId = (key: 'approval' | 'clarify', requestId: string): boolean => {
  if ($overlayState.get()[key]?.requestId !== requestId) return false
  patchOverlayState({ [key]: null })
  return true
}

export const clearApprovalOverlay = (requestId: string): boolean => clearOverlayByRequestId('approval', requestId)
export const clearClarifyOverlay = (requestId: string): boolean => clearOverlayByRequestId('clarify', requestId)
export const resetOverlayState = () => $overlayState.set(buildOverlayState())

const FLOW_OVERLAY_RESET: Pick<OverlayState, 'approval' | 'clarify' | 'confirm' | 'pager' | 'secret' | 'sudo'> = {
  approval: null, clarify: null, confirm: null, pager: null, secret: null, sudo: null
}

export const resetFlowOverlays = () => $overlayState.set({ ...$overlayState.get(), ...FLOW_OVERLAY_RESET })
