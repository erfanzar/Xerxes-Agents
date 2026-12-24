// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Contract between the main process and the small window that walks the user through CuaDriver's two switches. */
export const SETUP_ACTION_CHANNEL = 'permission-setup:action'
export const SETUP_STATE_EVENT = 'permission-setup:state'

export const SETUP_ACTIONS = ['state', 'start', 'close'] as const
export type SetupAction = typeof SETUP_ACTIONS[number]

export interface SetupState {
  readonly accessibility: boolean
  readonly screen: boolean
  /** The user pressed the button, so System Settings is open and the switches are being checked. */
  readonly waiting: boolean
  /** Neither a denial nor proof of access. The next action only reads the status again. */
  readonly unreadable?: boolean
  readonly problem?: string
}
export interface SetupBridge {
  run(action: SetupAction): Promise<SetupState>
  onState(handler: (state: SetupState) => void): () => void
}

export const isSetupAction = (value: unknown): value is SetupAction =>
  typeof value === 'string' && (SETUP_ACTIONS as readonly string[]).includes(value)

export function asSetupState(value: unknown): SetupState | undefined {
  if (!value || typeof value !== 'object') return undefined
  const { accessibility, screen, waiting, unreadable, problem } = value as Record<string, unknown>
  if (typeof accessibility !== 'boolean' || typeof screen !== 'boolean' || typeof waiting !== 'boolean') return undefined
  if (problem !== undefined && (typeof problem !== 'string' || problem.length > 300)) return undefined
  if (unreadable !== undefined && typeof unreadable !== 'boolean') return undefined
  return { accessibility, screen, waiting, ...(unreadable ? { unreadable } : {}), ...(problem === undefined ? {} : { problem }) }
}
