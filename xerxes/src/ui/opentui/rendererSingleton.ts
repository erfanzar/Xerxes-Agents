// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { CliRenderer } from '@opentui/core'
import { resetTerminalModes } from '../lib/terminalModes.js'
import type { MouseTrackingMode } from '../lib/terminalTypes.js'

let active: CliRenderer | null = null
let completedTeardown: ActiveRendererTeardownResult | null = null
const DEFAULT_RECOVERY_HEARTBEAT_MS = 1_000
const DEFAULT_WAKE_GAP_MS = 5_000

interface ForceRepaintRenderer { forceFullRepaintRequested?: unknown; requestRender?: unknown }
interface RecoverySignalSource {
  off: (event: 'SIGCONT', listener: () => void) => unknown
  on: (event: 'SIGCONT', listener: () => void) => unknown
}
type RecoveryTimer = ReturnType<typeof setInterval>

export interface RendererRecoveryOptions {
  clearInterval?: (timer: RecoveryTimer) => void
  heartbeatMs?: number
  now?: () => number
  setInterval?: (callback: () => void, milliseconds: number) => RecoveryTimer
  signalSource?: RecoverySignalSource
  wakeGapMs?: number
}

export interface ActiveRendererTeardownResult {
  destroyError: unknown | null
  hadRenderer: boolean
  rendererDestroyed: boolean
  terminalReset: boolean
}

export function setActiveRenderer(renderer: CliRenderer): void {
  active = renderer
  completedTeardown = null
}

export const getActiveRenderer = (): CliRenderer | null => active

export function applyMouseTracking(mode: MouseTrackingMode): void {
  const renderer = getActiveRenderer()
  if (renderer) renderer.useMouse = mode !== 'off'
}

export function forceRendererRepaint(renderer: CliRenderer | null = active): boolean {
  if (!renderer) return false
  const repaintable = renderer as unknown as ForceRepaintRenderer
  if (typeof repaintable.requestRender !== 'function') return false
  if (typeof repaintable.forceFullRepaintRequested === 'boolean') repaintable.forceFullRepaintRequested = true
  ;(repaintable.requestRender as () => void).call(renderer)
  return true
}

export function installRendererRecovery(renderer: CliRenderer, options: RendererRecoveryOptions = {}): () => void {
  const now = options.now ?? Date.now
  const heartbeatMs = Math.max(250, Math.floor(options.heartbeatMs ?? DEFAULT_RECOVERY_HEARTBEAT_MS))
  const wakeGapMs = Math.max(heartbeatMs * 2, Math.floor(options.wakeGapMs ?? DEFAULT_WAKE_GAP_MS))
  const cancel = options.clearInterval ?? clearInterval
  const signalSource = options.signalSource ?? (process as unknown as RecoverySignalSource)
  let lastHeartbeatAt = now()
  let cleaned = false

  const recover = () => { lastHeartbeatAt = now(); forceRendererRepaint(renderer) }
  const timer = (options.setInterval ?? setInterval)(() => {
    const current = now()
    const elapsed = current - lastHeartbeatAt
    lastHeartbeatAt = current
    if (elapsed >= wakeGapMs) forceRendererRepaint(renderer)
  }, heartbeatMs)

  timer.unref?.()
  renderer.on('focus', recover)
  renderer.on('resize', recover)
  signalSource.on('SIGCONT', recover)

  const cleanup = () => {
    if (cleaned) return
    cleaned = true
    cancel(timer)
    renderer.off('focus', recover)
    renderer.off('resize', recover)
    renderer.off('destroy', cleanup)
    signalSource.off('SIGCONT', recover)
  }
  renderer.once('destroy', cleanup)
  return cleanup
}

export function clearActiveRenderer(renderer?: CliRenderer): boolean {
  if (renderer && active !== renderer) return false
  const hadRenderer = active !== null
  active = null
  completedTeardown = null
  return hadRenderer
}

export function destroyActiveRenderer(resetModes: () => boolean = () => resetTerminalModes()): ActiveRendererTeardownResult {
  if (completedTeardown) return completedTeardown
  const renderer = active
  let destroyError: unknown | null = null
  let rendererDestroyed = false
  let terminalReset = false
  active = null
  try {
    if (renderer) {
      try { renderer.destroy(); rendererDestroyed = true } catch (error) { destroyError = error }
    }
  } finally {
    try { terminalReset = resetModes() } catch { terminalReset = false }
  }
  return (completedTeardown = { destroyError, hadRenderer: renderer !== null, rendererDestroyed, terminalReset })
}
