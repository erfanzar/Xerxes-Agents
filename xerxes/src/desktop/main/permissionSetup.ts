// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import type { SetupReason } from '../../runtime/permissionSetupInbox.js'
import type { MacPermissionsState } from '../macPermissionsShared.js'
import type { SetupAction, SetupState } from '../permissionSetup.js'
import type { MacPermissions } from './macPermissions.js'

export const SETUP_POLL_MS = 1_500, SETUP_IDLE_POLL_MS = 15_000, SETUP_WATCH_MS = 10 * 60_000

type DriverPermission = 'accessibility' | 'screen'
export interface PermissionSetupPort {
  readonly permissions: Pick<MacPermissions, 'current' | 'onChange' | 'refresh'>
  /** Has CuaDriver ask macOS, which also adds it to the lists in System Settings. */
  startDriver(signal: AbortSignal): Promise<void>
  openPane(id: DriverPermission): Promise<void>
  /** Check the caller again immediately before making a loaded window visible. */
  show(focus: boolean, canPresent: () => boolean): void | Promise<void>
  send(state: SetupState): void
  hide(): void
  /** Runs once after the delay; returns a cancel function. */
  schedule(run: () => void, delayMs: number): () => void
  now(): number
}

/** A close invalidates every pending refresh, driver launch and pane transition for this presentation. */
export function createPermissionSetup(port: PermissionSetupPort) {
  const on: Record<DriverPermission, boolean> = { accessibility: false, screen: false }
  let open = false, offered = false, waiting = false, unreadable = false, disposed = false
  let generation = 0, presenting = 0, until = 0, problem: string | undefined, cancel: (() => void) | undefined
  let starting: Promise<void> | undefined
  let grant: AbortController | undefined
  function endGrant(): void { grant?.abort(); grant = undefined }
  const missing = (): DriverPermission | undefined => !on.accessibility ? 'accessibility' : !on.screen ? 'screen' : undefined
  const state = (): SetupState => ({ ...on, waiting, ...(unreadable ? { unreadable } : {}), ...(problem === undefined ? {} : { problem }) })
  const learn = (next: MacPermissionsState): void => {
    unreadable = false
    for (const id of ['accessibility', 'screen'] as const) {
      const status = next.items.find(item => item.id === id)?.status
      if (status === 'granted' || status === 'denied' || status === 'not_determined') on[id] = status === 'granted'
      else unreadable = true // keep the last observation, but don't present it as a current answer
    }
  }
  function fail(error: unknown): void {
    endGrant()
    waiting = false
    problem = `Could not open System Settings: ${errorMessage(error)}`.slice(0, 300)
    port.send(state())
  }
  function watch(): void {
    cancel?.(); cancel = undefined
    if (!open || (!unreadable && !missing())) return
    if (port.now() >= until) {
      endGrant()
      waiting = false
      problem = unreadable ? 'Automatic checks paused. Choose Re-check to resume.' : 'Automatic checks paused. Open System Settings again to resume.'
      port.send(state())
      return
    }
    const id = generation
    cancel = port.schedule(() => {
      void port.permissions.refresh().catch(error => {
        if (id === generation) { unreadable = true; problem = errorMessage(error).slice(0, 300); port.send(state()) }
      }).finally(() => { if (id === generation) watch() })
    }, waiting ? SETUP_POLL_MS : SETUP_IDLE_POLL_MS)
  }
  const stop = port.permissions.onChange(next => {
    const before = missing(), wasUnreadable = unreadable
    learn(next)
    if (!open) return
    const after = missing(), id = generation
    if (after !== before || wasUnreadable !== unreadable) problem = undefined
    if (!unreadable && !after) { waiting = false; cancel?.(); cancel = undefined; endGrant() }
    else if (waiting && !unreadable && after && after !== before) {
      void port.openPane(after).catch(error => { if (id === generation && missing() === after) fail(error) })
    }
    port.send(state())
  })

  function closed(): void {
    generation++; presenting = 0; open = false; starting = undefined; waiting = false; problem = undefined; cancel?.(); cancel = undefined; endGrant()
  }
  async function begin(id: number): Promise<void> {
    problem = undefined; until = port.now() + SETUP_WATCH_MS
    try {
      if (unreadable) { await port.permissions.refresh(); return }
      grant ??= new AbortController()
      await port.startDriver(grant.signal)
      const next = missing()
      if (id !== generation || !next || unreadable) return
      waiting = true
      await port.openPane(next)
    } catch (error) { if (id === generation && (unreadable || missing())) fail(error) }
    finally { if (id === generation) watch() }
  }
  return {
    /** `user`: Settings already refreshed the grants. `use`: needed now. `startup`: once unless opted out. */
    async request(reason: SetupReason | 'user', current?: () => boolean): Promise<void> {
      if (disposed || (reason === 'startup' && offered)) return
      const id = generation, next = reason === 'user' ? port.permissions.current() : await port.permissions.refresh()
      if (id !== generation || (current && !current())) return
      learn(next)
      if (!unreadable && !missing()) return
      if (reason === 'startup' && (offered || !next.notice)) return
      const canPresent = (): boolean => id === generation && (!current || current()) && (unreadable || !!missing())
      presenting++
      try { await port.show(reason === 'user', canPresent) }
      catch (error) { if (id === generation) closed(); throw error }
      if (id !== generation) return
      presenting--
      if (!canPresent()) {
        // A concurrent Settings click may still need the same window. Never dismiss an existing sheet.
        if (!open && !presenting) { closed(); port.hide() }
        return
      }
      open = true; offered = true; until = port.now() + SETUP_WATCH_MS
      port.send(state()); watch()
    },
    async run(action: SetupAction): Promise<SetupState> {
      if (action === 'close') { closed(); port.hide() }
      else if (action === 'start' && open && (unreadable || missing())) {
        const id = generation
        starting ??= begin(id).finally(() => { if (id === generation) starting = undefined })
        await starting
      }
      return state()
    },
    closed,
    dispose(): void { disposed = true; stop(); closed(); port.hide() },
  }
}
