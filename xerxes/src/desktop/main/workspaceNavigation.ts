// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { RemoteTarget } from './remote.js'
import type { SavedLocalContexts } from './savedLocal.js'
import type { SavedHostContexts } from './savedHosts.js'

/** Resolve only the machine and folder. Saved and live context selections can also contain a session. */
export async function freshWorkspaceTarget(
  directory: string | undefined, contextId: number | undefined, currentRemote: RemoteTarget | null,
  ports: {
    local: Pick<SavedLocalContexts, 'has' | 'selection'>
    hosts: Pick<SavedHostContexts, 'selection'>
    live(id: number): { workspace: string | null; remote?: RemoteTarget | null } | undefined
    pick(): Promise<string | null>
  },
): Promise<{ directory: string; remote: RemoteTarget | null } | null> {
  if (contextId !== undefined) {
    if (!Number.isSafeInteger(contextId) || directory !== undefined) throw new Error('Invalid workspace context')
    if (ports.local.has(contextId)) return { directory: ports.local.selection(contextId).directory, remote: null }
    if (contextId < 0) {
      const remote = ports.hosts.selection(contextId).machine
      return { directory: remote.workspacePath, remote }
    }
    const state = ports.live(contextId)
    if (state?.remote) return { directory: state.remote.workspacePath, remote: state.remote }
    if (state?.workspace) return { directory: state.workspace, remote: null }
    throw new Error('Workspace context is unavailable')
  }
  // The native folder dialog always picks a local path, even when opened from SSH.
  if (directory === undefined) {
    const picked = await ports.pick()
    return picked ? { directory: picked, remote: null } : null
  }
  return { directory, remote: currentRemote ? { ...currentRemote, workspacePath: directory } : null }
}

/** Navigation activates an existing view; it never reloads or rebinds its session. */
export interface WorkspaceView {
  readonly workspace: string | null; readonly cwd?: string | null; readonly sessionId: string | null; readonly remote: unknown
  isDestroyed(): boolean; isMinimized(): boolean; restore(): void; show(): void; focus(): void
}

export function activateWorkspaceView(views: readonly WorkspaceView[], workspace: string, sessionId?: string): boolean {
  const view = views.find(c => !c.remote && (c.workspace === workspace || c.cwd === workspace) && (!sessionId || c.sessionId === sessionId) && !c.isDestroyed())
  if (!view) return false
  if (view.isMinimized()) view.restore()
  view.show(); view.focus()
  return true
}
