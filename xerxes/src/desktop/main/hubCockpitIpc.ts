// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import { COCKPIT_ACTIONS, COCKPIT_CHANNEL_PREFIX, type CockpitFailure, type CockpitResult } from '../hubShared.js'
import type { HubCockpit } from './hubCockpit.js'

export interface CockpitIpcMain {
  handle(channel: string, listener: (event: { readonly sender: { readonly id: number } }, ...args: unknown[]) => unknown): void
}
export interface CockpitSenderEvents { onDestroyed(senderId: number, callback: () => void): void }

export const cockpitChannels = (): readonly string[] => COCKPIT_ACTIONS.map(a => COCKPIT_CHANNEL_PREFIX + a)

export function registerHubCockpitIpc(ipc: CockpitIpcMain, cockpit: HubCockpit, senders: CockpitSenderEvents): void {
  const watched = new Set<number>()
  for (const action of COCKPIT_ACTIONS) {
    ipc.handle(COCKPIT_CHANNEL_PREFIX + action, async (event, params): Promise<CockpitResult> => {
      const senderId = event.sender.id
      if (!watched.has(senderId)) {
        watched.add(senderId)
        senders.onDestroyed(senderId, () => { watched.delete(senderId); cockpit.releaseSender(senderId) })
      }
      try { return await cockpit.handle(action, params, senderId) }
      catch (e) { return { ok: false, code: 'cli_failed', message: `The Hub action failed: ${errorMessage(e).replace(/\s+/g, ' ').slice(0, 200)}` } satisfies CockpitFailure }
    })
  }
}
