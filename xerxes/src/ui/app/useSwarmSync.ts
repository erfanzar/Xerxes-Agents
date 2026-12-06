// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import type { GatewayEvent, SwarmBoardResponse, SwarmStatusSnapshot } from '../gatewayTypes.js'

import { applySwarmBoard, applySwarmStatus, hasPersistedSwarmContent } from './swarmStore.js'
import { $uiSessionId, getUiState } from './uiStore.js'

const RESUME_BOARD_FETCH_LIMIT = 200

/**
 * Hydrate durable swarm status AND full cross-channel board history for `sid`.
 * Safe to invoke on session resume/attach/switch: never throws and guards all
 * store writes against stale session switches.
 */
export async function hydrateSwarmSession(
  gw: Pick<GatewayClient, 'request'>,
  sid: string,
  options: { readonly isStillCurrent?: () => boolean; readonly isStatusCurrent?: () => boolean } = {}
): Promise<void> {
  const targetSid = sid.trim()
  if (!targetSid || typeof gw?.request !== 'function') return
  const isCurrent = options.isStillCurrent ?? (() => getUiState().sid === targetSid)
  const isStatusCurrent = options.isStatusCurrent ?? isCurrent

  try {
    const rawStatus = await gw.request<SwarmStatusSnapshot>('swarm.status', { session_id: targetSid })
    if (!rawStatus || !isCurrent()) return
    const status = isStatusCurrent() ? applySwarmStatus(rawStatus, targetSid) : null
    const effective = status ?? rawStatus
    if (!hasPersistedSwarmContent(effective)) return

    // Fetch all channels (`channel` omitted == '*') so ComposerLiveDock and
    // SwarmOverlay immediately have full persisted posts on resume.
    const rawBoard = await gw.request<SwarmBoardResponse>('swarm.board', {
      session_id: targetSid,
      limit: RESUME_BOARD_FETCH_LIMIT
    })
    if (rawBoard && isCurrent()) {
      applySwarmBoard(effective.session_id || targetSid, rawBoard, { resetIfEmptyHead: true })
    }
  } catch {
    // Best-effort discovery: older test harnesses or offline sockets omit swarm RPCs.
  }
}

/**
 * Reconcile durable swarm status and board history on session attach/switch,
 * then rely on live `'swarm_event'` broadcasts with zero background polling.
 */
export function useSwarmSync(gw: GatewayClient) {
  const sid = useStore($uiSessionId)

  useEffect(() => {
    if (!sid) return
    let active = true
    let version = 0

    const refresh = async () => {
      const requestVersion = ++version
      await hydrateSwarmSession(gw, sid, {
        isStillCurrent: () => active && getUiState().sid === sid,
        isStatusCurrent: () => active && getUiState().sid === sid && requestVersion === version
      })
    }

    const onEvent = (event: GatewayEvent) => {
      if (event.type === 'gateway.ready') {
        void refresh()
        return
      }
      if (event.type === 'swarm_event' && (event.payload?.session_id === sid || event.session_id === sid)) {
        // A live broadcast supersedes any in-flight initial status fetch.
        version += 1
      }
    }

    gw.on('event', onEvent)
    void refresh()

    return () => {
      active = false
      gw.off('event', onEvent)
    }
  }, [gw, sid])
}
