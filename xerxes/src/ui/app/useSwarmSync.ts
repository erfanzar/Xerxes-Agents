// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import type { GatewayEvent, SwarmBoardResponse, SwarmStatusSnapshot } from '../gatewayTypes.js'
import { applySwarmBoard, applySwarmStatus, hasPersistedSwarmContent } from './swarmStore.js'
import { $uiSessionId, getUiState } from './uiStore.js'

const RESUME_BOARD_FETCH_LIMIT = 200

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
    const effective = (isStatusCurrent() ? applySwarmStatus(rawStatus, targetSid) : null) ?? rawStatus
    if (!hasPersistedSwarmContent(effective)) return
    const rawBoard = await gw.request<SwarmBoardResponse>('swarm.board', { session_id: targetSid, limit: RESUME_BOARD_FETCH_LIMIT })
    if (rawBoard && isCurrent()) applySwarmBoard(effective.session_id || targetSid, rawBoard, { resetIfEmptyHead: true })
  } catch { /* best-effort discovery */ }
}

export function useSwarmSync(gw: GatewayClient) {
  const sid = useStore($uiSessionId)
  useEffect(() => {
    if (!sid) return
    let active = true, version = 0
    const refresh = () => {
      const reqVer = ++version
      return hydrateSwarmSession(gw, sid, {
        isStillCurrent: () => active && getUiState().sid === sid,
        isStatusCurrent: () => active && getUiState().sid === sid && reqVer === version
      })
    }
    const onEvent = (e: GatewayEvent) => {
      if (e.type === 'gateway.ready') void refresh()
      else if (e.type === 'swarm_event' && (e.payload?.session_id === sid || e.session_id === sid)) version += 1
    }
    gw.on('event', onEvent); void refresh()
    return () => { active = false; gw.off('event', onEvent) }
  }, [gw, sid])
}
