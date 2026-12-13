// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import type { GatewayEvent, LearningCounts, LearningListResponse } from '../gatewayTypes.js'
import { $uiSessionId, getUiState, patchUiState } from './uiStore.js'

export function applyLearningCounts(workspace: string, counts: LearningCounts) {
  patchUiState({ learningWorkspace: workspace, pendingProposals: counts.pending_proposals, pendingLessons: counts.pending_lessons })
}

export function useLearningSync(gw: GatewayClient) {
  const sid = useStore($uiSessionId)
  useEffect(() => {
    let active = true, version = 0
    const refresh = async () => {
      const reqVer = ++version
      try {
        const res = await gw.request<LearningListResponse>('learning.list', sid ? { session_key: sid } : {})
        if (active && getUiState().sid === sid && reqVer === version && res.ok) applyLearningCounts(res.workspace, res.counts)
      } catch { /* best-effort while reconnecting */ }
    }
    const onEvent = (e: GatewayEvent) => {
      if (e.type === 'gateway.ready') void refresh()
      else if (e.type === 'learning.changed') {
        const s = getUiState()
        if (e.payload.workspace !== (s.learningWorkspace ?? s.info?.cwd)) return
        ++version; applyLearningCounts(e.payload.workspace, e.payload.counts)
      }
    }
    gw.on('event', onEvent); void refresh()
    return () => { active = false; gw.off('event', onEvent) }
  }, [gw, sid])
}
