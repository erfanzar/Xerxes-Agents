// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { durationOf } from './duration.js'
import type { Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'

const ttftOf = (ms: number): string => (ms < 1_000 ? `${Math.round(ms)}ms` : `${(ms / 1_000).toFixed(1)}s`)
const compactTokensOf = (n: number): string => (n < 1_000 ? String(Math.round(n)) : n < 1_000_000 ? `${(n / 1_000).toFixed(n < 10_000 ? 1 : 0)}K` : `${(n / 1_000_000).toFixed(1)}M`)

export function sessionMetrics(snap: Snapshot): [string, string][] {
  const livePhaseMs = snap.turnActive && snap.metricPhaseStartedAt != null ? Math.max(0, Date.now() - snap.metricPhaseStartedAt) : 0
  const metrics: [string, string][] = [
    ['Turns', String(snap.turnCount)],
    // Model and tool calls. "Steps" means the run's planned steps, shown just above.
    ['Calls', String(snap.llmSteps + snap.toolSteps)],
    ['Model time', durationOf(snap.llmDurationMs + (snap.metricPhase === 'llm' ? livePhaseMs : 0))],
    ['Tool time', durationOf(snap.toolDurationMs + (snap.metricPhase === 'tool' ? livePhaseMs : 0))],
  ]
  if (snap.ttftMs != null) metrics.push(['First response', ttftOf(snap.ttftMs)])
  if (snap.tokensPerSecond != null) metrics.push(['Generation', snap.tokensPerSecond.toFixed(1) + ' tokens/s'])
  const cachePrompt = (snap.cacheReadTokens ?? 0) + (snap.cacheWriteTokens ?? 0) + snap.inputTokens
  const cacheHit = snap.cacheReadTokens != null && cachePrompt > 0 ? snap.cacheReadTokens / cachePrompt : snap.cacheHitRate
  if (cacheHit != null) metrics.push(['Cache hit', Math.round(cacheHit * 100) + '%'])
  if (snap.cacheReadTokens != null && snap.cacheReadTokens > 0) metrics.push(['Cache read', compactTokensOf(snap.cacheReadTokens)])
  if (snap.cacheWriteTokens != null && snap.cacheWriteTokens > 0) metrics.push(['Cache written', compactTokensOf(snap.cacheWriteTokens)])
  if (snap.inputTokens > 0) metrics.push(['Uncached input', compactTokensOf(snap.inputTokens)])
  if (snap.costBasis === 'subscription') metrics.push(['Cost', 'Included in plan'])
  else if (snap.costUsd != null && snap.costUsd > 0) metrics.push(['Cost', '$' + snap.costUsd.toFixed(snap.costUsd < 0.01 ? 4 : 2)])
  if (snap.model) metrics.push(['Model', snap.model])
  if (snap.branch) metrics.push(['Branch', snap.branch])
  return metrics
}

export function SessionDiagnostics({ snap }: { snap: Snapshot }): ReactElement {
  const metrics = sessionMetrics(snap), metricMap = new Map(metrics), totalCalls = snap.llmSteps + snap.toolSteps
  const modelTime = metricMap.get('Model time'), cacheHit = metricMap.get('Cache hit')
  const parts = [
    snap.turnCount > 0 ? `Turns ${snap.turnCount.toLocaleString()}` : '',
    totalCalls > 0 ? `Calls ${totalCalls.toLocaleString()}` : '',
    snap.llmDurationMs > 0 && modelTime && modelTime !== '0s' ? modelTime : '',
    cacheHit !== undefined ? `Cache ${cacheHit}` : '',
  ].filter(Boolean)
  return (
    <details className="session-diagnostics__fold">
      <summary className="session-diagnostics__toggle">
        <span className="session-diagnostics__summary">{parts.length > 0 ? parts.join(' · ') : 'Session metrics'}</span>
        <T3Icon name="chevronRight" size={12} className="session-diagnostics__chev" />
      </summary>
      <dl className="session-diagnostics session-diagnostics__values" aria-label="Session statistics">
        {metrics.map(([label, value]) => <div key={label} data-wide={label === 'Model' || label === 'Branch' || undefined}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
    </details>
  )
}
