// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ReactElement } from 'react'
import { factoryThreadStatus } from '../../client/factory.js'
import type { ToolItem } from './types.js'
import { store, type Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'
import { toolOrbState, toolPhrase } from './activityPhrase.js'
import { SessionDiagnostics } from './SessionDiagnostics.js'
import { elapsedOf } from './duration.js'
import { ElapsedClock } from './ElapsedClock.js'
import { AgentOrb, type AgentOrbState } from './AgentOrb.js'

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
export interface RailState { readonly tone: 'needs' | 'working' | 'failed' | 'plan' | 'idle'; readonly label: string }

export function railStateOf(snap: Snapshot): RailState {
  if (snap.question?.replyState === 'reviewing') return { tone: 'working', label: 'Superagent reviewing' }
  if (snap.approval || snap.question) return { tone: 'needs', label: 'Needs you' }
  if (snap.turnActive) return { tone: 'working', label: 'Working' }
  if (snap.submissionPending) return { tone: 'working', label: 'Starting' }
  if (snap.failed) return { tone: 'failed', label: 'Failed' }
  const job = factoryThreadStatus(snap.factory?.run)
  if (job !== 'idle') return job === 'working' ? { tone: 'working', label: 'Working' } : { tone: 'needs', label: 'Needs you' }
  return snap.planMode ? { tone: 'plan', label: 'Planning' } : { tone: 'idle', label: 'Idle' }
}

function runningToolOf(snap: Snapshot): ToolItem | null {
  for (let i = snap.blocks.length - 1; i >= 0; i--) {
    const b = snap.blocks[i]
    if (b?.kind === 'tools') for (let j = b.items.length - 1; j >= 0; j--) if (b.items[j]?.state === 'working') return b.items[j]!
  }
  return null
}

export function orbStateOf(snap: Snapshot): AgentOrbState {
  if (snap.approval || (snap.question && snap.question.replyState !== 'reviewing')) return 'needs'
  if (snap.networkRetrying || (snap.submissionPending && !snap.turnActive)) return 'connecting'
  if (!snap.turnActive) {
    const job = factoryThreadStatus(snap.factory?.run)
    return job === 'working' ? 'solving' : job === 'waiting' ? 'needs' : 'breathing'
  }
  const running = runningToolOf(snap)
  if (running) return toolOrbState(running)
  const last = snap.blocks[snap.blocks.length - 1]
  return last?.kind === 'agent' && last.streaming ? 'composing' : 'solving'
}

export const currentActionOf = (snap: Snapshot): { verb: string; detail: string } | null => {
  const r = snap.turnActive ? runningToolOf(snap) : null
  return r ? { verb: toolPhrase(r), detail: r.path || r.arg || '' } : null
}

export function RailStatus({ snap }: { snap: Snapshot }): ReactElement {
  const state = railStateOf(snap), action = currentActionOf(snap), todos = snap.todos ?? []
  const context = snap.contextMax && snap.contextMax > 0 && snap.contextTokens != null ? Math.min(1, snap.contextTokens / snap.contextMax) : null
  const stoppable = snap.turnActive || snap.submissionPending, pct = context === null ? 0 : Math.round(context * 100)
  const showCost = snap.costBasis !== 'subscription' && snap.costUsd != null && snap.costUsd > 0 && !stoppable
  const shortModel = snap.model ? (snap.model.includes('/') ? snap.model.split('/').pop() ?? snap.model : snap.model) : ''
  return <section className="railcard railcard--status railstatus" data-tone={state.tone} aria-label="Task status">
    <div className="railstatus__head">
      <AgentOrb className="railstatus__orb" size={20} state={state.tone === 'failed' ? 'failed' : orbStateOf(snap)} live={state.tone === 'working' || state.tone === 'needs' || state.tone === 'failed'} />
      <strong>{state.label}</strong>
      {stoppable && <ElapsedClock active={snap.turnActive} since={snap.turnStartedAt} baseSeconds={snap.turnSeconds} format={elapsedOf} className="railstatus__clock" />}
      {showCost && <span className="railstatus__cost">${snap.costUsd!.toFixed(snap.costUsd! < 0.01 ? 4 : 2)}</span>}
      {!stoppable && !showCost && shortModel && <span className="railstatus__model" title={snap.model}>{shortModel}</span>}
      {stoppable && <button className="railstatus__stop" onClick={() => store.cancel()}>Stop</button>}
    </div>
    {action && <p className="railstatus__action" title={action.detail || action.verb}><T3Icon name="terminal" size={13} /><span>{action.verb}</span></p>}
    {(todos.length > 0 || context !== null) && <dl className="railstatus__facts">
      {todos.length > 0 && <div className="railstatus__fact railstatus__fact--todos"><dt>To-dos</dt><dd>{todos.filter(t => t.status === 'completed').length} of {todos.length}</dd></div>}
      {context !== null && <div className="railstatus__fact railstatus__fact--meter"><dt>Context</dt><dd><span className="railstatus__meter-val">{compact.format(snap.contextTokens ?? 0)} / {compact.format(snap.contextMax ?? 0)}</span><span className="railstatus__track" role="img" aria-label={`${pct} percent of the context window used`}><span className="railstatus__fill" data-full={context > 0.85 || undefined} style={{ width: `${pct}%` }} /></span></dd></div>}
    </dl>}
    <SessionDiagnostics snap={snap} />
  </section>
}
