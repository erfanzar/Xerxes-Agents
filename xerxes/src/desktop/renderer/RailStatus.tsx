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
import { Icon } from './Icon.js'
import { runProgressOf, type TodoItem } from './todoState.js'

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

export const todosOf = (snap: Snapshot): readonly TodoItem[] =>
  snap.todos ?? snap.plan?.items.map((item, i) => ({ id: String(i), content: item.text, status: item.done ? 'completed' as const : 'pending' as const })) ?? []

const TODO_WRITE = /(?:^|[._:/])todo_?write(?:_?tool)?$/i

/** The steps that describe the current run. A finished list stays in the chat after its run ends, so while a
 * new run is active it counts only if that run wrote it. Otherwise every new run would open at 100%. */
export function runStepsOf(snap: Snapshot): readonly TodoItem[] {
  const steps = todosOf(snap)
  if (!snap.turnActive || steps.some(s => s.status !== 'completed')) return steps
  const queued = new Set(snap.queue.map(q => q.blockId))
  for (let i = snap.blocks.length - 1; i >= 0; i--) {
    const b = snap.blocks[i]!
    if (b.kind === 'user' && !b.contextSummary && !queued.has(b.id)) break
    if (b.kind === 'tools' && b.items.some(t => t.state === 'done' && TODO_WRITE.test(t.name || t.verb))) return steps
  }
  return []
}

/** Fewer finished steps than this stay in the list. More fold away, so the step in progress sits under the bar. */
const FOLD_FINISHED = 3
const stepWord = { completed: 'completed', in_progress: 'in progress', pending: 'pending' } as const

function RunSteps({ snap, steps, action }: { snap: Snapshot; steps: readonly TodoItem[]; action: ReactElement | null }): ReactElement {
  const finished = steps.filter(s => s.status === 'completed'), fold = finished.length >= FOLD_FINISHED
  const open = fold ? steps.filter(s => s.status !== 'completed') : steps, current = steps.find(s => s.status === 'in_progress')
  const row = (item: TodoItem, i: number): ReactElement => (
    <li key={`${item.id}:${i}`} data-state={item.status}>
      <span className="railtodos__mark" aria-hidden="true">{item.status === 'completed' ? <T3Icon name="check" size={12} /> : item.status === 'in_progress' ? <AgentOrb size={20} state={snap.turnActive ? orbStateOf(snap) : 'breathing'} live={snap.turnActive} /> : null}</span>
      <span className="railtodos__text">{item.content}</span><span className="sr-only">{stepWord[item.status]}</span>
      {item === current && action}
    </li>
  )
  return <div className="runsteps">
    {fold && <details className="runsteps__finished"><summary><Icon name="chevron" size={12} />{finished.length} finished</summary><ol className="railtodos" aria-label="Finished steps">{finished.map(row)}</ol></details>}
    {open.length > 0 && <ol className="railtodos" aria-label="Steps">{open.map(row)}</ol>}
  </div>
}

export function RailStatus({ snap }: { snap: Snapshot }): ReactElement {
  const state = railStateOf(snap), action = currentActionOf(snap), steps = runStepsOf(snap), progress = runProgressOf(steps)
  const stoppable = snap.turnActive || snap.submissionPending
  const showCost = snap.costBasis !== 'subscription' && snap.costUsd != null && snap.costUsd > 0 && !stoppable
  const shortModel = snap.model ? (snap.model.includes('/') ? snap.model.split('/').pop() ?? snap.model : snap.model) : ''
  const actionLine = action && <p className="railstatus__action" title={action.detail || action.verb}><T3Icon name="terminal" size={13} /><span>{action.verb}</span></p>
  const stepInProgress = steps.some(s => s.status === 'in_progress')
  const label = state.tone === 'idle' && progress?.percent === 100 ? 'Finished' : state.label
  return <section className="railcard railcard--status railstatus" data-tone={state.tone} aria-label="Current run">
    <div className="railstatus__head">
      <AgentOrb className="railstatus__orb" size={20} state={state.tone === 'failed' ? 'failed' : orbStateOf(snap)} live={state.tone === 'working' || state.tone === 'needs' || state.tone === 'failed'} />
      <strong>{label}</strong>
      {stoppable && <ElapsedClock active={snap.turnActive} since={snap.turnStartedAt} baseSeconds={snap.turnSeconds} format={elapsedOf} className="railstatus__clock" />}
      {showCost && <span className="railstatus__cost">${snap.costUsd!.toFixed(snap.costUsd! < 0.01 ? 4 : 2)}</span>}
      {!stoppable && !showCost && shortModel && <span className="railstatus__model" title={snap.model}>{shortModel}</span>}
      {stoppable && <button className="railstatus__stop" onClick={() => store.cancel()}>Stop</button>}
    </div>
    {progress && <div className="runprogress">
      <div className="runprogress__head"><span className="runprogress__percent">{progress.percent}%</span><span className="runprogress__count">{progress.done} of {progress.total} {progress.total === 1 ? 'step' : 'steps'}</span></div>
      <div className="runprogress__track" role="progressbar" aria-label="Run progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress.percent} aria-valuetext={`${progress.percent}%, ${progress.done} of ${progress.total} steps finished`}><span className="runprogress__fill" style={{ width: `${progress.percent}%` }} /></div>
    </div>}
    {!stepInProgress && actionLine}
    {steps.length > 0 && <RunSteps snap={snap} steps={steps} action={actionLine} />}
    {snap.plan && <button type="button" className="railtodos__plan" onClick={() => store.setTab('plan')}>Open the plan</button>}
    <SessionDiagnostics snap={snap} />
  </section>
}
