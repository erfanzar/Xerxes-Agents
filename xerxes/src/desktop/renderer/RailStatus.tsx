// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The activity rail's status head — the one part that is always populated.
 *
 * The rail used to open on ten collapsed sections, so it looked identical
 * whether the agent was idle, running three subagents, or had failed, and
 * it spent a quarter of the window showing five words and five triangles.
 * This answers the questions a person actually has while an agent works:
 * what is it doing, how long has it been, how far through, how much
 * context is left, and what is this costing.
 *
 * Everything here is read from the snapshot the store already keeps. There
 * is deliberately no percentage bar for the turn itself — the wire carries
 * no completion signal, and the todo count is the only honest progress the
 * daemon actually reports.
 */

import type { ReactElement } from 'react'
import type { ToolItem } from './types.js'

import { store, type Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'
import { toolOrbState, toolPhrase } from './activityPhrase.js'
import { SessionDiagnostics } from './SessionDiagnostics.js'
import { elapsedOf } from './duration.js'
import { ElapsedClock } from './ElapsedClock.js'
import { AgentOrb, type OrbState } from './AgentOrb.js'


const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })

export interface RailState {
  readonly tone: 'needs' | 'working' | 'failed' | 'plan' | 'idle'
  readonly label: string
}

export function railStateOf(snap: Snapshot): RailState {
  if (snap.approval || snap.question) return { tone: 'needs', label: 'Needs you' }
  if (snap.turnActive) return { tone: 'working', label: 'Working' }
  if (snap.submissionPending) return { tone: 'working', label: 'Starting' }
  if (snap.failed) return { tone: 'failed', label: 'Failed' }
  if (snap.planMode) return { tone: 'plan', label: 'Planning' }
  return { tone: 'idle', label: 'Idle' }
}

/**
 * The orb animation for this moment: the running tool's kind, a sash while
 * the reply streams, scrambling bands while the model reasons, and a slow
 * breathing ring while the agent waits on you or rests.
 */
export function orbStateOf(snap: Snapshot): OrbState {
  if (snap.approval || snap.question) return 'breathing'
  if (snap.networkRetrying || (snap.submissionPending && !snap.turnActive)) return 'connecting'
  if (!snap.turnActive) return 'breathing'
  const running = runningToolOf(snap)
  if (running) return toolOrbState(running)
  const last = snap.blocks[snap.blocks.length - 1]
  return last?.kind === 'agent' && last.streaming ? 'composing' : 'solving'
}

function runningToolOf(snap: Snapshot): ToolItem | null {
  for (let index = snap.blocks.length - 1; index >= 0; index -= 1) {
    const block = snap.blocks[index]
    if (!block || block.kind !== 'tools') continue
    for (let itemIndex = block.items.length - 1; itemIndex >= 0; itemIndex -= 1) {
      const item = block.items[itemIndex]
      if (item && item.state === 'working') return item
    }
  }
  return null
}

/**
 * The tool call the agent is inside right now, as one line. Reads the same
 * fold the transcript renders, so it can never disagree with the feed.
 */
export function currentActionOf(snap: Snapshot): { verb: string; detail: string } | null {
  if (!snap.turnActive) return null
  const running = runningToolOf(snap)
  // Same phrase as the feed header; the unabridged target rides the tooltip.
  return running ? { verb: toolPhrase(running), detail: running.path || running.arg || '' } : null
}

export function RailStatus({ snap }: { snap: Snapshot }): ReactElement {
  const state = railStateOf(snap)
  const action = currentActionOf(snap)
  const todos = snap.todos ?? []
  const doneTodos = todos.filter(todo => todo.status === 'completed').length
  // Only once the runtime has actually reported usage. Defaulting a null
  // to 0 drew a full-width empty gauge reading "0 / 400K", which claims
  // the context is untouched rather than admitting it is unknown.
  const context = snap.contextMax && snap.contextMax > 0 && snap.contextTokens != null
    ? Math.min(1, snap.contextTokens / snap.contextMax)
    : null
  const stoppable = snap.turnActive || snap.submissionPending
  const showCost = snap.costBasis !== 'subscription' && snap.costUsd != null && snap.costUsd > 0 && !stoppable
  const shortModel = snap.model ? (snap.model.includes('/') ? snap.model.split('/').pop() ?? snap.model : snap.model) : ''
  return (
    <section className="railcard railcard--status railstatus" data-tone={state.tone} aria-label="Task status">
      <div className="railstatus__head">
        {/* The Cosmic Simurgh status mark animates while work is in flight,
            pulses warm gold when awaiting input, glows rose on failure, and
            rests quietly when idle. */}
        <AgentOrb
          className="railstatus__orb"
          size={20}
          state={state.tone === 'failed' ? 'failed' : state.tone === 'needs' ? 'needs' : orbStateOf(snap)}
          live={state.tone === 'working' || state.tone === 'needs' || state.tone === 'failed'}
        />
        <strong>{state.label}</strong>
        {stoppable && <ElapsedClock active={snap.turnActive} since={snap.turnStartedAt} baseSeconds={snap.turnSeconds} format={elapsedOf} className="railstatus__clock" />}
        {showCost && (
          <span className="railstatus__cost">${snap.costUsd!.toFixed(snap.costUsd! < 0.01 ? 4 : 2)}</span>
        )}
        {!stoppable && !showCost && shortModel && (
          <span className="railstatus__model" title={snap.model}>{shortModel}</span>
        )}
        {stoppable && <button className="railstatus__stop" onClick={() => store.cancel()}>Stop</button>}
      </div>

      {action && (
        <p className="railstatus__action" title={action.detail || action.verb}>
          <T3Icon name="terminal" size={13} />
          <span>{action.verb}</span>
        </p>
      )}

      {(todos.length > 0 || context !== null) && (
        <dl className="railstatus__facts">
          {todos.length > 0 && (
            <div className="railstatus__fact railstatus__fact--todos">
              {/* "To-dos", never "Steps": the statistics below count model
                  and tool steps under that name, and the two sat one above
                  the other reading "Steps 0 of 6" and "Steps 5607". */}
              <dt>To-dos</dt>
              <dd>{doneTodos} of {todos.length}</dd>
            </div>
          )}
          {context !== null && (
            <div className="railstatus__fact railstatus__fact--meter">
              {/* Labelled on its own row. Sitting unlabelled under "To-dos"
                  the bar read as step progress, which it never was. */}
              <dt>Context</dt>
              <dd>
                <span className="railstatus__meter-val">
                  {compact.format(snap.contextTokens ?? 0)} / {compact.format(snap.contextMax ?? 0)}
                </span>
                <span className="railstatus__track" role="img" aria-label={`${Math.round(context * 100)} percent of the context window used`}>
                  <span className="railstatus__fill" data-full={context > 0.85 || undefined} style={{ width: `${Math.round(context * 100)}%` }} />
                </span>
              </dd>
            </div>
          )}
        </dl>
      )}
      {/* This task's numbers live with the task; the Usage tab is about
          accounts (plans, keys, limits), not one session. */}
      <SessionDiagnostics snap={snap} />
    </section>
  )
}
