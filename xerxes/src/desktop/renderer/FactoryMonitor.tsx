// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useMemo, type ReactElement } from 'react'
import { factoryRepairing, factoryThreadStatus, type FactoryAction, type FactoryRun } from '../../client/factory.js'
import { elapsedOf } from './duration.js'
import { comparing } from './FactoryReport.js'
import { factoryFiles } from './factoryView.js'
import { useActiveClock } from './pageVisibility.js'

export const stages = ['brief', 'build', 'verify', 'review', 'handoff'] as const
export type Stage = FactoryRun['stage']
export const stageNames = { brief: 'Brief', build: 'Build', verify: 'Verify', review: 'Review', handoff: 'Apply' }

// Discussion and replay temporarily borrow the recorded stage, not its work or approvals.
export function answering(run: FactoryRun): boolean {
  return run.status === 'running' && (run.message === 'Reading the build to answer your question' || run.message.startsWith('discussion · '))
}

/** Stopped for a decision only the owner can make, not because something broke. */
export const awaitingOwner = (run: FactoryRun): boolean => run.status === 'blocked' && !!(run.ask || run.stale)

function nextStep(run: FactoryRun): string {
  const { stage, status, continuation } = run
  if (status === 'blocked') {
    if (run.ask) return run.ask.kind === 'decision' ? 'your answer' : 'your permission'
    if (run.stale) return 'rebuild on your files'
    if (continuation === 'plan') return ''
    if (continuation) return { budget: 'continue build', build: 'continue build', verify: 'run the checks', review: 'retry review', repair: 'keep repairing' }[continuation]
    return stage === 'handoff' ? 'request a revision' : run.brief ? 'edit checks' : ''
  }
  if (status === 'queued') return run.waitingFor ? 'apply dependency' : 'isolated build'
  if (status === 'paused') return 'resume'
  if (status === 'ready') return stage === 'brief' ? run.proposal || run.problemCheck !== undefined ? '' : 'start build' : 'your decision'
  if (status !== 'running' || comparing(run) || answering(run)) return ''
  if (stage === 'brief') return ''
  if (stage === 'build') return factoryRepairing(run) ? 'rerun checks' : 'run checks'
  if (stage === 'verify') return run.evidence.some(e => e.exitCode !== 0) ? 'review failure' : 'specialist review'
  const round = run.rounds?.at(-1)
  if (stage === 'review' && round) {
    if (round.verdicts.some(v => v.decision !== 'pass') || (round.final && round.final.decision !== 'pass')) return 'address findings'
    if (round.verdicts.length < round.required.length) return 'final review'
  }
  return 'your decision'
}

function stageSummary(run: FactoryRun, stage: Stage, files: number): string {
  const { status, evidence, brief } = run
  const current = stage === run.stage
  if (stages.indexOf(stage) > stages.indexOf(run.stage)) return 'Not started'
  if (current) {
    if (comparing(run)) return 'Comparing'
    if (answering(run)) return 'Discussing'
    if (status === 'paused') return 'Paused'
    if (status === 'stopped') return 'Stopped'
    if (status === 'blocked') return awaitingOwner(run) ? 'Needs you' : 'Blocked'
    if (status === 'queued') return run.waitingFor ? 'Waiting' : 'Queued'
    if (status === 'ready') return stage === 'brief' ? 'Needs you' : 'Ready'
  }
  switch (stage) {
    case 'brief': return current ? 'In progress' : 'Confirmed'
    case 'build': return factoryRepairing(run) ? `Repair ${run.repairs}` : files ? `${files} ${files === 1 ? 'file' : 'files'}` : current ? 'In progress' : 'Built'
    case 'verify': {
      const count = brief?.checks.length ?? 0
      if (evidence.some(e => e.exitCode !== 0)) return 'Failed'
      if (count && evidence.length === count) return `${count} passed`
      return count ? `${evidence.length} of ${count}` : 'Checking'
    }
    case 'review': {
      const round = run.rounds?.at(-1)
      if (!round) return current ? 'In review' : 'Reviewed'
      if (round.decision === 'pass') return 'Approved'
      if (round.verdicts.length === round.required.length && round.verdicts.every(v => v.decision === 'pass')) return 'Final check'
      return `${round.verdicts.length} of ${round.required.length}`
    }
    case 'handoff': return status === 'applied' ? 'Applied' : status === 'applying' ? 'Applying' : 'Preparing'
  }
}

/** Wall time includes the queue and owner decisions. Active work is a separate receipt in Job details. */
function JobClock({ run, offline }: { run: FactoryRun; offline: boolean }): ReactElement | null {
  const live = !offline && run.startedAt !== undefined && factoryThreadStatus(run) === 'working'
  const now = useActiveClock(1000, live)
  const elapsed = run.startedAt === undefined ? run.stats?.elapsedMs : (live ? now : run.updatedAt) - run.startedAt
  if (elapsed === undefined) return null
  return <span className="factory-elapsed" title={run.startedAt === undefined ? 'Active time' : 'Elapsed since the job started'} role="timer">{elapsedOf(elapsed / 1000)}</span>
}

interface MonitorProps {
  run: FactoryRun
  title: string
  heading: string
  selected: Stage
  offline: boolean
  waiting: boolean
  busy: boolean
  onAction: (action: FactoryAction) => void
  onStage: (stage: Stage) => void
  onDiscuss: () => void
  onActivity: () => void
  onDetails: () => void
  onStop: () => void
}

export function FactoryMonitor({ run, title, heading, selected, offline, waiting, busy, onStage, onDiscuss, onActivity, onDetails, onAction, onStop }: MonitorProps): ReactElement {
  const files = useMemo(() => factoryFiles(run.diff ?? '').length, [run.diff])
  const { stage, status } = run
  const round = stage === 'review' && status === 'running' && !answering(run) && !comparing(run) ? run.rounds?.at(-1) : null
  const number = stage === 'brief' || stage === 'build' ? undefined : run.rounds?.at(-1)?.number
  const next = offline || waiting ? '' : nextStep(run)
  const state = offline ? 'offline' : waiting || awaitingOwner(run) ? 'waiting' : status
  const editing = status === 'ready' && stage === 'brief'
  const current = selected === stage
  return <header className="factory-monitor" data-state={state}>
    <div className="factory-line factory-heading">
      <h1 dir="auto" title={title}>{title}</h1>
      <div className="factory-controls">
        <button type="button" className="factory-quiet" onClick={onDiscuss}>Conversation</button>
        <button type="button" className="factory-quiet" onClick={onActivity}>Activity</button>
        <button type="button" className="factory-quiet" aria-label="Job details" title="Job details" onClick={onDetails}>•••</button>
      </div>
    </div>
    <div className="factory-line factory-progress">
      <div className="factory-status">
        <div role="status">
          <h2 data-status={state}>{offline ? 'Disconnected' : waiting ? 'Waiting for your input' : heading}</h2>
          {offline ? <span>Last known state: {heading}</span> : !waiting && round && <span>{round.verdicts.length} of {round.required.length} reviews</span>}
        </div>
        <JobClock run={run} offline={offline} />
        {number !== undefined && <span>Round {number}</span>}
        {next && <span className="factory-next">Next: {next}</span>}
      </div>
      <div className="factory-controls" aria-busy={busy}>
        {!current ? <button type="button" className="btn" onClick={() => onStage(stage)}>Back to now</button> : !offline && !editing && <>
          {(status === 'running' || status === 'queued') && !comparing(run) && !answering(run) && <button type="button" className="btn" disabled={busy} onClick={() => onAction({ action: 'pause' })}>Pause</button>}
          {status === 'paused' && <button type="button" className="btn btn--solid" disabled={busy} onClick={() => onAction({ action: 'resume' })}>Resume</button>}
          {status !== 'stopped' && status !== 'applied' && status !== 'applying' && <button type="button" className="factory-quiet" disabled={busy} onClick={onStop}>
            {comparing(run) ? 'Cancel comparison' : answering(run) ? 'Cancel answer' : 'Stop'}
          </button>}
        </>}
      </div>
    </div>
    <nav aria-label="Job stages" className="factory-route">{stages.map((item, i) => {
      const here = item === stage && status !== 'applied'
      const done = i < stages.indexOf(stage) || status === 'applied'
      const summary = here && offline ? 'Offline' : here && waiting ? 'Needs you' : stageSummary(run, item, files)
      return <button key={item} type="button" title={`View ${stageNames[item]} stage · ${summary}`} aria-label={`${stageNames[item]}: ${summary}`} aria-pressed={item === selected}
        aria-current={here && status !== 'stopped' ? 'step' : undefined} data-phase={done ? 'done' : here ? 'current' : 'future'} onClick={() => onStage(item)}>
        <span>{stageNames[item]}</span>
      </button>
    })}</nav>
  </header>
}
