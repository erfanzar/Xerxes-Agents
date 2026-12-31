// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import type { FactoryRun } from '../../client/factory.js'
import type { FactoryRole, FactoryWorkerProgress } from '../../client/factoryProgress.js'
import { actionLabel } from './BuildActivity.js'
import { elapsedOf } from './duration.js'
import { useActiveClock } from './pageVisibility.js'
import { T3Icon } from './T3Icons.js'

const names = { scout: 'Scout', planner: 'Planner', critic: 'Critic', builder: 'Builder', verifier: 'Verifier',
  code: 'Code', security: 'Security', ui: 'UI', ux: 'UX', final: 'Final review' }
const icons = { scout: 'search', planner: 'squarePen', critic: 'fileDiff', builder: 'wrench', verifier: 'terminal',
  code: 'fileDiff', security: 'shieldCheck', ui: 'codeEditor', ux: 'search', final: 'checkCircle' } as const
const draftRoles = ['scout', 'planner', 'critic'] as const
const paths = { scout: 'M0 37H118C164 37 158 111 204 111H300', planner: 'M0 111H300', critic: 'M0 185H118C164 185 158 111 204 111H300' }
const QUIET_MS = 45_000

type Hold = 'paused' | 'offline' | 'waiting'
type State = Hold | 'pending' | 'quiet' | FactoryWorkerProgress['state']

function workerState(worker: FactoryWorkerProgress | undefined, hold: Hold | undefined, now: number): State {
  if (worker && worker.state !== 'active') return worker.state
  if (hold) return hold
  if (!worker) return 'pending'
  return now - worker.at >= QUIET_MS ? 'quiet' : 'active'
}

function detail(role: FactoryRole, state: State, worker: FactoryWorkerProgress | undefined, now: number): string {
  if (state === 'done') return role === 'scout' ? 'Both cases ready' : role === 'planner' ? 'Brief ready' : role === 'critic' ? 'Brief checked' : 'Finished'
  if (state === 'needsEdit') return 'Needs an edit'
  if (state === 'failed') return 'Could not finish'
  if (state === 'paused') return 'Paused'
  if (state === 'offline') return 'Last known activity'
  if (state === 'waiting') return 'On hold'
  if (!worker) return role === 'critic' ? 'Checks the brief when it is ready' : 'Waiting to start'
  if (state === 'quiet') return `No new events for ${elapsedOf((now - worker.at) / 1000)}`
  const tool = worker.tool ? actionLabel(worker.tool) : 'action'
  switch (worker.event) {
    case 'retrying': return 'Trying again'
    case 'waiting': return 'Waiting for model'
    case 'responding': return 'Model responding'
    case 'tool': return `Requested ${tool}`
    case 'result': return `Last action: ${tool}`
    case 'toolError': return `Last ${tool} failed`
    case 'denied': return `${worker.tool ? `${tool} was refused` : 'An action was refused'}, taking another way`
    default: return role === 'scout' ? 'Looking for user scenarios' : role === 'planner' ? 'Preparing scope and checks' : role === 'critic' ? 'Looking for gaps in the brief' : 'Starting'
  }
}

function stageRoles(run: FactoryRun): readonly FactoryRole[] {
  if (run.stage === 'brief') return draftRoles
  // Before the builder starts, the host tries the checks on the untouched project.
  if (run.stage === 'build') return run.progress?.builder || !run.progress?.verifier ? ['builder'] : ['verifier']
  if (run.stage === 'verify') return ['verifier']
  const round = run.rounds?.at(-1)
  if (run.stage !== 'review' || !round) return []
  if (run.progress?.final) return ['final']
  return round.required.filter(role => !round.verdicts.some(v => v.specialist === role))
}

/** Timestamps come from the private job, never the poll or animation clock. */
export function FactoryFlow({ run, hold }: { run: FactoryRun; hold: Hold | undefined }): ReactElement | null {
  const draft = run.stage === 'brief'
  const roles = stageRoles(run)
  const now = useActiveClock(1000, !hold && roles.some(role => run.progress?.[role]?.state === 'active'))
  const stateOf = (role: FactoryRole) => workerState(run.progress?.[role], hold, now)
  if (!draft && !roles.some(role => run.progress?.[role])) return null
  return <section className="factory-flow" data-draft={draft} aria-label={draft ? 'Brief assignments' : 'Worker activity'}>
    <div className="factory-lanes">
      {roles.map(role => {
        const state = stateOf(role), worker = run.progress?.[role]
        return <div key={role} data-worker={role} data-state={state}>
          <T3Icon name={state === 'done' ? 'check' : icons[role]} size={17} />
          <div>
            <div className="factory-agent"><span>{names[role]}</span>{worker && <small>{worker.actions} {worker.actions === 1 ? 'action' : 'actions'}</small>}</div>
            <p>{detail(role, state, worker, now)}</p>
          </div>
        </div>
      })}
    </div>
    {draft && <>
      <svg className="factory-wires" viewBox="0 0 300 222" preserveAspectRatio="none" aria-hidden="true">
        {draftRoles.map(role => <path key={role} className="factory-track" data-state={stateOf(role)} d={paths[role]} />)}
        {draftRoles.map(role => <path key={role} className="factory-signal" data-role={role} data-state={stateOf(role)} d={paths[role]} pathLength={320} />)}
      </svg>
      <div className="factory-sheet" aria-hidden="true">
        <svg viewBox="0 0 34 40" width="34" height="40">
          <path d="M7 2h14l9 9v23a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V6a4 4 0 0 1 4-4ZM21 2v7c0 1.5 1 2 2 2h7M10 17h13m-13 6h13" />
          <path className="factory-last-line" d="M10 29h9" />
        </svg>
        <span>Brief</span>
      </div>
    </>}
  </section>
}
