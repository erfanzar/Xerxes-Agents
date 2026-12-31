// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useMemo, type ReactElement } from 'react'
import { FACTORY_REPLAY_MESSAGE, type FactoryAction, type FactoryRun } from '../../client/factory.js'
import type { FactoryRound, FactoryVerdict } from '../../client/factoryEvidence.js'
import { parseFactoryPreviewEvidence } from '../../client/factoryPreview.js'
import type { FactoryComparison, FactoryReplayResult } from '../../client/factoryReplay.js'
import { durationOf } from './duration.js'
import { factoryInline, FactoryText } from './FactoryText.js'
import { T3Icon } from './T3Icons.js'

const names = { code: 'Code', security: 'Security', ui: 'UI', ux: 'UX', final: 'Final review' }
const outcomes = { pass: 'Passed', changes: 'Changes requested', escalate: 'Needs your decision' }
const decisions = { checking: 'Checking', reviewing: 'In review', repair: 'Changes needed', escalate: 'Needs attention', pass: 'Approved', interrupted: 'Interrupted' }

const caseNames = { success: 'Expected', negative: 'Failure case' }
// The heading already names the case.
const caseBody = (text: string): string => text.replace(/^\s*(?:Expected|Failure case):\s*(\S)/, (_, first: string) => first.toUpperCase())

export function AcceptanceCases({ run }: { run: FactoryRun }): ReactElement | null {
  if (!run.cases?.length) return null
  return <section className="factory-check-heading" aria-label="Acceptance cases">
    <h3>Acceptance cases</h3>
    <div className="factory-case-list">{run.cases.map(({ kind, description }, i) => <article key={i} className="factory-case" data-kind={kind}>
      <h4><T3Icon name={kind === 'success' ? 'checkCircle' : 'alertCircle'} size={14} />{caseNames[kind]}</h4>
      <FactoryText text={caseBody(description)} />
    </article>)}</div>
  </section>
}

/** What the builder says it did. The checks and reviews below are the proof. */
export function BuildSummary({ run }: { run: FactoryRun }): ReactElement | null {
  if (!run.summary) return null
  return <section className="factory-built" aria-label="What was built"><h3>What was built</h3><FactoryText text={run.summary} />
    {run.settled?.length ? <details className="factory-settled"><summary>{run.settled.length === 1 ? 'A question was decided for you' : `${run.settled.length} questions were decided for you`}</summary>
      {run.settled.map((text, i) => <FactoryText key={i} text={text} />)}</details> : null}
  </section>
}

export const checkResult = (exitCode: number): string => exitCode === 0 ? 'Passed' : exitCode === 124 ? 'Timed out' : `Exit ${exitCode}`

function Opinion({ verdict }: { verdict: FactoryVerdict }): ReactElement {
  return <details className="factory-evidence" open={verdict.decision !== 'pass'}>
    <summary><span>{names[verdict.specialist]}</span><span data-success={verdict.decision === 'pass'}>{outcomes[verdict.decision]}</span></summary>
    <FactoryText text={verdict.summary} />
  </details>
}

function Review({ round, prior, live = false }: { round: FactoryRound; prior: boolean; live?: boolean }): ReactElement {
  const { required, verdicts, final, parts, decision } = round
  const inReview = live && decision === 'reviewing'
  const unanimous = verdicts.length === required.length && verdicts.every(v => v.decision === 'pass')
  return <>
    <p className="factory-note">{round.workflowVersion} · Patch {round.reviewId.slice(0, 10)} · {parts} {parts === 1 ? 'part' : 'parts'}</p>
    {prior && round.checks.map(check => <details className="factory-evidence" key={check.command}>
      <summary><span>{factoryInline(check.description)}</span><span data-success={check.exitCode === 0}>{checkResult(check.exitCode)}</span></summary>
      <code className="factory-command">{check.command}</code>
      {check.excerpt && <pre className="factory-output">{check.excerpt}</pre>}
    </details>)}
    {required.map(role => {
      const verdict = verdicts.find(v => v.specialist === role)
      if (verdict) return <Opinion key={role} verdict={verdict} />
      return <div className="factory-line factory-pending" data-live={inReview} key={role}><span>{names[role]}</span><span>{inReview ? 'In review' : prior ? 'Not reviewed' : 'No verdict yet'}</span></div>
    })}
    {final ? <Opinion verdict={final} /> : !prior &&
      <div className="factory-line factory-pending" data-live={inReview && unanimous}><span>Final review</span><span>{!inReview ? 'No verdict yet'
        : unanimous ? 'Awaiting decision' : verdicts.some(v => v.decision !== 'pass') ? 'Not run' : 'After specialists'}</span></div>}
  </>
}

export function ReviewReport({ run, live = false }: { run: FactoryRun; live?: boolean }): ReactElement | null {
  const rounds = run.rounds ?? [], latest = rounds.at(-1)
  if (!latest) return null
  const current = run.stage === 'review' || run.stage === 'handoff'
  const checking = run.stage === 'verify'
  const previous = current || checking ? rounds.slice(0, -1) : rounds
  if (!current && !previous.length) return null
  return <section className="factory-results factory-opinions" aria-label="Review history">
    {current && <>
      <div className="factory-line">
        <h3>Specialist reviews</h3>
        <span className="factory-note">Round {latest.number} · {latest.verdicts.length} of {latest.required.length} reviews</span>
      </div>
      <Review key={latest.number} round={latest} prior={false} live={live && run.stage === 'review'} />
    </>}
    {previous.length > 0 && <details className="factory-context">
      <summary>Previous rounds · {previous.length}</summary>
      {previous.toReversed().map(round => <details className="factory-prior" key={round.number}>
        <summary>Round {round.number} · {decisions[round.decision]}</summary>
        <Review round={round} prior />
      </details>)}
    </details>}
  </section>
}

export function LayoutEvidence({ run }: { run: FactoryRun }): ReactElement | null {
  const frame = useMemo(() => parseFactoryPreviewEvidence(run.rendered), [run.rendered])
  if (!frame || frame.reviewId !== run.rounds?.at(-1)?.reviewId || frame.path !== run.preview?.path) return null
  const { width, height } = frame.viewport
  return <details className="factory-context factory-raster" open={frame.status !== 'passed'}>
    <summary>{frame.status === 'passed' ? 'Rendered preview' : frame.status === 'failed' ? 'Layout check failed' : 'Preview unavailable'}</summary>
    <p>{frame.journey}</p>
    <p className="factory-note">{frame.path} · {width} × {height} · Interaction not tested</p>
    {frame.pngBase64 && <img width={width} height={height} loading="lazy" alt={`Static render of ${frame.path}`} src={`data:image/png;base64,${frame.pngBase64}`} />}
  </details>
}

const cost = (value?: number) => value === undefined ? 'Cost unknown' : `${value > 0 && value < 0.01 ? '<$0.01' : `$${value.toFixed(2)}`} estimated`
export function JobDetails({ run }: { run: FactoryRun }): ReactElement {
  const { workflow, stats } = run
  return <dl className="factory-facts">
      <div><dt>Model</dt><dd>{run.model}</dd></div>
      {run.base && <div><dt>Base</dt><dd><code>{run.base}</code></dd></div>}
      {workflow && <div><dt>Workflow</dt><dd>{workflow.version} · {workflow.fullReview ? 'Full review' : 'Review by risk'}{workflow.earlyPreflight && ' · Early runner check'}{workflow.render && ' · Layout required'}{workflow.localAccess && ' · Local ports and GPU'}</dd></div>}
      {stats && <>
        <div><dt>Time</dt><dd>{durationOf(stats.elapsedMs)} active · {durationOf(stats.waitMs)} waiting</dd></div>
        <div><dt>Work</dt><dd>{stats.workers} workers · {stats.checks} checks · {run.repairs} repairs · {stats.interventions} interventions</dd></div>
        <div><dt>Usage</dt><dd>{stats.calls} calls · {stats.inputTokens.toLocaleString()} input tokens · {stats.outputTokens.toLocaleString()} output tokens · {cost(stats.estimatedUsd)}{!stats.complete && ' · Usage incomplete'}</dd></div>
      </>}
    </dl>
}

function Comparison({ pair }: { pair: FactoryComparison }): ReactElement {
  const { baseline, candidate, checkCount, regressions } = pair
  const complete = baseline.status === 'complete' && candidate.status === 'complete'
  const describe = (side: FactoryReplayResult) => side.status === 'complete'
    ? `${side.detected.length} of ${checkCount} flagged · ${side.elapsedMs} ms`
    : `${side.status === 'cancelled' ? 'Cancelled' : 'Incomplete'} · ${side.reason} · ${side.elapsedMs} ms`
  return <>
    <p>Unavailable checks flagged before approval</p>
    <dl className="factory-facts">
      <div><dt>Baseline</dt><dd>{describe(baseline)}</dd></div>
      <div><dt>Candidate</dt><dd>{describe(candidate)}</dd></div>
    </dl>
    {complete && <p>{regressions.length ? `Regressions on checks ${regressions.map(n => n + 1).join(', ')}` : 'No regressions on this measure'}</p>}
    <p className="factory-note">{pair.version} · {pair.caseCount} cases preserved, not executed · Tokens and cost not measured</p>
  </>
}

export function Replay({ run, busy, onAction }: { run: FactoryRun; busy: boolean; onAction: (action: FactoryAction) => void }): ReactElement | null {
  if (!run.workflow || !['ready', 'applied', 'stopped', 'blocked'].includes(run.status)) return null
  const reason = run.replayUnavailable ?? (!run.base || !run.workspaceId || !run.brief || !run.cases?.length ? 'Original job inputs are unavailable' : '')
  return <details className="factory-context factory-replay" open={!!run.comparison || !!run.replayError}>
    <summary>Replay · Runner availability</summary>
    {run.replayError && <p role="alert">{run.replayError}</p>}
    {reason ? <p>{reason}</p> : <>
      <p>Compare checking runners after approval with checking them before approval. Each version gets a fresh copy of the original files.</p>
      <p className="factory-note">One pair · 30 seconds · No model calls, project commands, network or changes to your workspace</p>
      {run.comparison && <Comparison pair={run.comparison} />}
      <button className="btn" type="button" disabled={busy} onClick={() => onAction({ action: 'replay', confirm: true })}>Compare offline</button>
    </>}
  </details>
}

export const comparing = (run: FactoryRun) => run.status === 'running' && run.message === FACTORY_REPLAY_MESSAGE
