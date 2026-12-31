// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useMemo, useRef, useState, type ReactElement } from 'react'
import { factoryRepairing, type FactoryAction, type FactoryBrief, type FactoryRun } from '../../client/factory.js'
import type { FactoryBoardRow } from '../../client/factoryBoard.js'
import { BuildActivity, isBuildToolEvent, RecentActivity } from './BuildActivity.js'
import { AskBox } from './FactoryAskBox.js'
import { BriefEditor } from './FactoryBriefEditor.js'
import { FactoryFlow } from './FactoryFlow.js'
import { answering, awaitingOwner, FactoryMonitor, stageNames, stages, type Stage } from './FactoryMonitor.js'
import { FileCounts, FilePatch, PatchReview } from './FactoryPatch.js'
import { AcceptanceCases, BuildSummary, checkResult, comparing, JobDetails, LayoutEvidence, Replay, ReviewReport } from './FactoryReport.js'
import { factoryInline, FactoryText } from './FactoryText.js'
import { factoryApplyAction, factoryFiles, factoryHtmlBlocks } from './factoryView.js'

interface Actions { busy: boolean; onAction: (input: FactoryAction) => void | Promise<boolean> }
interface WorkbenchProps extends Actions {
  run: FactoryRun
  jobs?: readonly FactoryBoardRow[]
  onApprovals?: () => void
  title?: string
  offline?: boolean
  waiting?: boolean
  error: string
  onDiscuss: () => void
}
const fields = ['outcome', 'scope', 'constraints'] as const

function FileNames({ files }: { files: readonly string[] }): ReactElement {
  return <ul className="factory-names">{files.map(file => <li key={file}><code className="factory-code">{file}</code></li>)}</ul>
}

function BriefSummary({ brief }: { brief: FactoryBrief }): ReactElement {
  return <dl className="factory-summary">{fields.map(field => brief[field].trim() && <div key={field}>
    <dt>{field.charAt(0).toUpperCase() + field.slice(1)}</dt><dd><FactoryText text={brief[field]} /></dd>
  </div>)}{!!brief.edits?.length && <div><dt>Unlocked files</dt><dd><FileNames files={brief.edits} /></dd></div>}</dl>
}

function PlannedChecks({ brief }: { brief: FactoryBrief }): ReactElement {
  return <ol className="factory-checklist" aria-label="Planned checks">{brief.checks.map((check, i) => <li key={i}>
    <p>{factoryInline(check.description)}</p><code className="factory-command">{check.command}</code>
  </li>)}</ol>
}

/** The request and everything agreed from it, one part at a time so none of them becomes a long scroll. */
function BriefPages({ run }: { run: FactoryRun }): ReactElement {
  const { brief, cases } = run
  const [picked, pick] = useState<string>()
  const request: [string, string, ReactElement] = ['request', 'Request', <FactoryText text={run.request} />]
  // Until there is a brief, the request is what the page is about.
  const pages: [id: string, label: string, body: ReactElement][] = [
    ...(brief ? [] : [request]),
    ...(brief ? [['brief', 'Brief', <BriefSummary brief={brief} />], ['checks', `Checks (${brief.checks.length})`, <PlannedChecks brief={brief} />]] satisfies [string, string, ReactElement][] : []),
    ...(cases?.length ? [['cases', `Cases (${cases.length})`, <AcceptanceCases run={run} />]] satisfies [string, string, ReactElement][] : []),
    ...(run.decisions?.length ? [['answers', `Your answers (${run.decisions.length})`, <div className="factory-answers">{run.decisions.map((text, i) => <FactoryText key={i} text={text} />)}</div>]] satisfies [string, string, ReactElement][] : []),
    ...(run.settled?.length ? [['settled', `Decided for you (${run.settled.length})`, <div className="factory-answers">
      <p>Reviewers asked these during the build. Darius chose the safest option that fits your request. Check them before you apply, or ask for changes.</p>
      {run.settled.map((text, i) => <FactoryText key={i} text={text} />)}
    </div>]] satisfies [string, string, ReactElement][] : []),
    ...(brief ? [request] : []),
  ]
  const page = pages.find(([id]) => id === picked) ?? pages[0]!
  return <section className="factory-pages" aria-label="Request and brief">
    {pages.length > 1 ? <div className="factory-brief-switch" role="group" aria-label="Brief page">
      {pages.map(([id, label]) => <button key={id} type="button" aria-pressed={page[0] === id} onClick={() => pick(id)}>{label}</button>)}
    </div> : <h3>Original request</h3>}
    {page[2]}
  </section>
}

function Evidence({ run, live }: { run: FactoryRun; live: boolean }): ReactElement | null {
  const { evidence, brief } = run
  const total = brief?.checks.length ?? evidence.length
  const passed = evidence.filter(check => check.exitCode === 0).length
  const pending = run.stage === 'verify' ? brief?.checks.slice(evidence.length) ?? [] : []
  const failed = passed < evidence.length
  if (!evidence.length && !pending.length) return null
  // A check that already passed on the untouched project says less about this change.
  const before = new Map(run.baseline?.map(row => [row.command, row.exitCode]))
  return <section className="factory-results" aria-label="Check results">
    <h3>{factoryRepairing(run) ? 'Previous checks' : `${passed} of ${total} ${total === 1 ? 'check' : 'checks'} passed`}</h3>
    {evidence.map(check => <details key={check.command} className="factory-evidence" open={check.exitCode !== 0}>
      <summary><span>{factoryInline(check.description)}</span>{before.has(check.command) && <small>{before.get(check.command) ? 'Failed before the change' : 'Passed before too'}</small>}
        <span data-success={check.exitCode === 0}>{checkResult(check.exitCode)}</span></summary>
      <code className="factory-command">{check.command}</code>
      {check.output ? <pre className="factory-output" tabIndex={0} aria-label={check.description}>{check.output}</pre> : <p>No output recorded</p>}
    </details>)}
    {pending.map((check, index) => <details key={check.command} className="factory-evidence">
      <summary><span>{factoryInline(check.description)}</span><span>{failed && !live ? 'Not run' : !index && live ? 'Running' : 'Pending'}</span></summary>
      <code className="factory-command">{check.command}</code>
    </details>)}
  </section>
}

function Preview({ run }: { run: FactoryRun }): ReactElement {
  const preview = run.preview
  const content = preview?.content.slice(0, 100_000) ?? ''
  const isHtml = /\.html?$/i.test(preview?.path ?? '')
  const blocks = useMemo(() => isHtml ? factoryHtmlBlocks(content) : [], [isHtml, content])
  if (preview && content.trim()) return <>
    <p className="factory-note">{preview.path} · {blocks.length ? 'Text only, without styles or scripts' : 'Source text'}{content.length < preview.content.length && ' · Preview truncated'}</p>
    {blocks.length ? <div className="factory-outline">{blocks.map((b, i) => b.heading ? <h3 key={i}>{b.text}</h3> : <p key={i}>{b.text}</p>)}</div>
      : <pre className="factory-output" tabIndex={0} aria-label={preview.path}>{content}</pre>}
  </>
  return <p>No file preview available</p>
}

function FileChanges({ run, busy, onAction, allowReview }: Actions & { run: FactoryRun; allowReview: boolean }): ReactElement | null {
  const [viewed, setViewed] = useState<FactoryRun | null>(null)
  const [expanded, setExpanded] = useState(false)
  const [selected, select] = useState<string | null>(null)
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set())
  const files = useMemo(() => factoryFiles(run.diff ?? ''), [run.diff])
  if (!run.diff) return null
  const handoff = allowReview && run.stage === 'handoff' && run.status === 'ready'
  const apply = handoff ? factoryApplyAction(run, viewed) : null
  const review = () => {
    setSeen(new Set(files.slice(0, 1).map(file => file.path)))
    setViewed(run)
  }
  const visible = expanded ? files : files.slice(0, 8)
  return <section className="factory-results factory-detail" aria-label="File changes">
    <div className="factory-line">
      <h3>{files.length ? `${files.length} ${files.length === 1 ? 'file' : 'files'} changed` : 'Changes'}</h3>
      {handoff && !apply && <button className="btn btn--solid" type="button" onClick={review}>Review changes</button>}
      {apply && <button className="factory-quiet" type="button" onClick={() => setViewed(null)}>Close review</button>}
    </div>
    {!files.length ? <pre className="factory-output" tabIndex={0} aria-label="Full patch">{run.diff}</pre> : apply ? <PatchReview files={files} seen={seen} onSeen={path => setSeen(now => new Set(now).add(path))} /> : <>
      {visible.map(file => {
        const open = selected === file.path || (selected === null && handoff && files.length === 1)
        return <div key={file.path} className="factory-file">
          <button type="button" aria-expanded={open} onClick={() => select(open ? '' : file.path)}>
            <span className="factory-path" dir="auto" title={file.path}><span className="factory-dir">{file.path.slice(0, file.path.lastIndexOf('/') + 1)}</span><span className="factory-name">{file.path.slice(file.path.lastIndexOf('/') + 1)}</span></span>
            <FileCounts file={file} />
          </button>
          {open && <FilePatch file={file} />}
        </div>
      })}
      {files.length > 8 && <button type="button" className="factory-quiet" onClick={() => setExpanded(!expanded)}>{expanded ? 'Show fewer files' : `Show ${files.length - 8} more files`}</button>}
    </>}
    {apply && <div className="factory-line factory-apply">
      <p>Apply this patch to your workspace?{files.length > 1 && <span className="factory-note"> You’ve opened {seen.size} of {files.length} files.</span>}</p>
      <button type="button" className="btn btn--solid" disabled={busy} onClick={() => onAction(apply)}>Apply</button>
    </div>}
  </section>
}

function Revision({ busy, onAction, text, setText }: Actions & { text: string; setText: (text: string) => void }): ReactElement {
  const send = async () => {
    if (await onAction({ action: 'revise', text: text.trim() })) setText('')
  }
  return <div className="factory-revision">
    <AskBox label="Request a revision" placeholder="Ask for a change to this version" text={text} setText={setText} busy={busy} onSend={send}>
      <p className="factory-note">Darius updates the brief and continues from this version</p>
      <button type="button" className="btn" disabled={busy || !text.trim()} onClick={send}>Send revision</button>
    </AskBox>
  </div>
}

const retryLabels = { plan: 'Retry brief', build: 'Continue build', review: 'Retry review', verify: 'Run checks again', repair: 'Keep repairing', budget: 'Continue build' }

function progressText(run: FactoryRun): [string, string] {
  const { stage, status, diff, message, brief, workspaceId } = run
  if (comparing(run)) return ['Comparing workflows', 'Checking runner availability on two copies of the original files']
  if (status === 'queued') return run.waitingFor ? ['Waiting for another job', 'The build starts after you apply the earlier changes'] : ['Queued', 'Waiting for a build slot']
  if (answering(run)) return ['Answering your question', '']
  if (status === 'stopped') {
    if (stage === 'handoff' && /apply was interrupted|inspect the workspace/i.test([message, ...run.activity].join('\n'))) {
      return ['Build stopped', 'Check your workspace for any partial changes']
    }
    if (!workspaceId) return ['Build stopped', 'Nothing was applied to your project']
    if (diff === undefined) return ['Build stopped', 'Check the isolated checkout for saved work without restarting the build']
    if (!diff) return ['Build stopped', 'No file changes in the isolated checkout']
    return ['Build stopped', 'Changes are in the isolated checkout. Nothing was applied to your project']
  }
  if (status === 'paused' && run.interrupted) return [stage === 'brief' ? 'Brief paused' : 'Build paused', message]
  if (status === 'paused') return stage === 'brief' ? ['Brief paused', 'Resume to finish the brief without starting over']
    : ['Build paused', workspaceId ? 'Resume in the same isolated checkout' : 'Resume to prepare the checkout']
  if (status === 'blocked' && run.ask?.kind === 'decision') return ['Darius has a question', message]
  // The files themselves are listed right below.
  if (status === 'blocked' && run.ask) return ['Darius needs your permission', run.ask.kind === 'files'
    ? `The change needs ${run.ask.files.length === 1 ? 'this locked file' : 'these locked files'}. Allow it and the build continues from its saved work.` : message]
  if (status === 'blocked' && run.stale) return ['Your files changed', message]
  if (status === 'blocked') return [stage === 'brief' ? 'Brief needs attention' : 'Build needs attention', message]
  if (status === 'ready' && stage === 'brief') return ['Review your brief', message.startsWith('Review the brief ') || (run.proposal && !/planner/i.test(message)) ? '' : message]
  if (status === 'ready') return ['Ready for review', 'Nothing has been applied to your project']
  if (status === 'applying') return ['Applying changes', 'Checking the patch against your workspace']
  if (status === 'applied') return ['Changes applied', message.startsWith('Applied, but') ? message : 'Your workspace now includes the reviewed changes']
  if (stage === 'brief') return run.brief ? ['Checking the brief', 'A second reader looks for gaps before you see it'] : ['Inspecting the project', '']
  if (stage === 'verify') {
    const next = brief?.checks[run.evidence.length]
    return next && brief ? [`Running check ${run.evidence.length + 1} of ${brief.checks.length}`, next.description] : ['Checking the patch', 'Comparing the verified files with the checkout']
  }
  if (stage === 'review') {
    const round = run.rounds?.at(-1)
    const final = round && round.required.length === round.verdicts.length && round.verdicts.every(v => v.decision === 'pass') && !round.final
    return final ? ['Final review', 'The final reviewer checks the patch, test results and independent cases']
      : ['Reviewing changes', message.startsWith('Reviewing ') ? message : 'Comparing the patch and test results with your brief']
  }
  if (stage === 'handoff') return ['Preparing changes', 'Checking your workspace']
  if (!workspaceId) return ['Preparing the build', 'Creating an isolated copy of your project']
  if (message.startsWith('Trying before any change')) return ['Trying the checks first', 'They run once on the untouched project, so a problem with a check shows up before any work']
  return [factoryRepairing(run) ? `Repairing changes · Attempt ${run.repairs}` : 'Building', diff ? 'Working in the isolated checkout' : 'File changes will appear here as they’re saved']
}

/** Every way to continue a stopped job, with the one that fits this problem first. */
function Recovery({ run, busy, onAction }: Actions & { run: FactoryRun }): ReactElement | null {
  const { status, continuation, ask, stale } = run
  const [answer, setAnswer] = useState('')
  const blocked = status === 'blocked'
  const inspect = status === 'stopped' && !!run.workspaceId && run.diff === undefined
  const reopen = !!(run.brief || run.proposal) && run.stage !== 'handoff' && (status === 'stopped' || blocked)
    && (run.stage !== 'brief' || run.cases?.length === 2)
  // Without a saved step to continue from, the same request is drafted again.
  const redraft = blocked && run.stage === 'brief' && !continuation && !run.brief && !run.proposal
  const rebuild = !!run.workflow && run.stage !== 'brief' && (status === 'stopped' || (blocked && !!stale))
  if (!inspect && !reopen && !redraft && !rebuild && !(blocked && continuation)) return null
  const deciding = ask?.kind === 'decision' && blocked && !!continuation && !stale
  const window = continuation === 'budget' || continuation === 'repair' ? { window: 'open' as const } : {}
  const button = (label: string, action: FactoryAction, main = true) =>
    <button type="button" className={main ? 'btn btn--solid' : 'btn'} disabled={busy} onClick={() => onAction(action)}>{label}</button>
  const send = async () => { if (await onAction({ action: 'continue', ...window, text: answer.trim() })) setAnswer('') }
  return <div className="factory-recovery" data-ask={ask?.kind}>
    {ask?.kind === 'files' && <FileNames files={ask.files} />}
    {deciding && <AskBox label="Your answer" placeholder="Tell Darius what you want here" text={answer} setText={setAnswer} busy={busy} onSend={send}>
      {button('Let Darius decide', { action: 'continue', ...window }, false)}
      <button type="button" className="btn btn--solid" disabled={busy || !answer.trim()} onClick={send}>Send and continue</button>
    </AskBox>}
    <div className="factory-controls">
      {inspect && button('Inspect changes', { action: 'inspect' })}
      {rebuild && button('Rebuild on my latest files', { action: 'rebuild' }, blocked)}
      {blocked && continuation && !stale && !deciding && (ask && ask.kind !== 'decision' ? <>
        {button(ask.kind === 'preview' ? 'Continue without a preview' : 'Allow and continue', { action: 'continue', allow: true })}
        {ask.kind === 'files' && button('Find another way', { action: 'continue', text: `Do not change ${ask.files.join(', ')}. Find a way that works without changing ${ask.files.length === 1 ? 'that file' : 'those files'}.`.slice(0, 4000) }, false)}
      </> : button(continuation === 'plan' && run.retryWorker ? `Retry ${run.retryWorker}` : retryLabels[continuation], { action: 'continue', ...window }))}
      {redraft && button('Retry brief', { action: 'revise', text: 'Try the same request again. Nothing about it has changed.' })}
      {reopen && button(status === 'stopped' ? 'Reopen brief' : 'Edit brief', { action: 'editChecks' }, false)}
    </div>
  </div>
}

const pendingSteps = {
  brief: 'Darius will inspect the request and propose a scope and checks.',
  build: 'When you start the build, the builder works in an isolated copy. Your project stays unchanged.',
  verify: 'Each approved check runs against the patch, and a failure goes back to the builder. Commands and output will appear here.',
  review: 'Specialists start only after the checks and any required layout evidence pass. A separate reviewer makes the final decision.',
  handoff: 'After approval, you can review the complete patch and decide whether to apply it to your workspace.',
}

function StageView({ run, selected, live, busy, onAction, onActivity, onBrief, revision, flow }: Actions & {
  run: FactoryRun; selected: Stage; live: boolean; onActivity: () => void; onBrief: () => void; revision: ReactElement; flow: ReactElement | null
}): ReactElement {
  const { stage, status, brief } = run
  const current = stage === selected
  const files = <FileChanges run={run} busy={busy} onAction={onAction} allowReview={current} />
  const checks = <Evidence run={run} live={live} />
  const reports = <>
    <ReviewReport run={run} live={live} />
    {run.review && !run.rounds?.length && <section className="factory-review"><h3>{stage === 'build' ? 'Previous review' : 'Review'}</h3><FactoryText text={run.review} /></section>}
  </>
  const preview = <>
    <LayoutEvidence run={run} />
    {run.preview && <details className="factory-context"><summary>Source · {run.preview.path}</summary><Preview run={run} /></details>}
  </>
  if (!current) {
    if (stages.indexOf(selected) > stages.indexOf(stage)) return <section className="factory-pending-stage">
      <h2>{stageNames[selected]} · Not started</h2><p>{pendingSteps[selected]}</p>
    </section>
    if (selected === 'brief') return <BriefPages run={run} />
    if (selected === 'build') return <><BuildSummary run={run} />{run.diff ? files : <p>No file changes recorded for this build</p>}{preview}</>
    if (selected === 'verify') return <>{checks}{preview}</>
    return reports
  }
  if (stage === 'brief' && flow) return <div className="factory-drafting">
    {flow}
    <div className="factory-draft-context">
      <details className="factory-context"><summary>Original request</summary><FactoryText text={run.request} /></details>
      {!!run.cases?.length && <details className="factory-context factory-cases"><summary>Acceptance cases</summary><AcceptanceCases run={run} /></details>}
      {brief && <details className="factory-context"><summary>Proposed brief</summary><BriefSummary brief={brief} /><PlannedChecks brief={brief} /></details>}
    </div>
    <p className="factory-note">You’ll review the scope and checks before the build starts</p>
  </div>
  const revise = status === 'blocked' || (stage === 'handoff' && status === 'ready')
  const working = flow && run.progress && Object.keys(run.progress).length ? flow : null
  // Reading goes in the wide column. The side one only ever holds short status, so neither half of the page runs empty.
  return <div className="factory-split">
    <div className="factory-main">
      {stage === 'handoff' && <BuildSummary run={run} />}
      {stage === 'review' && reports}
      {stage === 'verify' && checks}
      {stage === 'build' && factoryRepairing(run) && <>{run.review && <div className="factory-reason"><FactoryText text={run.review} /></div>}{checks}</>}
      {stage === 'build' && !run.diff && brief && !factoryRepairing(run) && status !== 'stopped' && <section className="factory-scope">
        <div className="factory-line"><h3>Build scope</h3><button className="factory-quiet" type="button" onClick={onBrief}>Full brief</button></div>
        <FactoryText text={brief.outcome} /><FactoryText text={brief.scope} />
      </section>}
      {stage === 'handoff' && !!run.overlaps?.length && status !== 'applied' && <p className="factory-overlap">Another job also changed {run.overlaps.join(', ')}. Applying one patch may require rebuilding the other.</p>}
      {files}
      {revise && revision}
      {stage === 'review' && checks}
      {stage === 'handoff' && <>{checks}{reports}</>}
      {preview}
      {(stage === 'build' || stage === 'verify' || stage === 'brief') && reports}
      {stage === 'brief' && <BriefPages run={run} />}
      <Replay run={run} busy={busy} onAction={onAction} />
    </div>
    <div className="factory-support">
      {stage === 'handoff' && run.base && <section className="factory-destination"><h3>Destination</h3><p>Current workspace · Base <code>{run.base.slice(0, 10)}</code></p></section>}
      {status !== 'stopped' && stage !== 'brief' && <section className="factory-history">
        {working ?? <>
          <div className="factory-line"><h3>Recent activity</h3><button className="factory-quiet" type="button" onClick={onActivity}>View all</button></div>
          <RecentActivity activity={answering(run) || comparing(run) ? [run.message] : run.activity} />
        </>}
        {run.repairs > 0 && <p className="factory-note">{run.repairs} repair attempt{run.repairs === 1 ? '' : 's'}</p>}
      </section>}
    </div>
  </div>
}

export function FactoryWorkbench({ run, jobs, title, offline = false, waiting = false, busy, error, onAction, onDiscuss, onApprovals }: WorkbenchProps): ReactElement {
  const { stage, status, brief } = run
  const [heading, note] = progressText(run)
  // The keyed stage page resets on navigation and Replay. Keep an unsent request with the job instead.
  const [revision, setRevision] = useState('')
  const [browsing, browse] = useState<{ from: Stage; page: Stage } | null>(null)
  const selected = browsing?.from === stage ? browsing.page : stage
  const journal = useRef<HTMLDialogElement>(null), details = useRef<HTMLDialogElement>(null), stop = useRef<HTMLDialogElement>(null)
  const [showLog, setShowLog] = useState(false)
  const onActivity = () => { setShowLog(true); journal.current?.showModal() }
  const readOnly = answering(run) || comparing(run)
  const onStop = () => { if (readOnly) onAction({ action: 'stop' }); else stop.current?.showModal() }
  const editing = stage === 'brief' && status === 'ready' && (brief ?? run.proposal)
  const live = status === 'running' && !readOnly && !offline && !waiting
  const flow = !readOnly && (status === 'running' || status === 'paused')
    ? <FactoryFlow run={run} hold={offline ? 'offline' : waiting ? 'waiting' : status === 'paused' ? 'paused' : undefined} /> : null
  const disabled = busy || offline
  return <section className="factory-workbench factory-job" aria-label="Darius Immortals">
    <FactoryMonitor run={run} title={title ?? run.title ?? 'Darius Immortals'} heading={heading} selected={selected}
      onStage={page => browse(page === stage ? null : { from: stage, page })} onDiscuss={onDiscuss} onActivity={onActivity}
      onDetails={() => details.current?.showModal()} onStop={onStop} busy={disabled} offline={offline} waiting={waiting} onAction={onAction} />
    {error && <p role="alert">{error}</p>}
    {selected === stage && note && note !== heading && !isBuildToolEvent(note) && !(status === 'running' && (offline || waiting)) &&
      <p role="status" className="factory-lead" data-state={awaitingOwner(run) ? 'waiting' : status}>{note}</p>}
    {editing && <div className="factory-editing" hidden={selected !== stage}>
      <BriefEditor key={JSON.stringify(editing)} run={run} brief={editing} {...(run.problemCheck === undefined ? {} : { problemCheck: run.problemCheck })}
        {...(jobs ? { jobs } : {})} busy={disabled} onAction={onAction} onStop={onStop} {...(onApprovals ? { onApprovals } : {})} />
    </div>}
    {(!editing || selected !== stage) && <div className="factory-content" key={`${stage}:${status}:${selected}`}>
      {selected === stage && <Recovery run={run} busy={disabled} onAction={onAction} />}
      <StageView run={run} selected={selected} live={live} flow={flow} busy={disabled} onAction={onAction} onActivity={onActivity}
        onBrief={() => browse({ from: stage, page: 'brief' })} revision={<Revision text={revision} setText={setRevision} busy={disabled} onAction={onAction} />} />
    </div>}
    <dialog className="factory-dialog" aria-label="Activity" ref={journal} onClose={() => setShowLog(false)}>
      <div className="factory-line"><h2>Activity</h2><button className="factory-quiet" type="button" onClick={() => journal.current?.close()}>Close</button></div>
      <div className="factory-log">{showLog && <BuildActivity activity={run.activity} />}<p className="factory-note">{run.model}</p></div>
    </dialog>
    <dialog className="factory-dialog" aria-label="Job details" ref={details}>
      <div className="factory-line"><h2>Job details</h2><button className="factory-quiet" type="button" onClick={() => details.current?.close()}>Close</button></div>
      <JobDetails run={run} />
      {editing && <><ReviewReport run={run} /><Replay run={run} busy={disabled} onAction={onAction} /></>}
    </dialog>
    {!readOnly && status !== 'applying' && status !== 'applied' && status !== 'stopped' && <dialog key={`${stage}:${status}`} className="factory-dialog factory-stop" aria-label="Stop job" ref={stop}>
      <h2>Stop this job?</h2><p>Work will stop without applying the patch. This won’t undo changes already made to your workspace.</p>
      <div className="factory-controls">
        <button type="button" className="btn" onClick={() => stop.current?.close()}>Keep working</button>
        <button type="button" className="btn btn--danger" disabled={disabled} onClick={() => { stop.current?.close(); onAction({ action: 'stop' }) }}>Stop job</button>
      </div>
    </dialog>}
  </section>
}
