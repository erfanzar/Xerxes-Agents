// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, useSyncExternalStore, type ReactElement, type ReactNode } from 'react'
import { isExternalAcpBinding } from './AcpRuntimePicker.js'
import { store, type Snapshot, type Store } from './store.js'
import { proposalKindLabel, proposalPreview, type LearningTarget, type Lesson, type ReflectionNotice, type StoredReflectionProposal } from './learning.js'
import { Icon } from './Icon.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'
import { T3Icon } from './T3Icons.js'

type Actions = Pick<Store, 'refreshLearning' | 'reviewLearning' | 'reviewAllLearning' | 'openLearning'>
interface ReviewProps { readonly snap: Snapshot; readonly actions: Actions }
export interface LearningReviewControlsProps extends ReviewProps { readonly target: LearningTarget; readonly id: string; readonly approved?: boolean; readonly disabled?: boolean; readonly initialReasonOpen?: boolean; readonly children?: ReactNode }
export interface LearningReviewControlsViewProps extends Omit<LearningReviewControlsProps, 'initialReasonOpen'> { readonly reasonOpen: boolean; readonly onOpenReason: () => void; readonly onCancelReason: () => void; readonly reasonError?: string; readonly onReasonError?: (message: string) => void }

export function LearnedBadge({ snap }: { snap: Pick<Snapshot, 'acpBinding' | 'learningCounts'> }): ReactElement | null {
  if (isExternalAcpBinding(snap.acpBinding)) return null
  const count = (snap.learningCounts?.pending_proposals ?? 0) + (snap.learningCounts?.pending_lessons ?? 0)
  return count ? <span className="learned-badge" aria-label={`${count} pending learned items`}>{count}</span> : null
}

export function LearningReviewControlsView({ target, id, approved = false, disabled = false, snap, actions, reasonOpen, onOpenReason, onCancelReason, reasonError = '', onReasonError, children }: LearningReviewControlsViewProps): ReactElement {
  const busy = Boolean(disabled || snap.learningReviewBusy || snap.learningLoading || snap.connection !== 'online')
  const action = approved ? 'rollback' : 'reject', verb = approved ? 'roll back' : 'reject', showReasonForm = reasonOpen && !disabled
  return <div className={`learning-review${showReasonForm ? ' is-open' : ''}`}>
    {children}
    {!approved && <button type="button" className="btn btn--solid learning-review__approve" disabled={busy} onClick={() => void actions.reviewLearning(target, id, 'approve')}>Approve</button>}
    {!showReasonForm ? <button type="button" className="btn" disabled={busy} aria-expanded={false} onClick={() => { onReasonError?.(''); onOpenReason() }}>{approved ? 'Roll back' : 'Reject'}</button> : (
      <form className="learning-reason" onSubmit={e => {
        e.preventDefault()
        const reason = (e.currentTarget.elements.namedItem('reason') as HTMLInputElement | null)?.value ?? ''
        if (!reason.trim()) { onReasonError?.(`Enter a reason to ${verb}.`); return }
        onReasonError?.(''); void actions.reviewLearning(target, id, action, reason)
      }}>
        <label><span className="studio-muted">Reason to {verb} (required)</span>
          <input name="reason" required autoFocus disabled={busy} autoComplete="off" aria-invalid={reasonError ? true : undefined} placeholder={approved ? 'Why roll back this lesson…' : 'Why reject this proposal…'} aria-label={`Reason to ${verb} this ${target}`} onChange={() => { if (reasonError) onReasonError?.('') }} onKeyDown={e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onReasonError?.(''); onCancelReason() } }} />
        </label>
        <button type="submit" className="btn btn--danger" disabled={busy}>{approved ? 'Confirm roll back' : 'Confirm reject'}</button>
        <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => { onReasonError?.(''); onCancelReason() }}>Cancel</button>
        {reasonError && <p className="studio-error" role="alert">{reasonError}</p>}
      </form>
    )}
  </div>
}

export function LearningReviewControls({ initialReasonOpen = false, ...props }: LearningReviewControlsProps): ReactElement {
  const [reasonOpen, setReasonOpen] = useState(initialReasonOpen), [reasonError, setReasonError] = useState('')
  useEffect(() => { if (props.disabled) { setReasonOpen(false); setReasonError('') } }, [props.disabled, props.id, props.approved])
  return <LearningReviewControlsView {...props} reasonOpen={reasonOpen} reasonError={reasonError} onReasonError={setReasonError} onOpenReason={() => setReasonOpen(true)} onCancelReason={() => setReasonOpen(false)} />
}

const ReviewResult = ({ target, id, snap }: { target: LearningTarget; id: string; snap: Snapshot }): ReactElement | null => {
  const r = snap.learningResults?.[`${target}:${id}`]
  return r ? <>{r.report && <pre className="studio-source learning-report" role="status">{r.report}</pre>}{r.error && <p className="studio-error" role="alert">{r.error}</p>}</> : null
}

const OUTCOME_KEY_LABELS: Readonly<Record<string, string>> = {
  ok: 'Result', error: 'Error', report: 'Report', path: 'Path', filePath: 'Path', file_path: 'Path',
  written: 'Written files', findings: 'Findings', warnings: 'Warnings', message: 'Message', status: 'Status', target: 'Target',
}
const outcomeFieldLabel = (key: string): string => {
  if (OUTCOME_KEY_LABELS[key]) return OUTCOME_KEY_LABELS[key]!
  const w = key.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim()
  return w ? w[0]!.toUpperCase() + w.slice(1) : key
}
function formatOutcomeScalar(key: string, value: unknown): string {
  if (key === 'ok' && typeof value === 'boolean') return value ? 'Applied' : 'Failed'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (typeof value === 'number' || typeof value === 'string') return String(value)
  if (value == null) return 'None'
  if (Array.isArray(value)) return value.length ? value.map(i => formatOutcomeScalar('', i)).join('\n') : 'None'
  if (typeof value === 'object') { const e = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined); return e.length ? e.map(([k, v]) => `${outcomeFieldLabel(k)}: ${formatOutcomeScalar(k, v)}`).join('\n') : 'None' }
  return String(value)
}
export const formatOutcomeEntries = (outcome: Readonly<Record<string, unknown>>): Array<{ readonly label: string; readonly value: string }> =>
  Object.entries(outcome).filter(([, v]) => v !== undefined).map(([k, v]) => ({ label: outcomeFieldLabel(k), value: formatOutcomeScalar(k, v) }))

export function ProposalCard({ stored, snap, actions }: ReviewProps & { stored: StoredReflectionProposal }): ReactElement {
  const p = stored.proposal, rows = stored.outcome ? formatOutcomeEntries(stored.outcome) : []
  return <article className="railcard learned-card" tabIndex={-1} data-learning-proposal={stored.id} aria-label={`${proposalKindLabel(p.kind)}: ${p.target}`}>
    <div className="railcard__head"><strong className="railcard__title">{proposalKindLabel(p.kind)}</strong><span className="railcard__meta">{stored.status ? stored.status[0]!.toUpperCase() + stored.status.slice(1) : ''}</span></div>
    <h4>{p.target}</h4><p className="learning-prose">{p.rationale}</p>
    <h5>Quoted evidence</h5><pre className="studio-source">{p.evidence.join('\n')}</pre>
    <details className="learning-preview"><summary>Preview proposed content</summary>{proposalPreview(p).map(i => <section key={i.title}><h5>{i.title}</h5><pre className="studio-source">{i.content}</pre></section>)}</details>
    {stored.reason && <p className="learning-prose">Review reason: {stored.reason}</p>}
    {rows.length > 0 && <details className="learning-preview" open={stored.status === 'failed'}><summary>Review outcome</summary><dl className="learning-outcome">{rows.map(r => <div key={r.label} className="learning-outcome__row"><dt>{r.label}</dt><dd>{r.value}</dd></div>)}</dl></details>}
    {stored.hint && <p>{stored.hint}</p>}
    {stored.status === 'acknowledged' && !stored.hint && <p>Idea acknowledged. Use <code>/plugin-creator</code> to develop it; no plugin code was applied.</p>}
    <ReviewResult target="proposal" id={stored.id} snap={snap} />
    {stored.status === 'pending' && <LearningReviewControls target="proposal" id={stored.id} snap={snap} actions={actions} />}
  </article>
}

export function LessonCard({ lesson, snap, actions }: ReviewProps & { lesson: Lesson }): ReactElement {
  const ev = lesson.evidence
  return <article className="railcard learned-card" aria-label={`Lesson: ${lesson.cue}`}>
    <div className="railcard__head"><strong className="railcard__title">{lesson.cue}</strong><span className="railcard__meta">Confidence {Math.round(lesson.confidence * 100)}%</span></div>
    <p className="learning-prose">{lesson.lesson}</p><h4>Evidence</h4>
    <pre className="studio-source">{ev.kind === 'shared' ? `Shared from ${ev.host} via ${ev.source} — ${ev.summary}` : ev.kind === 'tool_call' ? `${ev.toolName} — ${ev.summary}` : `Test (reported): ${ev.command}\nexit code ${ev.exitCode} — ${ev.summary}`}</pre>
    <ReviewResult target="lesson" id={lesson.id} snap={snap} />
    {(lesson.reviewStatus === 'pending' || lesson.reviewStatus === 'approved') && <LearningReviewControls target="lesson" id={lesson.id} approved={lesson.reviewStatus === 'approved'} snap={snap} actions={actions} />}
  </article>
}

export function LearnedLessons({ snap, actions }: ReviewProps): ReactElement {
  const [confirmApproveAll, setConfirmApproveAll] = useState(false)
  const pendingCount = snap.learning?.lessons.filter(l => l.reviewStatus === 'pending').length ?? 0
  const approveDisabled = snap.learningReviewBusy || snap.learningLoading || snap.connection !== 'online'
  useEffect(() => { if (pendingCount === 0 || snap.learningReviewBusy) setConfirmApproveAll(false) }, [pendingCount, snap.learningReviewBusy])
  return <section className="learned-lessons" aria-label="Lessons">{(['pending', 'approved'] as const).map(status => {
    const lessons = snap.learning?.lessons.filter(l => l.reviewStatus === status) ?? []
    if (!lessons.length) {
      if (!snap.learning || snap.learningLoading || snap.learningError || snap.connection !== 'online') return null
      return status === 'pending' ? <WorkspaceMessage key={status} icon="inbox" title="No pending lessons.">Xerxes collects lessons and their supporting evidence here for approval.</WorkspaceMessage>
        : <WorkspaceMessage key={status} icon="checkCircle" title="No approved lessons.">Once you approve a lesson, you can review it here or roll it back with a reason.</WorkspaceMessage>
    }
    const headingId = `learned-${status}-title`
    return <section className="learned-group" key={status} aria-labelledby={headingId}>
      <div className="learned-group__head">
        <div className="learned-group__heading"><h3 id={headingId}>{status === 'pending' ? 'Pending' : 'Approved'}</h3><p>{lessons.length === 1 ? '1 lesson' : `${lessons.length} lessons`}{status === 'pending' ? ' awaiting review' : ' in this workspace'}</p></div>
        {status === 'pending' && lessons.length > 0 && (confirmApproveAll ? <div className="learned-group__confirm" role="group" aria-label={`Confirm approving all ${lessons.length} pending lessons`}><button type="button" className="btn btn--solid learned-group__approve" disabled={approveDisabled} onClick={() => { setConfirmApproveAll(false); void actions.reviewAllLearning('lesson') }}>Confirm approve ({lessons.length})</button><button type="button" className="btn btn--ghost" disabled={approveDisabled} onClick={() => setConfirmApproveAll(false)}>Cancel</button></div>
          : <button type="button" className="btn btn--solid learned-group__approve" disabled={approveDisabled} onClick={() => setConfirmApproveAll(true)}>Approve all ({lessons.length})</button>)}
      </div>
      <div className="learned-group__items">{lessons.map(l => <LessonCard key={l.id} lesson={l} snap={snap} actions={actions} />)}</div>
    </section>
  })}</section>
}

export function LearnedPanel({ snap, actions = store }: { snap: Snapshot; actions?: Actions }): ReactElement {
  const pendingProposals = snap.learningCounts?.pending_proposals ?? 0, pendingLessons = snap.learningCounts?.pending_lessons ?? 0
  const [tab, setTab] = useState<'proposals' | 'lessons'>(() => !pendingProposals && pendingLessons ? 'lessons' : 'proposals'), [confirmApproveAllProposals, setConfirmApproveAllProposals] = useState(false)
  const root = useRef<HTMLDivElement>(null), focusedRequest = useRef(''), picked = useRef(false)
  const choose = (next: 'proposals' | 'lessons') => { picked.current = true; setConfirmApproveAllProposals(false); setTab(next) }
  useEffect(() => { if (picked.current) return; if (tab === 'proposals' && !pendingProposals && pendingLessons) setTab('lessons'); if (tab === 'lessons' && !pendingLessons && pendingProposals) setTab('proposals') }, [pendingProposals, pendingLessons, tab])
  useEffect(() => { void actions.refreshLearning() }, [snap.cwd, snap.sessionKey, snap.learningOpenRevision, actions])
  useEffect(() => { if (snap.learningProposalId) setTab('proposals') }, [snap.learningOpenRevision])
  useEffect(() => {
    if (tab !== 'proposals' || !snap.learningProposalId || !snap.learning) return
    const req = `${snap.learningOpenRevision}:${snap.learningProposalId}`
    if (focusedRequest.current === req) return
    const card = Array.from(root.current?.querySelectorAll<HTMLElement>('[data-learning-proposal]') ?? []).find(el => el.dataset.learningProposal === snap.learningProposalId)
    if (card) { focusedRequest.current = req; card.scrollIntoView({ block: 'center' }); card.focus({ preventScroll: true }) }
  }, [snap.learningOpenRevision, snap.learning, tab])
  const offline = snap.connection !== 'online', loading = snap.learningLoading || (!snap.learning && !snap.learningError && !offline), showEmpty = !!snap.learning && !loading && !snap.learningError && !offline
  const loadedPendingProposals = snap.learning?.proposals.filter(p => p.status === 'pending').length ?? 0, approveProposalsDisabled = snap.learningReviewBusy || snap.learningLoading || offline
  useEffect(() => { if (loadedPendingProposals === 0 || snap.learningReviewBusy) setConfirmApproveAllProposals(false) }, [loadedPendingProposals, snap.learningReviewBusy])
  return <div ref={root} className="learned-panel">
    <div className="learned-panel__toolbar">
      <div className="learned-panel__tabs" role="tablist" aria-label="Learned views" onKeyDown={e => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
        e.preventDefault(); e.stopPropagation()
        const next = e.key === 'Home' ? 'proposals' : e.key === 'End' ? 'lessons' : tab === 'proposals' ? 'lessons' : 'proposals'
        choose(next); e.currentTarget.querySelector<HTMLButtonElement>('#learning-' + next)?.focus()
      }}>
        {(['proposals', 'lessons'] as const).map(name => { const count = name === 'proposals' ? pendingProposals : pendingLessons; return <button type="button" role="tab" id={'learning-' + name} key={name} tabIndex={name === tab ? 0 : -1} aria-controls="learning-view" aria-selected={tab === name} className={name === tab ? 'is-selected' : ''} onClick={() => choose(name)}>{name === 'proposals' ? 'Proposals' : 'Lessons'}{count > 0 && <span className="learned-badge" aria-label={count + ' pending ' + name}>{count}</span>}</button> })}
      </div>
      <button type="button" className="btn btn--ghost learned-panel__refresh" aria-label="Refresh learned items" title="Refresh learned items" disabled={snap.learningLoading || snap.learningReviewBusy || offline} onClick={() => void actions.refreshLearning()}><T3Icon name="refresh" /></button>
    </div>
    {offline && <p className="studio-muted" role="status">Reconnect to load and review learned items.</p>}
    {!offline && loading && <p className="studio-progress" role="status"><span className="studio-spinner" />Loading learned items…</p>}
    {snap.learningReviewBusy && <p className="studio-progress" role="status">Reviewing…</p>}
    {snap.learningError && <p className="studio-error" role="alert">{snap.learningError}</p>}
    {Object.entries(snap.learningResults ?? {}).filter(([k]) => k.startsWith('lesson:') ? !snap.learning?.lessons.some(l => k === `lesson:${l.id}`) : k.startsWith('proposal:') && !snap.learning?.proposals.some(p => k === `proposal:${p.id}`)).map(([k, r]) => <div key={k}>{r.report && <pre className="studio-source" role="status">{r.report}</pre>}{r.error && <p className="studio-error" role="alert">{r.error}</p>}</div>)}
    <div role="tabpanel" id="learning-view" aria-labelledby={'learning-' + tab}>
      {tab === 'proposals' ? <section aria-label="Reflection proposals">
        {loadedPendingProposals > 0 && <div className="learned-group__head">
          <div className="learned-group__heading"><h3>{loadedPendingProposals} awaiting review</h3><p>Review the evidence before approving a change.</p></div>
          {confirmApproveAllProposals ? <div className="learned-group__confirm" role="group" aria-label={`Confirm approving all ${loadedPendingProposals} pending proposals`}><button type="button" className="btn btn--solid learned-group__approve" disabled={approveProposalsDisabled} onClick={() => { setConfirmApproveAllProposals(false); void actions.reviewAllLearning('proposal') }}>Confirm approve ({loadedPendingProposals})</button><button type="button" className="btn btn--ghost" disabled={approveProposalsDisabled} onClick={() => setConfirmApproveAllProposals(false)}>Cancel</button></div>
            : <button type="button" className="btn btn--solid learned-group__approve" disabled={approveProposalsDisabled} onClick={() => setConfirmApproveAllProposals(true)}>Approve all ({loadedPendingProposals})</button>}
        </div>}
        {snap.learning?.proposals.map(stored => <ProposalCard key={stored.id} stored={stored} snap={snap} actions={actions} />)}
        {showEmpty && !snap.learning?.proposals.length && <WorkspaceMessage icon="sparkles" title="No proposals yet.">After a task, Xerxes may suggest a skill, an agent update or a plugin and show the evidence behind it. Nothing is applied without approval.</WorkspaceMessage>}
      </section> : <LearnedLessons snap={snap} actions={actions} />}
    </div>
  </div>
}

export function ReflectionCard({ reflection, snap, actions = store }: ReviewProps & { reflection: ReflectionNotice }): ReactElement | null {
  if (isExternalAcpBinding(snap.acpBinding)) return null
  const stored = snap.learning?.proposals.find(r => r.id === reflection.id), pending = stored?.status === 'pending'
  const reviewButton = <button type="button" className="btn" onClick={() => actions.openLearning(reflection.id)}>Review</button>
  return <section className="railcard learned-card learned-notice" aria-label="What Xerxes learned">
    <div className="railcard__head"><Icon name="info" size={14} /><strong className="railcard__title">{proposalKindLabel(reflection.kind)}</strong>{stored && <span className="railcard__meta">{stored.status}</span>}</div>
    <h3>{reflection.target}</h3><p className="learning-prose">{reflection.rationale}</p><p className="studio-muted">{reflection.evidence_count} quoted evidence {reflection.evidence_count === 1 ? 'line' : 'lines'}. Nothing is applied without approval.</p>
    {pending || !stored ? <LearningReviewControls target="proposal" id={reflection.id} snap={snap} actions={actions} disabled={!stored}>{reviewButton}</LearningReviewControls> : <div className="learning-review">{reviewButton}</div>}
    {!stored && <p className="studio-muted">Open Review to load the proposal and its current status before deciding.</p>}{stored?.hint && <p>{stored.hint}</p>}
    <ReviewResult target="proposal" id={reflection.id} snap={snap} />{snap.learningError && <p className="studio-error" role="alert">{snap.learningError}</p>}
  </section>
}

export function ConnectedReflectionCard({ reflection }: { reflection: ReflectionNotice }): ReactElement | null {
  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot)
  return isExternalAcpBinding(snap.acpBinding) ? null : <ReflectionCard reflection={reflection} snap={snap} actions={store} />
}
