// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement, type ReactNode } from 'react'

import type { DecisionKind, DecisionState } from '../../client/hubStore.js'
import type { PendingInteraction, QuestionItem } from '../../client/sessionFold.js'
import { toolFamily } from '../../client/taskTypes.js'
import { Glyph, type GlyphName } from './Glyph.js'
import { Markdown } from './Markdown.js'
import { Sheet } from './Sheet.js'
import { humanToolName, optionLabel } from './toolView.js'

const PLAN_TOOL = 'ExitPlanModeTool'
const DEFAULT_TITLE = 'Allow this action?'
/** A card that slides into the place of the one just answered ignores taps for this long. */
export const HOLD_MS = 700

export type RequestStep = 'choose' | 'session' | 'change'
type RequestKind = 'command' | 'tool' | 'question' | 'plan'

const kindOf = (item: PendingInteraction): RequestKind =>
  item.kind === 'question' ? 'question' : item.toolName === PLAN_TOOL ? 'plan' : item.command !== undefined ? 'command' : 'tool'

export function requestGlyph(item: PendingInteraction): GlyphName {
  if (item.detailsHidden) return 'hidden'
  const kind = kindOf(item)
  if (kind !== 'tool') return kind
  switch (toolFamily(item.toolName)) {
    case 'command': return 'command'
    case 'read': return 'file'
    case 'edit': return 'pen'
    case 'search': return 'search'
    case 'agents': return 'agents'
    default: return 'shield'
  }
}

/** One line for a request that is not open. */
export function requestSummary(item: PendingInteraction): string {
  if (item.detailsHidden) return 'Wants something this phone can’t see'
  switch (kindOf(item)) {
    case 'question': return item.questions.length === 1 ? item.questions[0]!.question : item.questions.length === 0 ? 'Has a question' : `Has ${item.questions.length} questions`
    case 'plan': return item.plan === undefined ? 'Plan ready' : `Plan ready: ${item.plan.title}`
    case 'command': return 'Wants to run a command'
    case 'tool': return `Wants to use ${humanToolName(item.toolName)}`
  }
}

function requestTitle(item: PendingInteraction): string {
  if (item.detailsHidden) return 'This request is hidden on this phone'
  switch (kindOf(item)) {
    case 'question': return item.questions.length === 1 ? item.questions[0]!.question : item.questions.length === 0 ? 'This task has a question' : `${item.questions.length} questions`
    case 'plan': return 'Start this plan?'
    case 'command': return 'Run this command?'
    case 'tool': return `Allow ${humanToolName(item.toolName)}?`
  }
}

/** Why a request must not be approved from here, or undefined when everything it would do is on screen. */
export function approvalBlock(item: PendingInteraction, inTask: boolean): string | undefined {
  if (item.kind === 'question') return undefined
  if (item.detailsHidden) return 'The details were not sent to this phone, so you can’t approve it here. Deny it, or open the task on your desktop.'
  if (item.cut === true) return 'This is too long to show in full, so you can’t approve it here. Deny it, or read the rest on your desktop.'
  if (kindOf(item) === 'plan' && item.plan === undefined && !inTask) return 'The plan text was not sent with this request. Open the task to read it first.'
  return undefined
}

export const decisionLocked = (canRespond: boolean, decision: DecisionState | undefined): boolean =>
  !canRespond || decision?.phase === 'sending' || decision?.phase === 'unknown' || decision?.phase === 'resolved'

export function DecisionStatus({ decision }: { decision: DecisionState | undefined }): ReactElement | null {
  switch (decision?.phase) {
    case 'sending': return <p role="status" className="visually-hidden">Sending your decision</p>
    case 'failed': return <p role="alert" className="field-error">Not applied: {decision.message ?? 'The decision did not go through.'} You can try again.</p>
    case 'unknown': return <p role="alert" className="field-error">{decision.message ?? 'Could not confirm whether this was applied. Check the task before trying again.'}</p>
    case 'resolved': return <p role="status" className="hint">{decision.already === true ? (decision.by ? `Already resolved by ${decision.by}.` : decision.message ?? 'Already resolved by someone else.') : 'Decision sent.'}</p>
    default: return null
  }
}

function QuestionField({ question, showTitle, value, locked, onChange }: { question: QuestionItem; showTitle: boolean; value: string; locked: boolean; onChange: (value: string) => void }): ReactElement {
  const typed = question.options.includes(value) ? '' : value
  return (
    <fieldset className="question" disabled={locked}>
      <legend className={showTitle ? 'question-title' : 'visually-hidden'}>{question.question}</legend>
      {question.options.map(option => {
        const { label, recommended } = optionLabel(option)
        return (
          <button key={option} type="button" className="option" aria-pressed={value === option} onClick={() => onChange(option)}>
            <span>{label}{recommended ? <span className="option-note">Recommended</span> : null}</span><Glyph name="check" size={20} />
          </button>
        )
      })}
      {question.allowFreeForm || question.options.length === 0 ? (
        <label className="field"><span>{question.options.length > 0 ? 'Or write your own' : 'Your answer'}</span><input type="text" value={typed} onChange={e => onChange(e.target.value)} /></label>
      ) : null}
    </fieldset>
  )
}

function QuestionForm({ item, locked, sending, onAnswer }: { item: PendingInteraction; locked: boolean; sending: boolean; onAnswer: (answers: Readonly<Record<string, string>>) => void }): ReactElement {
  const [answers, setAnswers] = useState<Readonly<Record<string, string>>>({})
  const total = item.questions.length, missing = item.questions.filter(q => (answers[q.id] ?? '').trim() === '').length
  if (total === 0) return <p className="hint">The question was not sent to this phone. Open the task on your desktop to answer it.</p>
  return (
    <form onSubmit={e => { e.preventDefault(); if (missing === 0 && !locked) onAnswer(answers) }}>
      {item.questions.map(q => <QuestionField key={q.id} question={q} showTitle={total > 1} value={answers[q.id] ?? ''} locked={locked} onChange={v => setAnswers(cur => ({ ...cur, [q.id]: v }))} />)}
      {total > 1 && missing > 0 ? <p className="hint">{missing} of {total} still need an answer</p> : null}
      <div className="actions"><button type="submit" className="btn btn-primary" disabled={missing > 0 || locked}>{sending ? 'Sending…' : total > 1 ? 'Send answers' : 'Send answer'}</button></div>
    </form>
  )
}

export interface RequestCardProps {
  readonly item: PendingInteraction
  readonly decision?: DecisionState | undefined
  readonly canRespond: boolean
  readonly disabledReason?: string | undefined
  readonly workspace?: string | undefined
  readonly machine?: string | undefined
  /** Shown above the request on the home screen: which task it belongs to. */
  readonly from?: ReactNode
  readonly inTask?: boolean
  /** Above zero, and again each time it changes: ignore taps for a moment because the card just moved. */
  readonly hold?: number
  readonly initialStep?: RequestStep
  readonly onDecide: (decision: DecisionKind) => void
  readonly onAnswer: (answers: Readonly<Record<string, string>>) => void
  readonly onRevise: (note: string) => void
  readonly onOpenTask?: (() => void) | undefined
  /** Ask the Hub again after an answer that could not be confirmed. */
  readonly onCheck?: (() => void) | undefined
  /** Put the request off. Only the owner's own list can do this. */
  readonly onSnooze?: (() => void) | undefined
}

/** One waiting request with everything it would do. Approving is offered only when all of it is on screen. */
export function RequestCard({
  item, decision, canRespond, disabledReason, workspace, machine, from, inTask = false, hold = 0, initialStep = 'choose', onDecide, onAnswer, onRevise, onOpenTask, onCheck, onSnooze,
}: RequestCardProps): ReactElement {
  const [chosen, setStep] = useState<RequestStep>(initialStep)
  const [note, setNote] = useState('')
  const [more, setMore] = useState(false)
  const [held, setHeld] = useState(hold > 0)
  useEffect(() => {
    if (hold === 0) return undefined
    setHeld(true)
    const timer = setTimeout(() => setHeld(false), HOLD_MS)
    return () => clearTimeout(timer)
  }, [hold])

  const kind = kindOf(item), blocked = approvalBlock(item, inTask), sending = decision?.phase === 'sending'
  const sessionAllowed = blocked === undefined && kind !== 'plan' && item.onceOnly !== true
  const step: RequestStep = chosen === 'session' && !sessionAllowed ? 'choose' : chosen
  const locked = held || decisionLocked(canRespond, decision)
  const sendingAs = (d: DecisionKind, label: string): string => (sending && decision.decision === d ? 'Sending…' : label)
  const facts: (readonly [string, string])[] = [
    ...(item.detailsHidden ? [] : item.inputs),
    ...(item.workspace === undefined ? [] : [['Folder', item.workspace] as const]),
    ...(workspace === undefined ? [] : [['Workspace', workspace] as const]),
    ...(machine === undefined ? [] : [['Machine', machine] as const]),
    ...(item.requestedBy === undefined ? [] : [['Asked by', item.requestedBy] as const]),
  ]

  return (
    <section className="card request" data-kind={item.kind} aria-label={requestTitle(item)}>
      {from}
      <h2 className="request-title">{step === 'session' ? `Allow ${kind === 'command' ? 'commands' : humanToolName(item.toolName)} for the whole session?` : requestTitle(item)}</h2>
      {item.title !== DEFAULT_TITLE && item.kind === 'permission' && !item.detailsHidden ? <p className="hint">{item.title}</p> : null}
      {item.plan !== undefined ? <div className="request-plan"><Markdown text={item.plan.text} /></div> : null}
      {item.command !== undefined && !item.detailsHidden ? <pre className="request-code" aria-label="Command">{item.command}</pre> : null}
      {item.description !== '' && !item.detailsHidden ? <p className="request-about">{item.description}</p> : null}
      {facts.length === 0 || step === 'session' ? null : <dl className="facts">{facts.map(([k, v], i) => <div key={`${i}:${k}`}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
      <DecisionStatus decision={decision} />
      {decision?.phase === 'unknown' && onCheck !== undefined ? <button type="button" className="btn" onClick={onCheck}>Check again</button> : null}
      {!canRespond && disabledReason !== undefined ? <p className="hint">{disabledReason}</p> : null}

      {item.kind === 'question' ? <QuestionForm item={item} locked={locked} sending={sending} onAnswer={onAnswer} />
        : step === 'session' ? (
          <>
            <p className="hint">This task can keep using {humanToolName(item.toolName)} without asking again until the session ends. You can still stop it at any time.</p>
            <div className="actions" role="group" aria-label="Confirm for the whole session">
              <button type="button" className="btn" onClick={() => setStep('choose')}>Go back</button>
              <button type="button" className="btn btn-primary" disabled={locked} onClick={() => onDecide('session')}>{sendingAs('session', 'Allow for session')}</button>
            </div>
          </>
        ) : step === 'change' ? (
          <form onSubmit={e => { e.preventDefault(); if (note.trim() !== '' && !locked) onRevise(note) }}>
            <label className="field"><span>What should change?</span><textarea rows={3} value={note} disabled={sending} onChange={e => setNote(e.target.value)} /></label>
            <div className="actions">
              <button type="button" className="btn" disabled={sending} onClick={() => setStep('choose')}>Cancel</button>
              <button type="submit" className="btn btn-primary" disabled={locked || note.trim() === ''}>{sendingAs('deny', 'Send feedback')}</button>
            </div>
          </form>
        ) : (
          <>
            {blocked === undefined ? null : <p className="hint">{blocked}</p>}
            <div className="actions" role="group" aria-label="Decide">
              {kind === 'plan' && blocked === undefined
                ? <button type="button" className="btn" disabled={locked} onClick={() => setStep('change')}>Ask for changes</button>
                : <button type="button" className="btn" disabled={locked} onClick={() => onDecide('deny')}>{sendingAs('deny', 'Deny')}</button>}
              {blocked !== undefined ? null : <button type="button" className="btn btn-primary" disabled={locked} onClick={() => onDecide('once')}>{sendingAs('once', kind === 'plan' ? 'Start plan' : 'Allow once')}</button>}
              {blocked !== undefined || (kind !== 'plan' && !sessionAllowed && onOpenTask === undefined) ? null : <button type="button" className="icon-btn icon-btn-line" disabled={locked} aria-haspopup="dialog" aria-label="More choices" onClick={() => setMore(true)}><Glyph name="more" /></button>}
            </div>
          </>
        )}

      {onSnooze === undefined ? null : <button type="button" className="btn btn-quiet" disabled={held || sending} aria-haspopup="dialog" onClick={onSnooze}>Snooze</button>}

      {more ? (
        <Sheet title="More choices" onClose={() => setMore(false)}>
          {sessionAllowed ? (
            <button type="button" className="row" onClick={() => { setMore(false); setStep('session') }}>
              <span className="mark mark-dim"><Glyph name="shield" /></span>
              <span className="row-text"><span className="row-title">Allow for this session</span><span className="row-sub">You confirm this on the next screen</span></span>
              <Glyph name="chev" size={17} />
            </button>
          ) : null}
          {kind === 'plan' ? (
            <button type="button" className="row" disabled={locked} onClick={() => { setMore(false); onDecide('deny') }}>
              <span className="mark mark-dim"><Glyph name="cross" /></span>
              <span className="row-text"><span className="row-title">Decline the plan</span><span className="row-sub">Without sending a note</span></span>
            </button>
          ) : null}
          {onOpenTask === undefined ? null : (
            <button type="button" className="row" onClick={() => { setMore(false); onOpenTask() }}>
              <span className="mark mark-dim"><Glyph name="chat" /></span>
              <span className="row-text"><span className="row-title">Open the task</span><span className="row-sub">Read the conversation before deciding</span></span>
              <Glyph name="chev" size={17} />
            </button>
          )}
        </Sheet>
      ) : null}
    </section>
  )
}
