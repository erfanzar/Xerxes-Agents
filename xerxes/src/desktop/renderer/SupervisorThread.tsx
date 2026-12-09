// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Fragment, useCallback, useEffect, useRef, useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import type { SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { withRecords } from '../../client/supervisorRecords.js'
import { endsTurn, stepPhrase, stepsFinished } from '../../client/supervisorSteps.js'
import { AgentOrb } from './AgentOrb.js'
import { XerxesLogoMark } from './BrandMark.js'
import { elapsedOf } from './duration.js'
import { Icon } from './Icon.js'
import { Markdown } from './markdown.js'
import { XerxesStatusMark } from './XerxesSprites.js'

/**
 * The XERXES conversation, shared by Chat and Activity. People and XERXES get
 * full messages; the Hub's notices ("Autopilot: woke for…", "Needs attention…",
 * "XERXES stopped…") are quiet one-line events. Consecutive identical notices
 * merge into one line with a count, a long run of notices folds its older lines
 * away, and a failure is the only notice drawn as an error.
 */

export type NoticeTone = 'info' | 'autopilot' | 'attention' | 'error'

export function noticeTone(text: string): NoticeTone {
  if (/^XERXES (stopped|failed)\b|\bcould not\b|^error\b/i.test(text)) return 'error'
  if (/^Needs attention\b|\bneeds you\b|^Watch:/i.test(text)) return 'attention'
  if (/^Autopilot\b|^XERXES did\b/i.test(text)) return 'autopilot'
  return 'info'
}

export interface EventLine {
  readonly id: string
  readonly text: string
  /** The latest occurrence. */
  readonly at: string
  readonly count: number
  readonly tone: NoticeTone
}

export type ThreadItem =
  | { readonly kind: 'message'; readonly message: SupervisorMessage }
  | { readonly kind: 'events'; readonly id: string; readonly lines: readonly EventLine[] }

/** Messages in order; each run of notices becomes one events item, identical neighbours merged. */
export function threadItems(messages: readonly SupervisorMessage[]): readonly ThreadItem[] {
  const items: ThreadItem[] = []
  for (const message of messages) {
    if (message.role !== 'system') {
      items.push({ kind: 'message', message })
      continue
    }
    const last = items.at(-1)
    const line: EventLine = { id: message.id, text: message.text, at: message.at, count: 1, tone: noticeTone(message.text) }
    if (last?.kind !== 'events') {
      items.push({ kind: 'events', id: message.id, lines: [line] })
      continue
    }
    const previous = last.lines.at(-1)
    const lines = previous !== undefined && previous.text === message.text
      ? [...last.lines.slice(0, -1), { ...previous, at: message.at, count: previous.count + 1 }]
      : [...last.lines, line]
    items[items.length - 1] = { kind: 'events', id: last.id, lines }
  }
  return items
}

/** Lines shown from a run of notices; older ones fold behind "N earlier events". */
export const VISIBLE_EVENTS = 3

const TONE_ICON = { info: 'info', autopilot: 'spark', attention: 'warning', error: 'error' } as const

function EventRow({ line, now }: { readonly line: EventLine; readonly now: number }): ReactElement {
  return (
    <li className="xevent" data-tone={line.tone}>
      <Icon name={TONE_ICON[line.tone]} size={13} />
      <span className="xevent__text">{line.text}</span>
      {line.count > 1 ? <span className="xevent__count" aria-label={`${line.count} times`}>×{line.count}</span> : null}
      <time className="xevent__time" dateTime={line.at}>{relativeTime(line.at, now)}</time>
    </li>
  )
}

function Events({ lines, now }: { readonly lines: readonly EventLine[]; readonly now: number }): ReactElement {
  // Folding one line saves nothing: only fold when at least two would hide.
  const fold = lines.length > VISIBLE_EVENTS + 1
  const hidden = fold ? lines.slice(0, lines.length - VISIBLE_EVENTS) : []
  const shown = fold ? lines.slice(-VISIBLE_EVENTS) : lines
  return (
    <>
      {hidden.length === 0 ? null : (
        <details className="xevents__more">
          <summary>{hidden.length} earlier event{hidden.length === 1 ? '' : 's'}</summary>
          <ul className="xevents__list">{hidden.map(line => <EventRow key={line.id} line={line} now={now} />)}</ul>
        </details>
      )}
      <ul className="xevents__list">{shown.map(line => <EventRow key={line.id} line={line} now={now} />)}</ul>
    </>
  )
}

function CopyReplyButton({ text }: { readonly text: string }): ReactElement {
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => () => { if (timerRef.current !== null) clearTimeout(timerRef.current) }, [])
  const onCopy = useCallback((): void => {
    const clipboard = typeof navigator === 'undefined' ? undefined : navigator.clipboard
    if (!clipboard?.writeText) return
    void clipboard.writeText(text).then(() => {
      setCopied(true)
      if (timerRef.current !== null) clearTimeout(timerRef.current)
      timerRef.current = setTimeout(() => setCopied(false), 1600)
    }).catch(() => undefined)
  }, [text])
  return (
    <>
      <button
        type="button"
        className={`xmsg__copy${copied ? ' is-copied' : ''}`}
        aria-label={copied ? 'Copied reply' : 'Copy reply'}
        title={copied ? 'Copied' : 'Copy reply'}
        onClick={onCopy}
      >
        <Icon name={copied ? 'check' : 'copy'} size={13} />
      </button>
      <span className="visually-hidden" role="status" aria-live="polite">{copied ? 'Reply copied.' : ''}</span>
    </>
  )
}

function MessageRow({ message, now, pending = false, assistantLabel = 'XERXES' }: { readonly message: SupervisorMessage; readonly now: number; readonly pending?: boolean; readonly assistantLabel?: string }): ReactElement {
  const time = <time dateTime={message.at}>{pending ? 'just now' : relativeTime(message.at, now)}</time>
  const voice = message.source === 'voice' ? ' · voice' : ''
  if (message.role === 'xerxes') {
    return (
      <li className="supervisor__message supervisor__message--xerxes">
        <div className="xmsg__head">
          <XerxesLogoMark size={18} className="xmsg__crest" decorative />
          <span className="xmsg__who">{assistantLabel}</span>
          {message.source === 'voice' ? <span className="xmsg__tag">voice</span> : null}
          <span className="xmsg__time">{time}</span>
          <CopyReplyButton text={message.text} />
        </div>
        <div className="msg msg--agent"><Markdown text={message.text} className="msg__text" /></div>
      </li>
    )
  }
  return (
    <li className={`supervisor__message supervisor__message--user${pending ? ' supervisor__message--pending' : ''}`}>
      <div className="msg msg--user"><div className="msg__text">{message.text}</div></div>
      <p className="xmsg__meta">{pending ? 'You' : message.author ?? 'You'}{voice} · {time}</p>
    </li>
  )
}

// ── live steps ────────────────────────────────────────────────────────

const STEP_ICON = { running: 'spinner', done: 'check', error: 'error' } as const

export function StepList({ steps, collapseCompleted = false }: { readonly steps: readonly SupervisorStep[]; readonly collapseCompleted?: boolean }): ReactElement {
  const renderStep = (step: SupervisorStep): ReactElement => step.kind === 'say'
    ? <li key={step.id} className="xstep xstep--say">{step.text}</li>
    : (
      <li key={step.id} className="xstep" data-state={step.state}>
        {step.state === 'running'
          ? <XerxesStatusMark state="working" size={14} live />
          : <Icon name={STEP_ICON[step.state]} size={13} />}
        <span>{step.text}</span>
      </li>
    )

  if (!collapseCompleted) {
    return <ol className="xsteps__list" aria-label="Steps">{steps.map(renderStep)}</ol>
  }

  // Group runs of >3 settled tool steps into a quiet collapsible disclosure so
  // multi-step research turns never spam vertical lines while live.
  const entries: Array<{ readonly kind: 'single'; readonly step: SupervisorStep } | { readonly kind: 'group'; readonly steps: readonly SupervisorStep[] }> = []
  let buffer: SupervisorStep[] = []
  const flush = (): void => {
    if (buffer.length > 3) entries.push({ kind: 'group', steps: buffer })
    else for (const s of buffer) entries.push({ kind: 'single', step: s })
    buffer = []
  }
  for (const step of steps) {
    if (step.kind === 'tool' && step.state !== 'running') {
      buffer.push(step)
    } else {
      flush()
      entries.push({ kind: 'single', step })
    }
  }
  flush()

  return (
    <ol className="xsteps__list" aria-label="Steps">
      {entries.map(entry => {
        if (entry.kind === 'single') return renderStep(entry.step)
        const failed = entry.steps.filter(s => s.state === 'error').length
        const names = [...new Set(entry.steps.map(s => s.text))].slice(0, 3)
        const detail = names.length ? ` (${names.join(', ')}${entry.steps.length > names.length ? ', …' : ''})` : ''
        return (
          <li key={`group:${entry.steps[0]!.id}`} className="xstep xstep--group">
            <details className="xsteps__group">
              <summary>Used {entry.steps.length} tools{failed > 0 ? ` · ${failed} failed` : ''}{detail}</summary>
              <ol className="xsteps__list">{entry.steps.map(renderStep)}</ol>
            </details>
          </li>
        )
      })}
    </ol>
  )
}

/** What XERXES is doing right now: a status line with a clock, then every step so far. */
export function LiveSteps({ steps, seconds, idle = 'Thinking…' }: {
  readonly steps: readonly SupervisorStep[]
  readonly seconds?: number
  /** The status line before the first step arrives. */
  readonly idle?: string
}): ReactElement {
  return (
    <div className="xsteps is-live">
      <div className="streamstatus supervisor__thinking">
        <AgentOrb size={20} state="working" />
        <span className="streamstatus__phrase" role="status" aria-live="polite">{stepPhrase(steps) ?? idle}</span>
        {seconds === undefined ? null : <span className="streamstatus__clock">{elapsedOf(seconds)}</span>}
      </div>
      {steps.length === 0 ? null : <StepList steps={steps} collapseCompleted />}
    </div>
  )
}

function StepsSummary({ steps }: { readonly steps: readonly SupervisorStep[] }): ReactElement {
  const tools = steps.filter(step => step.kind === 'tool')
  const failed = tools.filter(step => step.state === 'error').length
  const label = tools.length === 0 ? 'Thought through steps' : `Ran ${tools.length} step${tools.length === 1 ? '' : 's'}${failed > 0 ? ` · ${failed} failed` : ''}`
  return (
    <details className="xsteps">
      <summary>{label}</summary>
      <StepList steps={steps} />
    </details>
  )
}

/** Index of the item that finished the latest turn's steps, or -1 while they still run. */
function finishIndex(items: readonly ThreadItem[], steps: readonly SupervisorStep[], messages: readonly SupervisorMessage[]): number {
  if (steps.length === 0 || !stepsFinished(steps, messages)) return -1
  const at = Date.parse(steps.at(-1)!.at)
  return items.findIndex(item => item.kind === 'message'
    ? endsTurn(item.message) && Date.parse(item.message.at) >= at
    : item.lines.some(line => endsTurn({ role: 'system', text: line.text }) && Date.parse(line.at) >= at))
}

export interface ThreadMessagesProps {
  readonly messages: readonly SupervisorMessage[]
  /** What you just sent, shown until the Hub returns it. */
  readonly pending?: { readonly text: string; readonly at: string }
  readonly now: number
  readonly label: string
  /** Display name for assistant replies (defaults to 'XERXES'). */
  readonly assistantLabel?: string
  /** The latest turn's steps: folded above the reply that finished them. */
  readonly steps?: readonly SupervisorStep[]
  /** Settled action cards: shown as event lines at the time they were made. */
  readonly records?: readonly SupervisorConfirmation[]
}

export function ThreadMessages({ messages, pending, now, label, assistantLabel = 'XERXES', steps, records }: ThreadMessagesProps): ReactElement | null {
  const all = withRecords(messages, records ?? [])
  const items = threadItems(all)
  if (items.length === 0 && pending === undefined) return null
  const finished = steps === undefined ? -1 : finishIndex(items, steps, all)
  return (
    <ol className="xthread" aria-label={label}>
      {items.map((item, index) => (
        <Fragment key={item.kind === 'message' ? item.message.id : item.id}>
          {index === finished && steps !== undefined ? <li className="xsteps-item"><StepsSummary steps={steps} /></li> : null}
          {item.kind === 'message'
            ? <MessageRow message={item.message} now={now} assistantLabel={assistantLabel} />
            : <li className="xevents"><Events lines={item.lines} now={now} /></li>}
        </Fragment>
      ))}
      {pending === undefined ? null : (
        <MessageRow key="pending" message={{ id: 'pending', role: 'user', text: pending.text, at: pending.at, source: 'text' }} now={now} pending assistantLabel={assistantLabel} />
      )}
    </ol>
  )
}
