// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactElement } from 'react'
import { relativeTime } from '../../client/format.js'
import type { SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { withRecords } from '../../client/supervisorRecords.js'
import { endsTurn, stepPhrase, stepsFinished } from '../../client/supervisorSteps.js'
import { AgentOrb } from './AgentOrb.js'
import { XerxesLogoMark } from './BrandMark.js'
import { elapsedOf } from './duration.js'
import { Icon } from './Icon.js'
import { supervisorAction } from './supervisorAction.js'
import { Markdown } from './markdown.js'
import { XerxesStatusMark } from './XerxesSprites.js'

export type NoticeTone = 'info' | 'autopilot' | 'attention' | 'error'
export const VISIBLE_EVENTS = 3
const TONE_ICON = { info: 'info', autopilot: 'spark', attention: 'warning', error: 'error' } as const
const STEP_ICON = { running: 'spinner', done: 'check', error: 'error' } as const

export const noticeTone = (t: string): NoticeTone =>
  /^XERXES (stopped|failed)\b|\bcould not\b|^error\b/i.test(t) ? 'error' : /^Needs attention\b|^I need your input\b|\bneeds you\b|^Watch:/i.test(t) ? 'attention' : /^Autopilot\b|^XERXES did\b/i.test(t) ? 'autopilot' : 'info'

export interface EventLine {
  readonly id: string; readonly text: string; readonly at: string; readonly count: number; readonly tone: NoticeTone
  readonly record?: SupervisorConfirmation
}
export type ThreadItem = { readonly kind: 'message'; readonly message: SupervisorMessage } | { readonly kind: 'events'; readonly id: string; readonly lines: readonly EventLine[] }

export function threadItems(messages: readonly SupervisorMessage[], records: readonly SupervisorConfirmation[] = []): readonly ThreadItem[] {
  const items: ThreadItem[] = [], byId = new Map(records.map(r => [`card:${r.id}`, r]))
  let lines: EventLine[] | undefined
  for (const m of messages) {
    if (m.role !== 'system') { lines = undefined; items.push({ kind: 'message', message: m }); continue }
    if (!lines) { lines = []; items.push({ kind: 'events', id: m.id, lines }) }
    const prev = lines.at(-1), record = byId.get(m.id)
    // Distinct approvals can have the same abbreviated command. Keep their audit details separate.
    if (!record && prev && !prev.record && prev.text === m.text) {
      lines[lines.length - 1] = { ...prev, at: m.at, count: prev.count + 1 }
      continue
    }
    const tone = record ? record.state === 'failed' ? 'error' : record.auto ? 'autopilot' : 'info' : noticeTone(m.text)
    lines.push({ id: m.id, text: m.text, at: m.at, count: 1, tone, ...(record ? { record } : {}) })
  }
  return items
}

const eventClock = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' })
function EventRow({ line, now }: { readonly line: EventLine; readonly now: number }): ReactElement {
  const { record } = line, at = Date.parse(line.at)
  const time = Number.isFinite(at) && at > 0
    ? <time className="xevent__time" dateTime={line.at} title={new Date(at).toLocaleString()}>{Math.abs(now - at) < 86_400_000 ? eventClock.format(at) : relativeTime(line.at, now)}</time> : null
  if (!record) return (
    <li className="xevent" data-tone={line.tone}><Icon name={TONE_ICON[line.tone]} size={14} /><span className="xevent__text">{line.text}</span>{line.count > 1 && <span className="xevent__count" aria-label={`${line.count} times`}>×{line.count}</span>}{time}</li>
  )
  const action = supervisorAction(record)
  const icon = record.state === 'failed' ? 'error' : record.state === 'expired' ? 'clock' : record.state === 'cancelled' ? 'stop' : record.auto ? 'spark' : 'checkCircle'
  return (
    <li className="xevent" data-tone={line.tone}>
      <div className="xevent__record" data-state={record.state}>
        <div className="xevent__heading">
          <Icon name={icon} size={15} />
          <span className="xevent__label">{action.label} {action.status}</span>
          {time}
        </div>
        <div className="xevent__body">
          {record.targets.length > 0 && <span className="xevent__targets">{record.targets.join(' · ')}</span>}
          {action.run ? <pre><code>{action.detail}</code></pre> : <p>{action.detail}</p>}
          {action.shortened && <span>Shortened preview</span>}
          {record.message && <p className="xevent__reason">{record.message}</p>}
          {record.confirmedBy && <span>{record.auto ? 'On behalf of' : 'Approved by'} {record.confirmedBy}</span>}
        </div>
      </div>
    </li>
  )
}

function historyLabel(lines: readonly EventLine[]): string {
  const first = lines[0]?.record
  if (!first) return 'Action history'
  const action = supervisorAction(first)
  if (lines.length === 1) return `${action.label} ${action.status}`
  const same = lines.every(({ record }) => record && record.state === first.state && Boolean(record.auto) === Boolean(first.auto))
  if (!same) return `${lines.length} past actions`
  const kind = action.run && lines.every(({ record }) => record && supervisorAction(record).label === action.label)
    ? action.script ? 'scripts' : 'commands' : 'actions'
  return `${lines.length} ${kind} ${action.status}`
}

function Events({ lines, now }: { readonly lines: readonly EventLine[]; readonly now: number }): ReactElement {
  const history = lines.filter(l => l.record && l.record.state !== 'failed')
  const notices = lines.filter(l => !l.record || l.record.state === 'failed')
  return <>
    {history.length > 0 && <details className="xevents__history">
      <summary><Icon name="chevron" size={12} />{historyLabel(history)}</summary>
      <ul className="xevents__list">{history.map(line => <EventRow key={line.id} line={line} now={now} />)}</ul>
    </details>}
    {notices.length > 0 && <Notices lines={notices} now={now} />}
  </>
}

function Notices({ lines, now }: { readonly lines: readonly EventLine[]; readonly now: number }): ReactElement {
  const [expanded, setExpanded] = useState(false)
  const hidden = lines.length > VISIBLE_EVENTS + 1 && !lines.some(l => l.tone === 'error' || l.tone === 'attention') ? lines.length - VISIBLE_EVENTS : 0
  const row = (line: EventLine) => <EventRow key={line.id} line={line} now={now} />
  return <>
    {hidden > 0 && <details className="xevents__more" onToggle={e => setExpanded(e.currentTarget.open)}>
      <summary>{hidden} earlier events</summary>
      {expanded && <ul className="xevents__list">{lines.slice(0, hidden).map(row)}</ul>}
    </details>}
    <ul className="xevents__list">{lines.slice(hidden).map(row)}</ul>
  </>
}

function CopyReplyButton({ text }: { readonly text: string }): ReactElement {
  const [copied, setCopied] = useState(false), timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => () => { if (timerRef.current !== null) clearTimeout(timerRef.current) }, [])
  const onCopy = useCallback((): void => {
    const cb = typeof navigator === 'undefined' ? undefined : navigator.clipboard
    if (cb?.writeText) void cb.writeText(text).then(() => { setCopied(true); if (timerRef.current !== null) clearTimeout(timerRef.current); timerRef.current = setTimeout(() => setCopied(false), 1600) }).catch(() => undefined)
  }, [text])
  return <>
    <button type="button" className={`xmsg__copy${copied ? ' is-copied' : ''}`} aria-label={copied ? 'Copied reply' : 'Copy reply'} title={copied ? 'Copied' : 'Copy reply'} onClick={onCopy}><Icon name={copied ? 'check' : 'copy'} size={13} /></button>
    <span className="visually-hidden" role="status" aria-live="polite">{copied ? 'Reply copied.' : ''}</span>
  </>
}

function MessageRow({ message: m, now, pending = false, assistantLabel = 'XERXES' }: { readonly message: SupervisorMessage; readonly now: number; readonly pending?: boolean; readonly assistantLabel?: string }): ReactElement {
  const time = <time dateTime={m.at}>{pending ? 'just now' : relativeTime(m.at, now)}</time>
  return m.role === 'xerxes' ? (
    <li className="supervisor__message supervisor__message--xerxes">
      <div className="xmsg__head"><XerxesLogoMark size={18} className="xmsg__crest" decorative /><span className="xmsg__who">{assistantLabel}</span>{m.source === 'voice' && <span className="xmsg__tag">voice</span>}<span className="xmsg__time">{time}</span><CopyReplyButton text={m.text} /></div>
      <div className="msg msg--agent"><Markdown text={m.text} className="msg__text" /></div>
    </li>
  ) : (
    <li className={`supervisor__message supervisor__message--user${pending ? ' supervisor__message--pending' : ''}`} data-turn-anchor={m.id}>
      <div className="msg msg--user"><div className="msg__text">{m.text}</div></div>
      <p className="xmsg__meta">{pending ? 'You' : m.author ?? 'You'}{m.source === 'voice' ? ' · voice' : ''} · {time}</p>
    </li>
  )
}

export function StepList({ steps, collapseCompleted = false }: { readonly steps: readonly SupervisorStep[]; readonly collapseCompleted?: boolean }): ReactElement {
  const renderStep = (s: SupervisorStep): ReactElement => s.kind === 'say' ? <li key={s.id} className="xstep xstep--say">{s.text}</li>
    : <li key={s.id} className="xstep" data-state={s.state}>{s.state === 'running' ? <XerxesStatusMark state="working" size={14} live /> : <Icon name={STEP_ICON[s.state]} size={13} />}<span>{s.text}</span></li>
  if (!collapseCompleted) return <ol className="xsteps__list" aria-label="Steps">{steps.map(renderStep)}</ol>
  const entries: Array<{ kind: 'single'; step: SupervisorStep } | { kind: 'group'; steps: readonly SupervisorStep[] }> = []
  let buf: SupervisorStep[] = []
  const flush = (): void => { if (buf.length > 3) entries.push({ kind: 'group', steps: buf }); else for (const s of buf) entries.push({ kind: 'single', step: s }); buf = [] }
  for (const s of steps) { if (s.kind === 'tool' && s.state !== 'running') buf.push(s); else { flush(); entries.push({ kind: 'single', step: s }) } }
  flush()
  return (
    <ol className="xsteps__list" aria-label="Steps">{entries.map(e => {
      if (e.kind === 'single') return renderStep(e.step)
      const failed = e.steps.filter(s => s.state === 'error').length, names = [...new Set(e.steps.map(s => s.text))].slice(0, 3)
      const detail = names.length ? ` (${names.join(', ')}${e.steps.length > names.length ? ', …' : ''})` : ''
      return <li key={`group:${e.steps[0]!.id}`} className="xstep xstep--group"><details className="xsteps__group"><summary>Used {e.steps.length} tools{failed > 0 ? ` · ${failed} failed` : ''}{detail}</summary><ol className="xsteps__list">{e.steps.map(renderStep)}</ol></details></li>
    })}</ol>
  )
}

export const LiveSteps = ({ steps, seconds, idle = 'Thinking…' }: { readonly steps: readonly SupervisorStep[]; readonly seconds?: number; readonly idle?: string }): ReactElement => (
  <div className="xsteps is-live">
    <div className="streamstatus supervisor__thinking"><AgentOrb size={20} state="working" /><span className="streamstatus__phrase" role="status" aria-live="polite">{stepPhrase(steps) ?? idle}</span>{seconds !== undefined && <span className="streamstatus__clock">{elapsedOf(seconds)}</span>}</div>
    {steps.length > 0 && <StepList steps={steps} collapseCompleted />}
  </div>
)

function StepsSummary({ steps }: { readonly steps: readonly SupervisorStep[] }): ReactElement {
  const tools = steps.filter(s => s.kind === 'tool'), failed = tools.filter(s => s.state === 'error').length
  return <details className="xsteps"><summary>{!tools.length ? 'Thought through steps' : `Ran ${tools.length} step${tools.length === 1 ? '' : 's'}${failed > 0 ? ` · ${failed} failed` : ''}`}</summary><StepList steps={steps} /></details>
}

export interface ThreadMessagesProps {
  readonly messages: readonly SupervisorMessage[]; readonly pending?: { readonly text: string; readonly at: string }
  readonly now: number; readonly label: string; readonly assistantLabel?: string; readonly steps?: readonly SupervisorStep[]; readonly records?: readonly SupervisorConfirmation[]
}

export function ThreadMessages({ messages, pending, now, label, assistantLabel = 'XERXES', steps, records }: ThreadMessagesProps): ReactElement | null {
  const all = useMemo(() => withRecords(messages, records ?? []), [messages, records])
  const items = useMemo(() => threadItems(all, records), [all, records])
  if (!items.length && pending === undefined) return null
  const at = steps?.length && stepsFinished(steps, all) ? Date.parse(steps.at(-1)!.at) : NaN
  const finished = Number.isNaN(at) ? -1 : items.findIndex(i => i.kind === 'message' ? endsTurn(i.message) && Date.parse(i.message.at) >= at : i.lines.some(l => endsTurn({ role: 'system', text: l.text }) && Date.parse(l.at) >= at))
  return (
    <ol className="xthread" aria-label={label}>
      {items.map((item, idx) => (
        <Fragment key={item.kind === 'message' ? item.message.id : item.id}>
          {idx === finished && steps !== undefined && <li className="xsteps-item"><StepsSummary steps={steps} /></li>}
          {item.kind === 'message' ? <MessageRow message={item.message} now={now} assistantLabel={assistantLabel} /> : <li className="xevents"><Events lines={item.lines} now={now} /></li>}
        </Fragment>
      ))}
      {pending !== undefined && <MessageRow key="pending" message={{ id: 'pending', role: 'user', text: pending.text, at: pending.at, source: 'text' }} now={now} pending assistantLabel={assistantLabel} />}
    </ol>
  )
}
