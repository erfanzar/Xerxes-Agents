// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement } from 'react'
import { relativeTime } from '../../client/format.js'
import type { SupervisorAttachment, SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { withRecords } from '../../client/supervisorRecords.js'
import { stepPhrase, threadTimeline } from '../../client/supervisorSteps.js'
import { AgentOrb } from './AgentOrb.js'
import { XerxesLogoMark } from './BrandMark.js'
import { elapsedOf } from './duration.js'
import { Icon } from './Icon.js'
import { supervisorAction } from './supervisorAction.js'
import { Markdown } from './markdown.js'

export type NoticeTone = 'info' | 'autopilot' | 'attention' | 'error'
export const VISIBLE_EVENTS = 3
const TONE_ICON = { info: 'info', autopilot: 'spark', attention: 'warning', error: 'error' } as const
const STEP_ICON = { running: 'clock', done: 'check', error: 'error' } as const

export const noticeTone = (t: string): NoticeTone =>
  /^XERXES (stopped|failed)\b|\bcould not\b|^error\b/i.test(t) ? 'error' : /^Needs attention\b|^I need your input\b|\bneeds you\b|^Watch:/i.test(t) ? 'attention' : /^Autopilot\b|^XERXES did\b/i.test(t) ? 'autopilot' : 'info'

export interface EventLine {
  readonly id: string; readonly text: string; readonly at: string; readonly count: number; readonly tone: NoticeTone
  readonly record?: SupervisorConfirmation
  readonly step?: SupervisorStep
}
export type ThreadItem = { readonly kind: 'message'; readonly message: SupervisorMessage } | { readonly kind: 'events'; readonly id: string; readonly lines: readonly EventLine[] }

export function threadItems(messages: readonly SupervisorMessage[], records: readonly SupervisorConfirmation[] = [], steps: readonly SupervisorStep[] = []): readonly ThreadItem[] {
  const items: ThreadItem[] = [], byId = new Map(records.map(r => [`card:${r.id}`, r]))
  let lines: EventLine[] | undefined
  const timeline = threadTimeline(messages, steps)
  for (const m of timeline) {
    if ('kind' in m) {
      // The footer is already showing this update. Once another event arrives
      // it belongs in history at its original start time.
      if (m === timeline.at(-1) && (m.kind === 'say' || (m.state === 'running' && (!lines || !isHistory(lines.at(-1)!))))) continue
      const id = `step:${m.id}`
      if (!lines) { lines = []; items.push({ kind: 'events', id, lines }) }
      lines.push({ id, text: m.text, at: m.at, count: 1, tone: 'info', step: m })
      continue
    }
    if (m.role !== 'system') { lines = undefined; items.push({ kind: 'message', message: m }); continue }
    if (!lines) { lines = []; items.push({ kind: 'events', id: m.id, lines }) }
    const prev = lines.at(-1), record = byId.get(m.id)
    // Distinct approvals can have the same abbreviated command. Keep their audit details separate.
    if (!record && prev && !prev.record && !prev.step && prev.text === m.text) {
      lines[lines.length - 1] = { ...prev, at: m.at, count: prev.count + 1 }
      continue
    }
    const tone = record ? record.state === 'failed' ? 'error' : record.auto ? 'autopilot' : 'info' : noticeTone(m.text)
    lines.push({ id: m.id, text: m.text, at: m.at, count: 1, tone, ...(record ? { record } : {}) })
  }
  return items
}

const eventClock = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' })
function blockedReason(text: string): string | undefined {
  const reason = text.match(/Workspace (?:script|command) blocked: ([^;]+)/i)?.[1]
  if (reason === 'package publishing is blocked') return 'Package publishing requires separate approval'
  return reason && reason[0]!.toUpperCase() + reason.slice(1)
}

function issueFor(line: EventLine): { title: string; reason: string } | undefined {
  const { record, text } = line
  if (record?.state === 'failed') {
    const { label } = supervisorAction(record)
    if (text.startsWith('Outcome unknown:')) return { title: `${label} outcome unknown`, reason: 'Check the result before retrying' }
    const reason = record.message && blockedReason(record.message)
    if (reason) return { title: `${label} blocked`, reason }
    return { title: `${label} failed`, reason: record.message || record.targets.join(' · ') }
  }
  if (/^XERXES stopped: it could not reach its model/.test(text)) {
    return /timed out|did not answer within/.test(text)
      ? { title: 'Model timed out', reason: 'Send your message again or choose another model' }
      : { title: 'Model unavailable', reason: 'Check the connection or choose another model' }
  }
  if (text.startsWith('XERXES stopped: ')) return { title: 'Superagent stopped', reason: text.slice('XERXES stopped: '.length) }
  // Old receipts can outlive the corresponding record in a bounded thread snapshot.
  const receipt = text.match(/^(?:Autopilot needs you: this was not done|Not done): Run workspace (script|command):/)
  if (receipt) {
    const reason = blockedReason(text), label = receipt[1] === 'script' ? 'Script' : 'Command'
    return { title: `${label} ${reason ? 'blocked' : 'failed'}`, reason: reason ?? 'Open for details' }
  }
  if (/^(?:Autopilot needs you: the outcome is unknown|Outcome unknown):/.test(text)) return { title: 'Outcome unknown', reason: 'Check the result before retrying' }
  return undefined
}

function RecordBody({ record }: { readonly record: SupervisorConfirmation }): ReactElement {
  const action = supervisorAction(record)
  return <div className="xevent__body">
    {record.targets.length > 0 && <span className="xevent__targets">{record.targets.join(' · ')}</span>}
    {action.run ? <pre><code>{action.detail}</code></pre> : <p>{action.detail}</p>}
    {action.shortened && <span>Shortened preview</span>}
    {record.message && <p className="xevent__reason">{record.message}</p>}
    {record.confirmedBy && <span>{record.auto ? 'Autopilot for' : 'Approved by'} {record.confirmedBy === 'You' ? 'you' : record.confirmedBy}</span>}
  </div>
}

function EventTime({ iso, now }: { readonly iso: string; readonly now: number }): ReactElement | null {
  const at = Date.parse(iso)
  return Number.isFinite(at) && at > 0
    ? <time className="xevent__time" dateTime={iso} title={new Date(at).toLocaleString()}>{Math.abs(now - at) < 86_400_000 ? eventClock.format(at) : relativeTime(iso, now)}</time> : null
}

/** `titled` is false when the fold above already names this one action. */
function EventRow({ line, now, titled = true }: { readonly line: EventLine; readonly now: number; readonly titled?: boolean }): ReactElement {
  const { record, step } = line
  if (step) return step.kind === 'say'
    ? <li className="xstep xstep--say">{step.text}</li>
    : <li className="xstep" data-state={step.state}><Icon name={STEP_ICON[step.state]} size={13} /><span>{step.state === 'done' ? step.text.replace(/^Running /, 'Ran ') : step.text}</span></li>
  const time = <EventTime iso={line.at} now={now} />
  const issue = issueFor(line)
  if (issue) return (
    <li className="xevent" data-tone="error">
      <details className="xevent__issue">
        <summary>
          <Icon name="error" size={15} />
          <span className="xevent__issue-copy"><span className="xevent__label">{issue.title}</span>
            {issue.reason && <span className="xevent__hint">{issue.reason}</span>}
          </span>
          {line.count > 1 && <span className="xevent__count" aria-label={`${line.count} times`}>×{line.count}</span>}
          {time}<Icon name="chevron" size={12} />
        </summary>
        {record ? <RecordBody record={record} /> : <div className="xevent__body"><p>{line.text}</p></div>}
      </details>
    </li>
  )
  if (!record) return (
    <li className="xevent" data-tone={line.tone}><Icon name={TONE_ICON[line.tone]} size={14} /><span className="xevent__text">{line.text}</span>{line.count > 1 && <span className="xevent__count" aria-label={`${line.count} times`}>×{line.count}</span>}{time}</li>
  )
  const action = supervisorAction(record)
  const icon = record.state === 'expired' || record.state === 'confirming' ? 'clock' : record.state === 'cancelled' ? 'stop' : record.auto ? 'spark' : 'checkCircle'
  return (
    <li className="xevent" data-tone={line.tone}>
      <div className="xevent__record" data-state={record.state}>
        {titled && <div className="xevent__heading">
          <Icon name={icon} size={15} />
          <span className="xevent__label">{action.label} {action.status}</span>
          {time}
        </div>}
        <RecordBody record={record} />
      </div>
    </li>
  )
}

function historyLabel(lines: readonly EventLine[]): string {
  const tools = lines.filter(l => l.step?.kind === 'tool')
  if (tools.length) {
    const failed = tools.filter(l => l.step?.state === 'error').length
    return `${tools.length} step${tools.length === 1 ? '' : 's'}${failed ? ` · ${failed} failed` : ''}`
  }
  const first = lines[0]?.record
  if (!first) return lines.some(l => l.step) ? 'Progress notes' : 'Autopilot activity'
  const action = supervisorAction(first)
  if (lines.length === 1) return `${action.label} ${action.status}`
  const same = lines.every(({ record }) => record && record.state === first.state && Boolean(record.auto) === Boolean(first.auto))
  if (!same) return 'Activity details'
  const kind = action.run && lines.every(({ record }) => record && supervisorAction(record).label === action.label)
    ? action.script ? 'scripts' : 'commands' : 'actions'
  return `${lines.length} ${kind} ${action.status}`
}

function isHistory(line: EventLine): boolean {
  if (line.record) return line.record.state !== 'failed'
  return !!line.step || /^(?:Autopilot did: |Done: Run workspace (?:command|script): )/.test(line.text)
}

function Events({ lines, now }: { readonly lines: readonly EventLine[]; readonly now: number }): ReactElement {
  // Fold only adjacent history. Partitioning the entire block by severity would move
  // a later successful action above an earlier failure.
  const groups: EventLine[][] = []
  for (const line of lines) {
    const last = groups.at(-1)
    if (last && isHistory(last[0]!) === isHistory(line)) last.push(line)
    else groups.push([line])
  }
  return <>{groups.map(group => {
    const first = group[0]!
    if (!isHistory(first)) return <Notices key={first.id} lines={group} now={now} />
    const note = group.findLast(l => l.step?.kind === 'say')?.text
    const failed = group.some(l => l.step?.state === 'error' || l.record?.state === 'failed')
    const single = group.length === 1 && first.record !== undefined
    return <details key={first.id} className="xevents__history" data-failed={failed || undefined}>
      <summary><Icon name="chevron" size={12} />{historyLabel(group)}{note && <span className="xevents__preview">{note}</span>}{single && <EventTime iso={first.at} now={now} />}</summary>
      <ul className="xevents__list">{group.map(line => <EventRow key={line.id} line={line} now={now} titled={!single} />)}</ul>
    </details>
  })}</>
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

function SentAttachment({ file }: { file: SupervisorAttachment }): ReactElement {
  const [src, setSrc] = useState('')
  useEffect(() => {
    if (file.kind !== 'image') return
    let active = true
    void window.xerxes?.superagentCall?.('superagent.preview', { id: file.id }).then(({ preview }) => {
      if (active && typeof preview === 'string' && preview.startsWith('data:image/jpeg;base64,')) setSrc(preview)
    }).catch(() => { /* Keep the filename when the cache is unavailable. */ })
    return () => { active = false }
  }, [file.kind, file.id])
  return src ? <img src={src} alt={file.name} title={file.name} onError={() => setSrc('')} />
    : <span className="supervisor__file" title={file.name}><Icon name="file" size={16} /><span>{file.name}</span></span>
}

function MessageRow({ message: m, now, pending = false, assistantLabel = 'Superagent' }: { readonly message: SupervisorMessage; readonly now: number; readonly pending?: boolean; readonly assistantLabel?: string }): ReactElement {
  const time = <time dateTime={m.at}>{pending ? 'just now' : relativeTime(m.at, now)}</time>
  return m.role === 'xerxes' ? (
    <li className="supervisor__message supervisor__message--xerxes">
      <div className="xmsg__head"><XerxesLogoMark size={18} className="xmsg__crest" decorative /><span className="xmsg__who">{assistantLabel}</span>{m.source === 'voice' && <span className="xmsg__tag">voice</span>}<span className="xmsg__time">{time}</span><CopyReplyButton text={m.text} /></div>
      <div className="msg msg--agent"><Markdown text={m.text} className="msg__text" /></div>
    </li>
  ) : (
    <li className={`supervisor__message supervisor__message--user${pending ? ' supervisor__message--pending' : ''}`} data-turn-anchor={m.id}>
      {!!m.attachments?.length && <div className="msg__images">{m.attachments.map(file => <SentAttachment key={file.id} file={file} />)}</div>}
      <div className="msg msg--user"><div className="msg__text">{m.text}</div></div>
      <p className="xmsg__meta">{pending ? 'You' : m.author ?? 'You'}{m.source === 'voice' ? ' · voice' : ''} · {time}</p>
    </li>
  )
}

/** Only the current status belongs at the bottom. History lives in the thread. */
export function LiveSteps({ steps, seconds, idle = 'Thinking…', after }: {
  readonly steps: readonly SupervisorStep[]; readonly seconds?: number; readonly idle?: string; readonly after?: string
}): ReactElement {
  return <div className="xsteps is-live">
    <div className="streamstatus supervisor__thinking">
      <AgentOrb size={20} state="working" />
      <span className="streamstatus__phrase" role="status" aria-live="polite">{stepPhrase(steps, after) ?? idle}</span>
      {seconds !== undefined && <span className="streamstatus__clock">{elapsedOf(seconds)}</span>}
    </div>
  </div>
}

export interface ThreadMessagesProps {
  readonly messages: readonly SupervisorMessage[]; readonly pending?: { readonly text: string; readonly at: string }
  readonly now: number; readonly label: string; readonly assistantLabel?: string; readonly steps?: readonly SupervisorStep[]; readonly records?: readonly SupervisorConfirmation[]
}

export function ThreadMessages({ messages, pending, now, label, assistantLabel = 'Superagent', steps, records }: ThreadMessagesProps): ReactElement | null {
  const all = useMemo(() => withRecords(messages, records ?? []), [messages, records])
  const items = useMemo(() => threadItems(all, records, steps), [all, records, steps])
  if (!items.length && pending === undefined) return null
  return (
    <ol className="xthread" aria-label={label}>
      {items.map(item => item.kind === 'message'
        ? <MessageRow key={item.message.id} message={item.message} now={now} assistantLabel={assistantLabel} />
        : <li key={item.id} className="xevents"><Events lines={item.lines} now={now} /></li>)}
      {pending !== undefined && <MessageRow key="pending" message={{ id: 'pending', role: 'user', text: pending.text, at: pending.at, source: 'text' }} now={now} pending assistantLabel={assistantLabel} />}
    </ol>
  )
}
