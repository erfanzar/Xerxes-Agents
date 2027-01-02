// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement, type ReactNode } from 'react'
import { relativeTime } from '../../client/format.js'
import { SNOOZE_CHOICES, type NeedChange, type NeedItem, type NeedsView } from '../../client/needs.js'
import { AgentOrb } from './AgentOrb.js'
import { cronInEnglish } from './desktopRpc.js'
import type { DesktopDotEntry, DesktopInboxEntry, DesktopJobEntry, DesktopScheduleEntry } from './localSuperagentClient.js'
import { Lane, LedgerRow, RowContent, upcoming, type RowText } from './SuperagentLedger.js'
import { inboxGroup, inboxSource, jobGroup, workspaceOf } from './SuperagentPanels.js'
import { T3Icon, type T3IconName } from './T3Icons.js'

export type HomePane = 'chat' | 'agents' | 'inbox' | 'watches' | 'jobs'
export interface HomeRow extends RowText { readonly id: string; readonly pane: HomePane; readonly item: string; readonly need?: NeedItem }
export interface HomeData {
  readonly inbox: readonly DesktopInboxEntry[]; readonly jobs: readonly DesktopJobEntry[]
  readonly dots: readonly DesktopDotEntry[]; readonly schedules: readonly DesktopScheduleEntry[]
}
export interface Overview { readonly needs: readonly HomeRow[]; readonly running: readonly HomeRow[]; readonly fresh: readonly HomeRow[]; readonly next: readonly HomeRow[] }

const DAY = 86_400_000, LANE_ROWS = 4
// A failed job has no "seen" state, so an old one must not ask for attention forever.
const FAILED_JOB_FRESH = 3 * DAY

const needRow = (n: NeedItem, now: number): HomeRow => ({
  id: `need:${n.id}`, title: n.title, time: relativeTime(n.since, now), tone: n.kind === 'failed' ? 'failed' : 'needs', need: n,
  ...(n.detail === undefined ? {} : { detail: n.detail }),
  ...(n.inboxId ? { pane: 'inbox', item: n.inboxId } : n.jobId ? { pane: 'jobs', item: n.jobId } : n.scheduleId ? { pane: 'watches', item: n.scheduleId } : { pane: 'chat', item: n.cardId ?? '' }),
})

/** `listed` is the runtime's own list. Without it, as with an older runtime, the lane is worked out from the inbox and jobs. */
export function superagentOverview({ inbox, jobs, dots, schedules }: HomeData, now: number, listed?: readonly NeedItem[]): Overview {
  const fromInbox = (i: DesktopInboxEntry, tone: HomeRow['tone']): HomeRow =>
    ({ id: `inbox:${i.id}`, title: i.title, detail: inboxSource(i), time: relativeTime(i.createdAt, now), tone, pane: 'inbox', item: i.id })
  const fromJob = (j: DesktopJobEntry, tone: HomeRow['tone'], detail: string): HomeRow =>
    ({ id: `job:${j.id}`, title: j.title, detail, time: j.updatedAt ? relativeTime(j.updatedAt, now) : '', tone, pane: 'jobs', item: j.id })
  const stuck = (j: DesktopJobEntry): boolean => j.status === 'escalated'
    || (j.status === 'failed' && j.updatedAt !== undefined && now - Date.parse(j.updatedAt) < FAILED_JOB_FRESH)
  const planned = [
    ...dots.flatMap(d => d.status === 'active' && d.nextWakeAt ? [{ at: Date.parse(d.nextWakeAt), row: { id: `dot:${d.id}`, item: d.id, title: d.name, detail: d.cadenceCron ? cronInEnglish(d.cadenceCron) : '', pane: 'agents' as const } }] : []),
    ...schedules.flatMap(s => s.enabled && s.nextRunAt ? [{ at: Date.parse(s.nextRunAt), row: { id: `schedule:${s.id}`, item: s.id, title: s.prompt || 'Scheduled check', detail: cronInEnglish(s.cron), pane: 'watches' as const } }] : []),
  ].filter(p => p.at > now - 60_000).sort((a, b) => a.at - b.at)
  return {
    needs: listed ? listed.map(n => needRow(n, now)) : [
      ...inbox.filter(i => inboxGroup(i) === 'Needs review').map(i => fromInbox(i, i.kind === 'error' ? 'failed' : 'needs')),
      ...jobs.filter(stuck).map(j => fromJob(j, j.status === 'failed' ? 'failed' : 'needs', j.status === 'failed' ? 'Job failed' : 'Job needs a decision')),
    ],
    running: jobs.filter(j => jobGroup(j) === 'Active')
      .map(j => fromJob(j, j.blockedBy?.length ? 'next' : 'working', j.blockedBy?.length ? 'Waiting on another job' : workspaceOf(j.workspaceLabel))),
    fresh: inbox.filter(i => inboxGroup(i) === 'New updates').map(i => fromInbox(i, 'new')),
    next: planned.map(({ at, row }) => ({ ...row, time: upcoming(at, now), tone: 'next' })),
  }
}

const count = (n: number, one: string, many = one + 's'): string => `${n} ${n === 1 ? one : many}`

/** The headline is an answer, so it never says "nothing" while something is unread or failed to load. */
export function homeHeadline(o: Overview, { approvals, working, loading, failed }: { approvals: number; working: boolean; loading: boolean; failed: boolean }): { title: string; note: string } {
  const needs = o.needs.length + approvals
  const note = [
    working ? 'Superagent is working' : '',
    o.running.length ? `${count(o.running.length, 'job')} running` : '',
    o.fresh.length ? `${count(o.fresh.length, 'new report')}` : '',
  ].filter(Boolean).join(', ')
  return {
    title: needs ? `${count(needs, 'thing')} ${needs === 1 ? 'needs' : 'need'} you` : loading ? 'Checking your work…' : failed ? 'Some of your work could not be checked' : 'Nothing needs you',
    note: note || (loading || failed ? '' : 'Ask a question or hand over some work below'),
  }
}

const STARTS: readonly { pane: HomePane; icon: T3IconName; title: string; detail: string }[] = [
  { pane: 'jobs', icon: 'workflow', title: 'Hand over a job', detail: 'It runs the work, checks the result and shows you the evidence' },
  { pane: 'agents', icon: 'bot', title: 'Set up a Satrap', detail: 'An agent that repeats a task and reports what changed' },
  { pane: 'watches', icon: 'globe', title: 'Watch a source', detail: 'Follow a repository or web page and hear about changes' },
]

export interface NeedActions {
  readonly onChangeNeed?: (need: NeedItem, change: NeedChange) => void
  /** Undefined for a task that this window cannot open. */
  readonly openTaskOf?: (need: NeedItem) => (() => void) | undefined
  readonly onOpenSatrap?: (dotId: string) => void
}

/** One thing that needs the owner, opened in place. */
export function NeedRow({ row, need, busy, open = false, onOpen, onChangeNeed, openTaskOf, onOpenSatrap }: NeedActions & {
  readonly row: HomeRow; readonly need: NeedItem; readonly busy: boolean; readonly open?: boolean; readonly onOpen: (pane: HomePane, item?: string | null) => void
}): ReactElement {
  const { title, detail, time, tone } = row, { dotId } = need, isCard = need.cardId !== undefined
  const openTask = !isCard && need.taskId !== undefined ? openTaskOf?.(need) : undefined
  const go: readonly [string, () => void] | undefined = openTask ? ['Open task', openTask]
    : isCard ? dotId !== undefined && onOpenSatrap ? ['Open Satrap', () => onOpenSatrap(dotId)] : ['Open chat', () => onOpen('chat')]
      : row.pane !== 'chat' ? [row.pane === 'inbox' ? 'Read report' : row.pane === 'jobs' ? 'Open job' : 'Open schedule', () => onOpen(row.pane, row.item)] : undefined
  return (
    <LedgerRow title={title} tone={tone} open={open} {...(detail === undefined ? {} : { detail })} {...(time === undefined ? {} : { time })}>
      {need.kind === 'expired' && <p>Expired before you answered. Nothing ran.</p>}
      {detail !== undefined && <p>{detail}</p>}
      {need.recommended !== undefined && <p>Recommended answer: {need.recommended}</p>}
      {need.taskId !== undefined && !isCard && !openTask && <p>This window cannot open the task. Open its project to respond.</p>}
      <div className="xrow__actions">
        {need.canAskAgain && onChangeNeed && <button type="button" className="btn" disabled={busy} onClick={() => onChangeNeed(need, { id: need.id, action: 'ask_again' })}>Ask again</button>}
        {go && <button type="button" className="btn" onClick={go[1]}>{go[0]}</button>}
        {onChangeNeed && SNOOZE_CHOICES.map(c => <button key={c.minutes} type="button" className="btn" disabled={busy} onClick={() => onChangeNeed(need, { id: need.id, action: 'snooze', minutes: c.minutes })}>{c.label}</button>)}
        {need.canDismiss && onChangeNeed && <button type="button" className="btn" disabled={busy} onClick={() => onChangeNeed(need, { id: need.id, action: 'dismiss' })}>Dismiss</button>}
      </div>
    </LedgerRow>
  )
}

const NO_CARDS: ReadonlySet<string> = new Set()

export interface SuperagentHomeProps extends HomeData, NeedActions {
  readonly needs?: NeedsView
  /** Cards already shown in full above the lanes. */
  readonly shownCards?: ReadonlySet<string>
  readonly now: number; readonly loading: boolean; readonly errors: readonly string[]
  /** What the running turn is doing, or null when idle. */
  readonly activity: string | null
  readonly approvals: number; readonly cards: ReactNode; readonly needsModel: boolean
  readonly onChooseModel: () => void; readonly onOpen: (pane: HomePane, item?: string | null) => void; readonly onRefresh: () => void
}

export function SuperagentHome({ now, loading, errors, activity, approvals, cards, needsModel, onChooseModel, onOpen, onRefresh, needs, shownCards = NO_CARDS, onChangeNeed, openTaskOf, onOpenSatrap, ...data }: SuperagentHomeProps): ReactElement {
  const listed = needs === undefined || needs.phase === 'unsupported' ? undefined : needs.items.filter(n => n.kind !== 'card' || !shownCards.has(n.cardId ?? ''))
  const o = superagentOverview(data, now, listed), working = activity !== null
  const [allNeeds, setAllNeeds] = useState(false)
  const actions: NeedActions = { ...(onChangeNeed ? { onChangeNeed } : {}), ...(openTaskOf ? { openTaskOf } : {}), ...(onOpenSatrap ? { onOpenSatrap } : {}) }
  const lead = needsModel ? { title: 'Choose a model to start', note: 'Superagent needs a provider and model before it can work' }
    : homeHeadline(o, { approvals, working, loading, failed: errors.length > 0 })
  const lane = (title: string, rows: readonly HomeRow[]): ReactNode => rows.length > 0 && (
    <Lane title={title}>
      {rows.slice(0, LANE_ROWS).map(r => (
        <button key={r.id} type="button" className="xrow" data-tone={r.tone} title={r.title} onClick={() => onOpen(r.pane, r.item)}><RowContent {...r} /></button>
      ))}
      {rows.length > LANE_ROWS && <button type="button" className="xrow__more" onClick={() => onOpen(rows[LANE_ROWS]!.pane)}>Show all {rows.length}</button>}
    </Lane>
  )
  const quiet = !working && !approvals && !o.needs.length && !o.running.length && !o.fresh.length && !o.next.length
  return (
    <div className="xhome">
      <header className="xhome__lead">
        <AgentOrb size={44} state={working ? 'working' : approvals || o.needs.length ? 'needs' : 'breathing'} live={working} />
        <div><h2 role="status">{lead.title}</h2>{lead.note && <p>{lead.note}</p>}</div>
        {needsModel && <button type="button" className="btn btn--solid" onClick={onChooseModel}>Choose model</button>}
      </header>
      {errors.length > 0 && <div role="alert" className="notice is-error"><p>{errors[0]}</p><button type="button" className="btn" disabled={loading} onClick={onRefresh}>Try again</button></div>}
      {needs?.changeError !== undefined && <div role="alert" className="notice is-error"><p>{needs.changeError}</p></div>}
      {cards}
      <div className="xhome__lanes">
        {working && <Lane title="Now"><button type="button" className="xrow" data-tone="working" onClick={() => onOpen('chat')}><RowContent title={activity} detail="Open chat" tone="working" /></button></Lane>}
        {listed === undefined ? lane('Needs you', o.needs) : o.needs.length > 0 && (
          <Lane title="Needs you">
            {(allNeeds ? o.needs : o.needs.slice(0, LANE_ROWS)).map(r => r.need && <NeedRow key={r.id} row={r} need={r.need} busy={needs?.busyId !== undefined} onOpen={onOpen} {...actions} />)}
            {o.needs.length > LANE_ROWS && <button type="button" className="xrow__more" aria-expanded={allNeeds} onClick={() => setAllNeeds(v => !v)}>{allNeeds ? 'Show fewer' : `Show all ${o.needs.length}`}</button>}
          </Lane>
        )}
        {lane('Running', o.running)}{lane('New', o.fresh)}{lane('Next', o.next)}
        {quiet && !loading && !errors.length && !needsModel && <Lane title="Get started">{STARTS.map(s => (
          <button key={s.pane} type="button" className="xrow xrow--start" onClick={() => onOpen(s.pane)}>
            <T3Icon name={s.icon} size={16} /><span className="xrow__title">{s.title}<small>{s.detail}</small></span>
          </button>
        ))}</Lane>}
      </div>
    </div>
  )
}
