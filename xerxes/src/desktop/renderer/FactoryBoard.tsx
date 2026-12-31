// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactElement } from 'react'
import type { FactoryBoardRow } from '../../client/factoryBoard.js'
import { elapsedOf } from './duration.js'
import { FactoryInsights } from './FactoryInsights.js'
import { stages as stageOrder, stageNames } from './FactoryMonitor.js'
import { useActiveClock, usePerfPaused } from './pageVisibility.js'
import { canViewFactoryBoard, store, type Snapshot } from './store.js'

const groups = ['Needs you', 'Working', 'Ready', 'Queued', 'Done'] as const
type Group = typeof groups[number]
const filters = ['All', 'Active', 'Needs you', 'Ready', 'Done'] as const
type Filter = typeof filters[number]
type Order = 'status' | 'elapsed'
const stages = { brief: 'Drafting brief', build: 'Building', verify: 'Running checks', review: 'Reviewing changes', handoff: 'Preparing changes' }

function jobState(row: FactoryBoardRow, waiting: boolean, prerequisite?: string): [Group, string] {
  switch (row.status) {
    case 'queued': return ['Queued', row.waitingFor ? `Waiting for ${prerequisite ?? 'another job'}` : 'Waiting for a slot']
    case 'applying': return ['Working', 'Applying changes']
    case 'running': return waiting ? ['Needs you', 'Review request'] : ['Working', stages[row.stage]]
    case 'blocked': return ['Needs you', row.stage === 'verify' ? 'Review failed checks' : 'Review blocked build']
    case 'paused': return ['Needs you', 'Paused · Resume in thread']
    case 'ready': return row.stage === 'handoff' ? ['Ready', 'Review changes'] : ['Needs you', 'Review brief']
    case 'applied': return ['Done', 'Applied']
    case 'stopped': return ['Done', 'Stopped']
  }
}

export function splitRequests(text: string): string[] {
  const requests: string[] = []
  for (const line of text.split(/\r?\n/)) {
    const item = line.trimStart().replace(/^(?:[-*+•]|\d+[.)])\s+/, '')
    if (/^\[[xX]\](?:\s|$)/.test(item)) continue
    const request = item.replace(/^\[ \](?:\s+|$)/, '').trim()
    if (request) requests.push(request)
  }
  return requests
}

export function RequestDraft({ id, snap, text, setText }: { id?: string; snap: Snapshot; text: string; setText: (value: string) => void }): ReactElement {
  const requests = splitRequests(text), titleId = useId(), fieldId = useId(), hintId = useId()
  return <section id={id} className="factory-board__draft" aria-labelledby={titleId}>
    <h2 id={titleId}>New request</h2>
    <p>Describe the result you want. You’ll review the brief before any build starts.</p>
    <div className="factory-board__compose">
      <label htmlFor={fieldId}>Job request</label>
      <textarea id={fieldId} autoFocus rows={5} maxLength={16000} aria-describedby={hintId}
        placeholder="Describe a change, a bug, or a feature…" value={text} onChange={e => setText(e.currentTarget.value)} />
      <div className="factory-board__line">
        <span id={hintId}>Opens an unsent Darius Immortals draft. You can edit the request before sending it.</span>
        <button type="button" className="btn" disabled={snap.workspaceBusy} onClick={() => void store.newFactoryJob(snap, text.trim())}>Open draft</button>
      </div>
    </div>
    {requests.length > 1 && <details>
      <summary>Review {requests.length} separate requests</summary>
      <p>Open a separate Darius Immortals draft for each request you want to keep. Checked items are skipped.</p>
      {requests.length > 24 ? <p>Review up to 24 lines at a time</p> : <ol>{requests.map((request, index) =>
        <li className="factory-board__line" key={index}><span>{request}</span><button type="button" className="factory-quiet" disabled={snap.workspaceBusy}
          aria-label={`Open draft ${index + 1}: ${request}`} onClick={() => void store.newFactoryJob(snap, request)}>Open draft</button></li>)}</ol>}
    </details>}
  </section>
}

const hasLiveClock = (row: FactoryBoardRow): boolean => row.startedAt !== undefined &&
  (row.status === 'queued' || row.status === 'running' || row.status === 'applying')

interface Job { row: FactoryBoardRow; current: boolean; group: Group; label: string; elapsed: number | undefined }

export function factoryBoardJobs(rows: readonly FactoryBoardRow[], snap: Snapshot, now: number): Job[] {
  const titles = new Map(rows.map(row => [row.id, row.title]))
  const waiting = new Set(snap.sessions.filter(s => s.cwd === snap.cwd && s.status === 'waiting').map(s => s.id))
  return rows.map(row => {
    const current = snap.currentId === row.sessionId
    const [group, label] = jobState(row, current ? Boolean(snap.approval || snap.question) : waiting.has(row.sessionId), titles.get(row.waitingFor ?? ''))
    const elapsed = row.startedAt === undefined ? row.stats?.elapsedMs : (hasLiveClock(row) ? now : row.updatedAt) - row.startedAt
    return { row, current, group, label, elapsed: elapsed === undefined ? undefined : Math.max(0, elapsed) }
  })
}

export function selectFactoryJobs(jobs: readonly Job[], filter: Filter, search: string, order: Order): Job[] {
  const query = search.trim().toLowerCase()
  return jobs.filter(({ row, group, label }) =>
    (filter === 'All' || (filter === 'Active' ? group === 'Working' || group === 'Queued' : group === filter)) &&
    (!query || [row.title, group, label, stageNames[row.stage]].some(text => text.toLowerCase().includes(query))))
    .sort((a, b) => order === 'status' ? groups.indexOf(a.group) - groups.indexOf(b.group) : (b.elapsed ?? -1) - (a.elapsed ?? -1))
}

function JobList({ jobs, snap }: { jobs: readonly Job[]; snap: Snapshot }): ReactElement {
  if (!jobs.length) return <div className="factory-board__empty" role="status">
    <h2>No matching jobs</h2><p>Try another search or clear the filters.</p>
  </div>
  return <div className="factory-board__results">
    <div className="factory-board__head" aria-hidden="true"><span>Job</span><span>Status</span><span>Stage</span><span>Elapsed</span></div>
    <ul className="factory-board__list" role="list" aria-label="Jobs">{jobs.map(({ row, current, group, label, elapsed }) => {
      const stageIndex = stageOrder.indexOf(row.stage)
      const progress = [row.total && `${row.passed}/${row.total} checks`, row.reviewsTotal && `${row.reviewsDone}/${row.reviewsTotal} reviews`].filter(Boolean).join(' · ')
      const time = elapsed === undefined ? '' : elapsedOf(elapsed / 1000)
      return <li key={row.id}><button type="button" className="factory-board__job" data-group={group}
        aria-current={current || undefined} title={`Open ${row.title} · ${label}`} disabled={snap.workspaceBusy || !!snap.factoryBoard?.error}
        onClick={() => void store.openFactoryJob(snap, row)}>
        <span className="factory-board__job-name"><span className="factory-board__title">{row.title}</span><span className="factory-board__meta">{group}</span></span>
        <span className="factory-board__status"><span className="factory-board__dot" aria-hidden="true" />{label}</span>
        <span className="factory-board__stage">
          <span>{stageNames[row.stage]}</span>
          <span className="factory-board__track" aria-hidden="true">{stageOrder.map((stage, i) =>
            <span key={stage} data-state={i < stageIndex || row.status === 'applied' ? 'complete' : i === stageIndex ? 'current' : 'upcoming'} />)}</span>
          {progress && <span className="factory-board__progress">{progress}</span>}
        </span>
        <span className="factory-board__time" aria-label={time ? `Elapsed ${time}` : 'Elapsed time not recorded'}>{time || '—'}</span>
      </button></li>
    })}</ul>
  </div>
}

const refresh = () => void store.refreshFactoryBoard(store.getSnapshot())

export function FactoryBoard({ snap, active }: { snap: Snapshot; active: boolean }): ReactElement | null {
  const board = snap.factoryBoard, paused = usePerfPaused()
  const available = !!board && canViewFactoryBoard(snap), visible = available && board.open && active
  const [insights, setInsights] = useState(false), [filter, setFilter] = useState<Filter>('All'), [draft, setDraft] = useState(false)
  const [request, setRequest] = useState(''), [query, setQuery] = useState(''), [order, setOrder] = useState<Order>('status')
  const draftId = useId(), back = useRef<HTMLButtonElement>(null), search = useRef<HTMLInputElement>(null), lastFocus = useRef<HTMLElement | null>(null)
  const now = useActiveClock(5000, visible && !insights && Boolean(board?.rows?.some(hasLiveClock)))
  useEffect(() => {
    if (!visible || paused) return
    refresh()
    const timer = setInterval(refresh, 4000)
    return () => clearInterval(timer)
  }, [visible, paused])
  useLayoutEffect(() => {
    if (!visible) return
    const last = lastFocus.current
    const target = last?.isConnected && !last.closest('[hidden], :disabled') ? last : back.current
    target?.focus({ preventScroll: true })
  }, [visible])
  if (!available) return null
  const { rows, truncated, error } = board
  const jobs = !insights && rows ? factoryBoardJobs(rows, snap, now) : []
  const count = (group: Group) => jobs.filter(job => job.group === group).length
  return <section className="factory-board" hidden={!visible} aria-label="Darius Immortals jobs" onFocus={e => { lastFocus.current = e.target }}>
    <div className="factory-board__bar">
      <button type="button" className="factory-quiet" ref={back} aria-label="Back to thread" title="Back to thread (Esc)" onClick={() => store.showFactoryBoard(snap, false)}>← Back</button>
      <div className="factory-board__switch" role="group" aria-label="Darius Immortals">
        <button type="button" aria-pressed={!insights} onClick={() => setInsights(false)}>Jobs</button>
        <button type="button" aria-pressed={insights} onClick={() => setInsights(true)}>Insights</button>
      </div>
    </div>
    {error && <div role="alert">{error} <button type="button" className="factory-quiet" onClick={refresh}>Retry</button></div>}
    {!rows && !error && <p className="factory-board__empty" role="status">Loading jobs…</p>}
    <div className="factory-board__scroll" hidden={insights}>
      <header className="factory-board__header">
        <div><h1>Jobs</h1>{rows && !error && <p className="factory-board__counts">{count('Working')} working · {count('Needs you')} need you · {count('Ready')} ready</p>}</div>
        <button type="button" className={draft ? 'factory-quiet' : 'btn'} aria-expanded={draft} aria-controls={draft ? draftId : undefined}
          disabled={!draft && snap.workspaceBusy} onClick={() => setDraft(!draft)}>{draft ? 'Close request' : 'New job'}</button>
      </header>
      {draft && <RequestDraft id={draftId} snap={snap} text={request} setText={setRequest} />}
      {rows && rows.length > 0 ? <>
        <div className="factory-board__filter">
          <div className="factory-board__statuses" role="group" aria-label="Filter by job status">{filters.map(value =>
            <button key={value} type="button" aria-pressed={value === filter} onClick={() => setFilter(value)}>{value}</button>)}</div>
          <input ref={search} type="search" aria-label="Filter jobs" placeholder="Find a job" value={query} onChange={e => setQuery(e.currentTarget.value)} />
          <button type="button" className="factory-quiet factory-board__sort"
            aria-label={order === 'status' ? 'Sort: Status. Sort by elapsed time' : 'Sort: Elapsed. Sort by status'}
            onClick={() => setOrder(order === 'status' ? 'elapsed' : 'status')}>Sort: {order === 'status' ? 'Status' : 'Elapsed'}</button>
          {(filter !== 'All' || query !== '') && <button type="button" className="factory-quiet" onClick={() => {
            setFilter('All'); setQuery(''); search.current?.focus()
          }}>Clear filters</button>}
        </div>
        {truncated && <p className="factory-board__notice">Showing recent jobs only</p>}
        <JobList snap={snap} jobs={selectFactoryJobs(jobs, filter, query, order)} />
      </> : rows && !error && !draft && <div className="factory-board__empty"><h2>No jobs yet</h2><p>Open a draft to get started.</p></div>}
    </div>
    {visible && insights && rows && <div className="factory-board__scroll factory-board__insights">
      <FactoryInsights rows={rows} snap={snap} truncated={truncated} />
    </div>}
  </section>
}
