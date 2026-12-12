// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { relativeTime } from '../../client/format.js'
import { cronInEnglish } from './desktopRpc.js'
import { elapsedOf } from './duration.js'
import { Markdown } from './markdown.js'
import { SelectField } from './SelectField.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph, WorkspaceMessage, WorkspaceReader, WorkspaceStarters } from './WorkspaceLibrary.js'
import type {
  DesktopDotEntry, DesktopInboxEntry, DesktopJobEntry, DesktopMemoryEntry, DesktopScheduleEntry, DesktopWatchEntry,
} from './localSuperagentClient.js'

type Draft = (prompt: string) => void
type Panel = { loading: boolean; now: number; onRefresh(): void }

function PanelHeader({ title, description, loading, onRefresh, children }: {
  title: string; description: string; children?: ReactNode
} & Pick<Panel, 'loading' | 'onRefresh'>) {
  return <header className="super-page__header">
    <div><h2>{title}</h2><p>{description}</p></div>
    <div className="workspace-buttons">
      <button type="button" className="super-refresh" title={'Refresh ' + title} aria-label={'Refresh ' + title}
        disabled={loading} onClick={onRefresh}>{loading ? <span className="studio-spinner" /> : <T3Icon name="refresh" size={16} />}</button>
      {children}
    </div>
  </header>
}

function Section({ title, count, children }: { title: string; count: number; children: ReactNode }) {
  return <section className="super-section" aria-label={title}>
    <h3>{title}<span>{count}</span></h3>
    {children}
  </section>
}

function Loading({ label }: { label: string }) {
  return <p className="studio-progress" role="status">Loading {label}…</p>
}

function Search({ label, value, change }: { label: string; value: string; change(value: string): void }) {
  return <label className="super-search"><T3Icon name="search" />
    <input type="search" aria-label={label} placeholder={label + '…'} value={value}
      onChange={event => change(event.currentTarget.value)} />
  </label>
}

function Status({ label, tone }: { label: string; tone: 'on' | 'warn' | 'off' | 'working' | 'error' }) {
  return <span className="super-status" data-tone={tone}>{label}</span>
}

function Meta({ children }: { children: ReactNode }) {
  return <span className="super-meta">{children}</span>
}

function DateLabel({ value, now }: { value?: string; now: number }) {
  return value ? <time dateTime={value} title={new Date(value).toLocaleString()}>{relativeTime(value, now)}</time> : null
}

const checks = [
  { value: 'hourly', label: 'Every hour' },
  { value: 'daily', label: 'Daily at 09:00' },
  { value: 'weekdays', label: 'Weekdays at 09:00' },
  { value: 'weekly', label: 'Mondays at 09:00' },
]
export const satrapStarters = [
  { title: 'Repository digest', icon: 'gitBranch', frequency: 'weekdays', description: 'Summarize commits, new issues and open reviews.',
    prompt: 'Summarize recent commits, issues and open reviews in my repository. Highlight anything waiting on me.' },
  { title: 'Release tracker', icon: 'layers', frequency: 'daily', description: 'Catch new releases and flag breaking changes.',
    prompt: 'Track releases of a dependency I choose. Report new versions, breaking changes and relevant migration notes.' },
  { title: 'CI monitor', icon: 'activity', frequency: 'hourly', description: 'Report failed builds and when they recover.',
    prompt: 'Check the latest CI runs for my repository. Tell me when a build fails or recovers, with a link to the relevant run.' },
  { title: 'Weekly review', icon: 'checkCircle', frequency: 'weekly', description: 'Collect completed work and unresolved blockers.',
    prompt: 'Review the past week of project activity. Summarize completed work, unresolved blockers and decisions I need to make.' },
] as const

function cadence(value: string) {
  return checks.find(item => item.value === value)?.label ?? 'Daily at 09:00'
}

function CheckEditor({ children, schedule, setSchedule, onReview, disabled }: {
  children: ReactNode; schedule: string; setSchedule(value: string): void; onReview(): void; disabled: boolean
}) {
  return <form className="super-editor" onSubmit={event => { event.preventDefault(); if (!disabled) onReview() }}>
    {children}
    <div className="super-editor__bar">
      <div className="workspace-buttons"><T3Icon name="alarmClock" />
        <SelectField ariaLabel="Check frequency" listLabel="Check frequency" options={checks} value={schedule} onChange={setSchedule} />
      </div>
      <button type="submit" className="btn btn--solid" disabled={disabled}>Review in chat <T3Icon name="arrowRight" /></button>
    </div>
  </form>
}

export function SuperagentAgentsPanel({ dots, activeDotId, loading, now, onSelectDot, onControlDot, onRefresh, onAskSpawn }: Panel & {
  dots: readonly DesktopDotEntry[]; activeDotId: string | null
  onSelectDot(dotId: string | null): void
  onControlDot(dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): void
  onAskSpawn: Draft
}): ReactElement {
  const [editing, setEditing] = useState(false)
  const [task, setTask] = useState('')
  const [schedule, setSchedule] = useState('daily')
  const field = useRef<HTMLTextAreaElement>(null)
  const showEditor = editing || !dots.length
  return <div className="super-page" aria-label="Superagent satraps">
    <PanelHeader title="Satraps" description="Give an agent a recurring task. It remembers previous checks and reports changes to your inbox."
      loading={loading} onRefresh={onRefresh}>
      {dots.length > 0 && <button type="button" className={editing ? 'btn' : 'btn btn--solid'}
        onClick={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }}>
        {!editing && <T3Icon name="plus" />}{editing ? 'Close editor' : 'New Satrap'}
      </button>}
    </PanelHeader>
    {showEditor && <>
      <CheckEditor schedule={schedule} setSchedule={setSchedule} disabled={!task.trim()}
        onReview={() => onAskSpawn('Create a persistent Satrap. ' + task.trim() + '\nSchedule: ' + cadence(schedule) + '. Confirm the source and time zone with me before starting.')}>
        <textarea ref={field} rows={3} value={task} aria-label="Satrap instructions" placeholder="What should this Satrap check for you?"
          onChange={event => setTask(event.target.value)} />
      </CheckEditor>
      <WorkspaceStarters items={satrapStarters} busy={false} caption={item => cadence(item.frequency)}
        onPick={item => { setSchedule(item.frequency); setTask(item.prompt); field.current?.focus() }} />
    </>}
    {loading && !dots.length && <Loading label="Satraps" />}
    {!!dots.length && <Section title="Your Satraps" count={dots.length}>
      {dots.map(dot => <article key={dot.id} className="super-row">
        <WorkspaceGlyph icon="bot" />
        <div className="super-row__main">
          <div className="super-row__title">{dot.name}</div>
          <Meta>
            <Status label={dot.status} tone={dot.status === 'active' ? 'on' : dot.status === 'paused' ? 'warn' : 'off'} />
            {dot.cadenceCron && <span title={dot.cadenceCron}>{cronInEnglish(dot.cadenceCron)}</span>}
            <span>{dot.memoryCount} {dot.memoryCount === 1 ? 'memory' : 'memories'}</span>
            <span>{dot.wakeCount} wakes ({dot.silentTicks} quiet)</span>
            {dot.lastWakeAt && <span>Last check <DateLabel value={dot.lastWakeAt} now={now} /></span>}
            {dot.status === 'active' && dot.nextWakeAt && <span>Next check {new Date(dot.nextWakeAt).toLocaleString()}</span>}
          </Meta>
          <p>{dot.role}</p>
          {dot.lastSummary && <details><summary>Latest report</summary><p>{dot.lastSummary}</p></details>}
        </div>
        <div className="workspace-buttons">
          <button type="button" className="btn" onClick={() => onSelectDot(dot.id)}>{activeDotId === dot.id ? 'Open chat' : 'Chat'}</button>
          {dot.status !== 'retired' && <>
            <button type="button" className="btn" onClick={() => onControlDot(dot.id, 'wake_now')}>Wake</button>
            <button type="button" className="btn" onClick={() => onControlDot(dot.id, dot.status === 'paused' ? 'resume' : 'pause')}>
              {dot.status === 'paused' ? 'Resume' : 'Pause'}
            </button>
          </>}
        </div>
      </article>)}
    </Section>}
  </div>
}

const inboxGroups = ['Needs review', 'New updates', 'Already read'] as const
function inboxGroup(item: DesktopInboxEntry): typeof inboxGroups[number] {
  if (item.read) return 'Already read'
  if (['error', 'alert', 'decision'].includes(item.kind) || ['high', 'urgent'].includes(item.priority)) return 'Needs review'
  return 'New updates'
}

function inboxIcon(item: DesktopInboxEntry): T3IconName {
  if (inboxGroup(item) === 'Needs review') return 'alertCircle'
  return item.kind === 'briefing' ? 'fileText' : item.sourceKind === 'watch' ? 'globe' : 'inbox'
}

function excerpt(value: string) {
  return value.slice(0, 500).replace(/!?(?:\[([^\]]+)\]\([^)]+\))/g, '$1')
    .replace(/^[\s#>*-]+/gm, '').replace(/[*`]/g, '').replace(/\s+/g, ' ').trim()
}

function MessageMeta({ item, now }: { item: DesktopInboxEntry; now: number }) {
  return <Meta>
    <span>{item.kind}</span><span>{item.sourceName === 'superagent' ? 'Xerxes' : item.sourceName}</span>
    <DateLabel value={item.createdAt} now={now} />
  </Meta>
}

function Filters<T extends string>({ choices, value, onChange, label, children }: {
  choices: readonly T[]; value: T; onChange(value: T): void; label: string; children?: ReactNode
}) {
  return <div className="super-filters">
    <div role="group" aria-label={label} className="super-options">
      {choices.map(choice => <button key={choice} type="button" aria-pressed={value === choice}
        onClick={() => onChange(choice)}>{choice}</button>)}
    </div>
    {children}
  </div>
}

function NoResults({ clear }: { clear(): void }) {
  return <div className="super-none"><span role="status">No matches for these filters.</span>
    <button type="button" className="btn" onClick={clear}>Clear filters</button>
  </div>
}

const inboxFilters = ['All', 'Unread', 'Needs review'] as const
export function SuperagentInboxPanel({ items, unreadCount, loading, now, onMarkRead, onGenerateBriefing, onRefresh }: Panel & {
  items: readonly DesktopInboxEntry[]; unreadCount: number; onMarkRead(target: string): void; onGenerateBriefing(): void
}): ReactElement {
  const [filter, setFilter] = useState<typeof inboxFilters[number]>('All')
  const [query, setQuery] = useState('')
  const [opened, setOpened] = useState<string | null>(null)
  const current = items.find(item => item.id === opened)
  const needle = query.trim().toLowerCase()
  const matching = items.filter(item => {
    if (filter === 'Unread' && item.read) return false
    if (filter === 'Needs review' && inboxGroup(item) !== 'Needs review') return false
    return !needle || [item.title, item.sourceName, item.kind, item.body].some(value => value.toLowerCase().includes(needle))
  })
  const markRead = (id: string) => <button type="button" className="btn" onClick={() => {
    if (opened === id) setOpened(null)
    onMarkRead(id)
  }}><T3Icon name="check" />Mark read</button>
  return <div className="super-page" aria-label="Superagent inbox">
    <PanelHeader title="Inbox" description={unreadCount ? unreadCount + ' unread' : 'Briefings, findings and requests from your agents.'}
      loading={loading} onRefresh={onRefresh}>
      {unreadCount > 0 && <button type="button" className="btn" onClick={() => onMarkRead('all')}>Mark all read</button>}
      <button type="button" className="btn btn--solid" onClick={onGenerateBriefing}><T3Icon name="sparkles" />Generate briefing in chat</button>
    </PanelHeader>
    {!items.length ? loading ? <Loading label="inbox" /> :
      <WorkspaceMessage icon="inbox" title="Your inbox is clear">New reports and decisions will appear here. Generate a briefing to catch up on current work.</WorkspaceMessage>
      : <>
        <Filters<typeof inboxFilters[number]> choices={inboxFilters} label="Filter inbox" value={filter} onChange={setFilter}>
          <Search label="Search inbox" value={query} change={setQuery} />
        </Filters>
        {!matching.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
        {inboxGroups.map(title => {
          const group = matching.filter(item => inboxGroup(item) === title)
          if (!group.length) return null
          return <Section key={title} title={title} count={group.length}>
            {group.map(item => <article key={item.id} className="super-row" data-unread={!item.read || undefined}>
              <button type="button" className="super-open" aria-haspopup="dialog" aria-label={'Open ' + item.title}
                onClick={() => setOpened(item.id)}>
                <WorkspaceGlyph icon={inboxIcon(item)} />
                <span className="super-row__main">
                  <span className="super-row__title">{item.title}</span>
                  <MessageMeta item={item} now={now} />
                  {item.body && <span className="super-excerpt">{excerpt(item.body)}</span>}
                </span>
                <T3Icon name="chevronRight" size={17} />
              </button>
              {!item.read && markRead(item.id)}
            </article>)}
          </Section>
        })}
      </>}
    {current && <WorkspaceReader name={current.title} icon={inboxIcon(current)} onClose={() => setOpened(null)}
      footer={!current.read && markRead(current.id)}>
      <MessageMeta item={current} now={now} />
      {current.body ? <div className="super-report"><Markdown text={current.body} className="msg__text" /></div> : <p>No additional details.</p>}
    </WorkspaceReader>}
  </div>
}

export function SuperagentWatchesPanel({ watches, memory, schedules, loading, now, onControlWatch, onRefresh, onDraft }: Panel & {
  watches: readonly DesktopWatchEntry[]; memory: readonly DesktopMemoryEntry[]; schedules: readonly DesktopScheduleEntry[]
  onControlWatch(watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): void
  onDraft?: Draft
}): ReactElement {
  const [target, setTarget] = useState('')
  const [frequency, setFrequency] = useState('hourly')
  const [editing, setEditing] = useState(false)
  const [query, setQuery] = useState('')
  const id = useId()
  const field = useRef<HTMLInputElement>(null)
  const matching = memory.filter(item =>
    [item.key, item.value, item.kind, item.scope].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  return <div className="super-page" aria-label="Superagent watches and memory">
    <PanelHeader title="Watches & memory" description="Follow changes to a repository or web page and review what Xerxes remembers."
      loading={loading} onRefresh={onRefresh}>
      {onDraft && !!watches.length && <button type="button" className={editing ? 'btn' : 'btn btn--solid'}
        onClick={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }}>
        {!editing && <T3Icon name="plus" />}{editing ? 'Close editor' : 'New watch'}
      </button>}
    </PanelHeader>
    {onDraft && (editing || !watches.length) &&
      <CheckEditor schedule={frequency} setSchedule={setFrequency} disabled={!target.trim()}
        onReview={() => onDraft('Set up a watch for ' + target.trim() + '. Check frequency: ' + cadence(frequency) + '. Report meaningful changes to my inbox. Confirm the source and timing before starting.')}>
        <div className="super-source">
          <WorkspaceGlyph icon="globe" />
          <div>
            <label htmlFor={id}>Watch a source</label>
            <input id={id} ref={field} type="text" spellCheck={false} autoComplete="off" placeholder="GitHub owner/repository or a public web address"
              value={target} onChange={event => setTarget(event.target.value)} />
          </div>
        </div>
      </CheckEditor>}
    {loading && !watches.length && !memory.length && !schedules.length ? <Loading label="watches and memory" /> : <>
      {!!watches.length && <Section title="Sources" count={watches.length}>
        {watches.map(watch => <article key={watch.id} className="super-row">
          <WorkspaceGlyph icon={watch.kind === 'github' ? 'gitBranch' : 'globe'} />
          <div className="super-row__main">
            <div className="super-row__title">{watch.name}</div>
            <Meta>
              <Status label={watch.enabled ? 'Watching' : 'Paused'} tone={watch.enabled ? 'on' : 'off'} />
              <span>{watch.kind === 'github' ? 'GitHub' : watch.kind}</span>
              {watch.kind !== 'webhook' && <span>Every {elapsedOf(watch.cadenceSeconds)}</span>}
              {watch.checkCount !== undefined && <span>{watch.checkCount} checks</span>}
              <span>{watch.changeCount} {watch.changeCount === 1 ? 'change' : 'changes'}</span>
              {watch.lastCheckAt && <span>Last check <DateLabel value={watch.lastCheckAt} now={now} /></span>}
            </Meta>
            <p>{watch.target}</p>
            {watch.lastError && <p className="studio-error">{watch.lastError}</p>}
            {watch.lastPreview && <details><summary>Latest change</summary><p>{watch.lastPreview}</p></details>}
          </div>
          <div className="workspace-buttons">
            <button type="button" className="btn" onClick={() => onControlWatch(watch.id, 'check_now')}>Check now</button>
            <button type="button" className="btn" onClick={() => onControlWatch(watch.id, 'toggle', !watch.enabled)}>
              {watch.enabled ? 'Pause' : 'Resume'}
            </button>
          </div>
        </article>)}
      </Section>}
      <Section title="Saved memory" count={memory.length}>
        {memory.length === 0 && <WorkspaceMessage icon="layers" title="No saved memories">Ask Xerxes to remember a project preference or a way of working.</WorkspaceMessage>}
        {(memory.length > 4 || query) && <Search label="Search memory" value={query} change={setQuery} />}
        {!matching.length && !!query && <NoResults clear={() => setQuery('')} />}
        {matching.map(entry => <article className="super-row" key={entry.scope + ':' + entry.key}>
          <WorkspaceGlyph icon="layers" />
          <div className="super-row__main">
            <div className="super-row__title">{entry.key}</div>
            <Meta>
              {entry.kind && <span>{entry.kind}</span>}
              <span>{entry.scope === 'global' ? 'All workspaces' : entry.scope}</span>
              {entry.updatedAt && <DateLabel value={entry.updatedAt} now={now} />}
            </Meta>
            {entry.value.length > 320 ? <details><summary>Read memory</summary><p>{entry.value}</p></details>
              : <p>{entry.value.trim() && entry.value !== '""' ? entry.value : 'No saved text'}</p>}
          </div>
        </article>)}
      </Section>
      {!!schedules.length && <Section title="Scheduled checks" count={schedules.length}>
        {schedules.map(schedule => <article key={schedule.id} className="super-row">
          <WorkspaceGlyph icon="alarmClock" />
          <div className="super-row__main">
            <div className="super-row__title">{schedule.prompt || schedule.id}</div>
            <Meta>
              <Status label={schedule.enabled ? 'Enabled' : 'Paused'} tone={schedule.enabled ? 'on' : 'off'} />
              <span title={schedule.cron}>{cronInEnglish(schedule.cron)} {schedule.timezone}</span>
              {schedule.enabled && schedule.nextRunAt && <span>Next run {new Date(schedule.nextRunAt).toLocaleString()}</span>}
            </Meta>
          </div>
        </article>)}
      </Section>}
    </>}
  </div>
}

const jobFilters = ['All', 'Active', 'Needs review', 'Finished'] as const
function jobGroup(job: DesktopJobEntry): typeof jobFilters[number] {
  if (['failed', 'escalated'].includes(job.status) || job.blockedBy?.length) return 'Needs review'
  return ['done', 'completed', 'cancelled'].includes(job.status) ? 'Finished' : 'Active'
}

function JobInfo({ job, now }: { job: DesktopJobEntry; now: number }) {
  return <Meta>
    <Status label={job.status} tone={jobGroup(job) === 'Needs review' ? 'warn' : job.status === 'cancelled' ? 'off'
      : jobGroup(job) === 'Finished' ? 'on' : 'working'} />
    {job.workspaceLabel && <span>{job.workspaceLabel === 'local' ? 'This Mac' : job.workspaceLabel}</span>}
    {job.attempts && <span>Attempt {job.attempts}</span>}
    {job.updatedAt && <DateLabel value={job.updatedAt} now={now} />}
  </Meta>
}

export function SuperagentJobsPanel({ jobs, loading, now, onRefresh, onDraft }: Panel & {
  jobs: readonly DesktopJobEntry[]; onDraft?: Draft
}): ReactElement {
  const [filter, setFilter] = useState<typeof jobFilters[number]>('All')
  const [query, setQuery] = useState('')
  const [opened, setOpened] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)
  const [task, setTask] = useState('')
  const field = useRef<HTMLTextAreaElement>(null)
  const current = jobs.find(job => job.id === opened)
  const needle = query.trim().toLowerCase()
  const shown = jobs.filter(job => (filter === 'All' || jobGroup(job) === filter) && (!needle ||
    [job.title, job.status, job.summary, job.workspaceLabel, ...(job.criteria ?? [])].join(' ').toLowerCase().includes(needle)))
  const summary = (job: DesktopJobEntry) => job.summary?.trim().replace(/\s+/g, ' ') === job.title.trim().replace(/\s+/g, ' ') ? '' : job.summary
  return <div className="super-page" aria-label="Superagent jobs">
    <PanelHeader title="Jobs" description="Track delegated work and review the evidence for each result." loading={loading} onRefresh={onRefresh}>
      {onDraft && !!jobs.length && <button type="button" className={creating ? 'btn' : 'btn btn--solid'}
        onClick={() => { setCreating(!creating); if (!creating) requestAnimationFrame(() => field.current?.focus()) }}>
        {!creating && <T3Icon name="plus" />}{creating ? 'Close editor' : 'New job'}
      </button>}
    </PanelHeader>
    {onDraft && (creating || !jobs.length) && <form className="super-editor" onSubmit={event => {
      event.preventDefault()
      if (task.trim()) onDraft('Create a supervised job for this objective: ' + task.trim() + '\nConfirm the workspace and success criteria with me before starting.')
    }}>
      <textarea ref={field} rows={3} value={task} aria-label="Job objective" placeholder="Describe the job and how you’ll know it’s done…"
        onChange={event => setTask(event.target.value)} />
      <div className="super-editor__bar"><span>Review the request before sending.</span>
        <button type="submit" className="btn btn--solid" disabled={!task.trim()}>Review in chat <T3Icon name="arrowRight" /></button>
      </div>
    </form>}
    {!jobs.length && loading && <Loading label="jobs" />}
    {!jobs.length && !loading && !onDraft && <WorkspaceMessage icon="workflow" title="No jobs yet">Ask Xerxes to supervise a task in your workspace.</WorkspaceMessage>}
    {jobs.length > 0 && <>
      <Filters<typeof jobFilters[number]> choices={jobFilters} value={filter} onChange={setFilter} label="Filter jobs">
        <Search label="Search jobs" value={query} change={setQuery} />
      </Filters>
      {!shown.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
      {shown.length > 0 && <Section title={filter === 'All' ? 'All jobs' : filter} count={shown.length}>
        {shown.map(job => <article key={job.id} className="super-row">
          <button type="button" className="super-open" aria-haspopup="dialog" onClick={() => setOpened(job.id)}>
            <WorkspaceGlyph icon={jobGroup(job) === 'Finished' ? 'checkCircle' : jobGroup(job) === 'Needs review' ? 'alertCircle' : 'workflow'} />
            <span className="super-row__main">
              <JobInfo job={job} now={now} />
              <span className="super-row__title super-objective">{job.title}</span>
              {summary(job) && <span className="super-excerpt">{summary(job)}</span>}
            </span>
            <T3Icon name="chevronRight" size={17} />
          </button>
        </article>)}
      </Section>}
    </>}
    {current && <WorkspaceReader icon="workflow" name="Job details" onClose={() => setOpened(null)}
      footer={onDraft && <button type="button" className="btn" onClick={() => {
        setOpened(null)
        onDraft('Give me a progress update on job ' + current.id + '. Summarize recent evidence, any blockers and the next step.')
      }}>Ask for an update <T3Icon name="arrowRight" /></button>}>
      <JobInfo job={current} now={now} />
      <p className="super-prose">{current.title}</p>
      {summary(current) && <p className="super-prose">{summary(current)}</p>}
      {current.blockedBy?.length ? <p>Waiting on {current.blockedBy.join(', ')}</p> : null}
      {current.criteria?.length ? <><h3>Success criteria</h3><ul>{current.criteria.map((criterion, index) => <li key={index}>{criterion}</li>)}</ul></> : null}
      {current.evidence?.length ? <><h3>Evidence</h3>{current.evidence.map((entry, index) =>
        <div key={index}><strong>Attempt {entry.attempt} · {entry.verdict}</strong><p className="super-prose">{entry.summary}</p></div>)}</> : null}
      {current.strategy && <p>Strategy · {current.strategy}</p>}
      <p className="studio-muted">Job ID · {current.id}</p>
    </WorkspaceReader>}
  </div>
}
