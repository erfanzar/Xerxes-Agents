// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { relativeTime } from '../../client/format.js'
import { cronInEnglish } from './desktopRpc.js'
import { elapsedOf } from './duration.js'
import type { DesktopDotEntry, DesktopInboxEntry, DesktopJobEntry, DesktopMemoryEntry, DesktopScheduleEntry, DesktopWatchEntry } from './localSuperagentClient.js'
import { Markdown } from './markdown.js'
import { usePanelDraft } from './panelDrafts.js'
import { SelectField } from './SelectField.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph, WorkspaceMessage, WorkspaceReader, WorkspaceStarters } from './WorkspaceLibrary.js'

type Draft = (prompt: string, accepted?: () => void) => void

// The local setup panels unmount on tab changes. Keep both the instructions and
// cadence until the user actually transfers them into the main chat draft.
function useSetupDraft(panel: 'satrap' | 'watch' | 'job') {
  const draft = usePanelDraft('local-setup:' + panel)
  const frequency = usePanelDraft('local-frequency:' + panel)
  const [editing, setEditing] = useState(Boolean(draft.text))
  const clear = (): void => {
    if (draft.read() !== draft.text || frequency.read() !== frequency.text) return
    draft.write('')
    frequency.write('')
  }
  return { editing, setEditing, text: draft.text, setText: draft.write, schedule: frequency.text || (panel === 'watch' ? 'hourly' : 'daily'), setSchedule: frequency.write, clear }
}
type Panel = { error?: string | null; loading: boolean; now: number; onRefresh(): void }

const PanelHeader = ({ title, description, loading, onRefresh, children }: { title: string; description: string; children?: ReactNode } & Pick<Panel, 'loading' | 'onRefresh'>): ReactElement => (
  <header className="super-page__header">
    <div><h2>{title}</h2><p>{description}</p></div>
    <div className="workspace-buttons">
      <button type="button" className="super-refresh" title={'Refresh ' + title} aria-label={'Refresh ' + title} disabled={loading} onClick={onRefresh}>{loading ? <span className="studio-spinner" /> : <T3Icon name="refresh" size={16} />}</button>
      {children}
    </div>
  </header>
)
const Section = ({ title, count, children }: { title: string; count: number; children: ReactNode }): ReactElement => <section className="super-section" aria-label={title}><h3>{title}<span>{count}</span></h3>{children}</section>
const PanelError = ({ message, onRefresh }: { message: string; onRefresh(): void }): ReactElement => (
  <div role="alert" className="notice is-error"><p>{message}</p><button type="button" className="btn" onClick={onRefresh}>Refresh</button></div>
)
const Loading = ({ label }: { label: string }): ReactElement => <p className="studio-progress" role="status">Loading {label}…</p>
const Search = ({ label, value, change }: { label: string; value: string; change(v: string): void }): ReactElement => <label className="super-search"><T3Icon name="search" /><input type="search" aria-label={label} placeholder={label + '…'} value={value} onChange={e => change(e.currentTarget.value)} /></label>
const Status = ({ label, tone }: { label: string; tone: 'on' | 'warn' | 'off' | 'working' | 'error' }): ReactElement => <span className="super-status" data-tone={tone}>{label}</span>
const Meta = ({ children }: { children: ReactNode }): ReactElement => <span className="super-meta">{children}</span>
const DateLabel = ({ value, now }: { value?: string; now: number }): ReactElement | null => value ? <time dateTime={value} title={new Date(value).toLocaleString()}>{relativeTime(value, now)}</time> : null
const Filters = <T extends string>({ choices, value, onChange, label, children }: { choices: readonly T[]; value: T; onChange(v: T): void; label: string; children?: ReactNode }): ReactElement => (
  <div className="super-filters"><div role="group" aria-label={label} className="super-options">{choices.map(c => <button key={c} type="button" aria-pressed={value === c} onClick={() => onChange(c)}>{c}</button>)}</div>{children}</div>
)
const NoResults = ({ clear }: { clear(): void }): ReactElement => <div className="super-none"><span role="status">No matches for these filters.</span><button type="button" className="btn" onClick={clear}>Clear filters</button></div>
const ToggleEditorBtn = ({ open, label, onToggle }: { open: boolean; label: string; onToggle(): void }): ReactElement => <button type="button" className={open ? 'btn' : 'btn btn--solid'} onClick={onToggle}>{!open && <T3Icon name="plus" />}{open ? 'Close editor' : label}</button>

const checks = [{ value: 'hourly', label: 'Every hour' }, { value: 'daily', label: 'Daily at 09:00' }, { value: 'weekdays', label: 'Weekdays at 09:00' }, { value: 'weekly', label: 'Mondays at 09:00' }]
export const satrapStarters = [
  { title: 'Repository digest', icon: 'gitBranch', frequency: 'weekdays', description: 'Summarize commits, new issues and open reviews.', prompt: 'Summarize recent commits, issues and open reviews in my repository. Highlight anything waiting on me.' },
  { title: 'Release tracker', icon: 'layers', frequency: 'daily', description: 'Catch new releases and flag breaking changes.', prompt: 'Track releases of a dependency I choose. Report new versions, breaking changes and relevant migration notes.' },
  { title: 'CI monitor', icon: 'activity', frequency: 'hourly', description: 'Report failed builds and when they recover.', prompt: 'Check the latest CI runs for my repository. Tell me when a build fails or recovers, with a link to the relevant run.' },
  { title: 'Weekly review', icon: 'checkCircle', frequency: 'weekly', description: 'Collect completed work and unresolved blockers.', prompt: 'Review the past week of project activity. Summarize completed work, unresolved blockers and decisions I need to make.' },
] as const
const cadence = (v: string): string => checks.find(i => i.value === v)?.label ?? 'Daily at 09:00'

const CheckEditor = ({ children, schedule, setSchedule, onReview, disabled }: { children: ReactNode; schedule: string; setSchedule(v: string): void; onReview(): void; disabled: boolean }): ReactElement => (
  <form className="super-editor" onSubmit={e => { e.preventDefault(); if (!disabled) onReview() }}>
    {children}
    <div className="super-editor__bar">
      <div className="workspace-buttons"><T3Icon name="alarmClock" /><SelectField ariaLabel="Check frequency" listLabel="Check frequency" options={checks} value={schedule} onChange={setSchedule} /></div>
      <button type="submit" className="btn btn--solid" disabled={disabled}>Review in chat <T3Icon name="arrowRight" /></button>
    </div>
  </form>
)

export function SuperagentAgentsPanel({ error, dots, activeDotId, loading, now, onSelectDot, onControlDot, onRefresh, onAskSpawn }: Panel & {
  dots: readonly DesktopDotEntry[]; activeDotId: string | null; onSelectDot(dotId: string | null): void; onControlDot(dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): void; onAskSpawn: Draft
}): ReactElement {
  const { editing, setEditing, text: task, setText: setTask, schedule, setSchedule, clear } = useSetupDraft('satrap')
  const field = useRef<HTMLTextAreaElement>(null)
  return (
    <div className="super-page" aria-label="Superagent satraps">
      <PanelHeader title="Satraps" description="Give an agent a recurring task. It remembers previous checks and reports changes to your inbox." loading={loading} onRefresh={onRefresh}>
        {dots.length > 0 && <ToggleEditorBtn open={editing} label="New Satrap" onToggle={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {(editing || !dots.length) && <>
        <CheckEditor schedule={schedule} setSchedule={setSchedule} disabled={!task.trim()} onReview={() => onAskSpawn('Create a persistent Satrap. ' + task.trim() + '\nSchedule: ' + cadence(schedule) + '. Confirm the source and time zone with me before starting.', clear)}>
          <textarea ref={field} rows={3} value={task} aria-label="Satrap instructions" placeholder="What should this Satrap check for you?" onChange={e => setTask(e.target.value)} />
        </CheckEditor>
        <WorkspaceStarters items={satrapStarters} busy={false} caption={i => cadence(i.frequency)} onPick={i => { setSchedule(i.frequency); setTask(i.prompt); field.current?.focus() }} />
      </>}
      {loading && !dots.length && <Loading label="Satraps" />}
      {!!dots.length && <Section title="Your Satraps" count={dots.length}>
        {dots.map(d => (
          <article key={d.id} className="super-row">
            <WorkspaceGlyph icon="bot" />
            <div className="super-row__main">
              <div className="super-row__title">{d.name}</div>
              <Meta>
                <Status label={d.status} tone={d.status === 'active' ? 'on' : d.status === 'paused' ? 'warn' : 'off'} />
                {d.cadenceCron && <span title={d.cadenceCron}>{cronInEnglish(d.cadenceCron)}</span>}
                <span>{d.memoryCount} {d.memoryCount === 1 ? 'memory' : 'memories'}</span><span>{d.wakeCount} wakes ({d.silentTicks} quiet)</span>
                {d.lastWakeAt && <span>Last check <DateLabel value={d.lastWakeAt} now={now} /></span>}
                {d.status === 'active' && d.nextWakeAt && <span>Next check {new Date(d.nextWakeAt).toLocaleString()}</span>}
              </Meta>
              <p>{d.role}</p>
              {d.lastSummary && <details><summary>Latest report</summary><p>{d.lastSummary}</p></details>}
            </div>
            <div className="workspace-buttons">
              <button type="button" className="btn" onClick={() => onSelectDot(d.id)}>{activeDotId === d.id ? 'Open chat' : 'Chat'}</button>
              {d.status !== 'retired' && <><button type="button" className="btn" disabled={loading} onClick={() => onControlDot(d.id, 'wake_now')}>Wake</button><button type="button" className="btn" disabled={loading} onClick={() => onControlDot(d.id, d.status === 'paused' ? 'resume' : 'pause')}>{d.status === 'paused' ? 'Resume' : 'Pause'}</button></>}
            </div>
          </article>
        ))}
      </Section>}
    </div>
  )
}

const inboxGroups = ['Needs review', 'New updates', 'Already read'] as const, inboxFilters = ['All', 'Unread', 'Needs review'] as const
const inboxGroup = (i: DesktopInboxEntry): typeof inboxGroups[number] => i.read ? 'Already read' : (['error', 'alert', 'decision'].includes(i.kind) || ['high', 'urgent'].includes(i.priority) ? 'Needs review' : 'New updates')
const inboxIcon = (i: DesktopInboxEntry): T3IconName => inboxGroup(i) === 'Needs review' ? 'alertCircle' : i.kind === 'briefing' ? 'fileText' : i.sourceKind === 'watch' ? 'globe' : 'inbox'
const excerpt = (v: string): string => v.slice(0, 500).replace(/!?(?:\[([^\]]+)\]\([^)]+\))/g, '$1').replace(/^[\s#>*-]+/gm, '').replace(/[*`]/g, '').replace(/\s+/g, ' ').trim()
const MessageMeta = ({ item, now }: { item: DesktopInboxEntry; now: number }): ReactElement => <Meta><span>{item.kind}</span><span>{item.sourceName === 'superagent' ? 'Xerxes' : item.sourceName}</span><DateLabel value={item.createdAt} now={now} /></Meta>

export function SuperagentInboxPanel({ error, items, unreadCount, loading, now, onMarkRead, onGenerateBriefing, onRefresh }: Panel & { items: readonly DesktopInboxEntry[]; unreadCount: number; onMarkRead(target: string): void; onGenerateBriefing(): void }): ReactElement {
  const [filter, setFilter] = useState<typeof inboxFilters[number]>('All'), [query, setQuery] = useState(''), [opened, setOpened] = useState<string | null>(null)
  const current = items.find(i => i.id === opened), q = query.trim().toLowerCase()
  const matching = items.filter(i => (filter !== 'Unread' || !i.read) && (filter !== 'Needs review' || inboxGroup(i) === 'Needs review') && (!q || [i.title, i.sourceName, i.kind, i.body].some(v => v.toLowerCase().includes(q))))
  const markRead = (id: string): ReactElement => <button type="button" className="btn" disabled={loading} onClick={() => { if (opened === id) setOpened(null); onMarkRead(id) }}><T3Icon name="check" />Mark read</button>
  return (
    <div className="super-page" aria-label="Superagent inbox">
      <PanelHeader title="Inbox" description={unreadCount ? unreadCount + ' unread' : 'Briefings, findings and requests from your agents.'} loading={loading} onRefresh={onRefresh}>
        {unreadCount > 0 && <button type="button" className="btn" disabled={loading} onClick={() => onMarkRead('all')}>Mark all read</button>}
        <button type="button" className="btn btn--solid" onClick={onGenerateBriefing}><T3Icon name="sparkles" />Generate briefing in chat</button>
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {!items.length ? (error ? null : loading ? <Loading label="inbox" /> : <WorkspaceMessage icon="inbox" title="Your inbox is clear">New reports and decisions will appear here. Generate a briefing to catch up on current work.</WorkspaceMessage>) : <>
        <Filters<typeof inboxFilters[number]> choices={inboxFilters} label="Filter inbox" value={filter} onChange={setFilter}><Search label="Search inbox" value={query} change={setQuery} /></Filters>
        {!matching.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
        {inboxGroups.map(title => {
          const g = matching.filter(i => inboxGroup(i) === title)
          return g.length ? (
            <Section key={title} title={title} count={g.length}>{g.map(item => (
              <article key={item.id} className="super-row" data-unread={!item.read || undefined}>
                <button type="button" className="super-open" aria-haspopup="dialog" aria-label={'Open ' + item.title} onClick={() => setOpened(item.id)}>
                  <WorkspaceGlyph icon={inboxIcon(item)} />
                  <span className="super-row__main"><span className="super-row__title">{item.title}</span><MessageMeta item={item} now={now} />{item.body && <span className="super-excerpt">{excerpt(item.body)}</span>}</span>
                  <T3Icon name="chevronRight" size={17} />
                </button>
                {!item.read && markRead(item.id)}
              </article>
            ))}</Section>
          ) : null
        })}
      </>}
      {current && <WorkspaceReader name={current.title} icon={inboxIcon(current)} onClose={() => setOpened(null)} footer={!current.read && markRead(current.id)}><MessageMeta item={current} now={now} />{current.body ? <div className="super-report"><Markdown text={current.body} className="msg__text" /></div> : <p>No additional details.</p>}</WorkspaceReader>}
    </div>
  )
}

export function SuperagentWatchesPanel({ error, watches, memory, schedules, loading, now, onControlWatch, onRefresh, onDraft }: Panel & {
  watches: readonly DesktopWatchEntry[]; memory: readonly DesktopMemoryEntry[]; schedules: readonly DesktopScheduleEntry[]
  onControlWatch(watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): void; onDraft?: Draft
}): ReactElement {
  const { editing, setEditing, text: target, setText: setTarget, schedule: freq, setSchedule: setFreq, clear } = useSetupDraft('watch')
  const [query, setQuery] = useState('')
  const id = useId(), field = useRef<HTMLInputElement>(null)
  const matching = memory.filter(i => [i.key, i.value, i.kind, i.scope].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  return (
    <div className="super-page" aria-label="Superagent watches and memory">
      <PanelHeader title="Watches & memory" description="Follow changes to a repository or web page and review what Xerxes remembers." loading={loading} onRefresh={onRefresh}>
        {onDraft && !!watches.length && <ToggleEditorBtn open={editing} label="New watch" onToggle={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {onDraft && (editing || !watches.length) && (
        <CheckEditor schedule={freq} setSchedule={setFreq} disabled={!target.trim()} onReview={() => onDraft('Set up a watch for ' + target.trim() + '. Check frequency: ' + cadence(freq) + '. Report meaningful changes to my inbox. Confirm the source and timing before starting.', clear)}>
          <div className="super-source"><WorkspaceGlyph icon="globe" /><div><label htmlFor={id}>Watch a source</label><input id={id} ref={field} type="text" spellCheck={false} autoComplete="off" placeholder="GitHub owner/repository or a public web address" value={target} onChange={e => setTarget(e.target.value)} /></div></div>
        </CheckEditor>
      )}
      {loading && !watches.length && !memory.length && !schedules.length ? <Loading label="watches and memory" /> : <>
        {!!watches.length && <Section title="Sources" count={watches.length}>{watches.map(w => (
          <article key={w.id} className="super-row">
            <WorkspaceGlyph icon={w.kind === 'github' ? 'gitBranch' : 'globe'} />
            <div className="super-row__main">
              <div className="super-row__title">{w.name}</div>
              <Meta><Status label={w.enabled ? 'Watching' : 'Paused'} tone={w.enabled ? 'on' : 'off'} /><span>{w.kind === 'github' ? 'GitHub' : w.kind}</span>{w.kind !== 'webhook' && <span>Every {elapsedOf(w.cadenceSeconds)}</span>}{w.checkCount !== undefined && <span>{w.checkCount} checks</span>}<span>{w.changeCount} {w.changeCount === 1 ? 'change' : 'changes'}</span>{w.lastCheckAt && <span>Last check <DateLabel value={w.lastCheckAt} now={now} /></span>}</Meta>
              <p>{w.target}</p>{w.lastError && <p className="studio-error">{w.lastError}</p>}{w.lastPreview && <details><summary>Latest change</summary><p>{w.lastPreview}</p></details>}
            </div>
            <div className="workspace-buttons"><button type="button" className="btn" disabled={loading} onClick={() => onControlWatch(w.id, 'check_now')}>Check now</button><button type="button" className="btn" disabled={loading} onClick={() => onControlWatch(w.id, 'toggle', !w.enabled)}>{w.enabled ? 'Pause' : 'Resume'}</button></div>
          </article>
        ))}</Section>}
        <Section title="Saved memory" count={memory.length}>
          {!error && !memory.length && <WorkspaceMessage icon="layers" title="No saved memories">Ask Xerxes to remember a project preference or a way of working.</WorkspaceMessage>}
          {(memory.length > 4 || query) && <Search label="Search memory" value={query} change={setQuery} />}
          {!matching.length && !!query && <NoResults clear={() => setQuery('')} />}
          {matching.map(e => (
            <article className="super-row" key={e.scope + ':' + e.key}>
              <WorkspaceGlyph icon="layers" />
              <div className="super-row__main">
                <div className="super-row__title">{e.key}</div>
                <Meta>{e.kind && <span>{e.kind}</span>}<span>{e.scope === 'global' ? 'All workspaces' : e.scope}</span>{e.updatedAt && <DateLabel value={e.updatedAt} now={now} />}</Meta>
                {e.value.length > 320 ? <details><summary>Read memory</summary><p>{e.value}</p></details> : <p>{e.value.trim() && e.value !== '""' ? e.value : 'No saved text'}</p>}
              </div>
            </article>
          ))}
        </Section>
        {!!schedules.length && <Section title="Scheduled checks" count={schedules.length}>{schedules.map(s => (
          <article key={s.id} className="super-row">
            <WorkspaceGlyph icon="alarmClock" />
            <div className="super-row__main"><div className="super-row__title">{s.prompt || s.id}</div><Meta><Status label={s.enabled ? 'Enabled' : 'Paused'} tone={s.enabled ? 'on' : 'off'} /><span title={s.cron}>{cronInEnglish(s.cron)} {s.timezone}</span>{s.enabled && s.nextRunAt && <span>Next run {new Date(s.nextRunAt).toLocaleString()}</span>}</Meta></div>
          </article>
        ))}</Section>}
      </>}
    </div>
  )
}

const jobFilters = ['All', 'Active', 'Needs review', 'Finished'] as const
const jobGroup = (j: DesktopJobEntry): typeof jobFilters[number] => ['failed', 'escalated'].includes(j.status) || j.blockedBy?.length ? 'Needs review' : ['done', 'completed', 'cancelled'].includes(j.status) ? 'Finished' : 'Active'
const JobInfo = ({ job, now }: { job: DesktopJobEntry; now: number }): ReactElement => (
  <Meta><Status label={job.status} tone={jobGroup(job) === 'Needs review' ? 'warn' : job.status === 'cancelled' ? 'off' : jobGroup(job) === 'Finished' ? 'on' : 'working'} />{job.workspaceLabel && <span>{job.workspaceLabel === 'local' ? 'This Mac' : job.workspaceLabel}</span>}{job.attempts && <span>Attempt {job.attempts}</span>}{job.updatedAt && <DateLabel value={job.updatedAt} now={now} />}</Meta>
)

export function SuperagentJobsPanel({ error, jobs, loading, now, onRefresh, onDraft }: Panel & { jobs: readonly DesktopJobEntry[]; onDraft?: Draft }): ReactElement {
  const [filter, setFilter] = useState<typeof jobFilters[number]>('All'), [query, setQuery] = useState(''), [opened, setOpened] = useState<string | null>(null)
  const { editing: creating, setEditing: setCreating, text: task, setText: setTask, clear } = useSetupDraft('job')
  const field = useRef<HTMLTextAreaElement>(null)
  const current = jobs.find(j => j.id === opened), q = query.trim().toLowerCase()
  const shown = jobs.filter(j => (filter === 'All' || jobGroup(j) === filter) && (!q || [j.title, j.status, j.summary, j.workspaceLabel, ...(j.criteria ?? [])].join(' ').toLowerCase().includes(q)))
  const summary = (j: DesktopJobEntry): string | undefined => j.summary?.trim().replace(/\s+/g, ' ') === j.title.trim().replace(/\s+/g, ' ') ? '' : j.summary
  return (
    <div className="super-page" aria-label="Superagent jobs">
      <PanelHeader title="Jobs" description="Track delegated work and review the evidence for each result." loading={loading} onRefresh={onRefresh}>
        {onDraft && !!jobs.length && <ToggleEditorBtn open={creating} label="New job" onToggle={() => { setCreating(!creating); if (!creating) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {onDraft && (creating || !jobs.length) && (
        <form className="super-editor" onSubmit={e => { e.preventDefault(); if (task.trim()) onDraft('Create a supervised job for this objective: ' + task.trim() + '\nConfirm the workspace and success criteria with me before starting.', clear) }}>
          <textarea ref={field} rows={3} value={task} aria-label="Job objective" placeholder="Describe the job and how you’ll know it’s done…" onChange={e => setTask(e.target.value)} />
          <div className="super-editor__bar"><span>Review the request before sending.</span><button type="submit" className="btn btn--solid" disabled={!task.trim()}>Review in chat <T3Icon name="arrowRight" /></button></div>
        </form>
      )}
      {!jobs.length && loading && <Loading label="jobs" />}
      {!jobs.length && !loading && !error && !onDraft && <WorkspaceMessage icon="workflow" title="No jobs yet">Ask Xerxes to supervise a task in your workspace.</WorkspaceMessage>}
      {jobs.length > 0 && <>
        <Filters<typeof jobFilters[number]> choices={jobFilters} value={filter} onChange={setFilter} label="Filter jobs"><Search label="Search jobs" value={query} change={setQuery} /></Filters>
        {!shown.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
        {shown.length > 0 && <Section title={filter === 'All' ? 'All jobs' : filter} count={shown.length}>{shown.map(j => (
          <article key={j.id} className="super-row">
            <button type="button" className="super-open" aria-haspopup="dialog" onClick={() => setOpened(j.id)}>
              <WorkspaceGlyph icon={jobGroup(j) === 'Finished' ? 'checkCircle' : jobGroup(j) === 'Needs review' ? 'alertCircle' : 'workflow'} />
              <span className="super-row__main"><JobInfo job={j} now={now} /><span className="super-row__title super-objective">{j.title}</span>{summary(j) && <span className="super-excerpt">{summary(j)}</span>}</span>
              <T3Icon name="chevronRight" size={17} />
            </button>
          </article>
        ))}</Section>}
      </>}
      {current && (
        <WorkspaceReader icon="workflow" name="Job details" onClose={() => setOpened(null)} footer={onDraft && <button type="button" className="btn" onClick={() => { setOpened(null); onDraft('Give me a progress update on job ' + current.id + '. Summarize recent evidence, any blockers and the next step.') }}>Ask for an update <T3Icon name="arrowRight" /></button>}>
          <JobInfo job={current} now={now} /><p className="super-prose">{current.title}</p>{summary(current) && <p className="super-prose">{summary(current)}</p>}
          {current.blockedBy?.length ? <p>Waiting on {current.blockedBy.join(', ')}</p> : null}
          {current.criteria?.length ? <><h3>Success criteria</h3><ul>{current.criteria.map((c, i) => <li key={i}>{c}</li>)}</ul></> : null}
          {current.evidence?.length ? <><h3>Evidence</h3>{current.evidence.map((e, i) => <div key={i}><strong>Attempt {e.attempt} · {e.verdict}</strong><p className="super-prose">{e.summary}</p></div>)}</> : null}
          {current.strategy && <p>Strategy · {current.strategy}</p>}<p className="studio-muted">Job ID · {current.id}</p>
        </WorkspaceReader>
      )}
    </div>
  )
}
