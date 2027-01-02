// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { relativeTime } from '../../client/format.js'
import { ActionDialog } from './ActionDialog.js'
import { cronInEnglish } from './desktopRpc.js'
import { elapsedOf } from './duration.js'
import type { DesktopDotEntry, DesktopInboxEntry, DesktopJobEntry, DesktopMemoryEntry, DesktopScheduleEntry, DesktopWatchEntry } from './localSuperagentClient.js'
import { Markdown } from './markdown.js'
import { usePanelDraft } from './panelDrafts.js'
import { SelectField } from './SelectField.js'
import { exactTime, Facts, Lane, LedgerRow, upcoming, type RowTone } from './SuperagentLedger.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph, WorkspaceMessage } from './WorkspaceLibrary.js'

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
/** `openId` is the row that starts open, when Home links straight to one item. */
type Panel = { error?: string | null; loading: boolean; now: number; openId?: string | null; onRefresh(): void }

/** `intro` is the centred first-run page. Opening a view already reads it again, so it needs no refresh button. */
const PanelHeader = ({ title, description, loading, onRefresh, intro = false, children }: { title: string; description: string; intro?: boolean; children?: ReactNode } & Pick<Panel, 'loading' | 'onRefresh'>): ReactElement => (
  <header className="super-page__header">
    <div><h2>{title}</h2><p>{description}</p></div>
    <div className="workspace-buttons">
      {!intro && <button type="button" className="super-refresh" title={'Refresh ' + title} aria-label={'Refresh ' + title} disabled={loading} onClick={onRefresh}>{loading ? <span className="studio-spinner" /> : <T3Icon name="refresh" size={16} />}</button>}
      {children}
    </div>
  </header>
)
const PanelError = ({ message, onRefresh }: { message: string; onRefresh(): void }): ReactElement => (
  <div role="alert" className="notice is-error"><p>{message}</p><button type="button" className="btn" onClick={onRefresh}>Try again</button></div>
)
const Loading = ({ label }: { label: string }): ReactElement => <p className="studio-progress" role="status">Loading {label}…</p>
const Search = ({ label, value, change }: { label: string; value: string; change(v: string): void }): ReactElement => <label className="super-search"><T3Icon name="search" /><input type="search" aria-label={label} placeholder={label + '…'} value={value} onChange={e => change(e.currentTarget.value)} /></label>
/** Lanes already group a short list. Searching and filtering only earn their space on a longer one. */
const FILTER_FROM = 6
/** Below this many items a list still has room to suggest the next one. */
const SUGGEST_BELOW = 4
const Filters = <T extends string>({ choices, value, onChange, label, children }: { choices: readonly T[]; value: T; onChange(v: T): void; label: string; children?: ReactNode }): ReactElement => (
  <div className="super-filters"><div role="group" aria-label={label} className="super-options">{choices.map(c => <button key={c} type="button" aria-pressed={value === c} onClick={() => onChange(c)}>{c}</button>)}</div>{children}</div>
)
const NoResults = ({ clear }: { clear(): void }): ReactElement => <div className="super-none"><span role="status">No matches for these filters</span><button type="button" className="btn" onClick={clear}>Clear filters</button></div>
const ToggleEditorBtn = ({ open, label, onToggle }: { open: boolean; label: string; onToggle(): void }): ReactElement => <button type="button" className={open ? 'btn' : 'btn btn--solid'} onClick={onToggle}>{!open && <T3Icon name="plus" />}{open ? 'Close editor' : label}</button>
const Actions = ({ children }: { children: ReactNode }): ReactElement => <div className="xrow__actions">{children}</div>
const Report = ({ label, text }: { label: string; text: string }): ReactElement => <div className="xrow__report"><h4>{label}</h4><p>{text}</p></div>
const sentence = (v: string): string => v ? v[0]!.toUpperCase() + v.slice(1).replaceAll('_', ' ') : v
const ago = (iso: string | undefined, now: number): string => iso ? relativeTime(iso, now) : ''
export const workspaceOf = (label: string | undefined): string => label === undefined ? '' : label === 'local' ? 'This computer' : label

const checks = [{ value: 'hourly', label: 'Every hour' }, { value: 'daily', label: 'Daily at 09:00' }, { value: 'weekdays', label: 'Weekdays at 09:00' }, { value: 'weekly', label: 'Mondays at 09:00' }]
export const satrapStarters = [
  { title: 'Repository digest', icon: 'gitBranch', frequency: 'weekdays', description: 'Summarize commits, new issues and open reviews', prompt: 'Summarize recent commits, issues and open reviews in my repository. Highlight anything waiting on me.' },
  { title: 'Release tracker', icon: 'layers', frequency: 'daily', description: 'Catch new releases and flag breaking changes', prompt: 'Track releases of a dependency I choose. Report new versions, breaking changes and relevant migration notes.' },
  { title: 'CI monitor', icon: 'activity', frequency: 'hourly', description: 'Report failed builds and when they recover', prompt: 'Check the latest CI runs for my repository. Tell me when a build fails or recovers, with a link to the relevant run.' },
  { title: 'Weekly review', icon: 'checkCircle', frequency: 'weekly', description: 'Collect completed work and unresolved blockers', prompt: 'Review the past week of project activity. Summarize completed work, unresolved blockers and decisions I need to make.' },
] as const
const cadence = (v: string): string => checks.find(i => i.value === v)?.label ?? 'Daily at 09:00'
interface Starter { readonly title: string; readonly icon: T3IconName; readonly description: string; readonly prompt: string; readonly frequency?: string }
const watchStarters: readonly Starter[] = [
  { title: 'New releases', icon: 'layers', frequency: 'daily', description: 'Hear about each new version of a project', prompt: 'new releases of ' },
  { title: 'Issues and pull requests', icon: 'gitBranch', frequency: 'hourly', description: 'Follow what people open in a repository', prompt: 'new issues and pull requests in ' },
  { title: 'Status page', icon: 'activity', frequency: 'hourly', description: 'Know when a service goes down or recovers', prompt: 'the status page at https://' },
  { title: 'Any web page', icon: 'globe', frequency: 'daily', description: 'Catch edits to docs, pricing or a changelog', prompt: 'changes to the page at https://' },
]
const jobStarters: readonly Starter[] = [
  { title: 'Fix a failing test', icon: 'activity', description: 'Find the cause, fix it and show the test passing', prompt: 'Find and fix the failing tests in my project. It is done when the full suite passes and the cause is explained.' },
  { title: 'Upgrade a dependency', icon: 'layers', description: 'Move to the new version and handle breaking changes', prompt: 'Upgrade a dependency I choose to its latest version. It is done when breaking changes are handled and all checks pass.' },
  { title: 'Review a branch', icon: 'gitBranch', description: 'Look for bugs, risks and missing tests', prompt: 'Review a branch I choose against its base. It is done when every finding names the file, the risk and a suggested fix.' },
  { title: 'Finish a cleanup', icon: 'checkCircle', description: 'Remove dead code without changing behavior', prompt: 'Remove dead code and duplication from a module I choose. It is done when behavior is unchanged and all checks pass.' },
]
const inboxStarters: readonly Starter[] = [
  { title: 'What changed today', icon: 'activity', description: 'Finished work, new commits and updates', prompt: 'What changed across my tasks and projects today?' },
  { title: 'What is waiting on me', icon: 'checkCircle', description: 'Open questions, approvals and reviews', prompt: 'What is waiting on me right now? List open questions, approvals and reviews.' },
  { title: 'What went wrong', icon: 'search', description: 'Failures from this week and what caused them', prompt: 'What failed this week, and what caused each failure?' },
]
const Starters = ({ title, items, onPick }: { title: string; items: readonly Starter[]; onPick(s: Starter): void }): ReactElement => <Lane title={title}>{items.map(s => (
  <button key={s.title} type="button" className="xrow xrow--start" onClick={() => onPick(s)}>
    <T3Icon name={s.icon} size={18} /><span className="xrow__title">{s.title}<small>{s.description}</small></span>{s.frequency && <span className="xrow__time">{cadence(s.frequency)}</span>}
  </button>
))}</Lane>

const CheckEditor = ({ children, schedule, setSchedule, onReview, disabled }: { children: ReactNode; schedule: string; setSchedule(v: string): void; onReview(): void; disabled: boolean }): ReactElement => (
  <form className="super-editor" onSubmit={e => { e.preventDefault(); if (!disabled) onReview() }}>
    {children}
    <div className="super-editor__bar">
      <div className="workspace-buttons"><T3Icon name="alarmClock" /><SelectField ariaLabel="Check frequency" listLabel="Check frequency" options={checks} value={schedule} onChange={setSchedule} /></div>
      <button type="submit" className="btn btn--solid" disabled={disabled}>Review in chat</button>
    </div>
  </form>
)

const dotLanes = [['active', 'Active'], ['paused', 'Paused'], ['retired', 'Retired']] as const

export function SuperagentAgentsPanel({ error, dots, activeDotId, loading, now, openId, onSelectDot, onControlDot, onRefresh, onAskSpawn }: Panel & {
  dots: readonly DesktopDotEntry[]; activeDotId: string | null; onSelectDot(dotId: string | null): void; onControlDot(dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now'): void; onAskSpawn: Draft
}): ReactElement {
  const { editing, setEditing, text: task, setText: setTask, schedule, setSchedule, clear } = useSetupDraft('satrap')
  const field = useRef<HTMLTextAreaElement>(null), [retiring, setRetiring] = useState<DesktopDotEntry | null>(null)
  return (
    <div className="super-page" data-intro={!dots.length || undefined} aria-label="Superagent satraps">
      {retiring && (
        <ActionDialog title={`Retire ${retiring.name}?`} confirmLabel="Retire" destructive onCancel={() => setRetiring(null)} onConfirm={() => {
          setRetiring(null); if (activeDotId === retiring.id) onSelectDot(null)
          onControlDot(retiring.id, 'retire')
        }}><p>It stops checking and leaves this list. You can’t resume it later. Reports already in your inbox stay there.</p></ActionDialog>
      )}
      <PanelHeader title="Satraps" description="Agents that repeat a task, remember earlier checks and report changes to your inbox" intro={!dots.length} loading={loading} onRefresh={onRefresh}>
        {dots.length > 0 && <ToggleEditorBtn open={editing} label="New Satrap" onToggle={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {(editing || !dots.length) && <>
        <CheckEditor schedule={schedule} setSchedule={setSchedule} disabled={!task.trim()} onReview={() => onAskSpawn('Create a persistent Satrap. ' + task.trim() + '\nSchedule: ' + cadence(schedule) + '. Confirm the source and time zone with me before starting.', clear)}>
          <textarea ref={field} rows={3} value={task} aria-label="Satrap instructions" placeholder="What should this Satrap check for you?" onChange={e => setTask(e.target.value)} />
        </CheckEditor>
        <Starters title="Templates" items={satrapStarters} onPick={s => { if (s.frequency) setSchedule(s.frequency); setTask(s.prompt); field.current?.focus() }} />
      </>}
      {loading && !dots.length && <Loading label="Satraps" />}
      <div className="super-board">{dotLanes.map(([status, title]) => {
        const group = dots.filter(d => d.status === status)
        return group.length > 0 && <Lane key={status} title={title}>{group.map(d => (
          <LedgerRow key={d.id} open={d.id === openId} tone={status === 'active' ? 'done' : 'off'} title={d.name} preview={d.lastSummary || d.role} detail={d.cadenceCron ? cronInEnglish(d.cadenceCron) : 'On request'}
            time={status === 'active' && d.nextWakeAt ? upcoming(Date.parse(d.nextWakeAt), now) : ago(d.lastWakeAt, now)}>
            <p>{d.role}</p>
            {d.lastSummary && <Report label="Latest report" text={d.lastSummary} />}
            <Facts items={[['Last check', d.lastWakeAt && exactTime(d.lastWakeAt)], ['Next check', status === 'active' && d.nextWakeAt ? exactTime(d.nextWakeAt) : undefined], ['Checks', `${d.wakeCount} (${d.silentTicks} with nothing new)`], ['Memories', d.memoryCount]]} />
            <Actions>
              <button type="button" className="btn" onClick={() => onSelectDot(d.id)}>{activeDotId === d.id ? 'Return to chat' : 'Chat'}</button>
              {status !== 'retired' && <>
                <button type="button" className="btn" disabled={loading} onClick={() => onControlDot(d.id, 'wake_now')}>Check now</button>
                <button type="button" className="btn" disabled={loading} onClick={() => onControlDot(d.id, status === 'paused' ? 'resume' : 'pause')}>{status === 'paused' ? 'Resume' : 'Pause'}</button>
                <button type="button" className="btn" disabled={loading} onClick={() => setRetiring(d)}>Retire…</button>
              </>}
            </Actions>
          </LedgerRow>
        ))}</Lane>
      })}</div>
      {!editing && dots.length > 0 && dots.length < SUGGEST_BELOW && <Starters title="Add another" items={satrapStarters} onPick={s => { if (s.frequency) setSchedule(s.frequency); setTask(s.prompt); setEditing(true); requestAnimationFrame(() => field.current?.focus()) }} />}
    </div>
  )
}

const inboxGroups = ['Needs review', 'New updates', 'Already read'] as const, inboxFilters = ['All', 'Unread', 'Needs review'] as const
export const inboxGroup = (i: DesktopInboxEntry): typeof inboxGroups[number] => i.read ? 'Already read' : (['error', 'alert', 'decision'].includes(i.kind) || ['high', 'urgent'].includes(i.priority) ? 'Needs review' : 'New updates')
/** Older runtimes sign the main thread's reports as "superagent" or "Xerxes". */
export const inboxSource = (i: DesktopInboxEntry): string => /^(?:superagent|xerxes)$/i.test(i.sourceName) ? 'Superagent' : i.sourceName
/** The first line of prose, without its Markdown marks. */
const inboxPreview = (body: string): string => (body.split('\n').find(l => l.trim() && !/^\s*#/.test(l)) ?? '').replace(/[*_`>]+/g, '').trim().slice(0, 200)
const inboxTone = (i: DesktopInboxEntry): RowTone => i.read ? 'off' : i.kind === 'error' ? 'failed' : inboxGroup(i) === 'Needs review' ? 'needs' : 'new'

export function SuperagentInboxPanel({ error, items, unreadCount, loading, now, openId, onMarkRead, onGenerateBriefing, onRefresh, onDraft }: Panel & { items: readonly DesktopInboxEntry[]; unreadCount: number; onMarkRead(target: string): void; onGenerateBriefing(): void; onDraft?: Draft }): ReactElement {
  const [filter, setFilter] = useState<typeof inboxFilters[number]>('All'), [query, setQuery] = useState('')
  const q = query.trim().toLowerCase()
  const matching = items.filter(i => (filter !== 'Unread' || !i.read) && (filter !== 'Needs review' || inboxGroup(i) === 'Needs review') && (!q || [i.title, i.sourceName, i.kind, i.body].some(v => v.toLowerCase().includes(q))))
  const intro = !items.length && !loading && !error
  return (
    <div className="super-page" data-intro={intro || undefined} aria-label="Superagent inbox">
      <PanelHeader title={intro ? 'Your inbox is clear' : 'Inbox'} description={intro ? 'New reports and decisions appear here. Generate a briefing to catch up on current work' : unreadCount ? unreadCount + ' unread' : 'Briefings, findings and requests from your agents'} intro={intro} loading={loading} onRefresh={onRefresh}>
        {unreadCount > 0 && <button type="button" className="btn" disabled={loading} onClick={() => onMarkRead('all')}>Mark all read</button>}
        <button type="button" className="btn btn--solid" onClick={onGenerateBriefing}>Generate briefing in chat</button>
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {!items.length ? (error ? null : loading ? <Loading label="inbox" /> : onDraft ? <Starters title="Or ask" items={inboxStarters} onPick={s => onDraft(s.prompt)} /> : null) : <>
        {items.length >= FILTER_FROM && <Filters<typeof inboxFilters[number]> choices={inboxFilters} label="Filter inbox" value={filter} onChange={setFilter}><Search label="Search inbox" value={query} change={setQuery} /></Filters>}
        {!matching.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
        <div className="super-board">{inboxGroups.map(title => {
          const group = matching.filter(i => inboxGroup(i) === title)
          return group.length > 0 && <Lane key={title} title={title}>{group.map(i => (
            <LedgerRow key={i.id} open={i.id === openId} tone={inboxTone(i)} title={i.title} preview={inboxPreview(i.body)} detail={inboxSource(i)} time={ago(i.createdAt, now)}>
              {i.body ? <div className="super-report"><Markdown text={i.body} className="msg__text" /></div> : <p>No additional details</p>}
              <Facts items={[['Type', sentence(i.kind)], ['Received', exactTime(i.createdAt)]]} />
              {(onDraft || !i.read) && <Actions>
                {onDraft && <button type="button" className="btn" onClick={() => onDraft(`About “${i.title}” from ${inboxSource(i)}: `)}>Reply in chat</button>}
                {!i.read && <button type="button" className="btn" disabled={loading} onClick={() => onMarkRead(i.id)}>Mark read</button>}
              </Actions>}
            </LedgerRow>
          ))}</Lane>
        })}</div>
      </>}
    </div>
  )
}

const watchDetail = (w: DesktopWatchEntry): string => !w.enabled ? 'Paused' : w.lastError ? 'Last check failed' : w.kind === 'webhook' ? 'When notified' : `Every ${elapsedOf(w.cadenceSeconds)}`

const scheduleDetail = (s: DesktopScheduleEntry): string => s.autoPaused ? 'Paused after repeated failures' : !s.enabled ? 'Paused' : s.lastError ? 'Last check failed' : cronInEnglish(s.cron)

export function SuperagentWatchesPanel({ error, watches, memory, schedules, loading, now, openId, onControlWatch, onControlSchedule, onRefresh, onDraft }: Panel & {
  watches: readonly DesktopWatchEntry[]; memory: readonly DesktopMemoryEntry[]; schedules: readonly DesktopScheduleEntry[]
  onControlWatch(watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean): void; onDraft?: Draft
  onControlSchedule(scheduleId: string, action: 'toggle' | 'remove', enabled?: boolean): void
}): ReactElement {
  const { editing, setEditing, text: target, setText: setTarget, schedule: freq, setSchedule: setFreq, clear } = useSetupDraft('watch')
  const [query, setQuery] = useState(''), [removing, setRemoving] = useState<DesktopWatchEntry | null>(null)
  const [removingSchedule, setRemovingSchedule] = useState<DesktopScheduleEntry | null>(null)
  const id = useId(), field = useRef<HTMLInputElement>(null)
  const matching = memory.filter(i => [i.key, i.value, i.kind, i.scope].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const intro = Boolean(onDraft) && !watches.length && !schedules.length && !memory.length
  return (
    <div className="super-page" data-intro={intro || undefined} aria-label="Superagent watches and memory">
      {removing && (
        <ActionDialog title={`Remove ${removing.name}?`} confirmLabel="Remove" destructive onCancel={() => setRemoving(null)} onConfirm={() => { setRemoving(null); onControlWatch(removing.id, 'remove') }}>
          <p>Superagent stops checking this source and deletes its check history. Reports already in your inbox stay there.</p>
        </ActionDialog>
      )}
      {removingSchedule && (
        <ActionDialog title={`Remove ${removingSchedule.prompt || 'this schedule'}?`} confirmLabel="Remove" destructive onCancel={() => setRemovingSchedule(null)} onConfirm={() => { setRemovingSchedule(null); onControlSchedule(removingSchedule.id, 'remove') }}>
          <p>Superagent stops running this check. Messages it already sent stay in your chat.</p>
        </ActionDialog>
      )}
      <PanelHeader title="Watches & memory" description="Sources Superagent follows for you, and what it remembers" intro={intro} loading={loading} onRefresh={onRefresh}>
        {onDraft && !!watches.length && <ToggleEditorBtn open={editing} label="New watch" onToggle={() => { setEditing(!editing); if (!editing) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {onDraft && (editing || !watches.length) && <>
        <CheckEditor schedule={freq} setSchedule={setFreq} disabled={!target.trim()} onReview={() => onDraft('Set up a watch for ' + target.trim() + '. Check frequency: ' + cadence(freq) + '. Report meaningful changes to my inbox. Confirm the source and timing before starting.', clear)}>
          <div className="super-source"><WorkspaceGlyph icon="globe" /><div><label htmlFor={id}>Watch a source</label><input id={id} ref={field} type="text" spellCheck={false} autoComplete="off" placeholder="GitHub owner/repository or a public web address" value={target} onChange={e => setTarget(e.target.value)} /></div></div>
        </CheckEditor>
        <Starters title="Ideas" items={watchStarters} onPick={s => { if (s.frequency) setFreq(s.frequency); setTarget(s.prompt); field.current?.focus() }} />
      </>}
      {loading && !watches.length && !memory.length && !schedules.length ? <Loading label="watches and memory" /> : <div className="super-board">
        {!!watches.length && <Lane title="Sources">{watches.map(w => (
          <LedgerRow key={w.id} open={w.id === openId} tone={!w.enabled ? 'off' : w.lastError ? 'failed' : 'done'} title={w.name} preview={w.lastError || w.lastPreview || w.target} detail={watchDetail(w)} time={ago(w.lastCheckAt, now)}>
            <p>{w.target}</p>
            {w.lastError && <p className="studio-error">{w.lastError}</p>}
            {w.lastPreview && <Report label="Latest change" text={w.lastPreview} />}
            <Facts items={[['Last check', w.lastCheckAt && exactTime(w.lastCheckAt)], ['Checks', w.checkCount], ['Changes found', w.changeCount]]} />
            <Actions>
              <button type="button" className="btn" disabled={loading} onClick={() => onControlWatch(w.id, 'check_now')}>Check now</button>
              <button type="button" className="btn" disabled={loading} onClick={() => onControlWatch(w.id, 'toggle', !w.enabled)}>{w.enabled ? 'Pause' : 'Resume'}</button>
              <button type="button" className="btn" disabled={loading} onClick={() => setRemoving(w)}>Remove…</button>
            </Actions>
          </LedgerRow>
        ))}</Lane>}
        {!!schedules.length && <Lane title="Scheduled">{schedules.map(s => (
          <LedgerRow key={s.id} open={s.id === openId} tone={s.autoPaused || (s.enabled && s.lastError) ? 'failed' : s.enabled ? 'done' : 'off'} title={s.prompt || 'Scheduled check'} detail={scheduleDetail(s)} time={s.enabled && s.nextRunAt ? upcoming(Date.parse(s.nextRunAt), now) : ''}>
            {s.lastError && <p className="studio-error">{s.lastError}</p>}
            <Facts items={[['Repeats', cronInEnglish(s.cron)], ['Time zone', s.timezone], ['Next run', s.enabled && s.nextRunAt ? exactTime(s.nextRunAt) : undefined]]} />
            <Actions>
              <button type="button" className="btn" disabled={loading} onClick={() => onControlSchedule(s.id, 'toggle', !s.enabled)}>{s.enabled ? 'Pause' : 'Resume'}</button>
              <button type="button" className="btn" disabled={loading} onClick={() => setRemovingSchedule(s)}>Remove…</button>
            </Actions>
          </LedgerRow>
        ))}</Lane>}
        <Lane title="Memory">
          {!error && !memory.length && <p className="xlane__empty">Nothing saved yet. Ask Superagent to remember a preference or a way of working.</p>}
          {(memory.length >= FILTER_FROM || query) && <Search label="Search memory" value={query} change={setQuery} />}
          {!matching.length && !!query && <NoResults clear={() => setQuery('')} />}
          {matching.map(e => {
            const value = e.value.trim() && e.value !== '""' ? e.value : 'No saved text'
            return <LedgerRow key={e.scope + ':' + e.key} tone="off" title={e.key} preview={value} detail={e.scope === 'global' ? 'All projects' : e.scope} time={ago(e.updatedAt, now)}>
              <p className="super-prose">{value}</p>
              <Facts items={[['Type', e.kind && sentence(e.kind)], ['Used in', e.scope === 'global' ? 'All projects' : e.scope]]} />
            </LedgerRow>
          })}
        </Lane>
      </div>}
      {onDraft && !editing && watches.length > 0 && watches.length < SUGGEST_BELOW && <Starters title="Watch something else" items={watchStarters} onPick={s => { if (s.frequency) setFreq(s.frequency); setTarget(s.prompt); setEditing(true); requestAnimationFrame(() => field.current?.focus()) }} />}
    </div>
  )
}

const jobGroups = ['Needs review', 'Active', 'Finished'] as const, jobFilters = ['All', ...jobGroups] as const
export const jobGroup = (j: DesktopJobEntry): typeof jobGroups[number] => ['failed', 'escalated'].includes(j.status) ? 'Needs review' : ['done', 'completed', 'cancelled'].includes(j.status) ? 'Finished' : 'Active'
const jobTone = (j: DesktopJobEntry): RowTone => j.status === 'failed' ? 'failed' : jobGroup(j) === 'Needs review' ? 'needs' : j.status === 'cancelled' ? 'off' : jobGroup(j) === 'Finished' ? 'done' : j.blockedBy?.length ? 'next' : 'working'
const jobDetail = (j: DesktopJobEntry): string => j.status === 'failed' ? 'Failed' : j.status === 'escalated' ? 'Needs a decision' : j.blockedBy?.length ? 'Waiting on another job' : j.status === 'cancelled' ? 'Cancelled' : workspaceOf(j.workspaceLabel)
const flat = (v: string): string => v.trim().replace(/\s+/g, ' ')

export function SuperagentJobsPanel({ error, jobs, loading, now, openId, onRefresh, onDraft }: Panel & { jobs: readonly DesktopJobEntry[]; onDraft?: Draft }): ReactElement {
  const [filter, setFilter] = useState<typeof jobFilters[number]>('All'), [query, setQuery] = useState('')
  const { editing: creating, setEditing: setCreating, text: task, setText: setTask, clear } = useSetupDraft('job')
  const field = useRef<HTMLTextAreaElement>(null)
  const q = query.trim().toLowerCase()
  const shown = jobs.filter(j => (filter === 'All' || jobGroup(j) === filter) && (!q || [j.title, j.status, j.summary, j.workspaceLabel, ...(j.criteria ?? [])].join(' ').toLowerCase().includes(q)))
  return (
    <div className="super-page" data-intro={!jobs.length || undefined} aria-label="Superagent jobs">
      <PanelHeader title="Jobs" description="Work you handed over, with the evidence for each result" intro={!jobs.length} loading={loading} onRefresh={onRefresh}>
        {onDraft && !!jobs.length && <ToggleEditorBtn open={creating} label="New job" onToggle={() => { setCreating(!creating); if (!creating) requestAnimationFrame(() => field.current?.focus()) }} />}
      </PanelHeader>
      {error && <PanelError message={error} onRefresh={onRefresh} />}
      {onDraft && (creating || !jobs.length) && <>
        <form className="super-editor" onSubmit={e => { e.preventDefault(); if (task.trim()) onDraft('Create a supervised job for this objective: ' + task.trim() + '\nConfirm the workspace and success criteria with me before starting.', clear) }}>
          <textarea ref={field} rows={3} value={task} aria-label="Job objective" placeholder="Describe the job and how you’ll know it’s done…" onChange={e => setTask(e.target.value)} />
          <div className="super-editor__bar"><span>You can edit the request before sending it</span><button type="submit" className="btn btn--solid" disabled={!task.trim()}>Review in chat</button></div>
        </form>
        <Starters title="Ideas" items={jobStarters} onPick={s => { setTask(s.prompt); field.current?.focus() }} />
      </>}
      {!jobs.length && loading && <Loading label="jobs" />}
      {!jobs.length && !loading && !error && !onDraft && <WorkspaceMessage icon="workflow" title="No jobs yet">Ask Superagent to supervise a task in your project.</WorkspaceMessage>}
      {jobs.length > 0 && <>
        {jobs.length >= FILTER_FROM && <Filters<typeof jobFilters[number]> choices={jobFilters} value={filter} onChange={setFilter} label="Filter jobs"><Search label="Search jobs" value={query} change={setQuery} /></Filters>}
        {!shown.length && <NoResults clear={() => { setQuery(''); setFilter('All') }} />}
        <div className="super-board">{jobGroups.map(title => {
          const group = shown.filter(j => jobGroup(j) === title)
          return group.length > 0 && <Lane key={title} title={title}>{group.map(j => (
            <LedgerRow key={j.id} open={j.id === openId} tone={jobTone(j)} title={j.title} preview={j.evidence?.at(-1)?.summary ?? j.criteria?.join(', ') ?? ''} detail={jobDetail(j)} time={ago(j.updatedAt, now)}>
              {j.summary && flat(j.summary) !== flat(j.title) && <p className="super-prose">{j.summary}</p>}
              {j.criteria?.length ? <div className="xrow__report"><h4>Success criteria</h4><ul>{j.criteria.map((c, i) => <li key={i}>{c}</li>)}</ul></div> : null}
              {j.evidence?.map((e, i) => <Report key={i} label={`Attempt ${e.attempt}${e.verdict ? `: ${e.verdict}` : ''}`} text={e.summary} />)}
              <Facts items={[['Status', sentence(j.status)], ['Project', workspaceOf(j.workspaceLabel)], ['Attempt', j.attempts], ['Waiting on', j.blockedBy?.join(', ')], ['Strategy', j.strategy], ['Job ID', j.id]]} />
              {onDraft && <Actions><button type="button" className="btn" onClick={() => onDraft('Give me a progress update on job ' + j.id + '. Summarize recent evidence, any blockers and the next step.')}>Ask for an update</button></Actions>}
            </LedgerRow>
          ))}</Lane>
        })}</div>
        {onDraft && !creating && jobs.length < SUGGEST_BELOW && <Starters title="Hand over another" items={jobStarters} onPick={s => { setTask(s.prompt); setCreating(true); requestAnimationFrame(() => field.current?.focus()) }} />}
      </>}
    </div>
  )
}
