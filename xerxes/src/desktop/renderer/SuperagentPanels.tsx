// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Calm, Paseo-aligned panels for Xerxes Superagent's Dot-class autonomous OS
 * inside Desktop & VS Code: Agents (persistent child Dots), Proactive Inbox &
 * Briefings, World Watchers + Operator Memory + Schedules, and Jobs.
 */

import { useId, useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import { Icon } from './Icon.js'
import { Markdown } from './markdown.js'
import type {
  DesktopDotEntry,
  DesktopInboxEntry,
  DesktopJobEntry,
  DesktopMemoryEntry,
  DesktopScheduleEntry,
  DesktopWatchEntry,
} from './localSuperagentClient.js'

function dotStatusTone(status: DesktopDotEntry['status']): 'on' | 'warn' | 'off' {
  if (status === 'active') return 'on'
  if (status === 'paused') return 'warn'
  return 'off'
}

function inboxTone(kind: DesktopInboxEntry['kind'], priority: DesktopInboxEntry['priority']): 'warn' | 'error' | 'on' | 'off' {
  if (kind === 'error' || priority === 'urgent') return 'error'
  if (kind === 'alert' || kind === 'decision' || priority === 'high') return 'warn'
  if (kind === 'briefing') return 'on'
  return 'off'
}

const INBOX_GROUPS = [
  { title: 'Needs review', kind: 'review' },
  { title: 'New updates', kind: 'new' },
  { title: 'Already read', kind: 'read' },
] as const

export function SuperagentAgentsPanel({
  dots,
  activeDotId,
  loading,
  now,
  onSelectDot,
  onControlDot,
  onRefresh,
  onAskSpawn,
}: {
  readonly dots: readonly DesktopDotEntry[]
  readonly activeDotId: string | null
  readonly loading: boolean
  readonly now: number
  readonly onSelectDot: (dotId: string | null) => void
  readonly onControlDot: (dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now') => void
  readonly onRefresh: () => void
  readonly onAskSpawn: () => void
}): ReactElement {
  return (
    <div className="xpanel" aria-label="Superagent satraps">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Satraps</h2>
          <p className="xpanel__sub">Satraps check their assigned work on a schedule. Each keeps its own memory and reports when something changes.</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
          <button type="button" className="btn btn--solid" onClick={onAskSpawn}>Create in chat</button>
        </div>
      </div>

      {dots.length === 0 ? (
        <div className="xpanel__empty">
          <p>{loading ? 'Loading satraps…' : 'No satraps commissioned yet.'}</p>
          <p className="xpanel__hint">Ask XERXES to commission a persistent Satrap for a repo, release train, cluster, or daily check-in.</p>
        </div>
      ) : (
        <ul className="xlist">
          {dots.map(dot => {
            const selected = activeDotId === dot.id
            const paused = dot.status === 'paused'
            return (
              <li key={dot.id} className={`xlist__row${selected ? ' is-selected' : ''}`}>
                <div className="xlist__main">
                  <div className="xlist__titleline">
                    <span className="xlist__dot" data-tone={dotStatusTone(dot.status)} aria-hidden="true" />
                    <span className="xlist__title">{dot.name}</span>
                    <span className="xlist__meta">{dot.status}</span>
                    {dot.cadenceCron ? <span className="xlist__meta xlist__mono">{dot.cadenceCron}</span> : null}
                  </div>
                  <p className="xlist__desc">{dot.role}</p>
                  <p className="xlist__foot">
                    <span>{dot.memoryCount} memories</span>
                    <span>·</span>
                    <span>{dot.wakeCount} wakes ({dot.silentTicks} quiet)</span>
                    {dot.lastWakeAt ? <><span>·</span><span>last wake {relativeTime(dot.lastWakeAt, now)}</span></> : null}
                  </p>
                </div>
                <div className="xlist__controls">
                  <button type="button" className="btn" onClick={() => onSelectDot(dot.id)}>
                    {selected ? 'Open chat' : 'Chat'}
                  </button>
                  {dot.status !== 'retired' ? (
                    <>
                      <button type="button" className="btn" onClick={() => onControlDot(dot.id, 'wake_now')}>Wake</button>
                      <button type="button" className="btn" onClick={() => onControlDot(dot.id, paused ? 'resume' : 'pause')}>
                        {paused ? 'Resume' : 'Pause'}
                      </button>
                    </>
                  ) : null}
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

export function SuperagentInboxPanel({
  items,
  unreadCount,
  loading,
  now,
  onMarkRead,
  onGenerateBriefing,
  onRefresh,
}: {
  readonly items: readonly DesktopInboxEntry[]
  readonly unreadCount: number
  readonly loading: boolean
  readonly now: number
  readonly onMarkRead: (target: string) => void
  readonly onGenerateBriefing: () => void
  readonly onRefresh: () => void
}): ReactElement {
  const [toggledIds, setToggledIds] = useState<Readonly<Record<string, boolean>>>({})
  const inboxId = useId()
  const toggleItem = (id: string, currentlyOpen: boolean): void => {
    setToggledIds(prev => ({ ...prev, [id]: !currentlyOpen }))
  }
  const grouped: Record<(typeof INBOX_GROUPS)[number]['kind'], DesktopInboxEntry[]> = { review: [], new: [], read: [] }
  for (const item of items) {
    const tone = inboxTone(item.kind, item.priority)
    grouped[item.read ? 'read' : tone === 'warn' || tone === 'error' ? 'review' : 'new'].push(item)
  }
  return (
    <div className="xpanel xpanel--inbox" aria-label="Superagent inbox">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Inbox</h2>
          <p className="xpanel__sub" role="status">{loading && !items.length ? 'Checking for updates…' : unreadCount === 0 ? 'No unread items' : `${unreadCount} unread${grouped.review.length > 0 ? ` · ${grouped.review.length} need review` : ''}`}</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
          {unreadCount > 0 ? (
            <button type="button" className="btn" onClick={() => onMarkRead('all')}>Mark all read</button>
          ) : null}
          <button type="button" className="btn btn--solid" onClick={onGenerateBriefing}>Generate briefing in chat</button>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="xpanel__empty">
          <p>{loading ? 'Loading inbox…' : 'Your inbox is clear.'}</p>
          <p className="xpanel__hint">Quiet wakes stay silent. Only real changes, briefings, and items needing your decision land here.</p>
        </div>
      ) : INBOX_GROUPS.map(({ title, kind }) => grouped[kind].length > 0 && (
        <section key={kind} className="xpanel__section" aria-label={title}>
          <h3 className="xpanel__section-title">{title}</h3>
          <ul className="xlist">
            {grouped[kind].map((item, idx) => {
              const defaultOpen = items.length === 1 || idx === 0 || !item.read
              const isOpen = toggledIds[item.id] ?? defaultOpen
              const detailsId = `${inboxId}-${kind}-${idx}`
              return (
                <li key={item.id} className={`xlist__row xlist__row--inbox${item.read ? '' : ' is-unread'}`}>
                  <div className="xlist__head">
                    <div className="xlist__main">
                      <div className="xlist__titleline">
                        <span className="xlist__dot" data-tone={item.read ? 'off' : inboxTone(item.kind, item.priority)} aria-hidden="true" />
                        <span className="xlist__title">{item.title}</span>
                      </div>
                      <div className="xlist__byline">
                        <span className="xlist__kind">{item.kind}</span>
                        <span aria-hidden="true">·</span>
                        <span>{item.sourceName}</span>
                        <span aria-hidden="true">·</span>
                        <time dateTime={item.createdAt}>{relativeTime(item.createdAt, now)}</time>
                      </div>
                    </div>
                    <div className="xlist__controls">
                      {item.body && items.length > 1 ? (
                        <button type="button" className="btn" aria-expanded={isOpen} aria-controls={detailsId} onClick={() => toggleItem(item.id, isOpen)}>
                          {isOpen ? 'Hide details' : 'Show details'}
                        </button>
                      ) : null}
                      {!item.read ? (
                        <button type="button" className="btn" onClick={() => onMarkRead(item.id)}>
                          <Icon name="check" size={12} />
                          <span>Mark read</span>
                        </button>
                      ) : null}
                    </div>
                  </div>
                  {item.body ? <div id={detailsId} className="xlist__body" hidden={!isOpen}>{isOpen ? <Markdown text={item.body} className="msg__text" /> : null}</div> : null}
                </li>
              )
            })}
          </ul>
        </section>
      ))}
    </div>
  )
}

export function SuperagentWatchesPanel({
  watches,
  memory,
  schedules,
  loading,
  now,
  onControlWatch,
  onRefresh,
}: {
  readonly watches: readonly DesktopWatchEntry[]
  readonly memory: readonly DesktopMemoryEntry[]
  readonly schedules: readonly DesktopScheduleEntry[]
  readonly loading: boolean
  readonly now: number
  readonly onControlWatch: (watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean) => void
  readonly onRefresh: () => void
}): ReactElement {
  return (
    <div className="xpanel" aria-label="Superagent watches and memory">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Watches &amp; memory</h2>
          <p className="xpanel__sub">Review changes to the sources you follow and the preferences XERXES remembers.</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
        </div>
      </div>

      <section className="xpanel__section">
        <h3 className="xpanel__section-title">World watches ({watches.length})</h3>
        {watches.length === 0 ? (
          <p className="xpanel__hint">{loading ? 'Loading watches…' : 'No external watches yet. Ask XERXES to watch a GitHub repo or web page.'}</p>
        ) : (
          <ul className="xlist">
            {watches.map(watch => (
              <li key={watch.id} className="xlist__row">
                <div className="xlist__main">
                  <div className="xlist__titleline">
                    <span className="xlist__dot" data-tone={watch.lastError ? 'warn' : watch.enabled ? 'on' : 'off'} aria-hidden="true" />
                    <span className="xlist__title">{watch.name}</span>
                    <span className="xlist__meta">{watch.kind}</span>
                    <span className="xlist__meta xlist__mono">{Math.round(watch.cadenceSeconds / 60)}m</span>
                  </div>
                  <p className="xlist__desc xlist__mono">{watch.target}</p>
                  <p className="xlist__foot">
                    <span>{watch.checkCount} checks</span>
                    <span>·</span>
                    <span>{watch.changeCount} changes</span>
                    {watch.lastCheckAt ? <><span>·</span><span>checked {relativeTime(watch.lastCheckAt, now)}</span></> : null}
                    {watch.lastError ? <><span>·</span><span className="xlist__err">{watch.lastError}</span></> : null}
                  </p>
                </div>
                <div className="xlist__controls">
                  <button type="button" className="btn" onClick={() => onControlWatch(watch.id, 'check_now')}>Check now</button>
                  <button type="button" className="btn" onClick={() => onControlWatch(watch.id, 'toggle', !watch.enabled)}>
                    {watch.enabled ? 'Pause' : 'Resume'}
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="xpanel__section">
        <h3 className="xpanel__section-title">Operator memory ({memory.length})</h3>
        {memory.length === 0 ? (
          <p className="xpanel__hint">{loading ? 'Loading saved preferences…' : 'No saved preferences yet'}</p>
        ) : (
          <ul className="xlist">
            {memory.map(entry => (
              <li key={`${entry.scope}:${entry.key}`} className="xlist__row">
                <div className="xlist__main">
                  <div className="xlist__titleline">
                    <span className="xlist__title xlist__mono">{entry.key}</span>
                    <span className="xlist__meta">{entry.scope}</span>
                    {entry.updatedAt ? <time className="xlist__meta" dateTime={entry.updatedAt}>{relativeTime(entry.updatedAt, now)}</time> : null}
                  </div>
                  <p className="xlist__desc">{entry.value}</p>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {schedules.length > 0 ? (
        <section className="xpanel__section">
          <h3 className="xpanel__section-title">Cron schedules ({schedules.length})</h3>
          <ul className="xlist">
            {schedules.map(schedule => (
              <li key={schedule.id} className="xlist__row">
                <div className="xlist__main">
                  <div className="xlist__titleline">
                    <span className="xlist__dot" data-tone={schedule.enabled ? 'on' : 'off'} aria-hidden="true" />
                    <span className="xlist__title">{schedule.prompt || schedule.id}</span>
                    <span className="xlist__meta">{schedule.enabled ? 'Enabled' : 'Paused'}</span>
                    <span className="xlist__meta xlist__mono">{schedule.cron}</span>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  )
}

export function SuperagentJobsPanel({
  jobs,
  loading,
  now,
  onRefresh,
}: {
  readonly jobs: readonly DesktopJobEntry[]
  readonly loading: boolean
  readonly now: number
  readonly onRefresh: () => void
}): ReactElement {
  return (
    <div className="xpanel" aria-label="Superagent jobs">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Jobs</h2>
          <p className="xpanel__sub">Long-running objectives and delegated tasks supervised by XERXES.</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
        </div>
      </div>

      {jobs.length === 0 ? (
        <div className="xpanel__empty">
          <p>{loading ? 'Loading jobs…' : 'No jobs to show'}</p>
          <p className="xpanel__hint">Ask XERXES to kick off a coding task, research run, or swarm across any connected workspace.</p>
        </div>
      ) : (
        <ul className="xlist">
          {jobs.map(job => (
            <li key={job.id} className="xlist__row">
              <div className="xlist__main">
                <div className="xlist__titleline">
                  {job.status === 'running' || job.status === 'verifying' ? (
                    <span className="swarm-ov-dot swarm-ov-dot--working" aria-hidden="true" />
                  ) : (
                    <span className="xlist__dot" data-tone={job.status === 'failed' ? 'error' : job.status === 'done' || job.status === 'completed' ? 'on' : 'off'} aria-hidden="true" />
                  )}
                  <span className="xlist__title">{job.title}</span>
                  <span className="xlist__meta">{job.status}</span>
                  {job.workspaceLabel ? <span className="xlist__meta">{job.workspaceLabel}</span> : null}
                  {job.updatedAt ? <time className="xlist__meta" dateTime={job.updatedAt}>{relativeTime(job.updatedAt, now)}</time> : null}
                </div>
                {job.summary ? <p className="xlist__desc">{job.summary}</p> : null}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
