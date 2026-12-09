// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Calm, Paseo-aligned panels for Xerxes Superagent's Dot-class autonomous OS
 * inside Desktop & VS Code: Agents (persistent child Dots), Proactive Inbox &
 * Briefings, World Watchers + Operator Memory + Schedules, and Jobs.
 */

import type { ReactElement } from 'react'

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
    <div className="xpanel" aria-label="Superagent agents">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Agents</h2>
          <p className="xpanel__sub">Persistent child agents with isolated memory, independent cron wakes, and quiet no-op suppression.</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
          <button type="button" className="btn btn--solid" onClick={onAskSpawn}>New agent</button>
        </div>
      </div>

      {dots.length === 0 ? (
        <div className="xpanel__empty">
          <p>{loading ? 'Loading agents…' : 'No child agents spawned yet.'}</p>
          <p className="xpanel__hint">Ask XERXES to spawn a persistent agent for a repo, inbox, release train, or daily check-in.</p>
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
  return (
    <div className="xpanel" aria-label="Superagent inbox">
      <div className="xpanel__head">
        <div>
          <h2 className="xpanel__title">Inbox{unreadCount > 0 ? ` · ${unreadCount} unread` : ''}</h2>
          <p className="xpanel__sub">Proactive briefings, watch diffs, decisions, and findings posted by XERXES and your child agents.</p>
        </div>
        <div className="xpanel__actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>Refresh</button>
          {unreadCount > 0 ? (
            <button type="button" className="btn" onClick={() => onMarkRead('all')}>Mark all read</button>
          ) : null}
          <button type="button" className="btn btn--solid" onClick={onGenerateBriefing}>Generate briefing</button>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="xpanel__empty">
          <p>{loading ? 'Loading inbox…' : 'Your inbox is clear.'}</p>
          <p className="xpanel__hint">Quiet wakes stay silent. Only real changes, briefings, and items needing your decision land here.</p>
        </div>
      ) : (
        <ul className="xlist">
          {items.map(item => (
            <li key={item.id} className={`xlist__row xlist__row--inbox${item.read ? '' : ' is-unread'}`}>
              <div className="xlist__main">
                <div className="xlist__titleline">
                  <span className="xlist__dot" data-tone={item.read ? 'off' : inboxTone(item.kind, item.priority)} aria-hidden="true" />
                  <span className="xlist__title">{item.title}</span>
                  <span className="xlist__meta">{item.kind}</span>
                  <span className="xlist__meta">{item.sourceName}</span>
                  <time className="xlist__meta" dateTime={item.createdAt}>{relativeTime(item.createdAt, now)}</time>
                </div>
                {item.body ? <div className="xlist__body"><Markdown text={item.body} className="msg__text" /></div> : null}
              </div>
              {!item.read ? (
                <div className="xlist__controls">
                  <button type="button" className="btn" onClick={() => onMarkRead(item.id)}>
                    <Icon name="check" size={12} />
                    <span>Mark read</span>
                  </button>
                </div>
              ) : null}
            </li>
          ))}
        </ul>
      )}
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
          <p className="xpanel__sub">Zero-cost SHA-256 external monitors (GitHub, web, webhooks) and durable preferences remembered across sessions.</p>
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
          <p className="xpanel__hint">No saved preferences yet. Preferences you mention in chat are distilled automatically.</p>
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
          <p>{loading ? 'Loading jobs…' : 'No active jobs.'}</p>
          <p className="xpanel__hint">Ask XERXES to kick off a coding task, research run, or swarm across any connected workspace.</p>
        </div>
      ) : (
        <ul className="xlist">
          {jobs.map(job => (
            <li key={job.id} className="xlist__row">
              <div className="xlist__main">
                <div className="xlist__titleline">
                  <span className="xlist__dot" data-tone={job.status === 'failed' ? 'warn' : job.status === 'done' || job.status === 'completed' ? 'off' : 'on'} aria-hidden="true" />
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
