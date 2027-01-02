// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'

import { plural, relativeTime } from '../../client/format.js'
import { inboxTasks, isHubOwner, requestSignature, tasksNeedingYou, workspaceAvailable, type WaitingRequest } from '../../client/hubStore.js'
import { taskKey, type TaskSummary } from '../../client/hubTypes.js'
import type { NeedChange, NeedItem } from '../../client/needs.js'
import { useHubState, useNeeds, useNow, useServices } from '../context.js'
import { homeNeeds, needOfRequest, ownerUnknown, taskOfNeed } from '../needs.js'
import { taskRoute } from '../routes.js'
import { decisionsBlocked, machineNote, placeLabel } from '../viewModel.js'
import { AppLink } from './AppLink.js'
import { Glyph, NeedsTile } from './Glyph.js'
import { NeedRow, NeedSheet } from './NeedRows.js'
import { NewTaskButton } from './NewTask.js'
import { RequestCard, requestGlyph, requestSummary } from './RequestCard.js'
import { ErrorBanner } from './Sheet.js'
import { TaskRow } from './TaskRow.js'

const RECENT_MS = 24 * 60 * 60_000
const RECENT_LIMIT = 3
const TOAST_MS = 3_200

interface Waiting extends WaitingRequest { readonly key: string }

/** Read what every waiting task asks for, and read it again whenever its set of requests changes. */
function useWaitingRequests(tasks: readonly TaskSummary[], live: boolean): void {
  const { controller } = useServices()
  const wanted = JSON.stringify(tasks.map(t => [t.workspaceId, t.id, requestSignature(t)]))
  useEffect(() => {
    if (!live) return
    for (const [workspaceId, sessionId] of JSON.parse(wanted) as [string, string, string][]) void controller.loadRequests(workspaceId, sessionId)
  }, [controller, wanted, live])
}

export function TaskSection({ title, note, tasks }: { readonly title: string; readonly note?: string; readonly tasks: readonly TaskSummary[] }): ReactElement | null {
  if (tasks.length === 0) return null
  return (
    <section className="section" aria-label={title}>
      <h2 className="section-title">{title}{note === undefined ? null : <span>{note}</span>}</h2>
      <ul className="rows">{tasks.map(t => <li key={taskKey(t.workspaceId, t.id)}><TaskRow task={t} showWorkspace /></li>)}</ul>
    </section>
  )
}

/** A waiting task whose request is not readable yet, or cannot be read here at all. */
function UnreadRequest({ task }: { readonly task: TaskSummary }): ReactElement {
  const state = useHubState(), { controller } = useServices()
  const entry = state.requests[taskKey(task.workspaceId, task.id)]
  const failed = entry?.phase === 'error', missing = entry?.phase === 'ready'
  return (
    <li className="card request" aria-busy={!failed && !missing}>
      <AppLink route={taskRoute(task.workspaceId, task.id)} className="request-from"><NeedsTile name="bell" /><span>{task.title}</span><Glyph name="chev" size={17} /></AppLink>
      {failed ? (
        <>
          <p role="alert" className="hint">Could not read this request: {entry.error ?? 'unknown error'}</p>
          <div className="actions"><button type="button" className="btn" onClick={() => { void controller.loadRequests(task.workspaceId, task.id) }}>Try again</button></div>
        </>
      ) : <p role="status" className="hint">{missing ? 'The details did not reach this phone. Open the task to see what it needs.' : 'Reading the request…'}</p>}
    </li>
  )
}

export function ForYouTab(): ReactElement {
  const state = useHubState(), now = useNow(), needs = useNeeds()
  const { controller, router, store } = useServices()
  const [picking, setPicking] = useState<NeedItem | undefined>(undefined)
  const live = state.connection.state === 'live'
  const needing = tasksNeedingYou(state)
  useWaitingRequests(needing, live)

  const [picked, setPicked] = useState<string | undefined>(undefined)
  const [toast, setToast] = useState<string | undefined>(undefined)
  useEffect(() => {
    if (toast === undefined) return undefined
    const timer = setTimeout(() => setToast(undefined), TOAST_MS)
    return () => clearTimeout(timer)
  }, [toast])

  const { ready, unread, listed, count: total } = homeNeeds(state, needs)
  const waiting: readonly Waiting[] = ready.map(w => ({ ...w, key: `${taskKey(w.task.workspaceId, w.task.id)}:${w.item.id}` }))
  const open = waiting.find(w => w.key === picked) ?? waiting[0]

  // A request that takes the place of another one without being picked must not catch the tap meant for the last one.
  const shown = useRef<string | undefined>(undefined), hold = useRef(false)
  if (open !== undefined && open.key !== shown.current) {
    hold.current = shown.current !== undefined && open.key !== picked
    shown.current = open.key
  }

  const answer = async (w: Waiting, done: string, send: () => Promise<void>): Promise<void> => {
    await send()
    const decision = store.getSnapshot().requests[taskKey(w.task.workspaceId, w.task.id)]?.decisions[w.item.id]
    if (decision?.phase === 'resolved') setToast(decision.already === true ? 'Someone else already answered this' : `${done}: ${w.task.title}`)
  }

  const changeNeed = async (change: NeedChange): Promise<boolean> => {
    const ok = await controller.needs.update(change)
    if (ok) setToast(change.action === 'snooze' ? 'Snoozed on every device' : change.action === 'dismiss' ? 'Dismissed' : 'Asked again. It waits for your approval')
    return ok
  }
  /** Where an item can be handled on this phone, or where to go instead. */
  const placeOf = (need: NeedItem): { readonly open?: { readonly label: string; readonly go: () => void }; readonly note?: string } => {
    if (need.cardId !== undefined) {
      return need.dotId === undefined ? { open: { label: 'Open the Xerxes chat', go: () => router.navigate({ name: 'xerxes' }) } } : { note: 'A Satrap asked for this. Answer it in that Satrap’s chat on your computer.' }
    }
    if (need.taskId === undefined) return { note: 'Open Superagent on your computer to see all of it.' }
    const task = taskOfNeed(state, need)
    return task !== undefined && workspaceAvailable(state.workspaces[task.workspaceId])
      ? { open: { label: 'Open the task', go: () => router.navigate(taskRoute(task.workspaceId, task.id)) } } : { note: 'This phone cannot reach the task right now. Open it on your computer.' }
  }

  const listedTasks = new Set(needs.items.flatMap(n => n.cardId === undefined && n.taskId !== undefined ? [n.taskId] : []))
  const hiddenTasks = new Set(needs.hidden.flatMap(n => n.cardId === undefined && n.taskId !== undefined ? [n.taskId] : []))
  // Saying All clear needs an answer first. Only the owner has this list.
  const unsure = needs.phase === 'loading' || needs.phase === 'error' || (needs.phase === 'idle' && (isHubOwner(state) || ownerUnknown(state)))
  // A task on an unreachable machine cannot be opened or trusted to still run, so it stays in Tasks.
  const rest = inboxTasks(state).filter(t => !needing.includes(t) && workspaceAvailable(state.workspaces[t.workspaceId]))
  const working = rest.filter(t => t.status === 'working')
  const failed = rest.filter(t => !listedTasks.has(t.id) && !hiddenTasks.has(t.id) && (t.status === 'failed' || (t.interrupted && t.status !== 'working')))
  const recent = rest.filter(t => t.status === 'idle' && !failed.includes(t) && !listedTasks.has(t.id) && now - Date.parse(t.updatedAt) < RECENT_MS).slice(0, RECENT_LIMIT)
  const empty = Object.keys(state.tasks).length === 0
  const lost = state.connection.state === 'reconnecting' || state.connection.state === 'closed'
  const title = total > 0 ? `${total} ${total === 1 ? 'needs' : 'need'} you`
    : lost ? 'Not connected'
      : !live || !state.inboxLoaded || state.workspaceOrder.length === 0 ? 'For you'
        : failed.length > 0 ? `${failed.length} to check` : unsure ? 'For you' : 'All clear'
  const note = lost ? 'This is what the phone last knew. It updates once the Hub is back.'
    : empty ? 'Start a task here or on your desktop.'
      : failed.length + working.length + recent.length === 0 && !unsure ? 'Nothing is running or waiting for you.' : undefined

  let body: ReactNode
  if (!state.inboxLoaded && empty && total === 0) {
    body = state.inboxError !== undefined ? null : (
      <div role="status" aria-busy="true"><span className="visually-hidden">Loading tasks…</span><div className="skeleton skeleton-tall" /><div className="skeleton" /><div className="skeleton" /></div>
    )
  } else if (state.workspaceOrder.length === 0 && total === 0) {
    body = (
      <div className="empty-state">
        <h2>Link your first machine</h2>
        <p>In the Xerxes desktop app, open Settings, then Hub &amp; phone, and choose “Link this Mac”. Its tasks show up here.</p>
        <button type="button" className="btn" disabled={!live} onClick={() => { void controller.refreshInbox() }}>Check again</button>
      </div>
    )
  } else {
    body = (
      <>
        {total === 0 ? (note === undefined ? null : <p className="page-note">{note}</p>) : (
          <ul className="requests" aria-label="Waiting for you">
            {waiting.map(w => {
              const { task, item } = w, { workspaceId, id } = task
              const age = <time dateTime={task.updatedAt}>{relativeTime(task.updatedAt, now)}</time>
              if (w !== open) {
                return (
                  <li key={w.key}>
                    <button type="button" className="row" aria-expanded={false} onClick={() => setPicked(w.key)}>
                      <NeedsTile name={requestGlyph(item)} />
                      <span className="row-text"><span className="row-title">{requestSummary(item)}</span><span className="row-sub">{task.title} · {placeLabel(state, workspaceId)}</span></span>
                      <span className="row-end">{age}</span><Glyph name="down" size={17} />
                    </button>
                  </li>
                )
              }
              const blocked = decisionsBlocked(state, workspaceId), need = needOfRequest(needs.items, id, item.id)
              return (
                <li key={w.key}>
                  <RequestCard
                    item={item} decision={w.decision} canRespond={blocked === undefined} disabledReason={blocked} hold={hold.current ? 1 : 0}
                    workspace={placeLabel(state, workspaceId)} machine={machineNote(state, workspaceId)}
                    from={<AppLink route={taskRoute(workspaceId, id)} className="request-from"><NeedsTile name={requestGlyph(item)} /><span>{task.title}</span>{age}<Glyph name="chev" size={17} /></AppLink>}
                    onDecide={d => { void answer(w, d === 'deny' ? 'Denied' : d === 'session' ? 'Allowed for this session' : item.plan === undefined ? 'Allowed once' : 'Plan started', () => controller.decideFor(workspaceId, id, item.id, d)) }}
                    onAnswer={a => { void answer(w, 'Answer sent', () => controller.answerFor(workspaceId, id, item.id, a)) }}
                    onRevise={note => { void answer(w, 'Feedback sent', () => controller.revisePlanFor(workspaceId, id, item.id, note)) }}
                    onOpenTask={() => router.navigate(taskRoute(workspaceId, id))}
                    onCheck={() => { void controller.loadRequests(workspaceId, id) }}
                    onSnooze={need === undefined ? undefined : () => setPicking(need)}
                  />
                </li>
              )
            })}
            {unread.map(t => <UnreadRequest key={taskKey(t.workspaceId, t.id)} task={t} />)}
            {listed.map(n => <li key={n.id}><NeedRow need={n} now={now} onPick={() => setPicking(n)} /></li>)}
          </ul>
        )}
        <TaskSection title="Needs a look" tasks={failed} />
        <TaskSection title="Running now" note={plural(working.length, 'task')} tasks={working} />
        <TaskSection title="Recent" tasks={recent} />
        {empty ? null : <AppLink route={{ name: 'tasks' }} className="btn btn-quiet more-link">All tasks</AppLink>}
      </>
    )
  }

  return (
    <section className="page" aria-labelledby="foryou-title">
      <header className="page-head">
        <h1 id="foryou-title" className="page-title">{title}</h1>
        <NewTaskButton />
      </header>
      {state.inboxError === undefined ? null : <ErrorBanner message={`Could not load tasks: ${state.inboxError}`} onRetry={() => { void controller.refreshInbox() }} />}
      {needs.phase === 'error' && live ? <ErrorBanner message={`Could not check everything that needs you: ${needs.error ?? 'unknown error'}`} onRetry={() => { void controller.needs.load() }} /> : null}
      {body}
      {picking === undefined ? null : <NeedSheet key={picking.id} need={picking} busy={needs.busyId !== undefined} live={live} error={needs.changeError} {...placeOf(picking)} onChange={changeNeed} onClose={() => setPicking(undefined)} />}
      <p role="status" className={toast === undefined ? 'toast' : 'toast is-on'}>{toast ?? ''}</p>
    </section>
  )
}
