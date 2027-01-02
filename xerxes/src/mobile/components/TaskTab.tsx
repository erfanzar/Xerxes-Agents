// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'

import { plural } from '../../client/format.js'
import { canMutate, presenceFor, type ConfigField, type SelectedSession } from '../../client/hubStore.js'
import { taskKey } from '../../client/hubTypes.js'
import { composerMode, isRunning, resolutionNotices } from '../../client/taskView.js'
import { useHubState, useNow, useServices } from '../context.js'
import { decisionsBlocked, effortLabel, machineNote, pendingDetailsUnavailable, placeLabel, sentenceCase, statusOfSelected, viewForSelected } from '../viewModel.js'
import { AgentsSheet, TodoCard, agentsButtonLabel } from './Agents.js'
import { Composer } from './Composer.js'
import { DiffSheet } from './DiffSheet.js'
import { Glyph, type GlyphName } from './Glyph.js'
import { BackButton } from './Page.js'
import { RequestCard } from './RequestCard.js'
import { ErrorBanner, PresenceChips, Sheet, SheetBack } from './Sheet.js'
import { EffortSheet, GoalSheet, ManageTaskSheet, ModeSheet, ModelSheet } from './TaskSheets.js'
import { TaskTranscript } from './TaskTranscript.js'
import { agentStatus } from './toolView.js'

export type TaskSetting = 'diff' | 'agents' | 'model' | 'effort' | 'mode' | 'goal' | 'manage'
type OpenSheet = TaskSetting | 'settings'

export const AGENT_DETAIL_REFRESH_MS = 3_000

/** The value in use, with a requested change named apart from it until the task reports it. */
function settingValue(field: ConfigField, fallback: string): string {
  const current = field.effective || fallback
  return field.requested === undefined || field.requested === field.effective ? current : `${current}, changing to ${field.requested}`
}

export function TaskSettingsSheet({ selected, agents, onPick, onClose }: {
  readonly selected: Pick<SelectedSession, 'model' | 'effort' | 'mode' | 'goal'>; readonly agents?: string | undefined; readonly onPick: (setting: TaskSetting) => void; readonly onClose: () => void
}): ReactElement {
  const rows: readonly (readonly [TaskSetting, GlyphName, string, string | undefined])[] = [
    ['diff', 'diff', 'Changes', 'Uncommitted files in this workspace'],
    ['agents', 'agents', 'Agents', agents ?? 'None'],
    ['model', 'chip', 'Model', settingValue(selected.model, 'Not reported')],
    ['effort', 'pulse', 'Effort', effortLabel(settingValue(selected.effort, 'Not reported'))],
    ['mode', 'plan', 'Mode', sentenceCase(settingValue(selected.mode, 'code'))],
    ['goal', 'flag', 'Goal', settingValue(selected.goal, 'None')],
    ['manage', 'pen', 'Rename or delete', undefined],
  ]
  return (
    <Sheet title="Task details" onClose={onClose}>
      <ul className="rows">
        {rows.map(([setting, glyph, title, value]) => (
          <li key={setting}>
            <button type="button" className="row" onClick={() => onPick(setting)}>
              <span className="mark mark-dim"><Glyph name={glyph} /></span>
              <span className="row-text"><span className="row-title">{title}</span>{value === undefined ? null : <span className="row-sub">{value}</span>}</span>
              <Glyph name="chev" size={17} />
            </button>
          </li>
        ))}
      </ul>
    </Sheet>
  )
}

/** Counts how often a request left the list while others stayed, because the ones below it then move up. */
function useMoves(ids: readonly string[]): number {
  const joined = JSON.stringify(ids)
  const before = useRef(ids)
  const [moves, setMoves] = useState(0)
  useEffect(() => {
    const now = JSON.parse(joined) as string[], moved = now.length > 0 && before.current.some(id => !now.includes(id))
    before.current = now
    if (moved) setMoves(n => n + 1)
  }, [joined])
  return moves
}

function TaskRequests({ selected }: { readonly selected: SelectedSession }): ReactElement | null {
  const state = useHubState(), { controller } = useServices()
  const { workspaceId, sessionId, decisions, tail: { pending } } = selected
  const moves = useMoves(pending.map(i => i.id)), blocked = decisionsBlocked(state, workspaceId)
  if (pending.length === 0) {
    return pendingDetailsUnavailable(state, selected)
      ? <p role="status" className="notice">This task is waiting for you, but the details did not reach this phone. Open it on your desktop to answer.</p> : null
  }
  return (
    <ul className="requests" aria-label="Waiting for you">
      {pending.map(item => (
        <li key={item.id}>
          <RequestCard
            item={item} decision={decisions[item.id]} canRespond={blocked === undefined} disabledReason={blocked} inTask hold={moves} machine={machineNote(state, workspaceId)}
            onDecide={d => { void controller.decideFor(workspaceId, sessionId, item.id, d) }}
            onAnswer={a => { void controller.answerFor(workspaceId, sessionId, item.id, a) }}
            onRevise={note => { void controller.revisePlanFor(workspaceId, sessionId, item.id, note) }}
            onCheck={() => { void controller.resync() }}
          />
        </li>
      ))}
    </ul>
  )
}

export function TaskTab({ workspaceId, sessionId }: { readonly workspaceId: string; readonly sessionId: string }): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller, router, store } = useServices()
  const [sheet, setSheet] = useState<OpenSheet | undefined>(undefined)
  const [reconnectingAcp, setReconnectingAcp] = useState(false)
  const [acpError, setAcpError] = useState<string | undefined>(undefined)

  useEffect(() => {
    controller.openSession(workspaceId, sessionId)
    return () => { controller.setPresence('idle') }
  }, [controller, workspaceId, sessionId])

  useEffect(() => { setSheet(undefined); setReconnectingAcp(false); setAcpError(undefined) }, [workspaceId, sessionId])

  const selected = state.selected
  const live = state.connection.state === 'live'
  const sendPhase = selected?.send.phase

  useEffect(() => {
    const open = store.getSnapshot().selected
    if (live && sendPhase === 'failed' && open !== undefined) {
      store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId: open.workspaceId, sessionId: open.sessionId })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only the transition to live clears a stale failure
  }, [live, store])

  const detailId = selected?.agentDetail.agentId
  const detailActive = selected?.agentDetail.agent !== undefined && agentStatus(selected.agentDetail.agent.status).active
  const agentsOpen = sheet === 'agents'
  useEffect(() => {
    if (!agentsOpen || detailId === undefined || !detailActive || !live) return
    const timer = setInterval(() => { void controller.inspectAgent(detailId) }, AGENT_DETAIL_REFRESH_MS)
    return () => clearInterval(timer)
  }, [controller, agentsOpen, detailId, detailActive, live])

  const summary = state.tasks[taskKey(workspaceId, sessionId)]
  if (selected === undefined || selected.workspaceId !== workspaceId || selected.sessionId !== sessionId) {
    return (
      <section className="task-page" aria-labelledby="task-title">
        <header className="bar">
          <BackButton fallback={{ name: 'tasks' }} />
          <div className="bar-text"><h1 id="task-title" className="bar-title">{summary?.title ?? 'Task'}</h1><p className="bar-sub">{placeLabel(state, workspaceId)}</p></div>
        </header>
        <p role="status" aria-busy="true" className="page-note">Opening task…</p>
      </section>
    )
  }

  const workspace = state.workspaces[workspaceId]
  const title = selected.tail.title ?? summary?.title ?? 'Task'
  const status = statusOfSelected(state, selected), view = viewForSelected(state, selected)
  const mutable = canMutate(state, workspaceId)
  const notices = resolutionNotices(selected)
  const draftKey = `task:${workspaceId}:${sessionId}`
  const sendProblem = selected.send.phase === 'failed' || selected.send.phase === 'unknown' ? selected.send.message : undefined
  const acp = selected.tail.acp
  const reconnectAcp = async (): Promise<void> => {
    if (reconnectingAcp || !mutable || !controller.reconnectAcp) return
    setReconnectingAcp(true); setAcpError(undefined)
    try { const o = await controller.reconnectAcp(); if (!o.ok) setAcpError(o.message ?? `Could not reconnect ${acp?.name ?? 'runtime'}.`) }
    finally { setReconnectingAcp(false) }
  }
  const agentsRunning = selected.agents.rows.length > 0 ? selected.agents.rows.filter(a => agentStatus(a.status).active).length : summary?.agents.active ?? 0
  const loadOptions = (): void => { void controller.loadTaskOptions?.() }
  const openSettings = (): void => { setSheet('settings'); if (selected.options.phase === 'idle') loadOptions() }
  const pickSetting = (setting: TaskSetting): void => {
    setSheet(setting)
    if (setting === 'diff') void controller.loadWorkspaceDiff?.()
    else if (setting === 'agents') void controller.loadAgents()
    else if (setting !== 'goal' && setting !== 'manage') loadOptions()
  }
  const closeSheet = (): void => { if (sheet === 'agents') controller.closeAgent(); setSheet(undefined) }

  return (
    <section className="task-page" aria-labelledby="task-title">
      <header className="bar">
        <BackButton fallback={{ name: 'tasks' }} />
        <div className="bar-text">
          <h1 id="task-title" className="bar-title">{title}</h1>
          <p className="bar-sub" role="status" aria-live="polite">{placeLabel(state, workspaceId)} · {view.label}{view.outdated === true ? ' · may be outdated' : ''}</p>
        </div>
        <button type="button" className="icon-btn" aria-haspopup="dialog" aria-label={`Task details${agentsRunning > 0 ? `, ${plural(agentsRunning, 'agent')} running` : ''}`} onClick={openSettings}>
          <Glyph name="tune" />{agentsRunning > 0 ? <span className="icon-count" aria-hidden="true">{agentsRunning}</span> : null}
        </button>
      </header>
      <PresenceChips chips={presenceFor(state, workspaceId, sessionId)} />

      {selected.error !== undefined ? <ErrorBanner message={`${selected.phase === 'error' ? 'Could not open this task' : 'Could not refresh this task'}: ${selected.error}`} onRetry={() => controller.openSession(workspaceId, sessionId)} /> : null}
      {selected.phase === 'loading' ? <p role="status" aria-busy="true" className="page-note">Loading task…</p> : null}
      {workspace?.readOnly === true ? <p role="status" className="notice">View only. This machine runs a Xerxes version that cannot verify commands from the Hub. Update Xerxes there to send, steer or approve from your phone.</p> : null}

      <TaskTranscript key={`${workspaceId}:${sessionId}`} selected={selected} working={isRunning(status)}>
        {notices.length === 0 ? null : <ul className="notes" role="status">{notices.map(n => <li key={n.id}>{n.text}</li>)}</ul>}
        {selected.tail.queuedSteers > 0 ? <p className="block-meta">{plural(selected.tail.queuedSteers, 'steer')} queued for the next step.</p> : null}
        <TodoCard todos={selected.tail.todos} />
        <TaskRequests selected={selected} />
      </TaskTranscript>

      {acp !== undefined && !acp.connected && controller.reconnectAcp !== undefined ? (
        <div role="status" className="acp-reconnect-bar">
          <div className="acp-reconnect-copy">
            <strong>{acp.name} is disconnected</strong><p className="block-meta">Resume this session before sending.</p>
            {acpError !== undefined ? <p role="alert" className="field-error">{acpError}</p> : null}
          </div>
          <button type="button" className="btn btn-primary" disabled={!mutable || reconnectingAcp} onClick={() => { void reconnectAcp() }}>{reconnectingAcp ? 'Reconnecting…' : `Reconnect ${acp.name}`}</button>
        </div>
      ) : null}

      <Composer key={draftKey} draftKey={draftKey} mode={composerMode(status)} running={isRunning(status)} canSend={mutable} sendMessage={sendProblem} onEdited={() => {
        if (store.getSnapshot().selected?.send.phase !== 'idle') store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId, sessionId })
      }} />

      {sheet === 'settings' ? <TaskSettingsSheet selected={selected} agents={agentsButtonLabel(selected.agents.rows, summary?.agents)} onPick={pickSetting} onClose={closeSheet} /> : null}
      {/* An open agent has its own way back to the list. */}
      <SheetBack.Provider value={sheet === 'agents' && detailId !== undefined ? undefined : () => setSheet('settings')}>
      {sheet === 'model' ? <ModelSheet workspace={workspace} options={selected.options} field={selected.model} canChange={mutable} onChoose={(p, m) => { void controller.setModel(p, m) }} onRefresh={loadOptions} onClose={closeSheet} /> : null}
      {sheet === 'effort' ? <EffortSheet workspace={workspace} options={selected.options} field={selected.effort} canChange={mutable} onChoose={e => { void controller.setEffort?.(e) }} onRefresh={loadOptions} onClose={closeSheet} /> : null}
      {sheet === 'mode' ? <ModeSheet options={selected.options} field={selected.mode} canChange={mutable} onChoose={m => { void controller.setMode?.(m) }} onClose={closeSheet} /> : null}
      {sheet === 'goal' ? <GoalSheet field={selected.goal} canChange={mutable} onSave={o => { void controller.setGoal(o) }} onClose={closeSheet} /> : null}
      {sheet === 'diff' ? <DiffSheet diff={selected.diff} onRefresh={() => { void controller.loadWorkspaceDiff?.() }} onClose={closeSheet} /> : null}
      {sheet === 'manage' ? (
        <ManageTaskSheet title={title} running={isRunning(status)} canChange={mutable}
          onRename={t => controller.renameTask?.(t) ?? Promise.resolve({ ok: false, message: 'Rename is not available.' })}
          onDelete={async () => {
            const res = await (controller.deleteTask?.() ?? Promise.resolve({ ok: false, message: 'Delete is not available.' }))
            if (res.ok) { closeSheet(); router.navigate({ name: 'tasks' }, { replace: true }) }
            return res
          }}
          onClose={closeSheet} />
      ) : null}
      {sheet === 'agents' ? (
        <AgentsSheet agents={selected.agents} detail={selected.agentDetail} now={now} canMutate={mutable}
          onOpen={id => { void controller.inspectAgent(id) }} onBack={() => controller.closeAgent()} onRetryList={() => { void controller.loadAgents() }}
          onRetryDetail={id => { void controller.inspectAgent(id) }} onSteerAgent={controller.steerAgent} onInterruptAgent={controller.interruptAgent} onClose={closeSheet} />
      ) : null}
      </SheetBack.Provider>
    </section>
  )
}
