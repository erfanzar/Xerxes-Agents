// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'

import { plural } from '../../client/format.js'
import { canMutate, presenceFor } from '../../client/hubStore.js'
import { taskKey } from '../../client/hubTypes.js'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { composerMode, isRunning, resolutionNotices } from '../../client/taskView.js'
import { useHubState, useNow, useServices } from '../context.js'
import { statusOfSelected, viewForSelected, workspaceLabel } from '../viewModel.js'
import { AgentsSheet, TodoCard, agentsButtonLabel } from './Agents.js'
import { AppLink } from './AppLink.js'
import { ApprovalSheet } from './ApprovalSheet.js'
import { Composer } from './Composer.js'
import { DiffSheet } from './DiffSheet.js'
import { InlineInteractions } from './Interactions.js'
import { ErrorBanner, Icon, PresenceChips, useDismissDetails } from './Sheet.js'
import { StatusBadge } from './StatusBadge.js'
import { EffortSheet, GoalSheet, ManageTaskSheet, ModeSheet, ModelSheet } from './TaskSheets.js'
import { TaskTranscript } from './TaskTranscript.js'
import { agentStatus } from './toolView.js'

type OpenSheet = { readonly kind: 'model' | 'effort' | 'mode' | 'goal' | 'agents' | 'diff' | 'manage' } | { readonly kind: 'approval'; readonly id: string }

export const AGENT_DETAIL_REFRESH_MS = 3_000

export function TaskTab({ workspaceId, sessionId, onOpenHub }: {
  workspaceId?: string | undefined; sessionId?: string | undefined; onOpenHub?: (() => void) | undefined
}): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller, router, store } = useServices()
  const [sheet, setSheet] = useState<OpenSheet | undefined>(undefined)
  const [reconnectingAcp, setReconnectingAcp] = useState(false)
  const [acpError, setAcpError] = useState<string | undefined>(undefined)
  const menuRef = useRef<HTMLDetailsElement>(null)
  const dismissControls = useDismissDetails(menuRef, true)

  useEffect(() => {
    if (workspaceId === undefined || sessionId === undefined) return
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
  const agentsOpen = sheet?.kind === 'agents'
  useEffect(() => {
    if (!agentsOpen || detailId === undefined || !detailActive || !live) return
    const timer = setInterval(() => { void controller.inspectAgent(detailId) }, AGENT_DETAIL_REFRESH_MS)
    return () => clearInterval(timer)
  }, [controller, agentsOpen, detailId, detailActive, live])

  const routed = workspaceId !== undefined && sessionId !== undefined
  if (selected === undefined || (routed && (selected.workspaceId !== workspaceId || selected.sessionId !== sessionId))) {
    return (
      <section className="task-page" aria-labelledby="task-title">
        <div className="page-head"><h1 id="task-title" className="page-title">Task</h1></div>
        {routed ? <p role="status" aria-busy="true">Opening task…</p> : (
          <div className="empty-state"><h2>No task selected</h2><p className="empty">Choose a task from the Inbox to open it here.</p><AppLink route={{ name: 'inbox' }} className="btn">Open Inbox</AppLink></div>
        )}
      </section>
    )
  }

  const summary = state.tasks[taskKey(selected.workspaceId, selected.sessionId)]
  const workspace = state.workspaces[selected.workspaceId]
  const title = selected.tail.title ?? summary?.title ?? 'Task'
  const status = statusOfSelected(state, selected)
  const mutable = canMutate(state, selected.workspaceId)
  const notices = resolutionNotices(selected)
  const draftKey = `task:${selected.workspaceId}:${selected.sessionId}`
  const sendProblem = selected.send.phase === 'failed' || selected.send.phase === 'unknown' ? selected.send.message : undefined
  const acp = selected.tail.acp
  const reconnectAcp = async (): Promise<void> => {
    if (reconnectingAcp || !mutable || !controller.reconnectAcp) return
    setReconnectingAcp(true); setAcpError(undefined)
    try { const o = await controller.reconnectAcp(); if (!o.ok) setAcpError(o.message ?? `Could not reconnect ${acp?.name ?? 'runtime'}.`) }
    finally { setReconnectingAcp(false) }
  }
  const approvalItem = sheet?.kind === 'approval' ? selected.tail.pending.find(i => i.id === sheet.id) : undefined
  const agentTotal = selected.agents.rows.length || summary?.agents.total || 0
  const agentActive = selected.agents.rows.length > 0 ? selected.agents.rows.filter(r => agentStatus(r.status).active).length : summary?.agents.active ?? 0
  const disabledReason = mutable ? undefined : workspace?.readOnly === true ? 'This machine runs a Xerxes version that cannot verify decisions from the Hub.' : 'Decisions need a live connection to this workspace.'
  const openDiff = (): void => { dismissControls(); setSheet({ kind: 'diff' }); void controller.loadWorkspaceDiff?.() }
  const openControl = (kind: 'model' | 'effort' | 'mode' | 'goal' | 'manage'): void => {
    dismissControls(); setSheet({ kind })
    if (kind === 'model' || kind === 'effort' || kind === 'mode') void controller.loadTaskOptions?.()
  }
  const closeSheet = (): void => { if (sheet?.kind === 'agents') controller.closeAgent(); setSheet(undefined) }

  const menuItems: readonly (readonly [string, () => void])[] = [
    [`Model: ${selected.model.effective ?? 'not reported'}`, () => openControl('model')],
    [`Effort: ${selected.effort.effective ?? 'not reported'}`, () => openControl('effort')],
    [`Mode: ${selected.mode.effective ?? 'code'}`, () => openControl('mode')],
    [`Goal${selected.goal.effective ? '' : ': none'}`, () => openControl('goal')],
    ['Changes', openDiff],
    ['Rename & delete', () => openControl('manage')],
  ]

  return (
    <section className="task-page" data-thread="open" aria-labelledby="task-title">
      <header className="task-head">
        <div className="task-bar">
          <AppLink route={{ name: 'inbox' }} className="task-back" ariaLabel="Back to Inbox">
            <Icon d="M10 3.2L5.2 8 10 12.8" strokeWidth={1.9} roundJoin /><span className="visually-hidden">Inbox</span>
          </AppLink>
          <div className="task-ident">
            <h1 id="task-title" className="page-title task-title">{title}</h1>
            <div className="task-subline">
              <span className="card-workspace">{workspaceLabel(state, selected.workspaceId)}</span>
              <span className="task-sep" aria-hidden="true">·</span>
              <div role="status" aria-live="polite" className="task-status-inline"><StatusBadge view={viewForSelected(state, selected)} /></div>
            </div>
          </div>
          <div className="task-capsule" role="toolbar" aria-label="Task actions">
            <button type="button" className="capsule-btn" aria-haspopup="dialog" aria-label="Workspace changes" onClick={openDiff}>
              <Icon d="M9 3.5v5M6.5 6h5M6.5 13h5" size={17} viewBox="0 0 18 18" roundJoin />
            </button>
            <button type="button" className="capsule-btn" aria-haspopup="dialog" onClick={() => { if (menuRef.current) menuRef.current.open = false; setSheet({ kind: 'agents' }); void controller.loadAgents() }}>
              <Icon d="M9 6.2v2.4m0 0-3.3 3.2M9 8.6l3.3 3.2" size={17} viewBox="0 0 18 18" roundJoin>
                <circle cx="9" cy="4.2" r="2" /><circle cx="4.5" cy="13.5" r="2" /><circle cx="13.5" cy="13.5" r="2" />
              </Icon>
              {agentTotal > 0 ? <span className={agentActive > 0 ? 'capsule-count is-live' : 'capsule-count'}>{agentTotal}</span> : null}
              <span className="visually-hidden">{agentsButtonLabel(selected.agents.rows, summary?.agents) ?? 'Agents'}</span>
            </button>
            <details
              ref={menuRef}
              className="task-menu"
              onKeyDown={e => { if (e.currentTarget.open) moveMenuFocus(e, e.currentTarget) }}
              onBlur={e => { if (e.relatedTarget instanceof Node && !e.currentTarget.contains(e.relatedTarget)) e.currentTarget.open = false }}
              onToggle={e => { if (e.currentTarget.open && selected.options.phase === 'idle') void controller.loadTaskOptions?.() }}
            >
              <summary className="capsule-btn" aria-label="Task controls">
                <Icon d="M3 5h12M3 9h12M3 13h12" size={17} viewBox="0 0 18 18">
                  <circle cx="6.5" cy="5" r="1.4" fill="currentColor" /><circle cx="11.5" cy="9" r="1.4" fill="currentColor" /><circle cx="7.5" cy="13" r="1.4" fill="currentColor" />
                </Icon>
              </summary>
              <div className="task-menu-panel" role="menu" aria-label="Task controls">
                {menuItems.map(([label, action]) => (
                  <button key={label} type="button" className="task-menu-item" role="menuitem" onClick={action}>
                    <span className="task-menu-text">{label}</span><span className="task-menu-chev" aria-hidden="true">›</span>
                  </button>
                ))}
              </div>
            </details>
            {onOpenHub !== undefined ? (
              <button type="button" className="capsule-btn" aria-haspopup="dialog" aria-label="Hub and workspaces" onClick={onOpenHub}>
                <Icon size={17} viewBox="0 0 18 18" roundJoin>
                  <rect x="3" y="3.5" width="12" height="4.5" rx="1.5" /><rect x="3" y="10" width="12" height="4.5" rx="1.5" />
                  <circle cx="5.6" cy="5.75" r="0.6" fill="currentColor" /><circle cx="5.6" cy="12.25" r="0.6" fill="currentColor" />
                </Icon>
                <span className={live ? 'capsule-dot is-live' : 'capsule-dot'} aria-hidden="true" />
              </button>
            ) : null}
          </div>
        </div>
        <PresenceChips chips={presenceFor(state, selected.workspaceId, selected.sessionId)} />
      </header>

      {selected.error !== undefined ? <ErrorBanner message={`${selected.phase === 'error' ? 'Could not open this task' : 'Could not refresh this task'}: ${selected.error}`} onRetry={() => { if (workspaceId !== undefined && sessionId !== undefined) controller.openSession(workspaceId, sessionId) }} /> : null}
      {selected.phase === 'loading' ? <p role="status" aria-busy="true">Loading task…</p> : null}
      {workspace?.readOnly === true ? <p role="status" className="notice">View only. This machine runs a Xerxes version that cannot verify commands from the Hub. Update Xerxes there to send, steer or approve from your phone.</p> : null}

      <TaskTranscript key={`${selected.workspaceId}:${selected.sessionId}`} selected={selected} working={isRunning(status)}>
        {notices.length === 0 ? null : <ul className="notes" role="status">{notices.map(n => <li key={n.id}>{n.text}</li>)}</ul>}
        {selected.tail.queuedSteers > 0 ? <p className="block-meta">{plural(selected.tail.queuedSteers, 'steer')} queued for the next step.</p> : null}
        <TodoCard todos={selected.tail.todos} />
        <InlineInteractions items={selected.tail.pending} decisions={selected.decisions} canRespond={mutable} disabledReason={disabledReason} onDecide={(id, d) => { void controller.decide(id, d) }} onAnswer={(id, a) => { void controller.answerQuestion(id, a) }} onDetails={id => setSheet({ kind: 'approval', id })} />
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
        if (store.getSnapshot().selected?.send.phase !== 'idle') store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId: selected.workspaceId, sessionId: selected.sessionId })
      }} />

      {sheet?.kind === 'model' ? <ModelSheet workspace={workspace} options={selected.options} field={selected.model} canChange={mutable} onChoose={(p, m) => { void controller.setModel(p, m) }} onRefresh={() => { void controller.loadTaskOptions?.() }} onClose={closeSheet} /> : null}
      {sheet?.kind === 'effort' ? <EffortSheet workspace={workspace} options={selected.options} field={selected.effort} canChange={mutable} onChoose={e => { void controller.setEffort?.(e) }} onRefresh={() => { void controller.loadTaskOptions?.() }} onClose={closeSheet} /> : null}
      {sheet?.kind === 'mode' ? <ModeSheet options={selected.options} field={selected.mode} canChange={mutable} onChoose={m => { void controller.setMode?.(m) }} onClose={closeSheet} /> : null}
      {sheet?.kind === 'goal' ? <GoalSheet field={selected.goal} canChange={mutable} onSave={o => { void controller.setGoal(o) }} onClose={closeSheet} /> : null}
      {sheet?.kind === 'diff' ? <DiffSheet diff={selected.diff} onRefresh={() => { void controller.loadWorkspaceDiff?.() }} onClose={closeSheet} /> : null}
      {sheet?.kind === 'manage' ? (
        <ManageTaskSheet title={title} running={isRunning(status)} canChange={mutable}
          onRename={t => controller.renameTask?.(t) ?? Promise.resolve({ ok: false, message: 'Rename is not available.' })}
          onDelete={async () => { const res = await (controller.deleteTask?.() ?? Promise.resolve({ ok: false, message: 'Delete is not available.' })); if (res.ok) { closeSheet(); router.navigate({ name: 'inbox' }) } return res }}
          onClose={closeSheet} />
      ) : null}
      {sheet?.kind === 'agents' ? (
        <AgentsSheet agents={selected.agents} detail={selected.agentDetail} now={now} canMutate={mutable}
          onOpen={id => { void controller.inspectAgent(id) }} onBack={() => controller.closeAgent()} onRetryList={() => { void controller.loadAgents() }}
          onRetryDetail={id => { void controller.inspectAgent(id) }} onSteerAgent={controller.steerAgent} onInterruptAgent={controller.interruptAgent} onClose={closeSheet} />
      ) : null}
      {approvalItem !== undefined ? (
        <ApprovalSheet item={approvalItem} decision={selected.decisions[approvalItem.id]} canRespond={mutable} disabledReason={disabledReason}
          onDecide={d => { void controller.decide(approvalItem.id, d) }} onAnswer={a => { void controller.answerQuestion(approvalItem.id, a) }} onClose={closeSheet} />
      ) : null}
    </section>
  )
}
