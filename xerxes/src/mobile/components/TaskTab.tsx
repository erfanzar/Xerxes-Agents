// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useEffect, useRef, useState, type ReactElement } from 'react'

import { plural } from '../../client/format.js'
import { canMutate, presenceFor } from '../../client/hubStore.js'
import { taskKey } from '../../client/hubTypes.js'
import { composerMode, isRunning, resolutionNotices } from '../../client/taskView.js'
import { useHubState, useNow, useServices } from '../context.js'
import { statusOfSelected, viewForSelected, workspaceLabel } from '../viewModel.js'
import { AgentsSheet, TodoCard, agentsButtonLabel } from './Agents.js'
import { AppLink } from './AppLink.js'
import { ApprovalSheet } from './ApprovalSheet.js'
import { DiffSheet } from './DiffSheet.js'
import { InlineInteractions } from './Interactions.js'
import { TaskTranscript } from './TaskTranscript.js'
import { Composer } from './Composer.js'
import { StatusBadge } from './StatusBadge.js'
import { EffortSheet, GoalSheet, ManageTaskSheet, ModeSheet, ModelSheet } from './TaskSheets.js'
import { agentStatus } from './toolView.js'

type OpenSheet =
  | { readonly kind: 'model' | 'effort' | 'mode' | 'goal' | 'agents' | 'diff' | 'manage' }
  | { readonly kind: 'approval'; readonly id: string }

/** How often an open, still-running agent's steps are re-read while its sheet is showing. */
export const AGENT_DETAIL_REFRESH_MS = 3_000

export function TaskTab({
  workspaceId,
  sessionId,
  onOpenHub,
}: {
  workspaceId?: string | undefined
  sessionId?: string | undefined
  onOpenHub?: (() => void) | undefined
}): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller, router, store } = useServices()
  const [sheet, setSheet] = useState<OpenSheet | undefined>(undefined)
  const [reconnectingAcp, setReconnectingAcp] = useState(false)
  const [acpError, setAcpError] = useState<string | undefined>(undefined)
  const menuRef = useRef<HTMLDetailsElement>(null)
  const dismissControls = (): void => {
    const menu = menuRef.current
    if (!menu?.open) return
    menu.open = false
    menu.querySelector('summary')?.focus({ preventScroll: true })
  }

  useEffect(() => {
    const closeMenu = (event: Event): void => {
      const menu = menuRef.current
      if (!menu?.open) return
      if (event instanceof KeyboardEvent && event.key === 'Escape' && !event.isComposing) {
        event.preventDefault()
        dismissControls()
        return
      }
      if (event.target instanceof Node && !menu.contains(event.target)) {
        menu.open = false
      }
    }
    document.addEventListener('pointerdown', closeMenu)
    document.addEventListener('keydown', closeMenu)
    return () => {
      document.removeEventListener('pointerdown', closeMenu)
      document.removeEventListener('keydown', closeMenu)
    }
  }, [])

  // Viewing while this screen is showing; idle once the person leaves it, so others stop seeing them here.
  useEffect(() => {
    if (workspaceId === undefined || sessionId === undefined) return
    // openSession announces 'viewing' itself once the task is open.
    controller.openSession(workspaceId, sessionId)
    return () => { controller.setPresence('idle') }
  }, [controller, workspaceId, sessionId])

  // Each task keeps its own sheets: a sheet opened on one task never shows over another.
  useEffect(() => {
    setSheet(undefined)
    setReconnectingAcp(false)
    setAcpError(undefined)
  }, [workspaceId, sessionId])

  const selected = state.selected
  const live = state.connection.state === 'live'
  const sendPhase = selected?.send.phase

  // A send that failed before the link dropped is stale once the link is back.
  useEffect(() => {
    const open = store.getSnapshot().selected
    if (live && sendPhase === 'failed' && open !== undefined) {
      store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId: open.workspaceId, sessionId: open.sessionId })
    }
    // Only the transition to live matters; a failure while live stays visible.
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
        <div className="page-head">
          <h1 id="task-title" className="page-title">Task</h1>
        </div>
        {routed ? (
          <p role="status" aria-busy="true">Opening task…</p>
        ) : (
          <div className="empty-state">
            <h2>No task selected</h2>
            <p className="empty">Choose a task from the Inbox to open it here.</p>
            <AppLink route={{ name: 'inbox' }} className="btn">Open Inbox</AppLink>
          </div>
        )}
      </section>
    )
  }

  const summary = state.tasks[taskKey(selected.workspaceId, selected.sessionId)]
  const workspace = state.workspaces[selected.workspaceId]
  const title = selected.tail.title ?? summary?.title ?? 'Task'
  const status = statusOfSelected(state, selected)
  const view = viewForSelected(state, selected)
  const mutable = canMutate(state, selected.workspaceId)
  const chips = presenceFor(state, selected.workspaceId, selected.sessionId)
  const notices = resolutionNotices(selected)
  const draftKey = `task:${selected.workspaceId}:${selected.sessionId}`
  const sendProblem = selected.send.phase === 'failed' || selected.send.phase === 'unknown' ? selected.send.message : undefined
  const acp = selected.tail.acp
  const acpDisconnected = acp !== undefined && !acp.connected
  const handleReconnectAcp = async (): Promise<void> => {
    if (reconnectingAcp || !mutable || controller.reconnectAcp === undefined) return
    setReconnectingAcp(true)
    setAcpError(undefined)
    try {
      const outcome = await controller.reconnectAcp()
      if (!outcome.ok) setAcpError(outcome.message ?? `Could not reconnect ${acp?.name ?? 'runtime'}.`)
    } finally {
      setReconnectingAcp(false)
    }
  }
  const approvalItem = sheet?.kind === 'approval' ? selected.tail.pending.find(item => item.id === sheet.id) : undefined
  const agentsLabel = agentsButtonLabel(selected.agents.rows, summary?.agents)
  const agentTotal = selected.agents.rows.length > 0 ? selected.agents.rows.length : summary?.agents.total ?? 0
  const agentActive = selected.agents.rows.length > 0
    ? selected.agents.rows.filter(row => agentStatus(row.status).active).length
    : summary?.agents.active ?? 0
  const disabledReason = mutable
    ? undefined
    : workspace?.readOnly === true
      ? 'This machine runs a Xerxes version that cannot verify decisions from the Hub.'
      : 'Decisions need a live connection to this workspace.'

  const openAgents = (): void => {
    if (menuRef.current) menuRef.current.open = false
    setSheet({ kind: 'agents' })
    void controller.loadAgents()
  }
  const openDiff = (): void => {
    dismissControls()
    setSheet({ kind: 'diff' })
    void controller.loadWorkspaceDiff?.()
  }
  const openControlSheet = (kind: 'model' | 'effort' | 'mode' | 'goal' | 'manage'): void => {
    dismissControls()
    setSheet({ kind })
    if (kind === 'model' || kind === 'effort' || kind === 'mode') {
      void controller.loadTaskOptions?.()
    }
  }
  const closeSheet = (): void => {
    if (sheet?.kind === 'agents') controller.closeAgent()
    setSheet(undefined)
  }

  return (
    <section className="task-page" data-thread="open" aria-labelledby="task-title">
      <header className="task-head">
        <div className="task-bar">
          <AppLink route={{ name: 'inbox' }} className="task-back" ariaLabel="Back to Inbox">
            <svg className="btn-icon" viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M10 3.2L5.2 8 10 12.8" />
            </svg>
            <span className="visually-hidden">Inbox</span>
          </AppLink>
          <div className="task-ident">
            <h1 id="task-title" className="page-title task-title">{title}</h1>
            <div className="task-subline">
              <span className="card-workspace">{workspaceLabel(state, selected.workspaceId)}</span>
              <span className="task-sep" aria-hidden="true">·</span>
              <div role="status" aria-live="polite" className="task-status-inline">
                <StatusBadge view={view} />
              </div>
            </div>
          </div>
          <div className="task-capsule" role="toolbar" aria-label="Task actions">
            <button type="button" className="capsule-btn" aria-haspopup="dialog" aria-label="Workspace changes" onClick={openDiff}>
              <svg className="btn-icon" viewBox="0 0 18 18" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M9 3.5v5M6.5 6h5M6.5 13h5" />
              </svg>
            </button>
            <button type="button" className="capsule-btn" aria-haspopup="dialog" onClick={openAgents}>
              <svg className="btn-icon" viewBox="0 0 18 18" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="9" cy="4.2" r="2" />
                <circle cx="4.5" cy="13.5" r="2" />
                <circle cx="13.5" cy="13.5" r="2" />
                <path d="M9 6.2v2.4m0 0-3.3 3.2M9 8.6l3.3 3.2" />
              </svg>
              {agentTotal > 0 ? <span className={agentActive > 0 ? 'capsule-count is-live' : 'capsule-count'}>{agentTotal}</span> : null}
              <span className="visually-hidden">{agentsLabel ?? 'Agents'}</span>
            </button>
            <details
              ref={menuRef}
              className="task-menu"
              onKeyDown={event => { if (event.currentTarget.open) moveMenuFocus(event, event.currentTarget) }}
              onBlur={event => {
                if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false
              }}
              onToggle={event => {
                if (event.currentTarget.open && selected.options.phase === 'idle') {
                  void controller.loadTaskOptions?.()
                }
              }}
            >
              <summary className="capsule-btn" aria-label="Task controls">
                <svg className="btn-icon" viewBox="0 0 18 18" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
                  <path d="M3 5h12M3 9h12M3 13h12" />
                  <circle cx="6.5" cy="5" r="1.4" fill="currentColor" />
                  <circle cx="11.5" cy="9" r="1.4" fill="currentColor" />
                  <circle cx="7.5" cy="13" r="1.4" fill="currentColor" />
                </svg>
              </summary>
              <div className="task-menu-panel" role="menu" aria-label="Task controls">
                <button type="button" className="task-menu-item" role="menuitem" onClick={() => openControlSheet('model')}>
                  <span className="task-menu-text">Model: {selected.model.effective ?? 'not reported'}</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
                <button type="button" className="task-menu-item" role="menuitem" onClick={() => openControlSheet('effort')}>
                  <span className="task-menu-text">Effort: {selected.effort.effective ?? 'not reported'}</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
                <button type="button" className="task-menu-item" role="menuitem" onClick={() => openControlSheet('mode')}>
                  <span className="task-menu-text">Mode: {selected.mode.effective ?? 'code'}</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
                <button type="button" className="task-menu-item" role="menuitem" onClick={() => openControlSheet('goal')}>
                  <span className="task-menu-text">Goal{selected.goal.effective ? '' : ': none'}</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
                <button type="button" className="task-menu-item" role="menuitem" onClick={openDiff}>
                  <span className="task-menu-text">Changes</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
                <button type="button" className="task-menu-item" role="menuitem" onClick={() => openControlSheet('manage')}>
                  <span className="task-menu-text">Rename &amp; delete</span>
                  <span className="task-menu-chev" aria-hidden="true">›</span>
                </button>
              </div>
            </details>
            {onOpenHub !== undefined ? (
              <button type="button" className="capsule-btn" aria-haspopup="dialog" aria-label="Hub and workspaces" onClick={onOpenHub}>
                <svg className="btn-icon" viewBox="0 0 18 18" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <rect x="3" y="3.5" width="12" height="4.5" rx="1.5" />
                  <rect x="3" y="10" width="12" height="4.5" rx="1.5" />
                  <circle cx="5.6" cy="5.75" r="0.6" fill="currentColor" />
                  <circle cx="5.6" cy="12.25" r="0.6" fill="currentColor" />
                </svg>
                <span className={live ? 'capsule-dot is-live' : 'capsule-dot'} aria-hidden="true" />
              </button>
            ) : null}
          </div>
        </div>
        {chips.length === 0 ? null : (
          <ul className="chips" aria-label="People on this task">
            {chips.map(chip => <li key={chip.userId} className="chip">{chip.name}{chip.state === 'typing' ? ' · typing' : ''}</li>)}
          </ul>
        )}
      </header>

      {selected.error !== undefined ? (
        <div role="alert" className="notice is-error">
          <p>{selected.phase === 'error' ? 'Could not open this task' : 'Could not refresh this task'}: {selected.error}</p>
          <button type="button" className="btn" onClick={() => { if (workspaceId !== undefined && sessionId !== undefined) controller.openSession(workspaceId, sessionId) }}>Try again</button>
        </div>
      ) : null}
      {selected.phase === 'loading' ? <p role="status" aria-busy="true">Loading task…</p> : null}
      {workspace?.readOnly === true ? (
        <p role="status" className="notice">View only. This machine runs a Xerxes version that cannot verify commands from the Hub. Update Xerxes there to send, steer or approve from your phone.</p>
      ) : null}

      <TaskTranscript key={`${selected.workspaceId}:${selected.sessionId}`} selected={selected} working={isRunning(status)}>
        {notices.length === 0 ? null : <ul className="notes" role="status">{notices.map(notice => <li key={notice.id}>{notice.text}</li>)}</ul>}
        {selected.tail.queuedSteers > 0 ? <p className="block-meta">{plural(selected.tail.queuedSteers, 'steer')} queued for the next step.</p> : null}
        <TodoCard todos={selected.tail.todos} />
        <InlineInteractions
          items={selected.tail.pending}
          decisions={selected.decisions}
          canRespond={mutable}
          disabledReason={disabledReason}
          onDecide={(id, decision) => { void controller.decide(id, decision) }}
          onAnswer={(id, answers) => { void controller.answerQuestion(id, answers) }}
          onDetails={id => setSheet({ kind: 'approval', id })}
        />
      </TaskTranscript>

      {acpDisconnected && controller.reconnectAcp !== undefined ? (
        <div role="status" className="acp-reconnect-bar">
          <div className="acp-reconnect-copy">
            <strong>{acp.name} is disconnected</strong>
            <p className="block-meta">Resume this session before sending.</p>
            {acpError !== undefined ? <p role="alert" className="field-error">{acpError}</p> : null}
          </div>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!mutable || reconnectingAcp}
            onClick={() => { void handleReconnectAcp() }}
          >
            {reconnectingAcp ? 'Reconnecting…' : `Reconnect ${acp.name}`}
          </button>
        </div>
      ) : null}

      <Composer
        key={draftKey}
        draftKey={draftKey}
        mode={composerMode(status)}
        running={isRunning(status)}
        canSend={mutable}
        sendMessage={sendProblem}
        onEdited={() => {
          if (store.getSnapshot().selected?.send.phase === 'idle') return
          store.dispatch({ type: 'send', state: { phase: 'idle' }, workspaceId: selected.workspaceId, sessionId: selected.sessionId })
        }}
      />

      {sheet?.kind === 'model' ? (
        <ModelSheet
          workspace={workspace}
          options={selected.options}
          field={selected.model}
          canChange={mutable}
          onChoose={(profile, model) => { void controller.setModel(profile, model) }}
          onRefresh={() => { void controller.loadTaskOptions?.() }}
          onClose={closeSheet}
        />
      ) : null}
      {sheet?.kind === 'effort' ? (
        <EffortSheet
          workspace={workspace}
          options={selected.options}
          field={selected.effort}
          canChange={mutable}
          onChoose={effort => { void controller.setEffort?.(effort) }}
          onRefresh={() => { void controller.loadTaskOptions?.() }}
          onClose={closeSheet}
        />
      ) : null}
      {sheet?.kind === 'mode' ? (
        <ModeSheet
          options={selected.options}
          field={selected.mode}
          canChange={mutable}
          onChoose={mode => { void controller.setMode?.(mode) }}
          onClose={closeSheet}
        />
      ) : null}
      {sheet?.kind === 'goal' ? (
        <GoalSheet field={selected.goal} canChange={mutable} onSave={objective => { void controller.setGoal(objective) }} onClose={closeSheet} />
      ) : null}
      {sheet?.kind === 'diff' ? (
        <DiffSheet diff={selected.diff} onRefresh={() => { void controller.loadWorkspaceDiff?.() }} onClose={closeSheet} />
      ) : null}
      {sheet?.kind === 'manage' ? (
        <ManageTaskSheet
          title={title}
          running={isRunning(status)}
          canChange={mutable}
          onRename={nextTitle => controller.renameTask?.(nextTitle) ?? Promise.resolve({ ok: false, message: 'Rename is not available.' })}
          onDelete={async () => {
            const res = await (controller.deleteTask?.() ?? Promise.resolve({ ok: false, message: 'Delete is not available.' }))
            if (res.ok) {
              closeSheet()
              router.navigate({ name: 'inbox' })
            }
            return res
          }}
          onClose={closeSheet}
        />
      ) : null}
      {sheet?.kind === 'agents' ? (
        <AgentsSheet
          agents={selected.agents}
          detail={selected.agentDetail}
          now={now}
          canMutate={mutable}
          onOpen={id => { void controller.inspectAgent(id) }}
          onBack={() => controller.closeAgent()}
          onRetryList={() => { void controller.loadAgents() }}
          onRetryDetail={id => { void controller.inspectAgent(id) }}
          onSteerAgent={controller.steerAgent}
          onInterruptAgent={controller.interruptAgent}
          onClose={closeSheet}
        />
      ) : null}
      {approvalItem !== undefined ? (
        <ApprovalSheet
          item={approvalItem}
          decision={selected.decisions[approvalItem.id]}
          canRespond={mutable}
          disabledReason={disabledReason}
          onDecide={decision => { void controller.decide(approvalItem.id, decision) }}
          onAnswer={answers => { void controller.answerQuestion(approvalItem.id, answers) }}
          onClose={closeSheet}
        />
      ) : null}
    </section>
  )
}
