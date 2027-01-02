// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import { plural, relativeTime } from '../../client/format.js'
import type { AgentRow, AgentStep, TodoItem } from '../../client/taskTypes.js'
import { Markdown } from './Markdown.js'
import { ErrorBanner, Sheet, useAsyncFeedback } from './Sheet.js'
import { ToolRow } from './ToolRow.js'
import { agentStatus, argsSummary } from './toolView.js'

type LoadPhase = 'idle' | 'loading' | 'ready' | 'error'
export interface AgentListView { readonly phase: LoadPhase; readonly rows: readonly AgentRow[]; readonly error?: string | undefined }
export interface AgentDetailView { readonly phase: LoadPhase; readonly agentId?: string | undefined; readonly agent?: AgentRow | undefined; readonly steps: readonly AgentStep[]; readonly truncated: boolean; readonly error?: string | undefined }

export interface AgentsPanelProps {
  readonly agents: AgentListView; readonly detail: AgentDetailView; readonly now: number; readonly canMutate?: boolean | undefined
  readonly onOpen: (agentId: string) => void; readonly onBack: () => void; readonly onRetryList: () => void; readonly onRetryDetail: (agentId: string) => void
  readonly onSteerAgent?: ((agentId: string, message: string) => Promise<{ readonly ok: boolean; readonly message?: string }>) | undefined
  readonly onInterruptAgent?: ((agentId: string) => Promise<{ readonly ok: boolean; readonly message?: string }>) | undefined
}

const agentTitle = (agent: AgentRow): string => agent.title || agent.name || agent.id
const agentLine = (agent: AgentRow, now: number): string => {
  const when = agent.updatedAt ?? agent.startedAt
  return [agent.toolCalls !== undefined ? plural(agent.toolCalls, 'tool call') : '', agent.model ?? '', when !== undefined ? `updated ${relativeTime(when, now)}` : ''].filter(Boolean).join(' · ')
}

/** Above this many agents the list takes the whole screen. */
const SHORT_LIST = 4
const agentRank = (agent: AgentRow): number => { const s = agentStatus(agent.status); return s.tone === 'problem' ? 0 : s.active ? 1 : 2 }

export function TodoCard({ todos }: { todos: readonly TodoItem[] | undefined }): ReactElement | null {
  if (!todos?.length) return null
  const done = todos.filter(t => t.status === 'completed').length
  return (
    <details className="card todo-card" open>
      <summary className="todo-head"><span>Todo list</span><span className="block-meta">{done} of {todos.length} done</span></summary>
      <ul className="todo-list" aria-label="Todo list">
        {todos.map((t, i) => (
          <li key={i} className={`todo todo-${t.status}`}>
            <span className="todo-box" role="img" aria-label={t.status === 'completed' ? 'done' : t.status === 'in_progress' ? 'in progress' : 'not started'}>{t.status === 'completed' ? '✓' : t.status === 'in_progress' ? '•' : ''}</span>
            <span className="todo-text">{t.content}</span>
          </li>
        ))}
      </ul>
    </details>
  )
}

function AgentStatusChip({ status }: { status: string }): ReactElement {
  const view = agentStatus(status)
  return <span className={`agent-status agent-${view.tone}`}>{view.active ? <span className="tool-spin" aria-hidden="true" /> : null}{view.label}</span>
}

export function AgentStepView({ step }: { step: AgentStep }): ReactElement {
  switch (step.kind) {
    case 'tool': return <ToolRow tool={{ name: step.name ?? 'tool', summary: argsSummary(step.args), state: step.state ?? 'done', args: step.args, output: step.output }} />
    case 'thinking': return <details className="fold"><summary>{step.state === 'working' ? 'Thinking…' : 'Thought it through'}</summary><p className="block-text block-dim">{step.text ?? ''}</p></details>
    case 'text': return <Markdown text={step.text ?? ''} className="block-md" />
    case 'notice': return <p className={`block-notice${step.state === 'error' ? ' is-error' : ''}`}>{step.text ?? ''}</p>
  }
}

function AgentList({ agents, now, onOpen, onRetryList }: Pick<AgentsPanelProps, 'agents' | 'now' | 'onOpen' | 'onRetryList'>): ReactElement {
  return (
    <>
      {agents.phase === 'error' ? <ErrorBanner message={`Could not load the agents: ${agents.error ?? 'unknown error'}`} onRetry={onRetryList} /> : null}
      {(agents.phase === 'loading' || agents.phase === 'idle') && agents.rows.length === 0 ? <p role="status" aria-busy="true">Loading agents…</p> : null}
      {agents.phase === 'ready' && agents.rows.length === 0 ? <p className="empty">This task has not started any agents.</p> : null}
      {agents.rows.length === 0 ? null : (
        <ul className="agent-list" aria-label="Agents">
          {[...agents.rows].sort((a, b) => agentRank(a) - agentRank(b)).map(agent => {
            const meta = agentLine(agent, now)
            return (
              <li key={agent.id}>
                <button type="button" className="agent-row" onClick={() => onOpen(agent.id)}>
                  <span className="agent-row-top"><span className="agent-name">{agentTitle(agent)}</span><AgentStatusChip status={agent.status} /></span>
                  {agent.name !== '' && agent.title !== '' && agent.name !== agent.title ? <span className="block-meta">{agent.name}</span> : null}
                  {meta === '' ? null : <span className="block-meta">{meta}</span>}
                  {agent.error === undefined ? null : <span className="field-error">{agent.error}</span>}
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </>
  )
}

function AgentDetail({ detail, now, canMutate, onBack, onRetryDetail, onSteerAgent, onInterruptAgent }:
  Pick<AgentsPanelProps, 'detail' | 'now' | 'canMutate' | 'onBack' | 'onRetryDetail' | 'onSteerAgent' | 'onInterruptAgent'>): ReactElement {
  const { agent } = detail
  const [steerDraft, setSteerDraft] = useState('')
  const { busy, feedback, run } = useAsyncFeedback()
  const canControl = agent !== undefined && agentStatus(agent.status).active && canMutate === true && detail.agentId !== undefined
  return (
    <div className="agent-detail">
      <button type="button" className="btn btn-quiet" onClick={onBack}>‹ All agents</button>
      {agent === undefined ? null : (
        <header className="agent-detail-head">
          <h3 className="card-title">{agentTitle(agent)}</h3>
          <AgentStatusChip status={agent.status} />
          {agentLine(agent, now) === '' ? null : <p className="block-meta">{agentLine(agent, now)}</p>}
          {agent.summary ? <p className="block-text">{agent.summary}</p> : null}
          {agent.error === undefined ? null : <p role="alert" className="field-error">{agent.error}</p>}
        </header>
      )}
      {canControl && (onSteerAgent !== undefined || onInterruptAgent !== undefined) ? (
        <div className="agent-actions">
          {onSteerAgent !== undefined ? (
            <form className="agent-steer-form" onSubmit={e => { e.preventDefault(); const t = steerDraft.trim(); if (!busy && t) void run(() => onSteerAgent(detail.agentId!, t), 'Message sent to agent.', 'Could not message agent.', () => setSteerDraft('')) }}>
              <input type="text" value={steerDraft} placeholder="Message this agent…" aria-label="Message this agent" onChange={e => setSteerDraft(e.target.value)} disabled={busy} />
              <button type="submit" className="btn btn-primary" disabled={busy || steerDraft.trim() === ''}>Send</button>
            </form>
          ) : null}
          {onInterruptAgent !== undefined ? <button type="button" className="btn" disabled={busy} onClick={() => { if (!busy) void run(() => onInterruptAgent(detail.agentId!), 'Stop requested.', 'Could not stop agent.') }}>Stop agent</button> : null}
          {feedback !== undefined ? <p role={feedback.error ? 'alert' : 'status'} className={feedback.error ? 'field-error' : 'block-meta'}>{feedback.text}</p> : null}
        </div>
      ) : null}
      {detail.phase === 'error' ? <ErrorBanner message={`Could not load this agent: ${detail.error ?? 'unknown error'}`} onRetry={detail.agentId === undefined ? undefined : () => onRetryDetail(detail.agentId!)} /> : null}
      {detail.phase === 'loading' && detail.steps.length === 0 ? <p role="status" aria-busy="true">Loading steps…</p> : null}
      {detail.truncated ? <p className="block-meta">Showing the latest steps only.</p> : null}
      {detail.phase === 'ready' && detail.steps.length === 0 ? <p className="empty">No steps recorded yet.</p> : null}
      {detail.steps.length === 0 ? null : (
        <ol className="blocks agent-steps" aria-label="Agent steps">
          {detail.steps.map((step, i) => <li key={i} className={`block block-${step.kind === 'text' ? 'assistant' : step.kind === 'tool' ? 'tools' : step.kind}`}><AgentStepView step={step} /></li>)}
        </ol>
      )}
    </div>
  )
}

export function AgentsPanel(props: AgentsPanelProps): ReactElement {
  return props.detail.agentId === undefined ? <AgentList {...props} /> : <AgentDetail {...props} />
}

export function AgentsSheet({ onClose, ...panel }: AgentsPanelProps & { readonly onClose: () => void }): ReactElement {
  const full = panel.detail.agentId !== undefined || panel.agents.rows.length > SHORT_LIST
  return <Sheet title={panel.detail.agentId === undefined ? 'Agents' : panel.detail.agent === undefined ? 'Agent' : agentTitle(panel.detail.agent)} onClose={onClose} fullScreen={full}><AgentsPanel {...panel} /></Sheet>
}

export function agentsButtonLabel(rows: readonly AgentRow[], counts: { readonly total: number; readonly active: number } | undefined): string | undefined {
  const total = rows.length > 0 ? rows.length : counts?.total ?? 0
  if (total === 0) return undefined
  const active = rows.length > 0 ? rows.filter(row => agentStatus(row.status).active).length : counts?.active ?? 0
  return `${plural(total, 'agent')}${active > 0 ? ` · ${active} running` : ''}`
}
