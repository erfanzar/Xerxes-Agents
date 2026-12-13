// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import { toolFailureText } from './blocks.js'
import { desktopError } from './desktopRpc.js'
import { ToolCallsSection } from './Execution.js'
import { Icon } from './Icon.js'
import { store } from './store.js'
import type { Block, SessionRow } from './types.js'

export function agentKindLabel(details: { readonly model?: string; readonly providerProfile?: string; readonly reasoningEffort?: string } | undefined): string {
  const model = details?.model?.trim() ?? ''
  if (!model) return ''
  const profile = details?.providerProfile?.trim() ?? '', effort = details?.reasoningEffort?.trim() ?? ''
  const route = profile && !model.startsWith(`${profile}/`) ? `${profile}/${model}` : model
  return effort ? `${route}[${effort}]` : route
}

export function agentState(s: string): { label: string; priority: number; tone: string } {
  if (/^(failed|error|timeout)$/.test(s)) return { label: 'Failed', priority: 2, tone: 'failed' }
  if (/^(waiting|blocked|needs_input)$/.test(s)) return { label: 'Needs attention', priority: 1, tone: 'waiting' }
  if (/^(running|working|acting|queued|pending|starting)$/.test(s)) return { label: s === 'queued' || s === 'pending' ? 'Queued' : s === 'starting' ? 'Awaiting runtime status' : 'Working', priority: 0, tone: 'working' }
  if (/^(done|completed|succeeded)$/.test(s)) return { label: 'Completed', priority: 3, tone: 'done' }
  if (/^(cancelled|canceled|interrupted)$/.test(s)) return { label: 'Stopped', priority: 2, tone: 'stopped' }
  return { label: s || 'Unknown', priority: 2, tone: 'idle' }
}

const fleetCache = new WeakMap<readonly SessionRow[], { readonly inputs: readonly Block[]; readonly result: readonly SessionRow[] }>()
const affectsRoster = (b: Block): boolean => b.kind === 'user' || b.kind === 'tools' || b.kind === 'agents'

export function activityFleetRows(rows: readonly SessionRow[], blocks: readonly Block[]): readonly SessionRow[] {
  const last = blocks.findLastIndex(b => b.kind === 'agents')
  if (last < 0) { fleetCache.delete(rows); return rows }
  const cached = fleetCache.get(rows)
  if (cached) {
    let count = 0, matches = true
    for (let i = 0; i <= last; i++) { const b = blocks[i]!; if (affectsRoster(b) && cached.inputs[count++] !== b) { matches = false; break } }
    if (matches && count === cached.inputs.length) return cached.result
  }
  const inputs: Block[] = []
  for (let i = 0; i <= last; i++) if (affectsRoster(blocks[i]!)) inputs.push(blocks[i]!)
  const result = mergeFleetRows(rows, inputs); fleetCache.set(rows, { inputs, result }); return result
}

function mergeFleetRows(rows: readonly SessionRow[], blocks: readonly Block[]): readonly SessionRow[] {
  const result = [...rows], byId = new Map<string, number>(), byRequest = new Map<string, number>(), byTitle = new Map<string, number>()
  const index = (r: SessionRow, at: number) => {
    if (!byId.has(r.id)) byId.set(r.id, at)
    const req = r.agentDetails?.requestKey; if (req && !byRequest.has(req)) byRequest.set(req, at)
    if (!byTitle.has(r.title)) byTitle.set(r.title, at)
  }
  result.forEach(index)
  const failures = new Map<string, string>()
  for (const block of blocks) {
    if (block.kind === 'user') failures.clear()
    if (block.kind === 'tools') for (const t of block.items) failures.set(t.id, toolFailureText({ error: t.error, result: t.output }, t.output))
    if (block.kind !== 'agents') continue
    for (const orig of block.members) {
      const err = !orig.runtimeId ? failures.get(orig.key.slice(0, orig.key.lastIndexOf(':'))) : ''
      const m = err && orig.status === 'working' ? { ...orig, status: 'failed', error: err } : orig
      const matched = m.runtimeId ? (byId.get(m.runtimeId) ?? -1) : Math.min(byId.get(m.key) ?? Infinity, byRequest.get(m.key) ?? Infinity, byTitle.get(m.title) ?? Infinity)
      if (matched >= 0 && Number.isFinite(matched)) {
        const row = result[matched]!
        result[matched] = { ...row, agentDetails: { summary: '', error: '', model: '', filesRead: [], filesWritten: [], ...row.agentDetails, requestKey: m.key, baseAgent: row.agentDetails?.baseAgent || m.baseAgent || '', goal: row.agentDetails?.goal || m.prompt || '' } }
        if (!byRequest.has(m.key)) byRequest.set(m.key, matched); continue
      }
      index({ id: m.key, title: m.title } as SessionRow, result.length)
      result.push({
        id: m.key, key: m.key, title: m.title, status: m.status === 'working' ? (m.backgroundTaskId ? 'running' : 'starting') : m.status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false,
        agentDetails: { provisional: true, baseAgent: m.baseAgent || '', goal: m.prompt || '', error: m.error || '', model: m.model || '', providerProfile: m.providerProfile || '', filesRead: [], filesWritten: [],
          summary: m.summary || (agentState(m.status).priority < 2 ? 'The spawn request is visible in the conversation. Waiting for the runtime to report this agent’s identity and state.' : 'This request has finished. Its runtime details were not recorded; the original request is retained.') },
      })
    }
  }
  return result
}

export function AgentRoster({ rows, onInspect }: { rows: readonly SessionRow[]; onInspect?: (id: string) => void }): ReactElement {
  const ordered = [...rows].sort((a, b) => agentState(a.status).priority - agentState(b.status).priority)
  const current = ordered.filter(r => agentState(r.status).priority < 2), completed = ordered.filter(r => agentState(r.status).priority >= 2)
  const failures = completed.filter(r => agentState(r.status).tone === 'failed').length
  const renderRows = (members: readonly SessionRow[]) => members.map(row => {
    const state = agentState(row.status), info = row.agentDetails, latest = info?.toolCalls?.findLast(c => c.state === 'working')
    const preview = info?.error || (state.tone === 'working' ? info?.notes?.at(-1) || latest?.arg || info?.thinking?.at(-1) : '') || info?.summary
    const head = <><Icon name="chevron" size={13} /><span className="agent-record__title">{row.title}</span><span className="agent-record__state">{state.label}</span>{preview && <span className="agent-record__preview">{preview}</span>}{(info?.model || info?.toolCount !== undefined) && <span className="agent-record__meta">{info.model && <span>{info.model}</span>}{info.toolCount !== undefined && info.toolCount > 0 && <span>{info.toolCount} tools</span>}</span>}</>
    if (onInspect) return <div className="agent-record" key={row.id} data-state={state.tone}><button type="button" className="agent-record__open" onClick={() => onInspect(row.id)}>{head}</button></div>
    return <details className="agent-record" key={row.id} data-state={state.tone}><summary>{head}</summary>
      <div className="agent-record__details">
        {info?.goal && info.goal !== row.title && <p>{info.goal}</p>}
        {info?.parentId && <p>Created by {rows.find(p => p.id === info.parentId)?.title || info.parentId}</p>}
        <p>{preview || (state.tone === 'working' ? 'The agent is working. No summary has been reported yet.' : 'No summary was reported for this agent.')}</p>
        {info?.error && info.summary && <p>{info.summary}</p>}
        {info && (info.inputTokens !== undefined || info.outputTokens !== undefined) && <dl>{info.inputTokens !== undefined && <><dt>Input tokens</dt><dd>{info.inputTokens.toLocaleString()}</dd></>}{info.outputTokens !== undefined && <><dt>Output tokens</dt><dd>{info.outputTokens.toLocaleString()}</dd></>}</dl>}
        {info && ([['Files read', info.filesRead], ['Files changed', info.filesWritten]] as const).map(([lbl, paths]) => Array.isArray(paths) && paths.length > 0 ? <div key={lbl}><strong>{lbl}</strong><ul>{paths.map(p => <li key={p}><code>{p}</code></li>)}</ul></div> : null)}
        {info?.toolCalls && info.toolCalls.length > 0 && <ToolCallsSection items={info.toolCalls} />}
        {info?.thinking && info.thinking.length > 0 && <details><summary>Reasoning</summary>{info.thinking.map((l, i) => <p key={i}>{l}</p>)}</details>}
        {info?.notes && info.notes.length > 0 && <details><summary>Progress</summary>{info.notes.map((l, i) => <p key={i}>{l}</p>)}</details>}
        {!info?.provisional && <AgentControls id={row.id} active={state.tone === 'working'} />}
      </div>
    </details>
  })
  return <div className="agent-roster">
    {current.length > 0 && <div className="agent-roster__current">{renderRows(current)}</div>}
    {completed.length > 0 && <details className="agent-roster__history"><summary><Icon name="chevron" size={13} /><span>Past agents</span><span>{completed.length}{failures ? ` · ${failures} failed` : ''}</span></summary>{renderRows(completed)}</details>}
  </div>
}

export function AgentControls({ id, active }: { id: string; active: boolean }): ReactElement {
  const [busy, setBusy] = useState(false), [message, setMessage] = useState(''), [feedback, setFeedback] = useState(''), [failed, setFailed] = useState(false)
  const run = async (action: 'send' | 'control'): Promise<void> => {
    if (busy) return
    setBusy(true); setFeedback(''); setFailed(false)
    try { setFeedback(action === 'send' ? await store.steerAgent(id, message) : await store.controlAgent(id, active ? 'stop' : 'retry', message)); if (action === 'send') setMessage('') }
    catch (e) { setFailed(true); setFeedback(desktopError(e)) } finally { setBusy(false) }
  }
  return <div className="agent-controls">
    <label>{active ? 'Message this agent' : 'Follow-up for retry'}<input value={message} onChange={e => setMessage(e.target.value)} placeholder={active ? 'Redirect at its next step' : 'Optional instruction'} onKeyDown={e => { if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229 && active && message.trim()) { e.preventDefault(); void run('send') } }} /></label>
    <div className="agent-controls__row">
      {active && <button type="button" className="btn btn--solid" disabled={busy || !message.trim()} onClick={() => void run('send')}>{busy ? 'Sending…' : 'Send'}</button>}
      <button type="button" className="btn" disabled={busy} onClick={() => void run('control')}>{busy ? 'Requesting…' : active ? 'Stop agent' : 'Retry agent'}</button>
    </div>
    {feedback && <p role={failed ? 'alert' : 'status'} data-error={failed || undefined}>{feedback}</p>}
  </div>
}
