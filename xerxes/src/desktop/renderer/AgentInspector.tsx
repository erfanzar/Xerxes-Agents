// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactElement } from 'react'
import { pageIsInactive } from './pageVisibility.js'
import { usePanelDraft } from './panelDrafts.js'
import { agentState } from './AgentRoster.js'
import { desktopCall, desktopError, record, text, type RpcRecord } from './desktopRpc.js'
import { OutputViewer, readableOutput } from './OutputViewer.js'
import type { Block, SessionRow } from './types.js'
import { Markdown } from './markdown.js'
import { agentResult, resultLabel } from './agentResult.js'
import { ActivityGroup, BlockView } from './App.js'
import { isDisclosedActivity, keyedActivityGroups } from './activityGroups.js'
import { useTranscriptScroll } from './transcriptScroll.js'
import { Icon } from './Icon.js'
import { store } from './store.js'
import { AGENT_HISTORY_PAGE, agentHistoryBlocks, agentLiveEventOf, agentTranscriptBlocks, appendLiveEvent, liveAgentBlocks, prependAgentHistory, readAgentHistory, refreshAgentHistory, retainLiveEvents, settleSavedTools, toolIdsOf, type AgentHistoryState, type AgentLiveEvent } from './agentTranscript.js'

export const agentProse = (s: string): string => s.replace(/^[ \t]*<\/?[a-z_][\w-]*>[ \t]*$/gim, '').replace(/\n{3,}/g, '\n\n').trim()
const LIVE_POLL_MS = 2000, inspected = new Map<string, RpcRecord>(), inspectedListeners = new Set<() => void>()
type HistoryView = { readonly kind: 'unknown' | 'unsupported' } | { readonly kind: 'unavailable'; readonly note: string } | { readonly kind: 'page'; readonly state: AgentHistoryState }
interface ReceivedEvent extends AgentLiveEvent { readonly seq: number }
const subInspected = (fn: () => void): (() => void) => { inspectedListeners.add(fn); return () => { inspectedListeners.delete(fn) } }
function publishAgentDetail(key: string, detail: RpcRecord): void {
  inspected.delete(key); inspected.set(key, detail)
  while (inspected.size > 32) { const k = inspected.keys().next().value; if (k === undefined) break; inspected.delete(k) }
  for (const fn of inspectedListeners) fn()
}
function agentFacts(row: SessionRow, detail: RpcRecord | null) {
  const info = row.agentDetails, raw = text(detail?.output), res = agentResult(raw)
  return {
    base: info?.baseAgent || text(detail?.agent_id), parent: info?.parentId || text(detail?.parent_id) || text(detail?.creator_id), prompt: info?.goal || text(detail?.prompt),
    model: info?.model || text(detail?.model), profile: info?.providerProfile || text(detail?.provider_profile), effort: info?.reasoningEffort || text(detail?.reasoning_effort),
    result: res ?? (info?.summary ? agentResult(info.summary) : null), output: res?.complete ? JSON.stringify(res.fields, null, 2) : readableOutput(raw), outputTrimmed: detail?.output_truncated === true || res?.complete === false,
  }
}
export function retainedAgentBlocks(info: SessionRow['agentDetails'], prompt: string, reply: string): Block[] {
  const blocks: Block[] = [], thinking = (info?.thinking ?? []).map(agentProse).filter(Boolean), calls = info?.toolCalls ?? []
  if (prompt) blocks.push({ kind: 'user', id: -1, text: prompt })
  if (thinking.length) blocks.push({ kind: 'thinking', id: -2, text: thinking.join('\n\n'), streaming: false })
  ;(info?.notes ?? []).map(agentProse).filter(Boolean).forEach((note, i) => blocks.push({ kind: 'agent', id: -10 - i, text: note, streaming: false }))
  if (calls.length) blocks.push({ kind: 'tools', id: -3, items: calls, running: calls.some(c => c.state === 'working') })
  if (reply) blocks.push({ kind: 'agent', id: -4, text: reply, streaming: false })
  return blocks
}
function provisionalCopy(state: ReturnType<typeof agentState>, info: NonNullable<SessionRow['agentDetails']>) {
  const wfErr = /workflow/i.test(info.error || ''), bgWf = Boolean(info.summary && /Background workflow/i.test(info.summary)), active = state.priority < 2
  return {
    note: state.tone === 'failed' && info.error ? (wfErr ? 'The workflow script failed during execution. Inspect the error output below.' : 'The spawn request failed before an agent identity was confirmed. No running agent is reported for this request.') : active ? (bgWf ? 'This workflow is running as a background task. Open Activity to watch its live output and logs.' : 'Waiting for the runtime to identify this spawn request.') : 'This request has finished. Its runtime identity was not recorded.',
    head: state.tone === 'failed' ? (wfErr ? 'Workflow execution failed.' : 'This request did not start an agent.') : active ? (bgWf ? 'Running in Activity.' : 'Not controllable yet.') : 'Read-only.',
    body: state.tone === 'failed' && wfErr ? 'The failure came from the workflow script itself; the agent can fix and re-run it.' : active && bgWf ? 'Open Activity to view logs or cancel this background workflow.' : state.tone !== 'failed' && active ? 'Message and stop appear once the runtime confirms this agent.' : 'No runtime identity was recorded, so it cannot be messaged or retried.',
  }
}

export function AgentInspector({ row, sessionKey, online }: { row: SessionRow; rows?: readonly SessionRow[]; sessionKey: string; online: boolean }): ReactElement {
  const info = row.agentDetails, [detail, setDetail] = useState<RpcRecord | null>(null), [error, setError] = useState(''), [retry, setRetry] = useState(0)
  const [history, setHistory] = useState<HistoryView>({ kind: 'unknown' }), [live, setLive] = useState<readonly ReceivedEvent[]>([]), [older, setOlder] = useState({ loading: false, error: '' })
  const received = useRef(0), blockIds = useRef(new Map<string, number>()), state = agentState(row.status), active = state.priority < 2, detailKey = `${sessionKey}:${row.id}`
  useEffect(() => {
    if (!online || info?.provisional) return
    let cur = true, timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      try {
        if (pageIsInactive()) { if (cur && active) timer = setTimeout(() => void load(), 5000); return }
        const sent = received.current, res = await desktopCall(window.xerxes, sessionKey, 'subagent.inspect', { task: row.id, history_limit: AGENT_HISTORY_PAGE }), agent = record(res.agent)
        if (text(agent.id) !== row.id) throw new Error('The daemon returned a different agent. Refresh to try again.')
        const read = readAgentHistory(res)
        if (cur) {
          setDetail(agent); setError(''); publishAgentDetail(detailKey, agent)
          setHistory(p => read.kind === 'page' ? { kind: 'page', state: refreshAgentHistory(p.kind === 'page' ? p.state : null, read.page, read.clipped) } : p.kind === 'page' ? p : read)
          if (read.kind === 'page') setLive(ev => retainLiveEvents(ev, sent, read.page))
        }
      } catch (f) { if (cur) setError(desktopError(f)) }
      if (cur && active) timer = setTimeout(() => void load(), LIVE_POLL_MS)
    }
    void load(); return () => { cur = false; if (timer) clearTimeout(timer) }
  }, [row.id, sessionKey, online, info?.provisional, state.priority, retry])
  useEffect(() => info?.provisional ? undefined : window.xerxes.onEvent(e => {
    if (e.type !== 'subagent_event') return
    const next = agentLiveEventOf(e.payload, row.id)
    if (next) { received.current += 1; setLive(ev => appendLiveEvent(ev, { ...next, seq: received.current })) }
  }), [row.id, info?.provisional])
  const page = history.kind === 'page' ? history.state : null
  const loadOlder = async (): Promise<void> => {
    if (!page?.more || !page.before || older.loading) return
    const before = page.before; setOlder({ loading: true, error: '' })
    try {
      const read = readAgentHistory(await desktopCall(window.xerxes, sessionKey, 'subagent.inspect', { task: row.id, history_limit: AGENT_HISTORY_PAGE, before }))
      if (read.kind !== 'page') throw new Error('Earlier activity is not available from this runtime.')
      setHistory(p => p.kind === 'page' && p.state.before === before ? { kind: 'page', state: prependAgentHistory(p.state, read.page, read.clipped) } : p)
      setOlder({ loading: false, error: '' })
    } catch (f) { setOlder({ loading: false, error: desktopError(f) }) }
  }
  const scroll = useTranscriptScroll(`agent:${row.id}`, { more: Boolean(page?.more), loading: older.loading, automatic: !older.error, load: loadOlder })
  const facts = agentFacts(row, detail), reply = info?.provisional || facts.result?.complete ? '' : agentProse(info?.summary || '') || facts.output
  const loading = history.kind === 'unknown' && online && !info?.provisional && !error
  const base = useMemo((): Block[] => loading ? (facts.prompt ? [{ kind: 'user', id: -1, text: facts.prompt }] : []) : !page ? retainedAgentBlocks(info, facts.prompt, reply) : (() => { const s = agentHistoryBlocks(page.actions, blockIds.current, active); return page.more || !facts.prompt || s.some(b => b.kind === 'user') ? s : [{ kind: 'user', id: -1, text: facts.prompt }, ...s] })(), [loading, page, active, info, facts.prompt, reply])
  const blocks = useMemo(() => agentTranscriptBlocks(settleSavedTools(base, live), liveAgentBlocks(live, toolIdsOf(base), active), active), [base, live, active])
  const prov = info?.provisional ? provisionalCopy(state, info) : null
  return <section className="agent-inspector agent-pane" aria-label="Agent inspector" data-state={state.tone}>
    <div className="stream agent-transcript" ref={scroll.ref} tabIndex={0} role="region" aria-label="Agent conversation">
      <div className="stream__col">
        {!online && <p role="status" className="agent-transcript__note">Disconnected. Showing what was loaded so far; reconnect for updates and controls.</p>}
        {history.kind === 'unsupported' && detail && <p className="agent-transcript__note">This runtime keeps only a summary of this agent’s work. Update the runtime to follow every step.</p>}
        {history.kind === 'unavailable' && <p className="agent-transcript__note">{history.note}</p>}
        {prov && <p role="status" className="agent-transcript__note">{prov.note}</p>}
        {page && (page.more || older.error) && <div className="history-pager"><button type="button" className="btn" disabled={older.loading} onClick={() => void scroll.loadOlder()}>{older.loading ? 'Loading earlier activity…' : older.error ? 'Retry loading earlier activity' : 'Show earlier activity'}</button>{older.error && <p role="alert">{older.error}</p>}</div>}
        <AgentTranscriptFeed blocks={blocks} active={active} />
        {!page && !loading && facts.result && <section className="msg msg--agent"><AgentResultFields result={facts.result} /></section>}
        {loading && <p className="agent-transcript__note">Loading the agent’s conversation…</p>}
        {page?.clipped && <p className="agent-transcript__note">Some long text in this conversation is shortened.</p>}
        {info?.error && <p className="studio-error">{info.error}</p>}
        {error && <div role="alert" className="studio-error"><p>{error}</p><button type="button" className="btn" disabled={!online} onClick={() => setRetry(v => v + 1)}>Retry agent details</button></div>}
      </div>
      {scroll.showJumpLatest && blocks.length > 0 && <div className="jump-latest-dock" data-scroll-ignore="true"><button type="button" className="jump-latest" data-working={active || undefined} title={active ? 'Still working · Jump to latest' : 'Jump to latest'} onClick={scroll.scrollToLatest}><span className="jump-latest__label">{active ? 'Still working · Jump to latest' : 'Jump to latest'}</span> <Icon name="chevron" size={12} /></button></div>}
    </div>
    {prov ? <div className="agent-dock agent-dock--readonly composer-wrap" role="note"><div className="composer-dock"><p><strong>{prov.head}</strong>{' '}{prov.body}</p></div></div> : <AgentDock key={row.id} sessionKey={sessionKey} id={row.id} title={row.title} active={active} online={online} />}
  </section>
}

export function AgentDetailsCard({ row, rows, sessionKey }: { row: SessionRow; rows: readonly SessionRow[]; sessionKey: string }): ReactElement {
  const info = row.agentDetails, state = agentState(row.status), facts = agentFacts(row, useSyncExternalStore(subInspected, () => inspected.get(`${sessionKey}:${row.id}`) ?? null, () => null))
  const files = info ? ([['Files read', info.filesRead], ['Files changed', info.filesWritten]] as const).flatMap(([l, p]) => Array.isArray(p) && p.length > 0 ? [[l, p] as const] : []) : []
  return <section className="railcard agent-card" aria-label="Agent details" data-state={state.tone}>
    <header className="railcard__head"><span className="railcard__title" title={row.title}>{row.title}</span><span className="railcard__meta" data-tone={state.tone}>{state.label}</span></header>
    <dl className="agent-card__facts"><dt>Base agent</dt><dd>{facts.base || 'Not reported'}</dd><dt>{info?.provisional ? 'Requested model' : 'Model'}</dt><dd>{facts.model || 'Not reported'}</dd>{facts.profile && <><dt>{info?.provisional ? 'Requested provider profile' : 'Provider profile'}</dt><dd>{facts.profile}</dd></>}{facts.effort && <><dt>Reasoning effort</dt><dd>{facts.effort}</dd></>}<dt>Created by</dt><dd>{facts.parent ? rows.find(c => c.id === facts.parent)?.title || facts.parent : 'Parent task'}</dd></dl>
    {facts.prompt && <details className="agent-card__fold"><summary>Assigned task</summary><p className="agent-card__prompt">{facts.prompt}</p></details>}
    {facts.result?.complete && <details className="agent-card__fold" open><summary>Result</summary><AgentResultFields result={facts.result} /></details>}
    {facts.output && !facts.result?.complete && <details className="agent-card__fold"><summary>Output</summary><OutputViewer text={facts.output} label="Agent output" />{facts.outputTrimmed && <p className="agent-card__note">Only the beginning of this output was saved.</p>}</details>}
    {files.map(([label, paths]) => <details key={label} className="agent-card__fold"><summary>{label} <span>{paths.length}</span></summary><ul>{paths.map(path => <li key={path}><code>{path}</code></li>)}</ul></details>)}
    <details className="agent-card__fold"><summary>Runtime details</summary><dl className="agent-card__facts"><dt>Agent ID</dt><dd>{info?.provisional ? state.priority < 2 ? 'Not assigned yet' : 'Not recorded' : row.id}</dd>{info?.toolCount !== undefined && <><dt>Tools</dt><dd>{info.toolCount}</dd></>}{info?.inputTokens !== undefined && <><dt>Input tokens</dt><dd>{info.inputTokens.toLocaleString()}</dd></>}{info?.outputTokens !== undefined && <><dt>Output tokens</dt><dd>{info.outputTokens.toLocaleString()}</dd></>}</dl></details>
  </section>
}
function AgentDock({ sessionKey, id, title, active, online }: { sessionKey: string; id: string; title: string; active: boolean; online: boolean }): ReactElement {
  const { text: message, read, write: setMessage } = usePanelDraft(JSON.stringify(['agent', sessionKey, id]))
  const [busy, setBusy] = useState<'' | 'send' | 'stop' | 'retry'>(''), [feedback, setFeedback] = useState<{ readonly text: string; readonly failed: boolean } | null>(null)
  const run = async (action: 'send' | 'stop' | 'retry'): Promise<void> => {
    if (busy) return
    setBusy(action); setFeedback(null)
    try { setFeedback({ text: action === 'send' ? await store.steerAgent(id, message) : await store.controlAgent(id, action, message), failed: false }); if (action !== 'stop' && read() === message) setMessage('') }
    catch (error) { setFeedback({ text: desktopError(error), failed: true }) } finally { setBusy('') }
  }
  return <fieldset className="agent-dock composer-wrap" disabled={!online}><legend className="visually-hidden">Control {title}</legend>
    <div className="composer-dock"><div className="composer">
      <textarea className="composer__input" rows={1} aria-label={active ? 'Message this agent' : 'Follow-up for retry'} placeholder={active ? 'Message this agent' : 'Continue this agent'} value={message} onChange={e => setMessage(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) { e.preventDefault(); if (message.trim()) void run(active ? 'send' : 'retry') } else if (e.key === 'Escape') { e.stopPropagation(); e.currentTarget.blur() } }} />
      <div className="agent-dock__actions">{active ? <><button type="button" className="composer__send composer__send--stop" aria-label="Stop agent" title="Stop this agent. The task and its other agents keep running." disabled={busy !== ''} onClick={() => void run('stop')}><Icon name="stop" size={16} /></button><button type="button" className="composer__send" aria-label="Send to agent" title="Send (⏎ · ⇧⏎ newline)" disabled={busy !== '' || !message.trim()} onClick={() => void run('send')}><Icon name="arrowUp" size={16} /></button></> : message.trim() ? <button type="button" className="composer__send" aria-label="Send to agent" title="Send to continue in a new attempt (⏎)" disabled={busy !== ''} onClick={() => void run('retry')}><Icon name="arrowUp" size={16} /></button> : <button type="button" className="composer__send agent-dock__retry" aria-label="Retry agent" title="Start a new attempt of this agent" disabled={busy !== ''} onClick={() => void run('retry')}><Icon name="retry" size={14} /><span>{busy === 'retry' ? 'Retrying…' : 'Retry'}</span></button>}</div>
    </div></div>
    <div className="agent-dock__foot">{feedback ? <p role={feedback.failed ? 'alert' : 'status'} data-error={feedback.failed || undefined}>{feedback.text}</p> : <span>{active ? 'Stopping ends only this agent. The task and other agents keep running.' : 'This agent has finished. Sending a message continues it in a new attempt.'}</span>}</div>
  </fieldset>
}
export const AgentTranscriptFeed = ({ blocks, active }: { blocks: readonly Block[]; active: boolean }): ReactElement =>
  !blocks.length ? <p className="agent-transcript__note">{active ? 'Waiting for the agent’s first step…' : 'This agent recorded no activity.'}</p>
  : <>{keyedActivityGroups(blocks).map(({ key, blocks: group }, i, groups) => <div key={key} data-history-anchor={group[0]!.id}>{isDisclosedActivity(group) ? <ActivityGroup blocks={group} active={active && i === groups.length - 1} turnActive={active} /> : group.map(b => <BlockView key={b.id} block={b} />)}</div>)}</>
const AgentResultFields = ({ result }: { result: NonNullable<ReturnType<typeof agentResult>> }): ReactElement => <section className="agent-inspector__result">
  <dl>{Object.entries(result.fields).map(([key, value]) => <div key={key}><dt>{resultLabel(key)}</dt><dd>{typeof value === 'string' ? <Markdown text={agentProse(value)} className="md--compact" /> : Array.isArray(value) && value.every(i => typeof i === 'string' || typeof i === 'number') ? <ul>{value.map((i, n) => <li key={n}>{String(i)}</li>)}</ul> : value !== null && typeof value === 'object' ? <pre>{JSON.stringify(value, null, 2)}</pre> : <p>{String(value)}</p>}</dd></div>)}</dl>
  {!result.complete && <p className="studio-muted">The saved result was cut short; fields after these were not kept.</p>}
</section>
