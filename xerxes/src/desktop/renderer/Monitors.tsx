// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { GatewayRpc } from '../../ui/app/interfaces.js'
import { createMonitor, listMonitors, listMonitorWebhooks, monitorAction, type MonitorSettings, type MonitorView } from '../../ui/lib/monitors.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopCall, desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { store, type Snapshot } from './store.js'

export function monitorFormSettings(data: FormData): MonitorSettings {
  const source = String(data.get('source')), target = String(data.get('target') ?? '').trim(), react = data.get('react') === 'on'
  const trigger = source === 'file' ? 'change' : source === 'terminal' && data.get('trigger') === 'completion' ? 'completion' : 'output'
  const settings: MonitorSettings = {
    duration_seconds: Number(data.get('duration')), react, max_reactions: Number(data.get('attempts')), reaction_timeout_seconds: Number(data.get('timeout')), trigger,
    ...(source === 'file' ? { source_kind: 'file', file_path: target } : source === 'websocket' ? { source_kind: 'websocket', websocket_url: target } : source === 'webhook' ? { source_kind: 'webhook', webhook_name: target } : { terminal_id: target }),
    ...(trigger === 'output' ? { match: String(data.get('match') ?? '').trim() } : {}),
    ...(react && String(data.get('tokens') ?? '').trim() ? { max_total_tokens: Number(data.get('tokens')) } : {}),
  }
  if (!target) throw Error('Choose a source to watch.')
  if (trigger === 'output' && !settings.match) throw Error('Enter text to match.')
  if (!Number.isSafeInteger(settings.duration_seconds) || settings.duration_seconds < 1 || settings.duration_seconds > 86400) throw Error('Watch duration must be 1–86400 seconds.')
  return settings
}

const submitForm = (form: HTMLFormElement | null): void => {
  if (!form) return
  if (typeof form.requestSubmit === 'function') form.requestSubmit()
  else form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }))
}

const ENDED: Readonly<Record<string, string>> = { stopped: 'Stopped', expired: 'Time ran out', 'source-ended': 'Source ended', 'limit-reached': 'Limit reached', failed: 'Failed', archived: 'Archived', interrupted: 'Interrupted', detached: 'Detached' }
const clock = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' })

/** A monitor that still does something: it is watching, or its reactions can still be cancelled. */
export const monitorIsLive = (row: Pick<MonitorView, 'state' | 'stopAction'>): boolean => row.state === 'watching' || Boolean(row.stopAction)

export function monitorLabel(row: MonitorView, commands?: ReadonlyMap<string, string>): { readonly name: string; readonly detail: string } {
  const source = row.source
  const name = source?.kind === 'file' ? source.path : source?.kind === 'websocket' ? source.url : source?.kind === 'webhook' ? source.name : commands?.get(row.terminalId) || row.terminalId
  const waitsFor = row.trigger === 'change' ? 'When it changes' : row.trigger === 'completion' ? 'When it finishes' : `When it says “${row.match}”`
  if (row.state !== 'watching') return { name, detail: row.stopAction ? 'Agent is reacting' : ENDED[row.state] ?? row.state }
  return { name, detail: [waitsFor, row.policy ? 'agent reacts' : '', row.expiresAt > 0 ? `until ${clock.format(row.expiresAt)}` : ''].filter(Boolean).join(' · ') }
}

export function Monitors({ snap, commands }: { snap: Snapshot; commands?: ReadonlyMap<string, string> }): ReactElement {
  const [rows, setRows] = useState<MonitorView[]>([]), [loaded, setLoaded] = useState(false), [detail, setDetail] = useState<MonitorView | null>(null)
  const [creating, setCreating] = useState(false), [editing, setEditing] = useState(false)
  const [source, setSource] = useState('terminal'), [trigger, setTrigger] = useState('output'), [react, setReact] = useState(false), [webhooks, setWebhooks] = useState<string[]>([])
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [selected, setSelected] = useState<string | null>(null)
  const createFormRef = useRef<HTMLFormElement>(null), editFormRef = useRef<HTMLFormElement>(null)
  const context = useRef({ key: snap.sessionKey, active: true, pending: false })
  if (context.current.key !== snap.sessionKey) { context.current.active = false; context.current = { key: snap.sessionKey, active: true, pending: false } }
  const scope = context.current
  const rpc: GatewayRpc = (method, params) => window.xerxes.call(method, { ...params, session_key: snap.sessionKey })
  const run = async (work: () => Promise<void>): Promise<void> => {
    if (scope.pending || !scope.active) return
    scope.pending = true; setBusy(true); setError('')
    try { await work() } catch (err) { if (scope.active) setError(desktopError(err)) } finally { scope.pending = false; if (scope.active) setBusy(false) }
  }
  const load = async (): Promise<void> => { const next = await listMonitors(rpc); if (scope.active) { setRows(next); setLoaded(true) } }
  const inspect = async (id: string, action: 'inspect' | 'stop' = 'inspect'): Promise<void> => { const next = await monitorAction(rpc, id, action); if (scope.active) { setDetail(next); setSelected(next.id); setEditing(false) } }
  useEffect(() => { scope.active = true; setDetail(null); setSelected(null); setCreating(false); setEditing(false); setRows([]); setLoaded(false); return () => { scope.active = false } }, [snap.sessionKey])
  const online = snap.connection === 'online'
  useEffect(() => {
    if (!online) return
    void run(load)
    return window.xerxes.onEvent(({ type, payload }) => {
      if (type === 'background_changed' && (!payload.session_id || payload.session_id === snap.currentId)) void load().catch(err => { if (scope.active) setError(desktopError(err)) })
    })
  }, [snap.sessionKey, snap.currentId, online])
  const closeDialog = (): void => { setSelected(null); setDetail(null); setCreating(false); setEditing(false); setError('') }
  const editingLimits = Boolean(editing && detail?.policy && !creating)
  const dialogDone = !creating && !editingLimits
  const dialogConfirmLabel = creating ? 'Start monitor' : editingLimits ? 'Save limits' : 'Close'
  const runningTerms = snap.terminals.filter(t => t.running)
  const live = rows.filter(monitorIsLive), ended = rows.filter(r => !monitorIsLive(r))
  const renderRow = (row: MonitorView): ReactElement => {
    const { name, detail: about } = monitorLabel(row, commands), watching = monitorIsLive(row)
    return (
      <div className="monitor-row" key={row.id} data-state={row.state === 'failed' ? 'failed' : watching ? 'live' : 'ended'}>
        <button type="button" className="monitor-row__main" disabled={busy} title={`${name}\n${about}`} onClick={() => { setSelected(row.id); setDetail(null); setEditing(false); void run(() => inspect(row.id)) }}>
          <span className="monitor-row__dot" aria-hidden="true" /><span className="monitor-row__name">{name}</span><span className="monitor-row__detail">{about}</span>
        </button>
        {row.stopAction && <button type="button" className="activity-action" disabled={busy || !online} aria-label={`Stop monitor: ${name}`} onClick={() => void run(async () => { await monitorAction(rpc, row.id, 'stop'); await load() })}>Stop</button>}
      </div>
    )
  }
  return (
    <section className="activity-section monitor-manager" aria-label="Monitors">
      <header className="activity-section__head">
        <h3>Monitors</h3>{live.length > 0 && <span className="activity-section__count">{live.length} running</span>}
        <button type="button" className="activity-action" disabled={busy || !online} onClick={() => { setSelected(null); setDetail(null); setError(''); setCreating(true); setEditing(false); setReact(false); setSource('terminal'); setTrigger('output'); store.loadTerminals() }}>New monitor</button>
      </header>
      {error && !creating && selected === null && <p className="studio-error" role="alert">{error} <button type="button" className="activity-action" disabled={busy || !online} onClick={() => void run(load)}>Try again</button></p>}
      {live.map(renderRow)}
      {!online && !loaded ? <p className="activity-note">Reconnect to see monitors</p>
        : loaded && live.length === 0 && !error && <p className="activity-note">None running. A monitor tells you when a file changes, a command finishes or some text appears.</p>}
      {ended.length > 0 && <details className="activity-fold"><summary><Icon name="chevron" size={12} />Ended <span>{ended.length}</span></summary>{ended.map(renderRow)}</details>}
      {(selected !== null || creating) && (
        <ActionDialog title={creating ? 'Create monitor' : editingLimits ? 'Edit reaction limits' : 'Monitor details'} done={dialogDone} confirmLabel={dialogConfirmLabel}
          busyLabel={creating ? 'Starting monitor…' : editingLimits ? 'Saving limits…' : 'Updating monitor…'} busy={busy} error={error}
          onCancel={() => (editingLimits ? setEditing(false) : closeDialog())}
          onConfirm={() => { if (creating) submitForm(createFormRef.current); else if (editingLimits) submitForm(editFormRef.current); else closeDialog() }}>
          {busy && !creating && !editingLimits && !detail && <p role="status">Loading monitor…</p>}
          {selected && !detail && !busy && error && <button type="button" className="btn" onClick={() => void run(() => inspect(selected))}>Retry inspection</button>}
          {detail && !creating && (
            <div className="monitor-detail">
              {!editingLimits && <>
                <p>{detail.sourceStatus} · {detail.state}</p><p>{detail.reaction}</p>
                {detail.error && <p className="studio-error">{detail.error}</p>}
                {detail.events.map((ev, i) => <pre key={i}>{ev}</pre>)}
                {detail.omittedEvents > 0 && <p>{detail.omittedEvents} earlier events omitted.</p>}
                <div className="lsp-actions">
                  {detail.stopAction && <button type="button" className="btn btn--danger" disabled={busy} onClick={() => void run(async () => { await inspect(detail.id, 'stop'); await load() })}>{detail.stopAction === 'cancel-reactions' ? 'Cancel reactions' : 'Stop watching'}</button>}
                  {detail.policy && <button type="button" className="btn" disabled={busy} onClick={() => { setEditing(true); setCreating(false) }}>Edit reaction limits</button>}
                </div>
              </>}
              {editingLimits && detail.policy && <form ref={editFormRef} key={detail.policy.revision} onSubmit={e => { e.preventDefault(); const data = new FormData(e.currentTarget); void run(async () => { await desktopCall(window.xerxes, snap.sessionKey, 'monitor.update', { monitor_id: detail.id, revision: detail.policy!.revision, max_reactions: Number(data.get('attempts')), reaction_timeout_seconds: Number(data.get('timeout')), max_total_tokens: String(data.get('tokens') ?? '').trim() ? Number(data.get('tokens')) : null }); if (!scope.active) return; await inspect(detail.id); await load() }) }}><ReactionFields policy={detail.policy} /></form>}
            </div>
          )}
          {creating && (
            <form ref={createFormRef} className="monitor-create" onSubmit={e => { e.preventDefault(); try { const settings = monitorFormSettings(new FormData(e.currentTarget)); void run(async () => { const next = await createMonitor(rpc, settings); if (!scope.active) return; setDetail(next); setSelected(next.id); setCreating(false); await load() }) } catch (err) { setError(desktopError(err)) } }}>
              <label className="field">Source<select name="source" aria-label="Monitor source" value={source} onChange={e => { setSource(e.target.value); if (e.target.value === 'webhook') void run(async () => setWebhooks(await listMonitorWebhooks(rpc))) }}><option value="terminal">Terminal</option><option value="file">Workspace file</option><option value="websocket">WebSocket</option><option value="webhook">Configured webhook</option></select></label>
              <label className="field">{source === 'terminal' ? 'Terminal' : source === 'file' ? 'Workspace-relative file path' : source === 'websocket' ? 'WebSocket URL' : 'Webhook'}
                {source === 'terminal' ? (runningTerms.length > 0 ? <select name="target" aria-label="Monitor target" required>{runningTerms.map(t => <option value={t.id} key={t.id}>{t.label || t.command || t.id}</option>)}</select> : <p className="row__s" role="status">No running terminals. Start a command first, or choose another source.</p>)
                  : source === 'webhook' ? (webhooks.length > 0 ? <select name="target" aria-label="Monitor target" required>{webhooks.map(n => <option key={n}>{n}</option>)}</select> : <p className="row__s" role="status">No webhooks configured on this runtime.</p>)
                    : <input name="target" aria-label="Monitor target" required placeholder={source === 'file' ? 'reports/results.json' : 'wss://example.com/events'} />}
              </label>
              {source === 'terminal' && <label className="field">Trigger<select name="trigger" value={trigger} onChange={e => setTrigger(e.target.value)}><option value="output">Output contains text</option><option value="completion">Command finishes</option></select></label>}
              {source !== 'file' && (source !== 'terminal' || trigger === 'output') && <label className="field">Text to match<input name="match" placeholder="e.g. DONE or error" required /></label>}
              <label className="field">Watch duration (seconds)<input name="duration" type="number" min={1} max={86400} defaultValue={3600} required /></label>
              <label className="choice-row"><input name="react" type="checkbox" checked={react} onChange={e => setReact(e.target.checked)} /> Let the agent react automatically</label>
              <p>{react ? 'Each reaction can use tools and model tokens within these limits.' : 'Only notify this session when the monitor matches.'}</p>
              <fieldset disabled={!react} hidden={!react} className="fieldset-plain"><ReactionFields /></fieldset>
            </form>
          )}
        </ActionDialog>
      )}
    </section>
  )
}

const ReactionFields = ({ policy }: { policy?: NonNullable<MonitorView['policy']> }): ReactElement => <>
  <label className="field">Maximum reactions<input name="attempts" type="number" min={1} max={10} defaultValue={policy?.maxReactions ?? 3} required /></label>
  <label className="field">Reaction timeout (seconds)<input name="timeout" type="number" min={1} max={86400} defaultValue={Math.round((policy?.maxDurationMs ?? 3600000) / 1000)} required /></label>
  <label className="field">Total token limit (optional)<input name="tokens" type="number" min={1} placeholder="No limit" defaultValue={policy?.maxTotalTokens ?? ''} /></label>
</>
