// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { SettingsSection } from './panelPrimitives.js'
import { store, type Snapshot } from './store.js'
import type { TerminalRow } from './types.js'

function clockOf(epoch: number | undefined, ref: Date): string {
  if (epoch === undefined) return ''
  const d = new Date(epoch)
  if (Number.isNaN(d.getTime())) return ''
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  return d.toDateString() === ref.toDateString() ? time : `${d.toLocaleDateString([], { month: 'short', day: 'numeric', ...(d.getFullYear() === ref.getFullYear() ? {} : { year: 'numeric' }) })}, ${time}`
}

const StatusRow = ({ title, sub }: { title: string; sub: string }): ReactElement =>
  <div className="row"><span className="dot dot--idle" aria-hidden="true" /><div className="row__main"><div className="row__t">{title}</div><div className="row__s">{sub}</div></div></div>

export function TerminalsCard({ snap, settings = false }: { snap: Snapshot; settings?: boolean }): ReactElement {
  useEffect(() => {
    store.loadTerminals()
    return window.xerxes.onEvent(({ type, payload }) => {
      if (type === 'background_changed' && (!payload.session_id || payload.session_id === snap.currentId)) store.loadTerminals()
    })
  }, [snap.sessionKey, snap.currentId])
  const online = snap.connection === 'online'
  const contents = <>
    {snap.terminalsError && <p className="studio-error" role="alert">{snap.terminalsError}</p>}
    <div className="rowlist">
      {!online && <StatusRow title="Runtime offline" sub="Reconnect to list and control terminals." />}
      {snap.terminals.length === 0 && online && !snap.terminalsError && <StatusRow title={snap.terminalsLoading ? 'Loading terminals…' : 'No terminals yet'} sub="Commands the agents run in this session appear here while they're active." />}
      {snap.terminals.map(row => <TerminalCard key={row.id} row={row} online={online} settings={settings} />)}
    </div>
    <div className="settings-actions"><button type="button" className="btn btn--ghost" disabled={!online || snap.terminalsLoading} onClick={() => store.loadTerminals()}><Icon name="retry" size={13} /> Refresh</button></div>
  </>
  return <><h2 className="modal__title">Terminals</h2>
    {settings ? <SettingsSection title="Session commands" description="Inspect retained output without interrupting a process.">{contents}</SettingsSection>
      : <><p className="modal__sub">Commands started in this session. Inspect retained output without interrupting the process.</p>{contents}</>}
  </>
}

export function TerminalCard({ row, online, settings = false }: { row: TerminalRow; online: boolean; settings?: boolean }): ReactElement {
  const id = useId(), inspectButton = useRef<HTMLButtonElement>(null), { running } = row
  const [open, setOpen] = useState(false), [output, setOutput] = useState(''), [truncated, setTruncated] = useState(false), [loading, setLoading] = useState(false)
  const [draft, setDraft] = useState(''), [error, setError] = useState(''), [pending, setPending] = useState<'write' | 'interrupt' | 'kill' | null>(null), [confirmKill, setConfirmKill] = useState(false)
  const state = running ? 'Running' : row.exitCode === null ? 'Exited' : `exit ${row.exitCode}`
  const started = clockOf(row.startedAt, new Date()), ended = running ? '' : clockOf(row.endedAt, new Date(row.startedAt))

  const inspect = (): void => {
    setLoading(true); setError('')
    store.inspectTerminal(row.id)
      .then(d => { if (d) { setOutput(d.output); setTruncated(d.outputTruncated); setOpen(true) } else setError('This terminal no longer has a retained result. Refresh the terminal list.') })
      .catch(e => setError(desktopError(e))).finally(() => setLoading(false))
  }
  const control = async (action: 'write' | 'interrupt' | 'kill'): Promise<void> => {
    if (pending || !online || !running) return
    setPending(action); setError('')
    try { await store.controlTerminal(row.id, action, action === 'write' ? `${draft}\n` : undefined); if (action === 'write') setDraft('') }
    catch (e) { setError(desktopError(e)) } finally { setPending(null) }
  }
  return <section className="terminal-row" aria-labelledby={id} aria-busy={loading || pending !== null}>
    <div className="terminal-row__head">
      <span className={`dot ${running ? 'dot--live' : 'dot--idle'}`} />
      <div className="terminal-row__identity" id={id}>
        <code className="terminal-row__command">{row.command || row.label || 'Terminal'}</code>
        <div className="terminal-row__meta">{state}{started && ` · started ${started}`}{ended && ` · ended ${ended}`}</div>
      </div>
      <div className="terminal-row__actions">
        <button type="button" ref={inspectButton} className="chipbtn" aria-describedby={id} aria-expanded={open} disabled={!online || loading || pending !== null} onClick={inspect}>{loading ? 'Reading…' : open ? 'Refresh output' : 'Inspect'}</button>
        {open && <button type="button" className="chipbtn" aria-describedby={id} disabled={loading || pending !== null} onClick={() => { setOpen(false); inspectButton.current?.focus() }}>Hide output</button>}
        {row.canInterrupt && running && <button type="button" className="chipbtn" disabled={!online || pending !== null} title="Send Ctrl+C to the live process" onClick={() => { void control('interrupt') }}>Interrupt</button>}
        {row.canKill && running && (confirmKill ? <>
          <button type="button" className="btn btn--danger" disabled={!online || pending !== null} onClick={() => { setConfirmKill(false); void control('kill') }}>{pending === 'kill' ? 'Killing…' : 'Confirm kill'}</button>
          <button type="button" className="chipbtn" disabled={pending !== null} onClick={() => setConfirmKill(false)}>Cancel</button>
        </> : <button type="button" className="chipbtn chipbtn--danger" disabled={!online || pending !== null} title="Terminate the process (SIGTERM)" onClick={() => setConfirmKill(true)}>Kill</button>)}
      </div>
    </div>
    {error && <p className="studio-error" role="alert">{error}</p>}
    {open && <div className="terminal-row__output">
      <pre tabIndex={0} role="region" aria-label="Terminal output">{output || (running ? 'No output yet.' : 'No output recorded.')}</pre>
      {truncated && <div className="row__s">Older output was dropped from this view.</div>}
      {row.canWrite && running && <form className="findwrap" onSubmit={e => { e.preventDefault(); if (draft.trim()) void control('write') }}>
        {settings && <label htmlFor={`${id}-input`}>Terminal input</label>}
        <input className="side__search findwrap__input" value={draft} aria-label="Terminal input" disabled={!online || pending !== null} spellCheck={false} {...(settings ? { id: `${id}-input` } : { placeholder: 'Send a line to this terminal…' })} onChange={e => setDraft(e.target.value)} onKeyDown={e => { if (e.key === 'Escape') setDraft('') }} />
        <button type="submit" className="btn btn--solid" disabled={!draft.trim() || !online || pending !== null}>{pending === 'write' ? 'Sending…' : 'Send ⏎'}</button>
      </form>}
      <details className="terminal-row__diagnostics"><summary>Process details</summary><p>{row.kind}{row.pid ? ` · PID ${row.pid}` : ''}</p><p>{row.id}</p></details>
    </div>}
  </section>
}
