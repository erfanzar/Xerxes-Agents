// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Settings → Terminals: every shell the daemon currently tracks for this
 * session — foreground execs, background commands, PTY seats — with the
 * control surface `terminal.control` actually allows per row (write,
 * interrupt, kill). Inspect reads a retained output tail; it never drains
 * the model's own buffer.
 */

import { useEffect, useId, useRef, useState, type ReactElement } from 'react'

import { store, type Snapshot } from './store.js'
import type { TerminalRow } from './types.js'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'

function clockOf(epoch: number | undefined, reference: Date): string {
  if (epoch === undefined) return ''
  const date = new Date(epoch)
  if (Number.isNaN(date.getTime())) return ''
  const time = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  if (date.toDateString() === reference.toDateString()) return time
  const day = date.toLocaleDateString([], {
    month: 'short', day: 'numeric',
    ...(date.getFullYear() === reference.getFullYear() ? {} : { year: 'numeric' }),
  })
  return `${day}, ${time}`
}

export function TerminalsCard({ snap }: { snap: Snapshot }): ReactElement {
  useEffect(() => {
    store.loadTerminals()
    return window.xerxes.onEvent(({ type, payload }) => {
      if (type === 'background_changed' && (!payload.session_id || payload.session_id === snap.currentId)) store.loadTerminals()
    })
  }, [snap.sessionKey, snap.currentId])
  const terminals = snap.terminals
  const online = snap.connection === 'online'

  return (
    <>
      <h2 className="modal__title">Terminals</h2>
      <p className="modal__sub">
        Commands started in this session. Inspect retained output without interrupting the process.
      </p>
      {snap.terminalsError && <p className="studio-error" role="alert">{snap.terminalsError}</p>}
      <div className="rowlist">
        {!online && (
          <div className="row">
            <span className="dot dot--idle" aria-hidden="true" />
            <div className="row__main">
              <div className="row__t">Runtime offline</div>
              <div className="row__s">Reconnect to list and control terminals.</div>
            </div>
          </div>
        )}
        {terminals.length === 0 && online && !snap.terminalsError && (
          <div className="row">
            <span className="dot dot--idle" aria-hidden="true" />
            <div className="row__main">
              <div className="row__t">{snap.terminalsLoading ? 'Loading terminals…' : 'No terminals yet'}</div>
              <div className="row__s">Commands the agents run in this session appear here while they&apos;re active.</div>
            </div>
          </div>
        )}
        {terminals.map(row => (
          <TerminalCard key={row.id} row={row} online={online} />
        ))}
      </div>
      <div className="settings-actions">
        <button type="button" className="btn btn--ghost" disabled={!online || snap.terminalsLoading} onClick={() => store.loadTerminals()}>
          <Icon name="retry" size={13} /> Refresh
        </button>
      </div>
    </>
  )
}

export function TerminalCard({ row, online }: { row: TerminalRow; online: boolean }): ReactElement {
  const id = useId()
  const inspectButton = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const [output, setOutput] = useState('')
  const [truncated, setTruncated] = useState(false)
  const [loading, setLoading] = useState(false)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [pending, setPending] = useState<'write' | 'interrupt' | 'kill' | null>(null)
  const [confirmKill, setConfirmKill] = useState(false)
  const running = row.running
  const state = running ? 'Running' : row.exitCode === null ? 'Exited' : `exit ${row.exitCode}`
  const started = clockOf(row.startedAt, new Date())
  const ended = running ? '' : clockOf(row.endedAt, new Date(row.startedAt))

  const inspect = (): void => {
    setLoading(true)
    setError('')
    store.inspectTerminal(row.id)
      .then(detail => {
        if (detail) {
          setOutput(detail.output)
          setTruncated(detail.outputTruncated)
          setOpen(true)
        } else setError('This terminal no longer has a retained result. Refresh the terminal list.')
      })
      .catch(failure => setError(desktopError(failure)))
      .finally(() => setLoading(false))
  }

  const control = async (action: 'write' | 'interrupt' | 'kill'): Promise<void> => {
    if (pending || !online || !running) return
    setPending(action)
    setError('')
    try {
      await store.controlTerminal(row.id, action, action === 'write' ? `${draft}\n` : undefined)
      if (action === 'write') setDraft('')
    } catch (failure) {
      setError(desktopError(failure))
    } finally {
      setPending(null)
    }
  }

  const send = (): void => {
    // The trailing newline is the Enter key — `terminal.control` deliberately
    // does not trim `chars`.
    if (!draft.trim()) return
    void control('write')
  }

  return (
    <section className="terminal-row" aria-labelledby={id} aria-busy={loading || pending !== null}>
      <div className="terminal-row__head">
        <span className={`dot ${running ? 'dot--live' : 'dot--idle'}`} />
        <div className="terminal-row__identity" id={id}>
          <code className="terminal-row__command">{row.command || row.label || 'Terminal'}</code>
          <div className="terminal-row__meta">
            {state}
            {started && ` · started ${started}`}
            {ended && ` · ended ${ended}`}
          </div>
        </div>
      <div className="terminal-row__actions">
        <button type="button" ref={inspectButton} className="chipbtn" aria-describedby={id} aria-expanded={open} disabled={!online || loading || pending !== null} onClick={inspect}>
          {loading ? 'Reading…' : open ? 'Refresh output' : 'Inspect'}
        </button>
        {open && <button type="button" className="chipbtn" aria-describedby={id} disabled={loading || pending !== null} onClick={() => { setOpen(false); inspectButton.current?.focus() }}>Hide output</button>}
        {row.canInterrupt && running && (
          <button
            type="button"
            className="chipbtn"
            disabled={!online || pending !== null}
            title="Send Ctrl+C to the live process"
            onClick={() => { void control('interrupt') }}
          >
            Interrupt
          </button>
        )}
        {row.canKill && running && (
          confirmKill ? (
            <>
              <button
                type="button"
                className="btn btn--danger"
                disabled={!online || pending !== null}
                onClick={() => { setConfirmKill(false); void control('kill') }}
              >
                {pending === 'kill' ? 'Killing…' : 'Confirm kill'}
              </button>
              <button type="button" className="chipbtn" disabled={pending !== null} onClick={() => setConfirmKill(false)}>
                Cancel
              </button>
            </>
          ) : (
            <button
              type="button"
              className="chipbtn chipbtn--danger"
              disabled={!online || pending !== null}
              title="Terminate the process (SIGTERM)"
              onClick={() => setConfirmKill(true)}
            >
              Kill
            </button>
          )
        )}
      </div>
      </div>
      {error && <p className="studio-error" role="alert">{error}</p>}
      {open && (
        <div className="terminal-row__output">
          <pre tabIndex={0} role="region" aria-label="Terminal output">{output || (row.running ? 'No output yet.' : 'No output recorded.')}</pre>
          {truncated && <div className="row__s">Older output was dropped from this view.</div>}
          {row.canWrite && running && (
            <form className="findwrap" onSubmit={event => { event.preventDefault(); send() }}>
              <input
                className="side__search findwrap__input"
                value={draft}
                aria-label="Terminal input"
                disabled={!online || pending !== null}
                spellCheck={false}
                placeholder="Send a line to this terminal…"
                onChange={event => setDraft(event.target.value)}
                onKeyDown={event => {
                  if (event.key === 'Escape') setDraft('')
                }}
              />
              <button type="submit" className="btn btn--solid" disabled={!draft.trim() || !online || pending !== null}>{pending === 'write' ? 'Sending…' : 'Send ⏎'}</button>
            </form>
          )}
          <details className="terminal-row__diagnostics"><summary>Process details</summary><p>{row.kind}{row.pid ? ` · PID ${row.pid}` : ''}</p><p>{row.id}</p></details>
        </div>
      )}
    </section>
  )
}
