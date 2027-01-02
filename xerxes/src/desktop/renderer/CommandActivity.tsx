// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import { commandGist } from './commandGist.js'
import { desktopCall, desktopError, record, text, type RpcRecord } from './desktopRpc.js'
import { elapsedOf } from './duration.js'
import { ElapsedClock } from './ElapsedClock.js'
import { Icon } from './Icon.js'
import { OutputViewer, readableOutput } from './OutputViewer.js'
import { pageIsInactive } from './pageVisibility.js'

export function CommandActivity({ row, sessionKey, online }: { row: RpcRecord; sessionKey: string; online: boolean }): ReactElement {
  const [open, setOpen] = useState(false), [detail, setDetail] = useState<RpcRecord | null>(null)
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [retry, setRetry] = useState(0)
  const running = row.state === 'running', started = typeof row.startedAt === 'number' ? row.startedAt : null
  const ended = typeof row.endedAt === 'number' ? row.endedAt : Date.now()
  const seconds = started === null ? null : Math.max(0, Math.floor((ended - started) / 1000))
  const elapsed = seconds === null ? '' : elapsedOf(seconds), fullCommand = text(detail?.command) || text(row.title)
  const label = text(row.label).trim()
  const heading = label && !text(row.title).startsWith(label.replace(/…$/, '')) ? label : commandGist(text(row.title))
  const state = text(row.state)
  const endLabel = state === 'completed' ? 'Completed' : state === 'failed' ? 'Failed' : state ? state[0]!.toUpperCase() + state.slice(1) : 'Finished'
  const outcome = !online ? 'Disconnected. Showing the retained output.' : running ? 'Running. Updates every 2 seconds.' : `${endLabel}${typeof row.exitCode === 'number' ? ` with exit code ${row.exitCode}` : ''}.`

  useEffect(() => {
    if (!open || !online) return
    let current = true, timer: ReturnType<typeof setTimeout> | undefined
    const load = async (): Promise<void> => {
      if (pageIsInactive()) { if (current && running) timer = setTimeout(() => void load(), 5000); return }
      try { const res = await desktopCall(window.xerxes, sessionKey, 'terminal.inspect', { terminal_id: row.id, max_output_chars: 24000 }); if (current) { setDetail(record(res.terminal)); setError('') } }
      catch (err) { if (current) setError(desktopError(err)) }
      if (current && running) timer = setTimeout(() => void load(), 2000)
    }
    void load()
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [open, online, row.id, sessionKey, running, retry])

  const interrupt = async (): Promise<void> => {
    if (busy || !online) return
    setBusy(true)
    try { await desktopCall(window.xerxes, sessionKey, 'terminal.control', { terminal_id: row.id, action: 'interrupt' }); setRetry(v => v + 1) }
    catch (err) { setError(desktopError(err)) }
    finally { setBusy(false) }
  }
  const output = detail ? readableOutput(text(detail.output)) : ''
  return (
    <details className="command-activity" data-state={state} open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary title={`${heading}\n${text(row.title)}`}>
        <Icon name="chevron" size={12} />
        <span className="command-activity__preview">{heading}</span>
        {!online ? <span className="command-activity__state">Disconnected</span> : running ? <span className="command-activity__state">Running</span> : state && state !== 'completed' ? <span className="command-activity__state">{endLabel}</span> : null}
        {running && online && started !== null ? <ElapsedClock active since={started} baseSeconds={seconds ?? 0} format={elapsedOf} className="command-activity__elapsed" />
          : elapsed && <span className="command-activity__elapsed">{elapsed}</span>}
      </summary>
      {open && (
        <div className="command-activity__body">
          <pre className="command-activity__command" aria-label="Full command" tabIndex={0}><span aria-hidden="true">$ </span>{fullCommand}</pre>
          {output.trim() !== '' && <OutputViewer compact text={output} />}
          {error && <p role="alert" className="studio-error">{error}</p>}
          <div className="command-activity__foot">
            <span>{outcome}{detail?.outputTruncated === true ? ' Showing the last part of its output.' : ''}</span>
            {running && <button type="button" disabled={!online} onClick={() => setRetry(v => v + 1)}>Refresh</button>}
            {running && detail?.canInterrupt === true && <button type="button" disabled={!online || busy} onClick={() => void interrupt()}>{busy ? 'Interrupting…' : 'Interrupt'}</button>}
          </div>
        </div>
      )}
    </details>
  )
}
