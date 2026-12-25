// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState } from 'react'
import { artemisIntent, isLookScope, type ActivityView, type PanelBridge, type PanelRequest } from '../artemis.js'
import type { LookScope } from '../screenLookShared.js'
import { screenScope } from '../wake.js'
import { Icon } from './Icon.js'

const filters = [
  { key: 'all', label: 'All', command: 'Status' },
  { key: 'waiting', label: 'Needs you', command: 'What needs me?' },
  { key: 'working', label: 'Working', command: 'What’s running?' },
  { key: 'failed', label: 'Failed', command: 'What failed?' },
] as const
const statusLabel = { waiting: 'Needs you', working: 'Working', failed: 'Failed' } as const
export function ArtemisBar({ request }: { request: PanelBridge }) {
  const [text, setText] = useState(''), [scope, setScope] = useState<LookScope>(), [activity, setActivity] = useState<ActivityView>()
  const [busy, setBusy] = useState(false), [notice, setNotice] = useState(''), [error, setError] = useState(false)
  const input = useRef<HTMLInputElement>(null), turn = useRef(0), list = useRef<HTMLDivElement>(null)
  const local = artemisIntent(text), implied = screenScope(text)
  const run = async (command: PanelRequest) => {
    const id = ++turn.current
    setNotice(''); setError(false); setBusy(command.kind !== 'refresh')
    try {
      const result = await request(command)
      if (turn.current !== id) return
      if (result.activity) setActivity(result.activity)
      else setNotice(result.message)
      if (result.error) setError(true)
      else if (command.kind === 'submit' && command.text === text) { setText(''); setScope(undefined) } // a filter keeps the draft
      if (command.kind === 'stop') setActivity(undefined)
    } catch { if (turn.current === id) { setError(true); setNotice('Could not confirm the request. Check Xerxes before trying again.') } }
    finally { if (turn.current === id) { setBusy(false); input.current?.focus() } }
  }
  useEffect(() => {
    void run({ kind: 'refresh' })
    const onKey = (e: KeyboardEvent) => {
      if (e.isComposing || e.defaultPrevented) return
      if (e.key === 'Escape') { e.preventDefault(); void run({ kind: 'close' }); return }
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
      const rows = [...(list.current?.querySelectorAll<HTMLButtonElement>('button:not(:disabled)') ?? [])]
      if (!rows.length || ![input.current, ...rows].some(el => el === document.activeElement)) return
      e.preventDefault()
      const index = rows.findIndex(el => el === document.activeElement)
      const next = index === -1 && e.key === 'ArrowUp' ? rows.length - 1 : index + (e.key === 'ArrowDown' ? 1 : -1)
      ;(rows[next] ?? input.current)?.focus()
    }
    window.addEventListener('keydown', onKey)
    return () => { turn.current++; window.removeEventListener('keydown', onKey) }
  }, [request])
  const c = activity?.counts
  return <>
    <form onSubmit={e => { e.preventDefault(); if (!busy && text.trim()) void run({ kind: 'submit', text, ...(scope ? { scope } : {}) }) }}>
      <Icon name="spark" size={20} />
      <input autoFocus ref={input} maxLength={4000} autoComplete="off" readOnly={busy} placeholder="Ask Artemis or type a command…" aria-label="Ask Artemis" value={text} onChange={e => { setText(e.target.value); setNotice('') }} />
      <button type="button" className="round" disabled={busy} title="Start live voice in Xerxes" aria-label="Start live voice" onClick={() => void run({ kind: 'voice' })}><Icon name="mic" size={17} /></button>
      <button className="round send" type="submit" disabled={busy || !text.trim()} title="Send" aria-label="Submit"><Icon name="arrowUp" size={15} /></button>
      <button type="button" className="round" aria-label="Close Artemis" title="Close (Esc)" onClick={() => void run({ kind: 'close' })}><Icon name="close" size={14} /></button>
    </form>
    <nav aria-label="Filter tasks">
      {filters.map(({ key, label, command }) => <button key={key} type="button" disabled={busy || !c} aria-pressed={activity?.filter === key} onClick={() => void run({ kind: 'submit', text: command })}>
        {label}{key !== 'all' && c && c[key] > 0 ? <span className="count">{c[key]}</span> : null}
      </button>)}
      <span className="space" />{c?.unavailable ? <span className="hint">Partial results</span> : null}
      <button type="button" className="round" disabled={busy} title="Refresh tasks" aria-label="Refresh tasks" onClick={() => void run({ kind: 'refresh' })}><Icon name="retry" size={14} /></button>
    </nav>
    <div ref={list} className="tasks" aria-live="polite">
      {notice && <p className="notice" role={error ? 'alert' : 'status'}>{notice}</p>}
      {!notice && !activity?.rows.length && <div className="empty">
        <p>{!activity ? 'Checking tasks…' : c?.unavailable ? 'Some hosts could not be checked' : activity.filter === 'all' ? 'Nothing is running' : 'No matching tasks'}</p>
        {activity && <p className="hint">Try “Show me where to change the model”</p>}
      </div>}
      {activity?.rows.map((row, i) => <button type="button" className="task" key={i} disabled={busy} title={row.title} onClick={() => void run({ kind: 'open', index: i })}>
        <span className="dot" data-state={row.status} /><bdi>{row.title}</bdi><small>{row.label}</small>
        <span className={row.status === 'working' ? 'sr' : 'state'} data-state={row.status}>{statusLabel[row.status]}</span>
      </button>)}
    </div>
    <footer>
      <label className="scope" title="Share one screenshot with this request"><Icon name="laptop" size={14} />
        <select aria-label="Share one screenshot" disabled={busy || !!local} value={local ? '' : scope ?? implied ?? ''} onChange={e => setScope(isLookScope(e.target.value) ? e.target.value : undefined)}>
          <option value="">No screen</option><option value="window">Window</option><option value="region">Region</option><option value="display">Display</option>
        </select><Icon name="caretDown" size={10} />
      </label>
      <span className="hint">{busy ? 'Working…' : local ? 'Local command' : scope || implied ? 'Review before sharing with Superagent' : 'Other requests go to Superagent'}</span>
      <span className="space" />
      <button type="button" title="Cancel the local Superagent turn and pending share" onClick={() => void run({ kind: 'stop' })}>Stop Superagent</button>
    </footer>
  </>
}
