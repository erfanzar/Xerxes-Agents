// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type ReactElement } from 'react'
import { RuntimeBrandIcon } from './BrandMark.js'
import { PickerLayer } from './Overlays.js'
import { T3Icon } from './T3Icons.js'
import { menuDestination } from '../../client/menuNavigation.js'
import { useDialogFocus } from './dialogFocus.js'
import { ageOf, store, type ExternalImportableRuntimeSummary, type ExternalImportableSessionRow } from './store.js'
import { compactModelTriggerName } from './T3ModelPicker.js'

export const OPEN_IMPORT_CHAT_EVENT = 'xerxes:open-import-chat'
export function openImportChatModal(runtime?: string): void {
  if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent(OPEN_IMPORT_CHAT_EVENT, { detail: { runtime: runtime ?? 'all' } }))
}

const folderLabelOf = (cwd: string): string => { const c = cwd.replace(/\/+$/, ''); return c ? (c.split(/[\\/]/).pop() || c) : '' }
const formatCompactCount = (n: number): string => n >= 10_000 ? `${Math.round(n / 1_000)}k` : n >= 1_000 ? `${(n / 1_000).toFixed(1).replace(/\.0$/, '')}k` : String(n)
const DEFAULT_RUNTIMES = [
  { id: 'antigravity', name: 'Antigravity', provider: 'antigravity' as const },
  { id: 'claude-code', name: 'Claude Code', provider: 'claude-code' as const },
  { id: 'codex', name: 'Codex', provider: 'codex' as const },
] as const

export function ImportChatModal({ open, initialRuntime = 'all', currentCwd, onClose, onImported, initialSessions, initialRuntimes }: {
  readonly open: boolean; readonly initialRuntime?: string; readonly currentCwd?: string; readonly onClose: () => void
  readonly onImported?: (sessionId: string) => void; readonly initialSessions?: readonly ExternalImportableSessionRow[]; readonly initialRuntimes?: readonly ExternalImportableRuntimeSummary[]
}): ReactElement | null {
  const [runtime, setRuntime] = useState<string>(initialRuntime || 'all'), [allProjects, setAllProjects] = useState(true), [query, setQuery] = useState('')
  const [sessions, setSessions] = useState<readonly ExternalImportableSessionRow[]>(initialSessions ?? []), [runtimes, setRuntimes] = useState<readonly ExternalImportableRuntimeSummary[]>(initialRuntimes ?? [])
  const [loading, setLoading] = useState(false), [error, setError] = useState<string | null>(null), [importingId, setImportingId] = useState<string | null>(null)
  const [manualOpen, setManualOpen] = useState(false), [manualRuntime, setManualRuntime] = useState('antigravity'), [manualId, setManualId] = useState('')
  const dialogRef = useRef<HTMLDivElement>(null), searchRef = useRef<HTMLInputElement>(null), requestId = useRef(0)

  useDialogFocus(dialogRef, open)
  useEffect(() => { if (!open) return; setRuntime(initialRuntime || 'all'); if (initialRuntime && initialRuntime !== 'all') setManualRuntime(initialRuntime); setError(null) }, [open, initialRuntime])

  const load = useCallback(async () => {
    const id = ++requestId.current; setLoading(true); setError(null)
    const res = await store.listImportableExternalSessions({ runtime: 'all', allProjects, limit: 120 })
    if (requestId.current !== id) return
    setLoading(false)
    if (!res.ok) { setError(res.error || 'Could not load external chats.'); return }
    setSessions(res.sessions); setRuntimes(res.runtimes)
  }, [allProjects])

  useEffect(() => { if (!open || initialSessions !== undefined) return; void load(); return () => { requestId.current++ } }, [open, initialSessions, load])
  useEffect(() => { if (open) searchRef.current?.focus() }, [open])
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape' || e.isComposing || !dialogRef.current?.contains(document.activeElement)) return
      e.preventDefault(); e.stopImmediatePropagation(); if (!importingId) onClose()
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [open, importingId, onClose])

  const visibleSessions = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return sessions.filter(item => (runtime === 'all' || item.runtimeId === runtime) && (!needle
      || item.title.toLowerCase().includes(needle) || item.id.toLowerCase().includes(needle)
      || item.cwd.toLowerCase().includes(needle) || item.runtimeName.toLowerCase().includes(needle)
      || (item.preview?.toLowerCase().includes(needle) ?? false) || (item.model?.toLowerCase().includes(needle) ?? false)))
  }, [sessions, runtime, query])

  const runtimeTabs = useMemo(() => {
    const counts = new Map<string, number>()
    for (const s of sessions) counts.set(s.runtimeId, (counts.get(s.runtimeId) ?? 0) + 1)
    const base = runtimes.length > 0 ? runtimes : DEFAULT_RUNTIMES.map(r => ({ ...r, available: true, count: counts.get(r.id) ?? 0 }))
    return base.map(r => ({ ...r, count: counts.get(r.id) ?? r.count }))
  }, [runtimes, sessions])

  const runImport = async (key: string, payload: Parameters<typeof store.importExternalSession>[0], fallbackError: string, onDone?: () => void): Promise<void> => {
    if (importingId) return
    setImportingId(key); setError(null)
    try {
      const res = await store.importExternalSession(payload)
      if (!res.ok) { setError(res.error || fallbackError); return }
      onDone?.(); onClose(); if (res.sessionId) onImported?.(res.sessionId)
    } finally { setImportingId(null) }
  }

  const handleImport = (item: ExternalImportableSessionRow): Promise<void> => runImport(
    `${item.runtimeId}:${item.id}`,
    { runtimeId: item.runtimeId, externalSessionId: item.id, title: item.title, connect: true, ...(item.cwd ? { cwd: item.cwd } : currentCwd ? { cwd: currentCwd } : {}), ...(item.source ? { source: item.source } : {}) },
    'Could not import conversation.',
  )
  const handleManualSubmit = (e: FormEvent): Promise<void> | void => {
    e.preventDefault(); const cleanId = manualId.trim(); if (!cleanId) return
    return runImport(`${manualRuntime}:${cleanId}`, { runtimeId: manualRuntime, externalSessionId: cleanId, ...(currentCwd ? { cwd: currentCwd } : {}), connect: true }, 'Could not import that session ID.', () => setManualId(''))
  }

  if (!open) return null
  return <PickerLayer>
    <div className="backdrop import-chat-backdrop" onClick={() => { if (!importingId) onClose() }}
      onKeyDown={e => { if (e.key === 'Escape' && !e.nativeEvent.isComposing) { e.preventDefault(); e.stopPropagation(); if (!importingId) onClose() } }}>
      <div ref={dialogRef} className="import-chat-modal" role="dialog" aria-modal="true" aria-label="Import chat from runtime" onClick={e => e.stopPropagation()}>
        <div className="import-chat-modal__head">
          <div className="import-chat-modal__titles"><h2>Import chat from runtime</h2><p>Import existing conversations and full history from Antigravity, Claude Code, Codex, or ACP runtimes.</p></div>
          <div className="import-chat-modal__head-actions">
            <button type="button" className="t3-icon-btn" title="Refresh list" aria-label="Refresh importable chats" disabled={loading || Boolean(importingId)} onClick={() => void load()}><T3Icon name="refresh" size={14} /></button>
            <button type="button" className="t3-icon-btn" title="Close" aria-label="Close import dialog" disabled={Boolean(importingId)} onClick={onClose}><T3Icon name="close" size={14} /></button>
          </div>
        </div>
        <div className="import-chat-modal__tabs" role="tablist" aria-label="Filter by runtime" onKeyDown={e => {
          if (e.altKey || e.ctrlKey || e.metaKey || e.nativeEvent.isComposing || e.key === 'ArrowUp' || e.key === 'ArrowDown') return
          const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]'))
          const next = menuDestination(e.key === 'ArrowRight' ? 'ArrowDown' : e.key === 'ArrowLeft' ? 'ArrowUp' : e.key, tabs.findIndex(t => t === document.activeElement), tabs.length)
          if (next === undefined) return
          e.preventDefault(); tabs[next]?.focus(); tabs[next]?.click()
        }}>
          <button type="button" role="tab" aria-selected={runtime === 'all'} tabIndex={runtime === 'all' || !runtimeTabs.some(t => t.id === runtime) ? 0 : -1} className={`import-chat-modal__tab${runtime === 'all' ? ' is-active' : ''}`} onClick={() => setRuntime('all')}><span>All</span><span className="import-chat-modal__count">{sessions.length}</span></button>
          {runtimeTabs.map(tab => <button key={tab.id} type="button" role="tab" aria-selected={runtime === tab.id} tabIndex={runtime === tab.id ? 0 : -1} className={`import-chat-modal__tab${runtime === tab.id ? ' is-active' : ''}`} onClick={() => { setRuntime(tab.id); setManualRuntime(tab.id) }}><RuntimeBrandIcon provider={tab.provider} size={13} /><span>{tab.name}</span><span className="import-chat-modal__count">{tab.count}</span></button>)}
        </div>
        <div className="import-chat-modal__controls">
          <label className="import-chat-modal__search">
            <T3Icon name="search" size={13} />
            <input ref={searchRef} type="text" className="import-chat-modal__search-input" value={query} onChange={e => setQuery(e.currentTarget.value)} placeholder="Search by title, session ID, model, or folder…" aria-label="Search importable chats" spellCheck={false} />
            {query && <button type="button" className="import-chat-modal__clear" aria-label="Clear search" onClick={() => { setQuery(''); searchRef.current?.focus() }}><T3Icon name="close" size={11} /></button>}
          </label>
          <button type="button" className={`import-chat-modal__scope-btn${allProjects ? ' is-on' : ''}`} aria-pressed={allProjects} title={allProjects ? 'Showing chats from all folders on this machine' : 'Showing chats matching the active folder'} disabled={Boolean(importingId)} onClick={() => { setSessions([]); setLoading(true); setAllProjects(p => !p) }}>{allProjects ? 'All folders' : 'This folder'}</button>
        </div>
        {error && <p className="import-chat-modal__err" role="alert">{error}</p>}
        <div className="import-chat-modal__list" role="list" aria-label="Importable conversations" aria-busy={loading}>
          {loading && sessions.length === 0 ? <div className="import-chat-modal__empty" role="status">Scanning external runtime sessions…</div>
            : visibleSessions.length === 0 ? <div className="import-chat-modal__empty" role="status">
              {query ? 'No matching chats found.' : 'No chats found for this filter. You can also import by session ID.'}
              {(query || runtime !== 'all') && <button type="button" className="btn btn--ghost" onClick={() => { setRuntime('all'); setQuery(''); searchRef.current?.focus() }}>Clear filters</button>}
            </div>
            : visibleSessions.map(item => {
              const key = `${item.runtimeId}:${item.id}`, folder = folderLabelOf(item.cwd), age = item.updatedAt ? ageOf(item.updatedAt) : '', modelShort = item.model ? compactModelTriggerName(item.model) : ''
              return <div key={key} className="import-chat-modal__row" role="listitem">
                <div className="import-chat-modal__row-main">
                  <div className="import-chat-modal__row-top"><RuntimeBrandIcon provider={item.provider} size={14} /><span className="import-chat-modal__row-title" title={item.title}>{item.title}</span>{item.alreadyImported && <span className="import-chat-modal__badge">Imported</span>}</div>
                  {item.preview && <div className="import-chat-modal__row-preview">{item.preview}</div>}
                  <div className="import-chat-modal__row-meta">
                    <span>{item.runtimeName}</span>{modelShort && <span>· {modelShort}</span>}
                    {item.turnCount && item.turnCount > 0 && <span>· {formatCompactCount(item.turnCount)} {item.turnCount === 1 ? 'turn' : 'turns'}</span>}
                    {item.messageCount && item.messageCount > (item.turnCount ?? 0) * 2 && <span>· {formatCompactCount(item.messageCount)} steps</span>}
                    {folder && <span title={item.cwd}>· {folder}</span>}{age && <span>· {age}</span>}<span className="import-chat-modal__row-id" title={item.id}>· {item.id.slice(0, 8)}</span>
                  </div>
                </div>
                <button type="button" className="btn import-chat-modal__btn" aria-label={`${item.alreadyImported ? 'Re-import' : 'Import'} ${item.title || item.id} from ${item.runtimeName}`} disabled={loading || Boolean(importingId)} onClick={() => void handleImport(item)}>{importingId === key ? 'Importing…' : item.alreadyImported ? 'Re-import' : 'Import'}</button>
              </div>
            })}
        </div>
        <div className="import-chat-modal__foot">
          {!manualOpen ? <button type="button" className="import-chat-modal__manual-toggle" onClick={() => setManualOpen(true)}><T3Icon name="plus" size={12} /><span>Import by session ID…</span></button> : (
            <form className="import-chat-modal__manual" onSubmit={e => void handleManualSubmit(e)}>
              <select aria-label="External runtime for manual import" value={manualRuntime} onChange={e => setManualRuntime(e.currentTarget.value)}>{runtimeTabs.map(t => <option key={t.id} value={t.id}>{t.name}</option>)}</select>
              <input type="text" value={manualId} onChange={e => setManualId(e.currentTarget.value)} placeholder="Paste external session UUID…" aria-label="External session ID" spellCheck={false} />
              <button type="submit" className="btn btn--solid" disabled={!manualId.trim() || Boolean(importingId)}>{importingId ? 'Importing…' : 'Import'}</button>
            </form>
          )}
        </div>
      </div>
    </div>
  </PickerLayer>
}
