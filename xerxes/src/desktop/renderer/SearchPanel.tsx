// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactElement } from 'react'
import { T3Icon } from './T3Icons.js'
import { useDialogFocus } from './dialogFocus.js'
import { store, type Snapshot } from './store.js'

function ageLabel(updatedAt: string): string {
  const epoch = updatedAt ? Date.parse(updatedAt) : Number.NaN
  if (Number.isNaN(epoch)) return ''
  const m = Math.floor((Date.now() - epoch) / 60_000)
  return m < 1 ? 'now' : m < 60 ? `${m}m` : m < 1440 ? `${Math.floor(m / 60)}h` : `${Math.floor(m / 1440)}d`
}

export const SessionSearch = ({ snap }: { snap: Snapshot }): ReactElement | null => snap.searchOpen ? <SessionSearchDialog snap={snap} /> : null

function SessionSearchDialog({ snap }: { snap: Snapshot }): ReactElement {
  const needle = snap.searchQuery ?? '', hits = snap.searchResults
  const [cursor, setCursor] = useState(0), ref = useRef<HTMLInputElement>(null), listRef = useRef<HTMLDivElement>(null)
  useDialogFocus(ref)
  useEffect(() => {
    if (needle.trim().length < 2) return
    const timer = setTimeout(() => { store.runSessionSearch(needle) }, 250)
    return () => clearTimeout(timer)
  }, [needle])
  useEffect(() => { setCursor(0) }, [needle])
  useEffect(() => { setCursor(v => (hits.length === 0 ? 0 : Math.min(v, hits.length - 1))) }, [hits.length])
  useEffect(() => { listRef.current?.querySelector<HTMLElement>('.srow.is-sel')?.scrollIntoView?.({ block: 'nearest' }) }, [cursor, hits.length])

  const open = (sessionId: string): void => { store.closeSessionSearch(); void store.openSession(sessionId) }
  const onKey = (e: ReactKeyboardEvent): void => {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setCursor(v => Math.min(v + 1, Math.max(hits.length - 1, 0))) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setCursor(v => Math.max(v - 1, 0)) }
    else if (e.key === 'Enter') { e.preventDefault(); const hit = hits[cursor]; if (hit) open(hit.sessionId) }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); store.closeSessionSearch() }
  }
  const statsLine = useMemo(() => {
    if (snap.searchSearching || snap.searchError) return ''
    const s = snap.searchStats, matches = hits.length ? `${hits.length} match${hits.length === 1 ? '' : 'es'}` : ''
    if (!s) return matches
    const base = `Index: ${s.sessions} session${s.sessions === 1 ? '' : 's'} · ${s.searchableMessages} messages`
    return matches ? `${matches} · ${base}` : base
  }, [hits.length, snap.searchError, snap.searchSearching, snap.searchStats])

  return <>
    <div className="backdrop backdrop--clear" onClick={() => store.closeSessionSearch()} />
    <div className="palette command-palette session-search" role="dialog" aria-modal="true" aria-label="Search sessions and messages" onKeyDown={e => { if (e.key === 'Escape' && !e.nativeEvent.isComposing) onKey(e) }}>
      <input ref={ref} type="search" className="palette__in" aria-label="Search across every saved session" placeholder="Search across every saved session…" spellCheck={false} role="combobox" aria-expanded={true} aria-controls="session-search-results" aria-activedescendant={hits[cursor] ? `session-search-hit-${cursor}` : undefined} aria-autocomplete="list" value={needle} onChange={e => store.setSessionSearchQuery(e.target.value)} onKeyDown={onKey} />
      {hits.length === 0 && <div className="search-status" role="status">
        {needle.trim().length < 2 ? 'Type at least two characters to search saved messages' : snap.searchSearching ? 'Searching messages…'
          : snap.searchError ? <>Search failed: {snap.searchError} <button type="button" className="btn" onClick={() => { ref.current?.focus(); store.runSessionSearch(needle) }}>Retry</button></>
          : 'No messages match. Try a different word or phrase.'}
      </div>}
      <div className="palette__list" ref={listRef} id="session-search-results" role="listbox" aria-label="Search results" aria-busy={snap.searchSearching}>
        {hits.map((hit, i) => {
          const age = ageLabel(hit.updatedAt), label = hit.title || hit.sessionId
          return <button type="button" key={`${hit.sessionId}:${hit.messageIndex}`} id={`session-search-hit-${i}`} role="option" tabIndex={-1} onMouseDown={e => e.preventDefault()} aria-selected={i === cursor} className={`srow${i === cursor ? ' is-sel' : ''}`} title={snap.turnActive ? `Open “${label}” in its own window while this task keeps running` : `Open “${label}”`} onMouseEnter={() => setCursor(i)} onClick={() => open(hit.sessionId)}>
            <span className="srow__head"><span className="srow__title">{hit.title || `#${hit.sessionId.slice(0, 6)}`}</span><span className="srow__meta"><code>{hit.role || 'message'}</code>{age ? ` · ${age}` : ''}</span></span>
            <span className="srow__excerpt">{hit.excerpt}</span>
          </button>
        })}
      </div>
      <div className="palette__foot"><span><kbd>↑↓</kbd> select</span><span><kbd>⏎</kbd> open</span><span className="palette__hint" role="status">{statsLine}</span><button type="button" className="palette__close" onClick={() => store.closeSessionSearch()} aria-label="Close search" title="Close (Esc)"><kbd>Esc</kbd><T3Icon name="close" size={14} /></button></div>
    </div>
  </>
}
