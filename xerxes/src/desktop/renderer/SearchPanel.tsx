// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Session search (⌘K → "Search sessions & messages…"): a debounce-fed
 * `session.search` box over the daemon's persisted transcripts. Each hit is
 * one matched message — role, excerpt, session title, age — and opening one
 * rides the same resume flow as the sidebar (⏎ or click). Mounted only while
 * open, exactly like the command palette.
 */

import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactElement } from 'react'

import { T3Icon } from './T3Icons.js'
import { useDialogFocus } from './dialogFocus.js'
import { store, type Snapshot } from './store.js'

function ageLabel(updatedAt: string): string {
  if (!updatedAt) return ''
  const epoch = Date.parse(updatedAt)
  if (Number.isNaN(epoch)) return ''
  const minutes = Math.floor((Date.now() - epoch) / 60_000)
  if (minutes < 1) return 'now'
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h`
  return `${Math.floor(hours / 24)}d`
}

export function SessionSearch({ snap }: { snap: Snapshot }): ReactElement | null {
  if (!snap.searchOpen) return null
  return <SessionSearchDialog snap={snap} />
}

function SessionSearchDialog({ snap }: { snap: Snapshot }): ReactElement {
  const needle = snap.searchQuery ?? ''
  const [cursor, setCursor] = useState(0)
  const ref = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  useDialogFocus(ref)

  // Debounced live search: 250ms after the last keystroke, ≥2 chars. The
  // store drops stale responses by sequence, so laggy answers never win.
  useEffect(() => {
    if (needle.trim().length < 2) return
    const timer = setTimeout(() => { store.runSessionSearch(needle) }, 250)
    return () => clearTimeout(timer)
  }, [needle])
  useEffect(() => {
    setCursor(0)
  }, [needle])

  const hits = snap.searchResults
  useEffect(() => {
    setCursor(value => (hits.length === 0 ? 0 : Math.min(value, hits.length - 1)))
  }, [hits.length])
  useEffect(() => {
    const active = listRef.current?.querySelector<HTMLElement>('.srow.is-sel')
    active?.scrollIntoView?.({ block: 'nearest' })
  }, [cursor, hits.length])
  // openSession stopped being a mid-turn no-op: it now navigates, or hands
  // the target to another window so the running turn keeps its connection —
  // which is exactly what the sidebar rows already do. The gate here was
  // resting on a comment the store had made false.
  const open = (sessionId: string): void => {
    store.closeSessionSearch()
    void store.openSession(sessionId)
  }
  const onKey = (event: ReactKeyboardEvent): void => {
    if (event.nativeEvent.isComposing) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setCursor(value => Math.min(value + 1, Math.max(hits.length - 1, 0)))
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setCursor(value => Math.max(value - 1, 0))
    } else if (event.key === 'Enter') {
      event.preventDefault()
      const hit = hits[cursor]
      if (hit) open(hit.sessionId)
    } else if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      store.closeSessionSearch()
    }
  }

  const statsLine = useMemo(() => {
    if (snap.searchSearching || snap.searchError) return ''
    const stats = snap.searchStats
    const count = hits.length
    if (!stats) return count ? `${count} match${count === 1 ? '' : 'es'}` : ''
    const base = `Index: ${stats.sessions} session${stats.sessions === 1 ? '' : 's'} · ${stats.searchableMessages} messages`
    return count ? `${count} match${count === 1 ? '' : 'es'} · ${base}` : base
  }, [hits.length, snap.searchError, snap.searchSearching, snap.searchStats])

  return (
    <>
      <div className="backdrop backdrop--clear" onClick={() => store.closeSessionSearch()} />
      <div className="palette command-palette session-search" role="dialog" aria-modal="true" aria-label="Search sessions and messages"
        onKeyDown={event => {
          if (event.key === 'Escape' && !event.nativeEvent.isComposing) onKey(event)
        }}>
        <input
          ref={ref}
          type="search"
          className="palette__in"
          aria-label="Search across every saved session"
          placeholder="Search across every saved session…"
          spellCheck={false}
          role="combobox"
          aria-expanded={true}
          aria-controls="session-search-results"
          aria-activedescendant={hits[cursor] ? `session-search-hit-${cursor}` : undefined}
          aria-autocomplete="list"
          value={needle}
          onChange={e => store.setSessionSearchQuery(e.target.value)}
          onKeyDown={onKey}
        />
        {hits.length === 0 && (
          <div className="search-status" role="status">
            {needle.trim().length < 2 ? 'Type at least two characters to search saved messages'
              : snap.searchSearching ? 'Searching messages…'
              : snap.searchError ? <>Search failed: {snap.searchError} <button type="button" className="btn" onClick={() => { ref.current?.focus(); store.runSessionSearch(needle) }}>Retry</button></>
              : 'No messages match. Try a different word or phrase.'}
          </div>
        )}
        <div className="palette__list" ref={listRef} id="session-search-results" role="listbox" aria-label="Search results" aria-busy={snap.searchSearching}>
          {hits.map((hit, index) => (
            <button
              type="button"
              key={`${hit.sessionId}:${hit.messageIndex}`}
              id={`session-search-hit-${index}`}
              role="option"
              tabIndex={-1}
              onMouseDown={event => event.preventDefault()}
              aria-selected={index === cursor}
              className={`srow${index === cursor ? ' is-sel' : ''}`}
              title={snap.turnActive ? `Open “${hit.title || hit.sessionId}” in its own window while this task keeps running` : `Open “${hit.title || hit.sessionId}”`}
              onMouseEnter={() => setCursor(index)}
              onClick={() => open(hit.sessionId)}
            >
              <span className="srow__head">
                <span className="srow__title">{hit.title || `#${hit.sessionId.slice(0, 6)}`}</span>
                <span className="srow__meta">
                  <code>{hit.role || 'message'}</code>
                  {ageLabel(hit.updatedAt) ? ` · ${ageLabel(hit.updatedAt)}` : ''}
                </span>
              </span>
              <span className="srow__excerpt">{hit.excerpt}</span>
            </button>
          ))}
        </div>
        <div className="palette__foot">
          <span><kbd>↑↓</kbd> select</span>
          <span><kbd>⏎</kbd> open</span>
          <span className="palette__hint" role="status">{statsLine}</span>
          <button type="button" className="palette__close" onClick={() => store.closeSessionSearch()} aria-label="Close search" title="Close (Esc)"><kbd>Esc</kbd><T3Icon name="close" size={14} /></button>
        </div>
      </div>
    </>
  )
}
