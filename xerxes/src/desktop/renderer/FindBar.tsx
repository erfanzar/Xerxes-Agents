// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { Icon } from './Icon.js'

type Finder = (text: string, caseSensitive: boolean, backwards: boolean, wrap: boolean) => boolean

export function FindBar(): ReactElement | null {
  const [open, setOpen] = useState(false), [needle, setNeedle] = useState('')
  const [missed, setMissed] = useState(false), [searched, setSearched] = useState(false)
  const input = useRef<HTMLInputElement>(null), lastQuery = useRef('')

  const resetMatch = (clearSelection = true): void => {
    setMissed(false); setSearched(false); lastQuery.current = ''
    if (clearSelection) window.getSelection()?.removeAllRanges()
  }
  const close = (): void => { setOpen(false); resetMatch(true) }

  useEffect(() => {
    const show = (): void => { setOpen(true); resetMatch(false); requestAnimationFrame(() => input.current?.select()) }
    window.addEventListener('xerxes:find', show)
    return () => window.removeEventListener('xerxes:find', show)
  }, [])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape') return
      e.preventDefault(); e.stopImmediatePropagation(); close()
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [open])

  const step = (backwards: boolean): void => {
    const text = needle.trim()
    if (!text) { resetMatch(true); return }
    if (text !== lastQuery.current) { window.getSelection()?.removeAllRanges(); lastQuery.current = text }
    const find = (window as unknown as { find?: Finder }).find
    const hit = find ? find(text, false, backwards, true) : false
    setSearched(true); setMissed(!hit)
  }

  if (!open) return null
  return (
    <div className="findbar" role="search" aria-label="Find in page">
      <input ref={input} type="search" className="findbar__in" value={needle} spellCheck={false} placeholder="Find in this view…" aria-label="Find in this view"
        onChange={e => {
          const next = e.target.value
          setNeedle(next); setMissed(false); setSearched(false)
          if (next.trim() !== lastQuery.current) { lastQuery.current = ''; window.getSelection()?.removeAllRanges() }
        }}
        onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); step(e.shiftKey) } }} />
      <button type="button" aria-label="Previous match" title="Previous match (⇧⏎)" onClick={() => step(true)}><Icon name="arrowUp" size={13} /></button>
      <button type="button" aria-label="Next match" title="Next match (⏎)" onClick={() => step(false)}><Icon name="arrowDown" size={13} /></button>
      {missed ? <span className="findbar__miss" role="status" aria-live="polite">Not in view</span>
        : searched && needle.trim() ? <span className="findbar__miss" role="status" aria-live="polite" data-found="true">Match found</span> : null}
      <button type="button" aria-label="Close find" title="Close (Esc)" onClick={close}><Icon name="close" size={13} /></button>
    </div>
  )
}
