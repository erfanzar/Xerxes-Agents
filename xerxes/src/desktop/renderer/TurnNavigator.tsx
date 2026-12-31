// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useLayoutEffect, useRef, useState, type ReactElement, type RefObject } from 'react'
import type { SupervisorMessage } from '../../client/hubParsers.js'
import type { Block, QueueItem } from './types.js'

export interface TurnLink { id: string; key: string; prompt: string; reply: string }

// Store only opaque references. Block IDs change when live turns become history.
function fingerprint(value: string): string {
  let a = 2166136261, b = 5381
  for (let i = 0; i < value.length; i++) {
    const n = value.charCodeAt(i)
    a = Math.imul(a ^ n, 16777619)
    b = Math.imul(b, 33) ^ n
  }
  return (a >>> 0).toString(36) + '-' + (b >>> 0).toString(36)
}

const excerpt = (text: string): string => text.slice(0, 600).replace(/!?\[([^\]]*)\]\([^)]+\)/g, '$1')
  .replace(/(^|\n)#{1,6}\s+|\*\*|__|`{1,3}/g, ' ').replace(/\s+/g, ' ').trim()

// A streaming reply changes the transcript array every frame. Reuse the
// summaries of immutable blocks so long prompts aren't hashed on each delta.
const prompts = new WeakMap<Block, { prompt: string; hash: string }>()
const replies = new WeakMap<Block, string>()

export function chatTurnLinks(blocks: readonly Block[], queue: readonly QueueItem[] = []): TurnLink[] {
  const links: TurnLink[] = [], occurrences = new Map<string, number>()
  let current: TurnLink | undefined
  for (const block of blocks) {
    if (block.kind === 'user') {
      if (queue.some(item => item.blockId === block.id) || block.unsent) continue
      current = undefined
      if (block.contextSummary) continue
      let summary = prompts.get(block)
      if (!summary) {
        const prompt = excerpt(block.text) || (block.images?.length ? 'Image attachment' : '')
        if (!prompt) continue
        const first = block.images?.[0]
        summary = { prompt, hash: fingerprint(block.text || (typeof first === 'string' ? first.slice(-200) : first?.ref) || prompt) }
        prompts.set(block, summary)
      }
      const { prompt, hash } = summary
      const n = occurrences.get(hash) ?? 0
      occurrences.set(hash, n + 1)
      current = { id: String(block.id), key: hash + ':' + n, prompt, reply: '' }
      links.push(current)
    } else if (current && block.kind === 'agent' && block.text) {
      current.reply = replies.get(block) ?? excerpt(block.text)
      if (!block.streaming) replies.set(block, current.reply)
    }
  }
  return links
}

export function supervisorTurnLinks(messages: readonly SupervisorMessage[]): TurnLink[] {
  const links: TurnLink[] = []
  let current: TurnLink | undefined
  for (const m of messages) {
    if (m.role === 'user') {
      current = { id: m.id, key: fingerprint(m.id), prompt: excerpt(m.text) || 'Voice message', reply: '' }
      links.push(current)
    } else if (m.role === 'xerxes' && current) current.reply = excerpt(m.text)
  }
  return links
}

function savedMarks(key: string): Set<string> {
  try {
    const values: unknown = JSON.parse(localStorage.getItem(key) ?? '[]')
    if (Array.isArray(values)) return new Set(values.filter((v): v is string => typeof v === 'string'))
  } catch { /* Storage may be disabled in an embedded view. */ }
  return new Set()
}

interface NavigatorProps {
  scope: string
  turns: readonly TurnLink[]
  stream: RefObject<HTMLDivElement | null>
  unpin(): void
  expand?(): void
}

export function TurnNavigator(props: NavigatorProps): ReactElement | null {
  if (!props.turns.length) return null
  return <Navigator key={props.scope} {...props} />
}

function Navigator({ scope, turns, stream, unpin, expand }: NavigatorProps): ReactElement | null {
  const storageKey = 'xerxes.turn-marks.v1.' + fingerprint(scope)
  const [bookmarks, setBookmarks] = useState(() => savedMarks(storageKey))
  const [temporary, setTemporary] = useState(false)
  const [active, setActive] = useState(''), [preview, setPreview] = useState<{ id: string; y: number } | null>(null)
  const [compact, setCompact] = useState(false), [scrollable, setScrollable] = useState(false)
  const rail = useRef<HTMLElement>(null), list = useRef<HTMLDivElement>(null), waiting = useRef<string | null>(null)
  const last = turns.at(-1)?.id
  const selected = preview && turns.find(t => t.id === preview.id)
  const buttons = () => list.current?.querySelectorAll<HTMLButtonElement>('[data-turn]')

  useLayoutEffect(() => {
    const el = stream.current
    if (!el) return
    let frame = 0
    const measure = (): void => {
      frame = 0
      if (!el.clientHeight) return
      setScrollable(el.scrollHeight > el.clientHeight + 8)
      setCompact(el.clientWidth < 860)
      const edge = el.getBoundingClientRect().top + Math.min(el.clientHeight * 0.24, 136)
      let current = ''
      for (const row of el.querySelectorAll<HTMLElement>('[data-turn-anchor]')) {
        const id = row.dataset.turnAnchor
        if (!id) continue
        if (row.getBoundingClientRect().top > edge && current) break
        current = id
      }
      if (el.scrollHeight - el.scrollTop - el.clientHeight < 4) current = last ?? ''
      setActive(current)
    }
    const schedule = () => { if (!frame) frame = requestAnimationFrame(measure) }
    const observer = new ResizeObserver(schedule)
    observer.observe(el)
    if (el.firstElementChild) observer.observe(el.firstElementChild)
    el.addEventListener('scroll', schedule, { passive: true })
    measure()
    return () => { observer.disconnect(); el.removeEventListener('scroll', schedule); cancelAnimationFrame(frame) }
  }, [stream, last, turns.length])

  useLayoutEffect(() => {
    const box = list.current, target = box?.querySelector<HTMLElement>('[aria-current]')
    if (!box || !target || preview) return
    if (target.offsetTop < box.scrollTop || target.offsetTop + target.offsetHeight > box.scrollTop + box.clientHeight)
      box.scrollTop = target.offsetTop - box.clientHeight / 2
  }, [active, preview, turns.length])

  function show(button: HTMLButtonElement): void {
    const parent = rail.current
    if (!parent || !button.dataset.turn) return
    const y = button.getBoundingClientRect().top - parent.getBoundingClientRect().top
    setPreview({ id: button.dataset.turn, y: Math.max(0, Math.min(y - 8, parent.clientHeight - 114)) })
  }
  function reveal(id: string): boolean {
    const el = stream.current
    if (!el) return false
    const target = Array.from(el.querySelectorAll<HTMLElement>('[data-turn-anchor]')).find(row => row.dataset.turnAnchor === id)
    if (!target) return false
    unpin()
    el.scrollTop += target.getBoundingClientRect().top - el.getBoundingClientRect().top - 22
    setActive(id)
    return true
  }
  useLayoutEffect(() => {
    if (waiting.current !== null) { reveal(waiting.current); waiting.current = null }
  })
  function jump(id: string): void {
    setPreview(null)
    waiting.current = null
    if (!reveal(id) && expand) { waiting.current = id; expand() }
    stream.current?.focus({ preventScroll: true })
  }
  function toggle(key: string): void {
    const next = new Set(bookmarks)
    if (!next.delete(key)) next.add(key)
    setBookmarks(next)
    try {
      if (next.size) localStorage.setItem(storageKey, JSON.stringify([...next]))
      else localStorage.removeItem(storageKey)
      setTemporary(false)
    } catch { setTemporary(true) }
  }
  useEffect(() => {
    if (!preview) return
    const close = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setPreview(null); stream.current?.focus({ preventScroll: true }) } }
    window.addEventListener('keydown', close, true)
    return () => window.removeEventListener('keydown', close, true)
  }, [preview, stream])

  if (!scrollable && turns.length < 2) return null
  const pointed = preview ? turns.findIndex(t => t.id === preview.id) : -1
  const near = (i: number): number | undefined => { const away = Math.abs(i - pointed); return pointed >= 0 && (away === 1 || away === 2) ? away : undefined }
  return <nav ref={rail} className="turn-nav" data-compact={compact || undefined} aria-label="Conversation navigation"
    onMouseLeave={() => { if (!rail.current?.matches(':has(:focus-visible)')) setPreview(null) }}
    onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget)) setPreview(null) }}>
    <div ref={list} className="turn-nav__list" onScroll={() => {
      const current = Array.from(buttons() ?? []).find(b => b.dataset.turn === preview?.id)
      if (current && current === document.activeElement) show(current)
      else setPreview(null)
    }}>
      {turns.map((t, i) => <button key={t.id} type="button" data-turn={t.id} className="turn-nav__mark" data-near={near(i)}
        aria-label={(bookmarks.has(t.key) ? 'Bookmarked · ' : '') + 'Jump to ' + t.prompt.slice(0, 100)}
        aria-current={t.id === active ? 'location' : undefined} data-saved={bookmarks.has(t.key) || undefined}
        tabIndex={t.id === (preview?.id ?? (active || turns[0]?.id)) ? 0 : -1}
        onMouseEnter={e => show(e.currentTarget)} onFocus={e => show(e.currentTarget)} onClick={() => jump(t.id)}
        onKeyDown={e => {
          const index = e.key === 'ArrowDown' ? i + 1 : e.key === 'ArrowUp' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? turns.length - 1 : -1
          if (index >= 0 && index < turns.length) { e.preventDefault(); buttons()?.[index]?.focus() }
        }}><span /></button>)}
    </div>
    {selected && <div className="turn-nav__preview" style={{ top: preview.y }}>
      <div className="turn-nav__card">
        <button type="button" className="turn-nav__save" aria-pressed={bookmarks.has(selected.key)}
          aria-label={bookmarks.has(selected.key) ? 'Remove bookmark' : 'Bookmark turn'} onClick={() => toggle(selected.key)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill={bookmarks.has(selected.key) ? 'currentColor' : 'none'} stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" aria-hidden="true"><path d="M5 5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16l-7-4-7 4Z" /></svg>
        </button>
        <button type="button" className="turn-nav__jump" onClick={() => jump(selected.id)}>
          <strong>{selected.prompt}</strong>
          {selected.reply && <span>{selected.reply}</span>}
        </button>
        {temporary && <small role="status">Saved in this window only</small>}
      </div>
    </div>}
  </nav>
}
