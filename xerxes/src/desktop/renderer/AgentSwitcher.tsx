// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { menuDestination } from '../../client/menuNavigation.js'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactElement, type ReactNode } from 'react'
import { AgentOrb } from './AgentOrb.js'
import { agentKindLabel, agentState } from './AgentRoster.js'
import { Icon } from './Icon.js'
import type { SessionRow } from './types.js'

const MENU_ROWS = 200

export function agentMenuRows(rows: readonly SessionRow[], filter = ''): readonly SessionRow[] {
  const needle = filter.trim().toLowerCase()
  return rows
    .map((row, index) => ({ row, index, priority: agentState(row.status).priority }))
    .filter(({ row }) => !needle || row.title.toLowerCase().includes(needle) || row.id.toLowerCase().includes(needle))
    .sort((a, b) => a.priority - b.priority || a.index - b.index)
    .map(({ row }) => row)
}

export function AgentMenu({ rows, currentId, label, title, onPick, variant = 'crumb' }: {
  rows: readonly SessionRow[]; currentId?: string; label: ReactNode; title: string; onPick: (id: string) => void; variant?: 'crumb' | 'count'
}): ReactElement {
  const [open, setOpen] = useState(false), [filter, setFilter] = useState('')
  const root = useRef<HTMLDivElement>(null), trigger = useRef<HTMLButtonElement>(null), list = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent): void => { if (e.target instanceof Node && !root.current?.contains(e.target)) { setOpen(false); setFilter('') } }
    document.addEventListener('mousedown', away)
    const frame = requestAnimationFrame(() => {
      const n = root.current
      ;(n?.querySelector<HTMLElement>('.agent-menu__filter') ?? n?.querySelector<HTMLElement>('[aria-current="true"]') ?? n?.querySelector<HTMLElement>('.agent-menu__row'))?.focus()
    })
    return () => { document.removeEventListener('mousedown', away); cancelAnimationFrame(frame) }
  }, [open])

  const shown = useMemo(() => (open ? agentMenuRows(rows, filter) : []), [open, rows, filter])
  const close = (): void => { setOpen(false); setFilter(''); trigger.current?.focus() }
  const keys = (e: KeyboardEvent<HTMLDivElement>): void => {
    if (!open) return
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); return }
    const items = [...(list.current?.querySelectorAll<HTMLButtonElement>('.agent-menu__row') ?? [])]
    const next = menuDestination(e.key, items.findIndex(item => item === document.activeElement), items.length)
    if (next !== undefined) { e.preventDefault(); items[next]?.focus() }
  }

  return (
    <div className={`agent-menu agent-menu--${variant}`} ref={root} onKeyDown={keys}>
      <button type="button" ref={trigger} className="agent-menu__trigger" aria-haspopup="menu" aria-expanded={open} title={title} onClick={() => (open ? close() : setOpen(true))}>
        <span className="agent-menu__label">{label}</span><Icon name="caretDown" size={11} />
      </button>
      {open && (
        <div className="agent-menu__pop" role="dialog" aria-label={title}>
          {rows.length > 8 && <input type="search" className="agent-menu__filter" aria-label="Filter agents" placeholder="Filter agents" value={filter} onChange={e => setFilter(e.target.value)} />}
          <div className="agent-menu__list" ref={list} role="menu" aria-label={title}>
            {shown.slice(0, MENU_ROWS).map(row => {
              const st = agentState(row.status), tools = row.agentDetails?.toolCount, current = row.id === currentId
              const sub = [st.label, agentKindLabel(row.agentDetails), tools ? `${tools} tool${tools === 1 ? '' : 's'}` : ''].filter(Boolean).join(' · ')
              return (
                <button type="button" key={row.id} role="menuitem" className="agent-menu__row" data-tone={st.tone} aria-current={current ? 'true' : undefined}
                  onClick={() => { setOpen(false); setFilter(''); onPick(row.id) }}>
                  {st.tone === 'waiting' ? <AgentOrb state="needs" size={14} /> : <span className="agent-menu__dot" aria-hidden="true" />}
                  <span className="agent-menu__text"><span className="agent-menu__title">{row.title}</span><span className="agent-menu__sub">{sub}</span></span>
                  <Icon name={current ? 'check' : 'chevron'} size={12} />
                </button>
              )
            })}
            {!shown.length && <p className="agent-menu__more">No agent matches.</p>}
            {shown.length > MENU_ROWS && <p className="agent-menu__more">{shown.length - MENU_ROWS} more. Filter to find them.</p>}
          </div>
        </div>
      )}
    </div>
  )
}
