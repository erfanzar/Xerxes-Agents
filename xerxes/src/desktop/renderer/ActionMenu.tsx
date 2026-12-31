// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { T3Icon } from './T3Icons.js'

export interface ActionMenuItem { readonly id: string; readonly label: string; readonly disabled?: boolean; readonly current?: boolean; readonly danger?: boolean; readonly badge?: ReactNode; readonly onSelect: () => void }

/** One text button that opens a short list: destinations in the top bar, secondary actions on rows. */
export function ActionMenu({ label, name, items, className = '', active = false, disabled = false }: {
  readonly label: string; readonly name: string; readonly items: readonly ActionMenuItem[]; readonly className?: string; readonly active?: boolean; readonly disabled?: boolean
}): ReactElement {
  const [open, setOpen] = useState(false), root = useRef<HTMLDivElement>(null), trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!open) return
    root.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus()
    const away = (e: MouseEvent): void => { if (e.target instanceof Node && !root.current?.contains(e.target)) setOpen(false) }
    const escape = (e: KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setOpen(false); trigger.current?.focus() } }
    document.addEventListener('mousedown', away); window.addEventListener('keydown', escape, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', escape, true) }
  }, [open])
  return <div className={`action-menu${className ? ` ${className}` : ''}`} ref={root} onKeyDown={e => { if (open) moveMenuFocus(e, e.currentTarget) }}
    onBlur={e => { if (e.relatedTarget instanceof Node && !e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}>
    <button ref={trigger} type="button" className="action-menu__trigger" data-active={active ? 'true' : undefined} disabled={disabled} aria-haspopup="menu" aria-expanded={open} aria-label={name === label ? undefined : `${label}, ${name}`} onClick={() => setOpen(v => !v)}>{label}<T3Icon name="chevronDown" size={12} /></button>
    {open && <div className="menu action-menu__list" role="menu" aria-label={name}>
      {items.map(item => <button key={item.id} type="button" role="menuitem" className="menu__item" data-danger={item.danger ? 'true' : undefined} disabled={item.disabled} aria-current={item.current ? 'page' : undefined} onClick={() => { setOpen(false); item.onSelect() }}><span>{item.label}</span>{item.badge}</button>)}
    </div>}
  </div>
}
