// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, type ReactElement, type ReactNode } from 'react'
import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'

export type ControlsTab = 'autopilot' | 'watch' | 'model' | 'safety' | 'connection'
export interface ControlsTabEntry { readonly id: ControlsTab; readonly label: string; readonly hint?: string }
export interface SupervisorControlsProps { readonly tab: ControlsTab; readonly tabs: readonly ControlsTabEntry[]; readonly onTab: (tab: ControlsTab) => void; readonly onClose: () => void; readonly children: ReactNode }

export function SupervisorControls({ tab, tabs, onTab, onClose, children }: SupervisorControlsProps): ReactElement {
  const dialog = useRef<HTMLDivElement>(null), mainRef = useRef<HTMLDivElement>(null), titleId = useId()
  useDialogFocus(dialog)
  useEffect(() => { if (mainRef.current) mainRef.current.scrollTop = 0 }, [tab])
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape' || e.isComposing || !dialog.current?.contains(document.activeElement)) return
      const input = document.activeElement
      if (input instanceof HTMLInputElement && input.type === 'search' && input.value) { e.stopPropagation(); return }
      e.preventDefault(); e.stopPropagation(); onClose()
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [onClose])
  const current = tabs.find(e => e.id === tab)
  return (
    <div className="backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose() }}>
      <div ref={dialog} className="modal xcontrols" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
        <nav className="modal__side" aria-label="Superagent controls">
          {tabs.map(entry => (
            <button key={entry.id} type="button" className={`mtab xcontrols__tab${entry.id === tab ? ' is-on' : ''}`}
              aria-current={entry.id === tab ? 'page' : undefined} onClick={() => onTab(entry.id)}>
              <span>{entry.label}</span>
              {entry.hint !== undefined ? <span className="xcontrols__hint">{entry.hint}</span> : null}
            </button>
          ))}
        </nav>
        <div ref={mainRef} className="modal__main">
          <div className="settings-topbar xcontrols__topbar">
            <h2 id={titleId} className="modal__title">{current?.label ?? 'Superagent controls'}</h2>
            <button type="button" className="settings-topbar__close" aria-label="Close" title="Close (Esc)" onClick={onClose}>
              <Icon name="close" size={14} /><span className="visually-hidden">Close</span>
            </button>
          </div>
          <div className="settings-page-body xcontrols__body">{children}</div>
        </div>
      </div>
    </div>
  )
}
