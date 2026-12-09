// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, type ReactElement, type ReactNode } from 'react'

import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'

/**
 * XERXES's controls (Autopilot, Watch, Model) as one dialog shaped like
 * Settings: tabs on the left, the chosen tab on the right. It floats over the
 * conversation instead of pushing it down; Escape, Close or a click on the
 * backdrop closes it.
 */

export type ControlsTab = 'autopilot' | 'watch' | 'model' | 'safety'

export interface ControlsTabEntry {
  readonly id: ControlsTab
  readonly label: string
  /** One short line under the tab name, e.g. "On · 2 workspaces". */
  readonly hint?: string
}

export interface SupervisorControlsProps {
  readonly tab: ControlsTab
  readonly tabs: readonly ControlsTabEntry[]
  readonly onTab: (tab: ControlsTab) => void
  readonly onClose: () => void
  readonly children: ReactNode
}

export function SupervisorControls({ tab, tabs, onTab, onClose, children }: SupervisorControlsProps): ReactElement {
  const dialog = useRef<HTMLDivElement>(null)
  const mainRef = useRef<HTMLDivElement>(null)
  const titleId = useId()
  useDialogFocus(dialog)
  useEffect(() => {
    if (mainRef.current) mainRef.current.scrollTop = 0
  }, [tab])
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      event.stopPropagation()
      onClose()
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [onClose])
  const current = tabs.find(entry => entry.id === tab)
  return (
    <div
      className="backdrop"
      onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}
    >
      <div ref={dialog} className="modal xcontrols" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
        <nav className="modal__side" aria-label="XERXES controls">
          <div className="cap">XERXES</div>
          {tabs.map(entry => (
            <button
              key={entry.id}
              type="button"
              className={`mtab xcontrols__tab${entry.id === tab ? ' is-on' : ''}`}
              aria-current={entry.id === tab ? 'page' : undefined}
              onClick={() => onTab(entry.id)}
            >
              <span>{entry.label}</span>
              {entry.hint === undefined ? null : <span className="xcontrols__hint">{entry.hint}</span>}
            </button>
          ))}
        </nav>
        <div ref={mainRef} className="modal__main">
          <div className="settings-topbar xcontrols__topbar">
            <div className="settings-topbar__crumb">
              <span className="settings-topbar__root">XERXES</span>
              <span className="settings-topbar__sep" aria-hidden="true">/</span>
              <span className="settings-topbar__current">{current?.label ?? 'Controls'}</span>
            </div>
            <button type="button" className="settings-topbar__close" aria-label="Close" title="Close (Esc)" onClick={onClose}>
              <Icon name="close" size={14} />
              <span className="visually-hidden">Close</span>
            </button>
          </div>
          <div className="settings-page-body xcontrols__body">
            <h2 id={titleId} className="modal__title">{current?.label ?? 'XERXES controls'}</h2>
            {children}
          </div>
        </div>
      </div>
    </div>
  )
}
