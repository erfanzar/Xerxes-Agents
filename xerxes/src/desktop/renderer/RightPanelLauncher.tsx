// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Task views shared by the empty rail and the open-tab picker.
 *
 * Shown when the user opens the Right Panel via the top-right PanelRight toggle
 * and no specific surface tab is currently open (or after closing the last tab).
 * Single-letter shortcuts jump straight to any Xerxes surface; once a surface
 * is open, `DesktopRail` renders its tabs and the Views switcher.
 */

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useEffect, useRef, type ReactElement } from 'react'
import { T3Icon, railT3IconOf } from './T3Icons.js'
import { activityFleetRows, agentState } from './AgentRoster.js'
import { showsImmortalsForSession, type Snapshot } from './store.js'
import { swarmMemberCounts } from './swarmState.js'
import type { RailPanel } from './railTabs.js'

const BLOCKING_OVERLAY_SELECTOR = [
  'dialog[open]',
  '[role="dialog"][aria-modal="true"]',
  '[role="dialog"]',
  '[role="menu"]',
  '[role="listbox"]',
  '.findbar',
  '.palette',
  '.hints',
  '.t3-popover',
  '.modelpop',
  '.acp-pop',
  '.combo-pop',
  '.swarm-model-picker',
].join(',')

/** True when a modal dialog, popover, or menu outside the launcher owns keyboard shortcuts. */
export function hasBlockingLauncherOverlay(launcherRoot: HTMLElement | null): boolean {
  if (typeof document === 'undefined') return false
  for (const el of document.querySelectorAll(BLOCKING_OVERLAY_SELECTOR)) {
    if (launcherRoot && launcherRoot.contains(el)) continue
    if (el instanceof HTMLElement && el.hidden) continue
    return true
  }
  return false
}

export function isEditableEventTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false
  const el = target as HTMLElement
  if (
    el.tagName === 'INPUT' ||
    el.tagName === 'TEXTAREA' ||
    el.tagName === 'SELECT' ||
    el.isContentEditable
  ) {
    return true
  }
  if (typeof el.closest === 'function') {
    return Boolean(el.closest('input, textarea, select, [contenteditable="true"], [role="textbox"]'))
  }
  return false
}

export type SurfaceGroupId = 'workspace' | 'orchestration' | 'runtime'

export interface SurfaceLauncherItem {
  readonly panel: RailPanel
  readonly label: string
  readonly shortcut: string
  readonly group: SurfaceGroupId
}

export const SURFACE_GROUPS: readonly { readonly id: SurfaceGroupId; readonly label: string }[] = [
  { id: 'workspace', label: 'Workspace' },
  { id: 'orchestration', label: 'Orchestration' },
  { id: 'runtime', label: 'Artifacts & runtime' },
]

export const XERXES_SURFACES: readonly SurfaceLauncherItem[] = [
  { panel: 'files', label: 'Files', shortcut: 'F', group: 'workspace' },
  { panel: 'review', label: 'Changes', shortcut: 'D', group: 'workspace' },
  { panel: 'terminal', label: 'Terminal', shortcut: 'T', group: 'workspace' },
  { panel: 'browser', label: 'Browser', shortcut: 'B', group: 'workspace' },
  { panel: 'activity', label: 'Activity', shortcut: 'V', group: 'orchestration' },
  { panel: 'subagents', label: 'Subagents', shortcut: 'A', group: 'orchestration' },
  { panel: 'swarm', label: 'Immortals', shortcut: 'I', group: 'orchestration' },
  { panel: 'btw', label: 'Side question', shortcut: 'S', group: 'orchestration' },
  { panel: 'docs', label: 'Artifacts', shortcut: 'R', group: 'runtime' },
  { panel: 'background', label: 'Background', shortcut: 'G', group: 'runtime' },
  { panel: 'outputs', label: 'Outputs', shortcut: 'O', group: 'runtime' },
  { panel: 'usage', label: 'Usage', shortcut: 'U', group: 'runtime' },
]

export function TaskViewList({ items, onPick, badgeFor, shortcuts = false, current }: {
  items: readonly SurfaceLauncherItem[]
  onPick: (panel: RailPanel) => void
  badgeFor?: (panel: RailPanel) => string | null
  shortcuts?: boolean
  current?: RailPanel
}): ReactElement {
  return <div className="t3-surface-launcher__list">
    {SURFACE_GROUPS.map(group => {
      const groupItems = items.filter(item => item.group === group.id)
      return groupItems.length > 0 && <div key={group.id} className="t3-surface-launcher__group" role="group" aria-label={group.label}>
        <span className="t3-surface-launcher__group-title">{group.label}</span>
        <div className="t3-surface-launcher__rows">
          {groupItems.map(item => {
            const meta = badgeFor?.(item.panel)
            return <button key={item.panel} type="button" role="menuitem" className="t3-surface-launcher__row" data-surface={item.panel} aria-current={current === item.panel ? 'page' : undefined} onClick={() => onPick(item.panel)}>
              <span className="t3-surface-launcher__ico" aria-hidden="true"><T3Icon name={railT3IconOf(item.panel)} size={15} /></span>
              <span className="t3-surface-launcher__label">{item.label}</span>
              {meta && <span className="t3-surface-launcher__meta" data-live={meta.includes('working') || meta.includes('active') || undefined}>{meta}</span>}
              {shortcuts && <kbd className="t3-surface-launcher__kbd" aria-hidden="true">{item.shortcut}</kbd>}
            </button>
          })}
        </div>
      </div>
    })}
  </div>
}

export function RightPanelLauncher({
  snap,
  onPick,
  onClose,
  fullWidth = false,
}: {
  readonly snap: Snapshot
  readonly onPick: (panel: RailPanel) => void
  readonly onClose: () => void
  readonly fullWidth?: boolean
}): ReactElement {
  const rootRef = useRef<HTMLElement>(null)
  const showSwarm = showsImmortalsForSession(snap)
  const items = showSwarm
    ? XERXES_SURFACES
    : XERXES_SURFACES.filter(item => item.panel !== 'swarm')

  const fleet = activityFleetRows(snap.fleet, snap.blocks)
  const workingAgents = fleet.filter(row => agentState(row.status).priority < 2).length
  const swarmCounts = snap.swarm ? swarmMemberCounts(snap.swarm.members) : null
  const snapOverlayOpen = Boolean(
    snap.paletteOpen ||
    snap.searchOpen ||
    snap.taskModalOpen ||
    snap.settingsOpen ||
    snap.pickerOpen ||
    snap.reasoningPickerOpen ||
    snap.delegationMenuOpen ||
    snap.modelMenuOpen ||
    snap.contextMenuOpen ||
    snap.wsMenuOpen ||
    snap.sessionMenu,
  )

  // Single-letter shortcuts + Escape dismissal while the launcher is open
  // (never hijacking typing in inputs or active modals/menus/popovers).
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || snapOverlayOpen || hasBlockingLauncherOverlay(rootRef.current)) return
      if (event.key === 'Escape' && !event.metaKey && !event.ctrlKey && !event.altKey) {
        if (isEditableEventTarget(event.target)) return
        event.preventDefault()
        event.stopPropagation()
        onClose()
        return
      }
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return
      if (isEditableEventTarget(event.target)) return
      const key = event.key.toUpperCase()
      const match = items.find(item => item.shortcut === key)
      if (!match) return
      event.preventDefault()
      event.stopPropagation()
      onPick(match.panel)
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [items, onPick, onClose, snapOverlayOpen])

  const badgeFor = (panel: RailPanel): string | null => {
    if (panel === 'review' && snap.changes.length > 0) return `${snap.changes.length}`
    if (panel === 'subagents' && fleet.length > 0) {
      return workingAgents > 0 ? `${workingAgents} working` : `${fleet.length}`
    }
    if (panel === 'swarm' && snap.swarm?.active) {
      return swarmCounts && swarmCounts.working > 0 ? `${swarmCounts.working} active` : 'active'
    }
    return null
  }

  return (
    <aside
      ref={rootRef}
      className="desktop-rail studio-sheet t3-surface-launcher"
      data-right-panel-launcher="true"
      aria-label="Workspace views"
    >
      <header className="t3-surface-launcher__head">
        {fullWidth ? <button type="button" className="workspace-page-nav__back" aria-label="Back to conversation" onClick={onClose}><span aria-hidden="true">←</span> Back to conversation</button> : <span className="composer__flex" />}
        {!fullWidth && <button type="button" aria-label="Close right panel" title="Close right panel" onClick={onClose}>
          <T3Icon name="close" size={14} />
        </button>}
      </header>

      <div className="t3-surface-launcher__body">
        <div className="t3-surface-launcher__inner">
          <div className="t3-surface-launcher__intro">
            <h2 className="t3-surface-launcher__title">Workspace views</h2>
            {!fullWidth && <p className="t3-surface-launcher__sub">Press a listed key to open a view.</p>}
          </div>
          <div role="menu" aria-label="Available workspace views" onKeyDown={event => moveMenuFocus(event, event.currentTarget)}>
            <TaskViewList items={items} onPick={onPick} badgeFor={badgeFor} shortcuts={!fullWidth} />
          </div>
        </div>
      </div>
    </aside>
  )
}
