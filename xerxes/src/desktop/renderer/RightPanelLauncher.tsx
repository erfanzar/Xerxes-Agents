// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, type ReactElement } from 'react'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { activityFleetRows, agentState } from './AgentRoster.js'
import type { RailPanel } from './railTabs.js'
import { showsImmortalsForSession, type Snapshot } from './store.js'
import { swarmMemberCounts } from './swarmState.js'
import { T3Icon, railT3IconOf } from './T3Icons.js'

const BLOCKING_OVERLAY_SELECTOR = 'dialog[open],[role="dialog"][aria-modal="true"],[role="dialog"],[role="menu"],[role="listbox"],.findbar,.palette,.hints,.t3-popover,.modelpop,.acp-pop,.combo-pop,.swarm-model-picker'

export function hasBlockingLauncherOverlay(launcherRoot: HTMLElement | null): boolean {
  if (typeof document === 'undefined') return false
  for (const el of document.querySelectorAll(BLOCKING_OVERLAY_SELECTOR)) {
    if ((launcherRoot && launcherRoot.contains(el)) || (el instanceof HTMLElement && el.hidden)) continue
    return true
  }
  return false
}

export function isEditableEventTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false
  const el = target as HTMLElement
  return el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable
    || (typeof el.closest === 'function' && Boolean(el.closest('input, textarea, select, [contenteditable="true"], [role="textbox"]')))
}

export type SurfaceGroupId = 'workspace' | 'orchestration' | 'runtime'
export interface SurfaceLauncherItem { readonly panel: RailPanel; readonly label: string; readonly shortcut: string; readonly group: SurfaceGroupId }

export const SURFACE_GROUPS: readonly { readonly id: SurfaceGroupId; readonly label: string }[] = [
  { id: 'workspace', label: 'Workspace' }, { id: 'orchestration', label: 'Orchestration' }, { id: 'runtime', label: 'Artifacts & runtime' },
]

export const XERXES_SURFACES: readonly SurfaceLauncherItem[] = (
  [
    ['files', 'Files', 'F', 'workspace'], ['review', 'Changes', 'D', 'workspace'], ['terminal', 'Terminal', 'T', 'workspace'], ['browser', 'Browser', 'B', 'workspace'],
    ['activity', 'Activity', 'V', 'orchestration'], ['subagents', 'Subagents', 'A', 'orchestration'], ['swarm', 'Immortals', 'I', 'orchestration'], ['btw', 'Side question', 'S', 'orchestration'],
    ['docs', 'Artifacts', 'R', 'runtime'], ['background', 'Background', 'G', 'runtime'], ['outputs', 'Outputs', 'O', 'runtime'], ['usage', 'Usage', 'U', 'runtime'],
  ] as const
).map(([panel, label, shortcut, group]) => ({ panel, label, shortcut, group }))

export function TaskViewList({ items, onPick, badgeFor, shortcuts = false, current }: {
  items: readonly SurfaceLauncherItem[]; onPick: (panel: RailPanel) => void; badgeFor?: (panel: RailPanel) => string | null; shortcuts?: boolean; current?: RailPanel
}): ReactElement {
  return <div className="t3-surface-launcher__list">
    {SURFACE_GROUPS.map(g => {
      const groupItems = items.filter(i => i.group === g.id)
      return groupItems.length > 0 && <div key={g.id} className="t3-surface-launcher__group" role="group" aria-label={g.label}>
        <span className="t3-surface-launcher__group-title">{g.label}</span>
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

export function RightPanelLauncher({ snap, onPick, onClose, fullWidth = false }: {
  readonly snap: Snapshot; readonly onPick: (panel: RailPanel) => void; readonly onClose: () => void; readonly fullWidth?: boolean
}): ReactElement {
  const rootRef = useRef<HTMLElement>(null)
  const items = showsImmortalsForSession(snap) ? XERXES_SURFACES : XERXES_SURFACES.filter(i => i.panel !== 'swarm')
  const fleet = activityFleetRows(snap.fleet, snap.blocks), workingAgents = fleet.filter(r => agentState(r.status).priority < 2).length
  const swarmCounts = snap.swarm ? swarmMemberCounts(snap.swarm.members) : null
  const snapOverlayOpen = Boolean(snap.paletteOpen || snap.searchOpen || snap.taskModalOpen || snap.settingsOpen || snap.pickerOpen || snap.reasoningPickerOpen || snap.delegationMenuOpen || snap.modelMenuOpen || snap.contextMenuOpen || snap.wsMenuOpen || snap.sessionMenu)

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || snapOverlayOpen || hasBlockingLauncherOverlay(rootRef.current) || isEditableEventTarget(event.target)) return
      if (event.key === 'Escape' && !event.metaKey && !event.ctrlKey && !event.altKey) { event.preventDefault(); event.stopPropagation(); onClose(); return }
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return
      const match = items.find(i => i.shortcut === event.key.toUpperCase())
      if (match) { event.preventDefault(); event.stopPropagation(); onPick(match.panel) }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [items, onPick, onClose, snapOverlayOpen])

  const badgeFor = (panel: RailPanel): string | null =>
    panel === 'review' && snap.changes.length > 0 ? `${snap.changes.length}`
      : panel === 'subagents' && fleet.length > 0 ? (workingAgents > 0 ? `${workingAgents} working` : `${fleet.length}`)
      : panel === 'swarm' && snap.swarm?.active ? (swarmCounts && swarmCounts.working > 0 ? `${swarmCounts.working} active` : 'active') : null

  return <aside ref={rootRef} className="desktop-rail studio-sheet t3-surface-launcher" data-right-panel-launcher="true" aria-label="Workspace views">
    <header className="t3-surface-launcher__head">
      {fullWidth ? <button type="button" className="workspace-page-nav__back" aria-label="Back to conversation" onClick={onClose}><span aria-hidden="true">←</span> Back to conversation</button>
        : <><span className="composer__flex" /><button type="button" aria-label="Close right panel" title="Close right panel" onClick={onClose}><T3Icon name="close" size={14} /></button></>}
    </header>
    <div className="t3-surface-launcher__body"><div className="t3-surface-launcher__inner">
      <div className="t3-surface-launcher__intro"><h2 className="t3-surface-launcher__title">Workspace views</h2>{!fullWidth && <p className="t3-surface-launcher__sub">Press a listed key to open a view.</p>}</div>
      <div role="menu" aria-label="Available workspace views" onKeyDown={e => moveMenuFocus(e, e.currentTarget)}><TaskViewList items={items} onPick={onPick} badgeFor={badgeFor} shortcuts={!fullWidth} /></div>
    </div></div>
  </aside>
}
