// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { activityFleetRows, agentState } from './AgentRoster.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { desktopCall } from './desktopRpc.js'
import { Icon, type IconName } from './Icon.js'
import { useOutsideDismiss } from './panelPrimitives.js'
import { artifactRowsOf, compactAge, type ArtifactRow } from './RailSections.js'
import { showsImmortalsForSession, store, type Snapshot } from './store.js'
import { swarmMemberCounts, type SwarmStatusSnapshot } from './swarmState.js'
import type { DiffFile, SessionRow } from './types.js'

export type MenuSection = 'subagents' | 'swarm' | 'btw' | 'docs' | 'review' | 'files' | 'terminal'
export type PreviewSide = 'left' | 'right'
type MenuEntry = { readonly id: MenuSection; readonly label: string; readonly icon: IconName; readonly preview: boolean }

export const MENU_SECTIONS: readonly MenuEntry[] = (
  [['subagents', 'Subagents', 'agents', true], ['btw', 'Side question', 'chat', false], ['docs', 'Artifacts', 'stack', true], ['review', 'Changes', 'changes', true], ['files', 'Files', 'folder', true], ['terminal', 'Terminal', 'terminal', false]] as const
).map(([id, label, icon, preview]) => ({ id, label, icon, preview }))
const SWARM_MENU_SECTION: MenuEntry = { id: 'swarm', label: 'Immortals', icon: 'tree', preview: true }
const baseName = (path: string): string => path.split('/').filter(Boolean).at(-1) ?? path
export const filterChanges = (changes: readonly DiffFile[], needle: string): readonly DiffFile[] => { const q = needle.trim().toLowerCase(); return q ? changes.filter(c => c.path.toLowerCase().includes(q)) : changes }

export interface SectionsMenuPanelProps {
  readonly hover: MenuSection | null; readonly hoverTop: number; readonly hoverSide?: PreviewSide; readonly hoverWidth?: number; readonly needle: string; readonly setNeedle: (value: string) => void
  readonly agents: readonly SessionRow[]; readonly artifacts: readonly ArtifactRow[] | null; readonly changes: readonly DiffFile[]; readonly swarm?: SwarmStatusSnapshot | null; readonly showSwarm?: boolean
  readonly onHover: (section: MenuSection | null, top: number, side?: PreviewSide, width?: number) => void; readonly onPick: (section: MenuSection, path?: string) => void
}

const PreviewGroup = ({ title, count, listRole, listLabel, children }: { title: string; count: number; listRole?: string; listLabel?: string; children: ReactNode }): ReactElement =>
  <><div className="sections-menu__group"><span>{title}</span><span>{count}</span></div><div className="sections-menu__items" {...(listRole ? { role: listRole } : {})} {...(listLabel ? { 'aria-label': listLabel } : {})}>{children}</div></>

function SectionPreview(props: SectionsMenuPanelProps & { section: MenuSection }): ReactElement {
  const { section, hoverTop, needle, setNeedle, agents, artifacts, changes, swarm, onPick } = props
  const label = section === 'swarm' ? SWARM_MENU_SECTION.label : (MENU_SECTIONS.find(e => e.id === section)?.label ?? '')
  const empty = (msg: string) => <p className="sections-menu__empty">{msg}</p>
  let body: ReactElement
  if (section === 'swarm') {
    const members = swarm?.members ?? []
    body = !swarm?.active && members.length === 0 ? empty('No active Immortals run. Run /immortals <task> or open the Immortals Board.')
      : <PreviewGroup title={swarm?.title || 'Immortals Board'} count={members.length}>{members.map(m => <button key={m.name} type="button" role="menuitem" className="sections-menu__item" title={`@${m.name} · ${m.state}`} onClick={() => onPick('swarm')}><span className="sections-menu__dot" data-live={m.state === 'working' || undefined} aria-hidden="true" /><span className="sections-menu__name">@{m.name}</span><span className="sections-menu__meta">{m.state}</span></button>)}</PreviewGroup>
  } else if (section === 'subagents') {
    body = agents.length === 0 ? empty('No subagents in this task.')
      : <PreviewGroup title="Subagents" count={agents.length}>{agents.map(r => <button key={r.id} type="button" role="menuitem" className="sections-menu__item" title={r.title} onClick={() => onPick('subagents', r.id)}><span className="sections-menu__dot" data-live={agentState(r.status).priority < 2 || undefined} aria-hidden="true" /><span className="sections-menu__name">{r.title}</span><span className="sections-menu__meta">{r.age}</span></button>)}</PreviewGroup>
  } else if (section === 'docs') {
    body = !artifacts ? empty('Artifacts load when the workspace runtime supports them.') : artifacts.length === 0 ? empty('No artifacts yet.')
      : <PreviewGroup title="Artifacts" count={artifacts.length}>{artifacts.map(r => <button key={r.id} type="button" role="menuitem" className="sections-menu__item" title={r.title} onClick={() => onPick('docs')}><Icon name="file" size={13} /><span className="sections-menu__name">{r.title}</span><span className="sections-menu__meta">{compactAge(r.updatedAt)}</span></button>)}</PreviewGroup>
  } else if (section === 'review') {
    body = changes.length === 0 ? empty('No changes in this task yet.')
      : <PreviewGroup title="Changes" count={changes.length}>{changes.map(c => <button key={c.path} type="button" role="menuitem" className="sections-menu__item" title={c.path} onClick={() => onPick('review', c.path)}><Icon name="file" size={13} /><span className="sections-menu__name">{baseName(c.path)}</span><span className="sections-menu__meta"><span className="add">+{c.adds}</span> <span className="del">−{c.dels}</span></span></button>)}</PreviewGroup>
  } else {
    const shown = filterChanges(changes, needle)
    body = <>
      <label className="sections-menu__search"><Icon name="search" size={13} /><input type="search" aria-label="Filter changed files" placeholder="Search in files" value={needle} spellCheck={false} onChange={e => setNeedle(e.target.value)} /></label>
      {changes.length === 0 ? empty('No changed files. Open Files to browse the project.')
        : <PreviewGroup title="Changed files" count={shown.length} listRole="menu" listLabel="Changed files">{shown.map(c => <button key={c.path} type="button" role="menuitem" className="sections-menu__item" title={c.path} onClick={() => onPick('files', c.path)}><Icon name="file" size={13} /><span className="sections-menu__name">{baseName(c.path)}</span><span className="sections-menu__badge" data-change={c.isNew ? 'added' : 'modified'} title={c.isNew ? 'Added' : 'Modified'}>{c.isNew ? 'A' : 'M'}</span></button>)}</PreviewGroup>}
    </>
  }
  const side = props.hoverSide ?? 'left', place = side === 'left' ? { right: 'calc(100% + 4px)', left: 'auto' } : { left: 'calc(100% + 4px)', right: 'auto' }
  return <div className="sections-menu__preview" role={section === 'files' ? 'dialog' : 'menu'} aria-label={label} data-side={side} style={{ top: hoverTop, ...place, width: props.hoverWidth ?? 300, maxWidth: 'none' }}>{body}</div>
}

export function SectionsMenuPanel(props: SectionsMenuPanelProps): ReactElement {
  const { hover, agents, artifacts, swarm, showSwarm, onHover, onPick } = props
  const sections = showSwarm || swarm !== undefined ? [MENU_SECTIONS[0]!, SWARM_MENU_SECTION, ...MENU_SECTIONS.slice(1)] : MENU_SECTIONS
  const swarmCounts = swarm ? swarmMemberCounts(swarm.members) : null
  const count = (id: MenuSection): number | null => id === 'subagents' ? agents.length : id === 'swarm' && swarm?.active ? swarm.members.length : id === 'docs' && artifacts ? artifacts.length : null
  return <div className="sections-menu__list" role="menu" aria-label="Sections">
    {sections.map(s => {
      const n = count(s.id), swarmLive = s.id === 'swarm' && Boolean(swarm?.active)
      const enter = (row: HTMLElement): void => {
        const list = row.parentElement?.getBoundingClientRect(), bound = (row.closest('.chat') ?? document.documentElement).getBoundingClientRect()
        const spaceLeft = list ? list.left - bound.left - 8 : 0, spaceRight = list ? bound.right - list.right - 8 : 0
        const side: PreviewSide = spaceLeft >= 300 || spaceLeft >= spaceRight ? 'left' : 'right'
        onHover(s.preview ? s.id : null, row.offsetTop, side, Math.max(180, Math.min(300, side === 'left' ? spaceLeft : spaceRight)))
      }
      return <button key={s.id} type="button" role="menuitem" className={`sections-menu__row${hover === s.id ? ' is-hover' : ''}`} aria-haspopup={s.preview ? 'menu' : undefined} aria-expanded={s.preview ? hover === s.id : undefined} onMouseEnter={e => enter(e.currentTarget)} onFocus={e => enter(e.currentTarget)} onClick={() => onPick(s.id)}>
        <Icon name={s.icon} size={14} /><span className="sections-menu__label">{s.label}</span>
        {swarmLive && <span className="sections-menu__live" data-working={(swarmCounts?.working ?? 0) > 0 ? 'true' : undefined}>{(swarmCounts?.working ?? 0) > 0 ? `${swarmCounts!.working} working` : 'active'}</span>}
        {n !== null && n > 0 && !swarmLive && <span className="sections-menu__count">{n}</span>}
        {s.preview && <Icon name="chevron" size={10} />}
      </button>
    })}
    {hover && <SectionPreview {...props} section={hover} />}
  </div>
}

export function SectionsMenu({ snap }: { snap: Snapshot }): ReactElement {
  const navigate = useDesktopNavigation(), root = useRef<HTMLDivElement>(null), closeMenu = useCallback(() => setOpen(false), [])
  const [open, setOpen] = useState(false), [needle, setNeedle] = useState(''), [artifacts, setArtifacts] = useState<readonly ArtifactRow[] | null>(null)
  const [hover, setHover] = useState<{ section: MenuSection; top: number; side: PreviewSide; width: number } | null>(null)
  const agents = useMemo(() => activityFleetRows(snap.fleet, snap.blocks), [snap.fleet, snap.blocks])
  useOutsideDismiss(open, root, closeMenu)
  useEffect(() => {
    if (!open || snap.connection !== 'online') return
    let live = true
    void desktopCall(window.xerxes, snap.sessionKey, 'artifacts.list').then(r => { if (live) setArtifacts(artifactRowsOf(r.artifacts)) }).catch(() => { if (live) setArtifacts(null) })
    void store.refreshSwarm({ silent: true }); return () => { live = false }
  }, [open, snap.sessionKey, snap.connection])
  const pick = (section: MenuSection, path?: string): void => { setOpen(false); setHover(null); setNeedle(''); navigate(section === 'subagents' && path ? 'activity' : section, path) }
  return <div className="sections-menu" ref={root}>
    <button type="button" className="sections-menu__trigger" data-swarm-active={snap.swarm?.active ? 'true' : undefined} aria-label="Sections" title="Sections" aria-haspopup="menu" aria-expanded={open} onClick={() => { setOpen(v => !v); setHover(null) }}><Icon name="stack" size={15} /></button>
    {open && <SectionsMenuPanel hover={hover?.section ?? null} hoverTop={hover?.top ?? 0} hoverSide={hover?.side ?? 'left'} hoverWidth={hover?.width ?? 300} needle={needle} setNeedle={setNeedle} agents={agents} artifacts={artifacts} changes={snap.changes} swarm={snap.swarm ?? null} showSwarm={showsImmortalsForSession(snap)} onHover={(section, top, side, width) => setHover(section ? { section, top, side: side ?? 'left', width: width ?? 300 } : null)} onPick={pick} />}
  </div>
}
