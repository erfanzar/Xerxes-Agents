// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { firedTimerEnd } from '../../client/firedTimers.js'
import { createContext, useContext, useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactElement, type ReactNode } from 'react'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { HooksPanel } from './HooksPanel.js'
import { activeAcpConfigOptionLabel, activeAcpModeLabel, activeAcpModelKnown, activeAcpThoughtLevelLabel, extraAcpConfigOptions, groupAcpConfigSelectOptions, isAcpConfigOptionEnabled, isExternalAcpBinding, transportBadgeLabel } from './AcpRuntimePicker.js'
import { ActionDialog } from './ActionDialog.js'
import { AgentOrb } from './AgentOrb.js'
import { activityFleetRows } from './AgentRoster.js'
import { parseArgs } from './blocks.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { BrowserPanel } from './BrowserPanel.js'
import { trustAllSkills } from './catalogBulk.js'
import { completionItemsOf, type Completer } from './codeCompletion.js'
import { CodeEditor } from './CodeEditor.js'
import { CommandActivity } from './CommandActivity.js'
import { ContextInspectorDisclosure } from './ContextInspector.js'
import { Deliveries } from './Deliveries.js'
import { cronInEnglish, desktopCall, desktopError, record, records, scheduleTime, specialistsOf, text, type RpcRecord, type Specialist } from './desktopRpc.js'
import { handleDialogEscape, useDialogFocus } from './dialogFocus.js'
import { DiffPreview } from './DiffPreview.js'
import { elapsedOf } from './duration.js'
import { FileActions, renderedViewOf, requestPreview, RichFilePreview, type RichPreview } from './FilePreview.js'
import { GitPanel } from './GitPanel.js'
import { Icon, type IconName } from './Icon.js'
import { LearnedBadge, LearnedPanel } from './LearnedPanel.js'
import { Markdown } from './markdown.js'
import { MonitorsDisclosure } from './Monitors.js'
import { OutputsPanel } from './OutputsPanel.js'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'
import { PanelEmpty as Empty, PanelFeedback as Feedback, useDesktopRequest } from './panelPrimitives.js'
import { isVscodeHost } from './host.js'
import { PluginsLibrary } from './PluginsLibrary.js'
import type { Destination } from './pluginLibrary.js'
import { ArtifactsSection, SubagentsSection } from './RailSections.js'
import { railFitOf, tabKey, type RailFit, type RailPanel, type RailTab } from './railTabs.js'
import { RemoteProviders } from './RemoteProviders.js'
import { ActionMenu } from './ActionMenu.js'
import { TaskViewList, XERXES_SURFACES } from './RightPanelLauncher.js'
import { RunHistory, type RunHistoryPage } from './RunHistory.js'
import { isMacPlatform } from './runModeView.js'
import { ScrollableCombobox } from './ScrollableCombobox.js'
import { SelectField } from './SelectField.js'
import { SideQuestionPanel } from './SideQuestion.js'
import { resolveExternalAcpCatalog, showsImmortalsForSession, store, type AcpAvailableCommand, type AcpCatalogResult, type AcpConfigOption, type AcpDiscoveredSkill, type AcpRuntimeCapabilities, type AcpSessionBinding, type Snapshot } from './store.js'
import { SwarmBoard } from './SwarmBoard.js'
import { T3Icon, railT3IconOf, type T3IconName } from './T3Icons.js'
import { TerminalPanel } from './TerminalPanel.js'
import { TerminalsCard } from './TerminalsPanel.js'
import type { Block } from './types.js'
import { UnifiedRuns } from './UnifiedRuns.js'
import { UsagePanel } from './UsagePanel.js'
import { WorkspaceFileTree } from './WorkspaceFileTree.js'
import { agentStarters, CapabilityGrid, CapabilityReader, scheduleStarters, WorkspaceGlyph, WorkspaceHeading, WorkspaceMessage, WorkspaceStarters } from './WorkspaceLibrary.js'
import { WorkspaceReview } from './WorkspaceReview.js'

function pythonCompleter(sessionKey: string, path: string): Completer {
  return async (src, line, character) => {
    const res = await window.xerxes.call('lsp.complete', { session_key: sessionKey, path, text: src, line, character }) as { ok?: boolean; items?: unknown }
    return res && res.ok !== false ? completionItemsOf(res.items) : []
  }
}

export type DesktopPanel =
  | 'subagents' | 'swarm' | 'btw' | 'docs' | 'artifacts' | 'agents' | 'xerxes' | 'extensions' | 'schedules'
  | 'activity' | 'files' | 'review' | 'terminal' | 'background' | 'browser' | 'usage' | 'outputs' | 'workspace' | 'snapshots' | null
export type DesktopPageName = 'agents' | 'xerxes' | 'extensions' | 'artifacts' | 'schedules'
export const PAGE_TITLES: Readonly<Record<DesktopPageName, string>> = {
  agents: 'Agents', xerxes: 'Superagent', extensions: 'Plugins', artifacts: 'Artifacts', schedules: 'Scheduled jobs',
}
function hasPluginsLibrary(snap: Pick<Snapshot, 'storageScope'>): boolean {
  return !isVscodeHost() && !snap.storageScope?.startsWith('ssh:')
}
export function desktopPageTitle(page: DesktopPageName, snap: Pick<Snapshot, 'acpBinding' | 'storageScope'>): string {
  if (page !== 'extensions') return PAGE_TITLES[page]
  return isExternalAcpBinding(snap.acpBinding) ? 'Customize' : hasPluginsLibrary(snap) ? 'Plugins' : 'Skills & tools'
}
const PAGE_NOTES: Readonly<Record<Exclude<DesktopPageName, 'xerxes'>, string>> = {
  agents: 'Give an agent a role and reuse its instructions across conversations.',
  extensions: 'Browse the capabilities available in this workspace.',
  artifacts: 'Reports, plans and documents this task saved.',
  schedules: 'Run recurring tasks and review their results in this workspace.',
}
export type { RailPanel } from './railTabs.js'
export const RAIL_PANELS: readonly RailPanel[] = ['subagents', 'swarm', 'btw', 'docs', 'review', 'files', 'terminal', 'browser', 'background', 'outputs', 'activity', 'usage']
const RAIL_ICONS: Record<RailPanel, IconName> = { subagents: 'agents', swarm: 'tree', btw: 'chat', docs: 'stack', files: 'folder', outputs: 'file', review: 'changes', terminal: 'terminal', browser: 'cloud', background: 'hourglass', activity: 'activity', usage: 'clock' }
const RAIL_NAMES: Record<RailPanel, string> = { subagents: 'Subagents', swarm: 'Immortals', btw: 'Side question', docs: 'Artifacts', review: 'Changes', files: 'Files', outputs: 'Outputs', terminal: 'Terminal', background: 'Background', browser: 'Browser', usage: 'Usage', activity: 'Activity' }
const railIconOf = (panel: RailPanel, vibes: boolean): IconName => (vibes && panel === 'activity' ? 'listBullets' : RAIL_ICONS[panel])
export const railTabName = (panel: RailPanel): string => RAIL_NAMES[panel]
export const DesktopNavigation = createContext<(panel: DesktopPanel, filePath?: string) => void>(() => {})
export const useDesktopNavigation = () => useContext(DesktopNavigation)

function useDataStyle(names: readonly string[]): boolean {
  const read = (): boolean => typeof document !== 'undefined' && names.includes(document.documentElement.getAttribute('data-style') ?? '')
  const [active, setActive] = useState(read)
  useEffect(() => {
    if (typeof MutationObserver === 'undefined') return
    const observer = new MutationObserver(() => setActive(read()))
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-style'] })
    return () => observer.disconnect()
  }, [])
  return active
}
export function useVibesStyle(): boolean { return useDataStyle(['vibes', 'neo']) }

function moveTabKey<T extends string>(event: ReactKeyboardEvent<HTMLElement>, order: readonly T[], current: T, onPick: (next: T) => void): void {
  if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') return
  event.preventDefault()
  const cur = order.indexOf(current)
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? order.length - 1 : event.key === 'ArrowRight' ? (cur + 1) % order.length : (cur <= 0 ? order.length - 1 : cur - 1)
  onPick(order[next]!)
  event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
}

export function DesktopPage({ panel, snap }: { panel: Exclude<DesktopPageName, 'xerxes'>; snap: Snapshot }): ReactElement {
  const ext = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const pageTitle = desktopPageTitle(panel, snap)
  const pageNote = panel === 'extensions' && ext ? `Discovered skills, commands and capabilities from ${ext.name}.` : PAGE_NOTES[panel]
  return (
    <section className={'desktop-page studio-sheet' + (panel === 'extensions' ? (ext ? ' acp-customize-page' : ' catalog-page') : '')} aria-label={pageTitle} aria-describedby="workspace-page-description">
      <div className="studio-sheet-content" key={`${panel}:${snap.cwd}:${snap.sessionKey}:${ext?.agent_id ?? 'native'}`}>
        {panel === 'extensions' && ext && <p className="desktop-page__note" id="workspace-page-description">{pageNote}</p>}
        {panel === 'agents' ? <SpecialistsPanel snap={snap} /> : panel === 'artifacts' ? <ArtifactsPanel snap={snap} page /> : panel === 'schedules' ? <SchedulesPanel snap={snap} /> : <ExtensionsPanel snap={snap} />}
      </div>
    </section>
  )
}

/** The views people reach for while a thread runs. They keep a fixed place in the work sheet; the rest live under More. */
export const WORK_VIEWS: readonly { readonly panel: RailPanel; readonly label: string }[] = [
  { panel: 'review', label: 'Changes' }, { panel: 'files', label: 'Files' }, { panel: 'terminal', label: 'Terminal' },
  { panel: 'browser', label: 'Browser' }, { panel: 'subagents', label: 'Agents' }, { panel: 'activity', label: 'Activity' },
]
const isWorkView = (tab: RailTab): boolean => !tab.item && WORK_VIEWS.some(view => view.panel === tab.panel)
function workViewCount(panel: RailPanel, snap: Snapshot): string {
  if (panel === 'review') return snap.changes.length > 0 ? String(snap.changes.length) : ''
  if (panel !== 'subagents') return ''
  const rows = activityFleetRows(snap.fleet, snap.blocks)
  return rows.length > 0 ? String(rows.length) : ''
}

export function WorkViewLinks({ snap, onPick }: { snap: Snapshot; onPick: (panel: RailPanel) => void }): ReactElement {
  return <div className="work-links" role="group" aria-label="Open a view">
    {WORK_VIEWS.map(view => {
      const count = workViewCount(view.panel, snap)
      return <button key={view.panel} type="button" className="work-links__item" onClick={() => onPick(view.panel)}>{view.label}{count && <span className="work-count">{count}</span>}</button>
    })}
    <RailAddMenu onPick={onPick} hideSwarm={!showsImmortalsForSession(snap)} />
  </div>
}

export function RailAddMenu({ onPick, hideSwarm = false, defaultOpen = false, current, label = 'Views', hideWorkViews = false }: { label?: string; hideWorkViews?: boolean; current?: RailPanel; onPick: (panel: RailPanel) => void; hideSwarm?: boolean; defaultOpen?: boolean }): ReactElement {
  const [open, setOpen] = useState(defaultOpen)
  const root = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent): void => { if (e.target instanceof Node && !root.current?.contains(e.target)) setOpen(false) }
    const menu = root.current
    ;(menu?.querySelector<HTMLButtonElement>('[role="menuitem"][aria-current]') ?? menu?.querySelector<HTMLButtonElement>('[role="menuitem"]'))?.focus()
    const escape = (e: KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setOpen(false); trigger.current?.focus() } }
    document.addEventListener('mousedown', away)
    window.addEventListener('keydown', escape, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', escape, true) }
  }, [open])
  const items = XERXES_SURFACES.filter(item => !(hideSwarm && item.panel === 'swarm') && !(hideWorkViews && WORK_VIEWS.some(view => view.panel === item.panel)))
  return (
    <div className="rail-add" ref={root} onKeyDown={e => { if (open) moveMenuFocus(e, e.currentTarget) }}
      onBlur={e => { if (e.relatedTarget instanceof Node && !e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}>
      <button ref={trigger} type="button" className="rail-add__trigger" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        {label} <T3Icon name="chevronDown" size={12} />
      </button>
      {open && (
        <div className="rail-add__menu" role="menu" aria-label="Views">
          <TaskViewList items={items} {...(current === undefined ? {} : { current })} onPick={v => { setOpen(false); onPick(v); trigger.current?.focus() }} />
        </div>
      )}
    </div>
  )
}

function renderSharedPanel(panel: DesktopPanel, snap: Snapshot, activityDetails: ReactNode): ReactElement | null {
  switch (panel) {
    case 'btw': return <SideQuestionPanel snap={snap} />
    case 'terminal': return <TerminalPanel snap={snap} />
    case 'usage': return <UsagePanel snap={snap} />
    case 'outputs': return <OutputsPanel snap={snap} />
    case 'background': return <ActivityPanel snap={snap} backgroundOnly />
    case 'browser': return <BrowserPanel />
    case 'activity': return <>{activityDetails}<ActivityPanel snap={snap} /></>
    default: return null
  }
}

export function DesktopRail({ panel, snap, close, activityDetails, filesExpanded = false, fullWidth = false, toggleFilesExpanded, setExpanded, reviewTarget, onReviewPreviewChange, filesTarget, artifactTarget, tabs, activeKey, onSelectTab, onCloseTab, onRetitle }: {
  tabs?: readonly RailTab[]; activeKey?: string; onSelectTab?: (key: string) => void; onCloseTab?: (key: string) => void; onRetitle?: (key: string, title: string) => void
  filesTarget?: { readonly path: string; readonly count: number }; artifactTarget?: { readonly id: string; readonly count: number }
  panel: RailPanel; snap: Snapshot; close: () => void; activityDetails: ReactNode; filesExpanded?: boolean; toggleFilesExpanded?: () => void
  fullWidth?: boolean; setExpanded?: (value: boolean) => void; reviewTarget?: { readonly path: string; readonly count: number }; onReviewPreviewChange?: (open: boolean) => void
}): ReactElement {
  const open = useDesktopNavigation(), vibes = useVibesStyle(), wide = filesExpanded || !toggleFilesExpanded
  const openTabs: readonly RailTab[] = tabs && tabs.length ? tabs : [{ panel }], currentKey = activeKey ?? panel
  const shownTabs: readonly RailTab[] = vibes ? [...WORK_VIEWS.map(view => ({ panel: view.panel })), ...openTabs.filter(tab => !isWorkView(tab))] : openTabs
  const activeTab = shownTabs.find(tab => tabKey(tab) === currentKey), item = activeTab?.item
  const expandLabel = filesExpanded ? 'Restore conversation' : `Expand ${activeTab?.title || railTabName(panel)}`
  const strip = useRef<HTMLElement>(null), returnToTab = useRef(false), aside = useRef<HTMLElement>(null), [actionSlot, setActionSlot] = useState<HTMLElement | null>(null), [fit, setFit] = useState<RailFit>('wide')
  const closeTab = (key: string): void => { returnToTab.current = Boolean(onCloseTab && shownTabs.length > 1); if (onCloseTab) onCloseTab(key); else close() }
  useEffect(() => {
    const active = strip.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')
    if (returnToTab.current) { returnToTab.current = false; active?.focus({ preventScroll: true }) }
    active?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
  }, [currentKey, shownTabs.length])
  useEffect(() => {
    const el = aside.current
    if (!el) return
    const syncFit = (): void => { const w = el.getBoundingClientRect().width; if (w > 0) setFit(railFitOf(w)) }
    syncFit()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(syncFit); observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return (
    <aside ref={aside} data-fit={fit} className={`desktop-rail studio-sheet${panel === 'review' ? ` desktop-rail--git${wide ? ' desktop-rail--review' : ''}` : panel === 'terminal' ? ' desktop-rail--terminal' : ''}`} aria-label="Task context">
      <header>
        {fullWidth && <button type="button" className="workspace-page-nav__back" aria-label="Back to conversation" onClick={close}><span aria-hidden="true">←</span> Back to conversation</button>}
        <nav ref={strip} className="desktop-rail__tabs" data-extra={shownTabs.some(tab => !(vibes && isWorkView(tab))) || undefined} role="tablist" aria-label="Open views" onKeyDown={e => {
          const isTab = (e.target as HTMLElement | null)?.getAttribute('role') === 'tab'
          if (e.key === 'Delete' && onCloseTab && isTab && !(vibes && activeTab && isWorkView(activeTab))) { e.preventDefault(); closeTab(currentKey); return }
          if (shownTabs.length < 2 || !isTab) return
          moveTabKey(e, shownTabs.map(tabKey), currentKey, nextKey => { const p = shownTabs.find(t => tabKey(t) === nextKey); if (p) { if (onSelectTab && openTabs.some(t => tabKey(t) === nextKey)) onSelectTab(nextKey); else open(p.panel) } })
        }}>
          {shownTabs.map(tab => {
            const fixed = vibes && isWorkView(tab), count = fixed ? workViewCount(tab.panel, snap) : ''
            const key = tabKey(tab), name = tab.title || (fixed ? WORK_VIEWS.find(view => view.panel === tab.panel)!.label : railTabName(tab.panel)), selected = key === currentKey, isItemTab = Boolean(tab.item), hasLabel = selected || isItemTab || fit !== 'narrow'
            return (
              <div key={key} className="desktop-rail__tab" data-selected={selected || undefined} data-fixed={fixed ? 'true' : undefined} data-item-tab={isItemTab ? 'true' : undefined} data-has-label={hasLabel ? 'true' : undefined}>
                <button role="tab" aria-selected={selected} className="desktop-rail__tabmain" tabIndex={selected ? 0 : -1} aria-label={name} title={name} onClick={() => { if (onSelectTab && openTabs.some(t => tabKey(t) === key)) onSelectTab(key); else open(tab.panel) }} onAuxClick={e => { if (e.button === 1 && !fixed) { e.preventDefault(); if (onCloseTab) onCloseTab(key); else close() } }}>
                  {fixed ? null : vibes ? <T3Icon name={railT3IconOf(tab.panel)} size={15} /> : <Icon name={railIconOf(tab.panel, vibes)} size={14} />}<span className="desktop-rail__tablabel">{name}</span>{count && <span className="work-count">{count}</span>}
                </button>
                {!fixed && <button type="button" className="desktop-rail__tabclose" aria-label={`Close ${name}`} title={`Close ${name}`} onClick={() => closeTab(key)}>{vibes ? <T3Icon name="close" size={11} /> : <Icon name="close" size={10} />}</button>}
              </div>
            )
          })}
        </nav>
        <RailAddMenu current={panel} label={vibes ? 'More' : 'Views'} hideWorkViews={vibes} onPick={v => open(v)} hideSwarm={!showsImmortalsForSession(snap)} />
        {vibes && <span className="work-commit-slot" ref={setActionSlot} />}
        {toggleFilesExpanded && <button type="button" aria-label={expandLabel} title={expandLabel} aria-pressed={filesExpanded} onClick={toggleFilesExpanded}>{vibes ? <T3Icon name={filesExpanded ? 'minimize' : 'maximize'} size={14} /> : <Icon name={filesExpanded ? 'collapse' : 'expand'} size={15} />}</button>}
        <button type="button" aria-label="Close task context" onClick={close}>{vibes ? <T3Icon name="close" size={14} /> : <Icon name="close" size={13} />}</button>
      </header>
      <div className="studio-sheet-content" key={panel === 'browser' ? `${currentKey}:${snap.cwd}` : `${currentKey}:${snap.cwd}:${snap.sessionKey}`}>
        {renderSharedPanel(panel, snap, activityDetails)}
        {panel === 'subagents' && <SubagentsSection rows={activityFleetRows(snap.fleet, snap.blocks)} sessionKey={snap.sessionKey} online={snap.connection === 'online'} swarm={snap.swarm ?? null} onOpenSwarm={() => { store.openSwarmBoard(); open('swarm') }} onInspect={id => open('activity', id)} />}
        {panel === 'swarm' && <SwarmBoard snap={snap} />}
        {panel === 'docs' && <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(item ? { target: { id: item, count: artifactTarget?.count ?? 0 }, onTitle: (t: string) => onRetitle?.(currentKey, t), onBack: () => open('docs') } : {})} />}
        {panel === 'files' && <FilesPanel snap={snap} close={close} changes={snap.changes} onOpen={p => open('files', p)} {...(item ? { target: { path: item, count: 0 } } : filesTarget ? { target: filesTarget } : {})} />}
        {panel === 'review' && <GitPanel snap={snap} initialPath={reviewTarget?.path ?? ''} initialRequest={reviewTarget?.count ?? 0} actionSlot={actionSlot} {...(onReviewPreviewChange ? { onPreviewChange: onReviewPreviewChange } : {})} onSnapshots={() => open('snapshots')} onReviewSent={() => { setExpanded?.(false); open('activity') }} />}
      </div>
    </aside>
  )
}

export function DesktopSheet({ panel, snap, close, activityDetails, target, onBack, onSelectPanel }: {
  activityDetails?: ReactNode; panel: Exclude<DesktopPanel, null>; snap: Snapshot; close: () => void
  target?: string; onBack?: () => void; onSelectPanel?: (next: Exclude<DesktopPanel, null>, nextTarget?: string) => void
}): ReactElement {
  const ref = useRef<HTMLDivElement>(null)
  useDialogFocus(ref)
  useEffect(() => {
    const key = (e: KeyboardEvent) => handleDialogEscape(e, close, ref.current?.contains(document.activeElement) ?? false)
    document.addEventListener('keydown', key, true)
    return () => document.removeEventListener('keydown', key, true)
  }, [])
  const names: Record<Exclude<DesktopPanel, null>, string> = {
    subagents: 'Subagents', swarm: 'Immortals Board', btw: 'Side question', docs: 'Artifacts', artifacts: 'Artifacts',
    agents: 'Specialists', xerxes: 'Superagent', extensions: desktopPageTitle('extensions', snap),
    schedules: 'Scheduled jobs', activity: 'Activity', files: 'Project files', review: 'Git', terminal: 'Terminal',
    usage: 'Usage', outputs: 'Outputs', workspace: 'Workspace', snapshots: 'Snapshots', background: 'Background', browser: 'Browser',
  }
  return (
    <div className="studio-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) close() }} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape') close() }}>
      <div className={'studio-sheet' + (panel === 'workspace' ? ' workspace-sheet' : '')} ref={ref} role="dialog" aria-modal="true" aria-label={names[panel]}>
        <header><h2>{names[panel]}</h2><button type="button" aria-label="Close dialog" onClick={close}><Icon name="close" size={13} /></button></header>
        <div className="studio-sheet-content" key={`${panel}:${snap.cwd}:${snap.sessionKey}`}>
          {renderSharedPanel(panel, snap, activityDetails)}
          {panel === 'artifacts' && <ArtifactsPanel snap={snap} {...(target ? { target, onBack } : {})} />}
          {panel === 'docs' && <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(target ? { target: { id: target, count: 0 }, ...(onBack ? { onBack } : {}) } : {})} />}
          {panel === 'subagents' && <SubagentsSection rows={activityFleetRows(snap.fleet, snap.blocks)} sessionKey={snap.sessionKey} online={snap.connection === 'online'} swarm={snap.swarm ?? null} onOpenSwarm={() => { store.openSwarmBoard(); if (onSelectPanel) onSelectPanel('swarm'); else close() }} onInspect={id => { if (onSelectPanel) onSelectPanel('activity', id) }} />}
          {panel === 'swarm' && <SwarmBoard snap={snap} onPrepared={close} />}
          {panel === 'agents' && <SpecialistsPanel snap={snap} />}
          {panel === 'extensions' && <ExtensionsPanel snap={snap} />}
          {panel === 'schedules' && <SchedulesPanel snap={snap} />}
          {panel === 'snapshots' && <SnapshotsPanel snap={snap} />}
          {panel === 'review' && <GitPanel snap={snap} onReviewSent={close} />}
          {panel === 'files' && <FilesPanel snap={snap} close={close} />}
          {panel === 'workspace' && <WorkspacePanel snap={snap} />}
        </div>
      </div>
    </div>
  )
}

function ArtifactsPanel({ snap, target, onBack, page }: { snap: Snapshot; page?: boolean; target?: string; onBack?: () => void }): ReactElement {
  const request = useDesktopRequest(snap.sessionKey)
  const exportBtn = <button type="button" className="btn btn--ghost artifacts-page__export" disabled={!snap.currentId || request.busy || snap.connection !== 'online'} onClick={() => void request.run(() => store.downloadSessionTranscript(snap.sessionKey))}><Icon name="download" size={13} /> Export session transcript</button>
  return (
    <div className="studio-form artifacts-page">
      {page && <WorkspaceHeading title="Artifacts" description={PAGE_NOTES.artifacts}>{exportBtn}</WorkspaceHeading>}
      <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(target ? { target: { id: target, count: 0 }, ...(onBack ? { onBack } : {}) } : {})} />
      <Feedback {...request} />
      {!page && <div className="artifacts-page__footer">{exportBtn}</div>}
    </div>
  )
}

function ListFilter({ label, value, onChange, total, count }: { label: string; value: string; onChange: (value: string) => void; total: number; count: number }): ReactElement | null {
  const input = useRef<HTMLInputElement>(null)
  if (total <= 5 && !value) return null
  return (
    <div className="studio-filter-row">
      <input ref={input} type="search" className="studio-filter" placeholder={label} aria-label={label} value={value} onChange={e => onChange(e.target.value)} />
      {value && <span role="status">{count ? `${count} of ${total}` : 'No matches'}</span>}
      {value && !count && <button type="button" className="btn" onClick={() => { onChange(''); input.current?.focus() }}>Clear filter</button>}
    </div>
  )
}

export function SpecialistsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const request = useDesktopRequest(snap.sessionKey)
  const [rows, setRows] = useState<Specialist[]>([]), [selected, setSelected] = useState(''), [loaded, setLoaded] = useState(false)
  const [mode, setMode] = useState<'list' | 'generate' | 'edit'>('list'), [description, setDescription] = useState('')
  const [content, setContent] = useState(''), [revision, setRevision] = useState<string | null>(null), [filter, setFilter] = useState('')
  const promptRef = useRef<HTMLTextAreaElement>(null)
  const load = async () => {
    const next = specialistsOf((await request.call('agentPreset.projectList')).agents)
    if (!request.alive.current) return
    setRows(next); setSelected(id => (next.some(r => r.id === id) ? id : (next[0]?.id ?? ''))); setLoaded(true)
  }
  useEffect(() => { void request.run(load) }, [])
  const query = filter.trim().toLowerCase()
  const matches = rows.filter(r => `${r.id} ${r.description}`.toLowerCase().includes(query))
  const active = matches.find(r => r.id === selected) ?? matches[0]
  const write = () => { setSelected('new-agent'); setContent('---\nname: new-agent\ndescription: Describe when to delegate to this specialist.\n---\n' + (description.trim() || 'You are a specialist.') + '\n'); setRevision(null); setMode('edit') }
  const edit = () => request.run(async () => {
    if (!active) return
    const res = await request.call('agentPreset.projectRead', { id: active.id })
    if (typeof res.content !== 'string' || typeof res.revision !== 'string') throw new Error('Invalid specialist draft')
    if (request.alive.current) { setSelected(active.id); setContent(res.content); setRevision(res.revision); setMode('edit') }
  })
  const generate = () => request.run(async () => {
    if (!description.trim()) throw new Error('Describe the specialist first.')
    const res = await request.call('agentPreset.projectGenerate', { description })
    if (!text(res.id) || typeof res.content !== 'string') throw new Error('Invalid generated specialist')
    if (request.alive.current) { setSelected(text(res.id)); setContent(res.content); setRevision(null); setMode('edit') }
  })
  const save = () => request.run(async () => {
    await request.call('agentPreset.projectWrite', { id: revision === null ? '' : selected, content, revision })
    if (!request.alive.current) return
    setFilter(''); setDescription(''); setMode('list'); await load()
  })
  return (
    <div className="specialists" onKeyDown={e => {
      if (!e.nativeEvent.isComposing && !e.ctrlKey && !e.altKey && !e.metaKey && e.key.toLowerCase() === 'g' && mode === 'list' && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) && !request.busy) {
        e.preventDefault(); if (!rows.length) promptRef.current?.focus(); else setMode('generate')
      }
    }}>
      <WorkspaceHeading title="Project agents" description={PAGE_NOTES.agents}>
        <button className="workspace-scope" type="button" disabled={request.busy} title={snap.cwd} aria-label={'Change workspace… ' + snap.cwd} onClick={() => store.chooseWorkspace()}>
          <T3Icon name="folder" /><span>{snap.cwd.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, '~')}</span><T3Icon name="chevronDown" size={13} />
        </button>
        {mode === 'list' && rows.length > 0 && <button type="button" className="btn btn--solid studio-primary" disabled={request.busy} onClick={() => setMode('generate')}><T3Icon name="plus" />New agent</button>}
      </WorkspaceHeading>
      <Feedback {...request} />
      {mode === 'generate' || (mode === 'list' && !rows.length) ? (
        <>
          <form className="workspace-draft" onSubmit={e => { e.preventDefault(); if (!request.busy && description.trim()) void generate() }}>
            <label htmlFor="agent-description">What should this agent do?</label>
            <textarea id="agent-description" ref={promptRef} rows={3} disabled={request.busy} value={description} onChange={e => setDescription(e.target.value)} placeholder="Describe its role, when to use it and what it should deliver…" />
            <div className="workspace-draft__bar">
              <button type="button" className="workspace-link" disabled={request.busy} onClick={write}><T3Icon name="squarePen" />Write instructions</button>
              <div className="workspace-buttons">
                {rows.length > 0 && <button type="button" className="btn" disabled={request.busy} onClick={() => setMode('list')}>Cancel</button>}
                <button type="submit" className="btn btn--solid studio-primary" disabled={request.busy || !description.trim()}><T3Icon name="sparkles" />{request.busy && loaded ? 'Drafting…' : 'Draft agent'}</button>
              </div>
            </div>
          </form>
          <WorkspaceStarters items={agentStarters} busy={request.busy} onPick={item => { setDescription(item.prompt); promptRef.current?.focus() }} />
        </>
      ) : mode === 'edit' ? (
        <form className="studio-form agent-editor" onSubmit={e => { e.preventDefault(); if (!request.busy) void save() }}>
          <label>Instructions · {selected}<textarea className="studio-source" rows={18} disabled={request.busy} value={content} onChange={e => setContent(e.target.value)} /></label>
          <p className="studio-muted">The name and description are exposed to the model for delegation. Full instructions load when used.</p>
          <div className="studio-actions">
            <button type="button" className="btn" disabled={request.busy} onClick={() => setMode('list')}>Cancel</button>
            <button type="submit" className="btn btn--solid studio-primary" disabled={request.busy}>Save agent</button>
          </div>
        </form>
      ) : (
        <>
          <ListFilter label="Filter agents by name or description" value={filter} onChange={setFilter} total={rows.length} count={matches.length} />
          {active && (
            <div className="studio-split">
              <nav aria-label="Project agents">
                {matches.map(r => (
                  <button type="button" key={r.id} aria-current={r.id === active.id || undefined} className={r.id === active.id ? 'is-selected' : ''} disabled={request.busy} onClick={() => setSelected(r.id)}>
                    {r.id}{r.error ? <span className="agent-list__warn" title={r.error} aria-label="Needs fixing"><Icon name="warning" size={13} /></span> : null}
                  </button>
                ))}
              </nav>
              <section className="agent-detail">
                <div className="agent-detail__heading"><h3>{active.id}</h3></div>
                <div className="studio-label">When to delegate</div>
                <p>{active.description}</p>
                {active.error && <p role="alert">{active.error}</p>}
                <p className="studio-muted">Project agent · .xerxes/agents</p>
                <button type="button" className="btn btn--solid" disabled={request.busy || !!active.error} onClick={() => { window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: 'Ask the ' + active.id + ' agent to ' })); open(null) }}>Use in conversation <Icon name="arrow" size={12} /></button>
                <button type="button" className="btn" disabled={request.busy} onClick={() => void edit()}>Edit instructions</button>
              </section>
            </div>
          )}
        </>
      )}
    </div>
  )
}

export type AcpCustomizeTab = 'skills' | 'commands' | 'capabilities'
export interface AcpCustomizePanelProps {
  readonly snap: Snapshot; readonly binding: AcpSessionBinding; readonly initialTab?: AcpCustomizeTab
  readonly onDisconnect?: () => Promise<boolean> | boolean; readonly onInsertCommand?: (command: string) => void
  readonly onApplyLaunchOptions?: (options: { readonly additionalDirectories: readonly string[]; readonly agent: string; readonly sandbox: boolean }) => Promise<boolean> | boolean
}

function AcpSwitch({ label, checked, textLabel, disabled, onClick }: { label: string; checked: boolean; textLabel: string; disabled: boolean; onClick: () => void }): ReactElement {
  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={label} className={`acp-cap-toggle${checked ? ' is-on' : ''}`} disabled={disabled} onClick={onClick}>
      <span className="acp-cap-toggle__track" aria-hidden="true"><span className="acp-cap-toggle__thumb" /></span>
      <span className="acp-cap-toggle__text">{textLabel}</span>
    </button>
  )
}

function AcpCapRow({ label, value, title, mono, configId, configType, supported }: {
  label: string; value?: ReactNode; title?: string; mono?: boolean; configId?: string; configType?: string; supported?: boolean
}): ReactElement {
  return (
    <div className="acp-cap-row" {...(configId !== undefined ? { 'data-config-id': configId } : {})} {...(configType !== undefined ? { 'data-config-type': configType } : {})} {...(supported !== undefined ? { 'data-supported': supported ? 'true' : 'false' } : {})}>
      <span className="acp-cap-row__label" {...(title ? { title } : {})}>{label}</span>
      <span className={mono ? 'acp-cap-row__value acp-cap-row__mono' : 'acp-cap-row__value'} {...(mono && title ? { title } : {})}>
        {supported !== undefined ? <><span className="acp-cap-row__dot" aria-hidden="true" /><span>{supported ? 'Supported' : 'Not advertised'}</span></> : value}
      </span>
    </div>
  )
}

function AcpCapSection({ title, label, children }: { title: string; label?: string; children: ReactNode }): ReactElement {
  return <section className="acp-cap-section" {...(label ? { 'aria-label': label } : {})}><h3>{title}</h3><div className="acp-cap-group">{children}</div></section>
}

export function AcpCustomizePanel({ snap, binding, initialTab = 'skills', onDisconnect, onInsertCommand, onApplyLaunchOptions }: AcpCustomizePanelProps): ReactElement {
  const open = useDesktopNavigation()
  const [tab, setTab] = useState<AcpCustomizeTab>(initialTab), [needle, setNeedle] = useState(''), [catalog, setCatalog] = useState<AcpCatalogResult | null>(null)
  const [loading, setLoading] = useState(snap.connection === 'online'), [disconnecting, setDisconnecting] = useState(false)
  const [sandboxDraft, setSandboxDraft] = useState(binding.sandbox === true), [dirsDraft, setDirsDraft] = useState<string[]>([...(binding.additional_directories ?? [])])
  const [dirInput, setDirInput] = useState(''), [agentDraft, setAgentDraft] = useState(binding.agent_override ?? ''), [applyingLaunch, setApplyingLaunch] = useState(false), [launchError, setLaunchError] = useState('')
  useEffect(() => {
    if (snap.connection !== 'online') return
    let active = true; setLoading(true)
    void store.loadAcpCatalog({ silent: true }).then(r => { if (active && r) setCatalog(r) }).finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [snap.connection, snap.cwd, snap.sessionKey, binding.agent_id, binding.external_session_id])
  const eff: AcpSessionBinding = catalog?.binding && catalog.binding.agent_id === binding.agent_id ? { ...binding, ...catalog.binding } : binding
  const dirsKey = (eff.additional_directories ?? []).join('\0'), bindSandbox = eff.sandbox === true, bindAgent = eff.agent_override ?? ''
  useEffect(() => { setSandboxDraft(bindSandbox); setDirsDraft(dirsKey ? dirsKey.split('\0') : []); setAgentDraft(bindAgent); setLaunchError('') }, [eff.agent_id, eff.external_session_id, dirsKey, bindSandbox, bindAgent])
  const resolved = resolveExternalAcpCatalog(eff)
  const skills: readonly AcpDiscoveredSkill[] = catalog?.skills.length ? catalog.skills : resolved.skills
  const commands: readonly AcpAvailableCommand[] = catalog?.commands.length ? catalog.commands : resolved.commands
  const capabilities: AcpRuntimeCapabilities | undefined = catalog?.capabilities ?? eff.capabilities
  const configOptions: readonly AcpConfigOption[] = catalog?.config_options.length ? catalog.config_options : (eff.config_options ?? [])
  const discoveryStatus = loading && snap.connection === 'online' ? <div className="studio-progress" role="status"><span className="studio-spinner" />Discovering {eff.name} features…</div> : null
  const query = needle.trim().toLowerCase(), matchQuery = (...parts: Array<string | undefined>) => !query || parts.some(p => p?.toLowerCase().includes(query))
  const filteredSkills = skills.filter(s => matchQuery(s.name, s.description, s.source, s.path))
  const filteredCommands = commands.filter(c => matchQuery(c.name, c.description, c.source, c.input_hint))
  const insertInChat = (slash: string): void => {
    const clean = slash.startsWith('/') ? slash : `/${slash}`
    if (onInsertCommand) { onInsertCommand(clean); return }
    window.dispatchEvent(new CustomEvent('xerxes:insert-command', { detail: clean })); open(null)
  }
  const switchToXerxes = async (): Promise<void> => {
    if (disconnecting || snap.acpConnecting) return
    setDisconnecting(true); try { await (onDisconnect ? onDisconnect() : store.disconnectAcpAgent()) } finally { setDisconnecting(false) }
  }
  const versionText = eff.agent_version ? (eff.agent_version.startsWith('v') ? eff.agent_version : `v${eff.agent_version}`) : ''
  const activeModel = activeAcpModelKnown(eff), activeThinking = activeAcpThoughtLevelLabel(eff), activeMode = eff.modes?.length ? activeAcpModeLabel(eff) : null
  const extraConfigs = extraAcpConfigOptions(eff), extraIds = new Set(extraConfigs.map(o => o.id))
  const stdIds = new Set([(eff.model_config_id ?? 'model').trim().toLowerCase(), 'model', (eff.thought_level_config_id ?? 'thought_level').trim().toLowerCase(), 'thought_level', (eff.mode_config_id ?? 'mode').trim().toLowerCase(), 'mode'])
  const otherConfigs = configOptions.filter(o => !extraIds.has(o.id) && !stdIds.has(o.id.trim().toLowerCase()) && !['model', 'thought_level', 'mode'].includes(o.category?.trim().toLowerCase() ?? '') && o.type !== 'select' && o.type !== 'boolean')
  const controlsDisabled = snap.connection !== 'online' || snap.turnActive || Boolean(snap.acpConnecting)
  const supportsLaunch = eff.provider === 'antigravity' || capabilities?.session.additional_directories === true
  const launchDirty = sandboxDraft !== bindSandbox || agentDraft.trim() !== bindAgent || dirsDraft.join('\0') !== dirsKey, mcpServers = eff.mcp_server_names ?? []
  const addExtraDir = (): void => { const c = dirInput.trim(); if (!c) return; if (!dirsDraft.includes(c)) setDirsDraft(p => [...p, c]); setDirInput('') }
  const applyLaunch = async (): Promise<void> => {
    if (applyingLaunch || controlsDisabled) return
    setApplyingLaunch(true); setLaunchError('')
    try {
      const nextAgent = agentDraft.trim()
      const ok = onApplyLaunchOptions ? await onApplyLaunchOptions({ additionalDirectories: dirsDraft, sandbox: sandboxDraft, agent: nextAgent })
        : await store.connectAcpAgent(eff.agent_id, undefined, { ...(eff.current_mode ? { modeId: eff.current_mode } : {}), ...(eff.external_session_id ? { resumeSessionId: eff.external_session_id } : {}), additionalDirectories: dirsDraft, sandbox: sandboxDraft, agent: nextAgent })
      if (!ok) setLaunchError(`Could not reconnect ${eff.name} with the updated launch options.`)
    } catch (err) { setLaunchError(desktopError(err)) } finally { setApplyingLaunch(false) }
  }
  const acpTabs: ReadonlyArray<{ id: AcpCustomizeTab; label: string; count?: number }> = [{ id: 'skills', label: 'Skills', count: skills.length }, { id: 'commands', label: 'Commands', count: commands.length }, { id: 'capabilities', label: 'Capabilities' }]
  const renderRows = (icon: IconName, rows: Array<{ key: string; name: string; source?: string; hint?: string; desc: string; title: string; slash: string }>, emptyText: string, paneLabel: string, totalLen: number) => (
    <div className="acp-customize__pane" role="tabpanel" aria-label={paneLabel}>
      {discoveryStatus && !totalLen ? discoveryStatus : rows.length === 0 ? <Empty>{emptyText}</Empty> : (
        <div className="acp-customize__list" role="list">
          {rows.map(r => (
            <div className="acp-customize__row" role="listitem" key={r.key}>
              <span className="acp-customize__icon" aria-hidden="true"><Icon name={icon} size={14} /></span>
              <div className="acp-customize__body">
                <div className="acp-customize__row-top"><strong className="acp-customize__name">{r.name}</strong>{r.source && <span className="acp-customize__source">{r.source}</span>}{r.hint && <span className="acp-customize__hint">{r.hint}</span>}</div>
                <p className="acp-customize__desc" title={r.title}>{r.desc}</p>
              </div>
              <button type="button" className="acp-customize__use" onClick={() => insertInChat(r.slash)}>Use in chat</button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
  return (
    <div className="studio-form acp-customize" data-provider={eff.provider}>
      <header className="acp-customize__head">
        <div className="acp-customize__heading">
          <h1>Customize</h1>
          <span className="acp-customize__runtime-pill" data-provider={eff.provider}><RuntimeBrandIcon provider={eff.provider} size={14} /><span>{eff.name} {transportBadgeLabel(eff.transport)}{versionText ? ` · ${versionText}` : ''}</span></span>
        </div>
        <button type="button" className="btn acp-customize__switch" disabled={disconnecting || Boolean(snap.acpConnecting)} onClick={() => void switchToXerxes()}>{disconnecting ? 'Switching…' : 'Switch to Xerxes'}</button>
      </header>
      <div className="acp-customize__bar">
        <div className="acp-customize__tabs" role="tablist" aria-label={`${eff.name} runtime views`} onKeyDown={e => moveTabKey(e, ['skills', 'commands', 'capabilities'], tab, next => { setTab(next); setNeedle('') })}>
          {acpTabs.map(t => <button key={t.id} type="button" role="tab" aria-selected={tab === t.id} tabIndex={tab === t.id ? 0 : -1} className={`acp-customize__tab${tab === t.id ? ' is-selected' : ''}`} onClick={() => { setTab(t.id); setNeedle('') }}><span>{t.label}</span>{t.count !== undefined && <span className="acp-customize__count">{t.count}</span>}</button>)}
        </div>
        {tab !== 'capabilities' && <label className="acp-catalog__search"><Icon name="search" size={13} /><input type="search" aria-label={`Search ${eff.name} ${tab}`} placeholder="Search" spellCheck={false} value={needle} onChange={e => setNeedle(e.target.value)} /></label>}
      </div>
      {tab === 'skills' && renderRows('spark', filteredSkills.map(s => { const slash = s.slash_command?.startsWith('/') ? s.slash_command : `/${s.name}`; return { key: s.name, name: s.name, ...(s.source ? { source: s.source } : {}), desc: s.description || s.path || `Use ${slash} in chat`, title: s.path || s.description || slash, slash } }), query ? `No skills match “${needle.trim()}”.` : `No skills discovered from ${eff.name} in this workspace yet.`, `${eff.name} skills`, skills.length)}
      {tab === 'commands' && renderRows('terminal', filteredCommands.map(c => { const slash = `/${c.name}`; return { key: c.name, name: slash, source: c.source || eff.name, ...(c.input_hint ? { hint: c.input_hint } : {}), desc: c.description || `${eff.name} slash command`, title: c.description || slash, slash } }), query ? `No commands match “${needle.trim()}”.` : `No slash commands advertised by ${eff.name} yet.`, `${eff.name} commands`, commands.length)}
      {tab === 'capabilities' && (
        <div className="acp-customize__pane acp-customize__caps" role="tabpanel" aria-label={`${eff.name} capabilities`}>
          <AcpCapSection title="Runtime">
            <AcpCapRow label="Agent" value={`${eff.agent_title || eff.name}${versionText ? ` · ${versionText}` : ''}`} />
            <AcpCapRow label="Transport" value={transportBadgeLabel(eff.transport)} />
            {eff.external_session_id && <AcpCapRow label="Session" value={eff.external_session_id.slice(0, 12)} mono title={eff.external_session_id} />}
          </AcpCapSection>
          <AcpCapSection title="Models & controls">
            <AcpCapRow label="Models" value={eff.models?.length ? `${activeModel ?? eff.models[0]!.name} · ${eff.models.length} available` : `${eff.name} managed`} />
            {eff.thought_levels?.length ? <AcpCapRow label="Thinking level" value={`${activeThinking} (${eff.thought_levels.map(l => l.name).join(', ')})`} /> : null}
            {eff.modes?.length ? <AcpCapRow label="Modes" value={`${activeMode} (${eff.modes.map(m => m.name).join(', ')})`} /> : null}
            {extraConfigs.map(opt => {
              if (opt.type === 'boolean') {
                const on = isAcpConfigOptionEnabled(opt)
                return <AcpCapRow key={opt.id} label={opt.name} title={opt.description || opt.name} configId={opt.id} configType="boolean" value={<AcpSwitch label={opt.name} checked={on} textLabel={activeAcpConfigOptionLabel(opt)} disabled={controlsDisabled} onClick={() => void store.setAcpConfigOption(opt.id, !on)} />} />
              }
              const grouped = groupAcpConfigSelectOptions(opt.options), hasGroups = grouped.some(b => b.group !== null)
              return <AcpCapRow key={opt.id} label={opt.name} title={opt.description || opt.name} configId={opt.id} configType={opt.type} value={
                <select className="acp-cap-select" aria-label={opt.name} value={String(opt.current_value ?? '')} disabled={controlsDisabled} onChange={e => void store.setAcpConfigOption(opt.id, e.target.value)}>
                  {hasGroups ? grouped.map(b => b.group ? <optgroup key={b.group} label={b.group}>{b.options.map(c => <option key={c.value} value={c.value}>{c.name}</option>)}</optgroup> : b.options.map(c => <option key={c.value} value={c.value}>{c.name}</option>)) : opt.options.map(c => <option key={c.value} value={c.value}>{c.name}</option>)}
                </select>
              } />
            })}
            {otherConfigs.map(opt => <AcpCapRow key={opt.id} label={opt.name} configId={opt.id} configType={opt.type} value={String(opt.current_value) || opt.type} />)}
          </AcpCapSection>
          {supportsLaunch && (
            <AcpCapSection title="Launch options" label="Launch options">
              <AcpCapRow label="Terminal sandbox" title="Run Antigravity terminal commands inside a sandbox (--sandbox)" value={<AcpSwitch label="Terminal sandbox" checked={sandboxDraft} textLabel={sandboxDraft ? 'On' : 'Off'} disabled={controlsDisabled || applyingLaunch} onClick={() => setSandboxDraft(v => !v)} />} />
              <div className="acp-cap-row acp-cap-row--stack">
                <div className="acp-cap-row__head"><label htmlFor="acp-launch-add-dir" className="acp-cap-row__label" title="Additional workspace folders passed via --add-dir">Additional directories</label><span className="acp-cap-row__mono">--add-dir</span></div>
                {dirsDraft.length > 0 && <div className="acp-launch-dirs" role="list" aria-label="Additional directories">{dirsDraft.map(dir => <span className="acp-launch-chip" role="listitem" key={dir}><span className="acp-cap-row__mono" title={dir}>{dir}</span><button type="button" className="acp-launch-chip__rm" aria-label={`Remove ${dir}`} disabled={controlsDisabled || applyingLaunch} onClick={() => setDirsDraft(p => p.filter(d => d !== dir))}><Icon name="close" size={10} /></button></span>)}</div>}
                <form className="acp-launch-add" onSubmit={e => { e.preventDefault(); addExtraDir() }}>
                  <input id="acp-launch-add-dir" type="text" className="acp-launch-input" aria-label="Add additional directory" placeholder="/path/to/extra-directory" spellCheck={false} value={dirInput} disabled={controlsDisabled || applyingLaunch} onChange={e => setDirInput(e.target.value)} />
                  <button type="submit" className="acp-customize__use" disabled={controlsDisabled || applyingLaunch || !dirInput.trim()}>Add</button>
                </form>
              </div>
              {eff.provider === 'antigravity' && (
                <div className="acp-cap-row">
                  <label htmlFor="acp-launch-agent" className="acp-cap-row__label" title="Optional Antigravity agent profile passed via --agent">Agent override</label>
                  <span className="acp-cap-row__value"><input id="acp-launch-agent" type="text" className="acp-launch-input acp-launch-input--compact" aria-label="Agent override" placeholder="Default (--agent)" spellCheck={false} value={agentDraft} disabled={controlsDisabled || applyingLaunch} onChange={e => setAgentDraft(e.target.value)} /></span>
                </div>
              )}
              <div className="acp-launch-footer">
                <span className="acp-cap-hint">Changes restart the {eff.name} process and resume this session.</span>
                <button type="button" className="btn btn--solid acp-customize__switch" disabled={controlsDisabled || applyingLaunch || !launchDirty} onClick={() => void applyLaunch()}>{applyingLaunch ? 'Reconnecting…' : 'Apply & reconnect'}</button>
              </div>
              {launchError && <p className="studio-error" role="alert">{launchError}</p>}
            </AcpCapSection>
          )}
          <AcpCapSection title="Prompt capabilities">{([['Images', capabilities?.prompt.image], ['Embedded context', capabilities?.prompt.embedded_context], ['Audio', capabilities?.prompt.audio]] as const).map(([l, s]) => <AcpCapRow key={l} label={l} supported={s === true} />)}</AcpCapSection>
          <AcpCapSection title="Session capabilities">{([['Resume', capabilities?.session.resume], ['Load', capabilities?.session.load], ['List', capabilities?.session.list], ['Fork', capabilities?.session.fork], ['Close', capabilities?.session.close], ['Additional directories', capabilities?.session.additional_directories]] as const).map(([l, s]) => <AcpCapRow key={l} label={l} supported={s === true} />)}</AcpCapSection>
          <AcpCapSection title="MCP & authentication">
            <AcpCapRow label="MCP over HTTP" supported={capabilities?.mcp.http === true} />
            <AcpCapRow label="MCP over SSE" supported={capabilities?.mcp.sse === true} />
            <AcpCapRow label="MCP servers" value={mcpServers.length > 0 ? `${mcpServers.length} passed through (${mcpServers.join(', ')})` : 'None configured in Xerxes'} />
            {capabilities?.auth_methods?.length ? <AcpCapRow label="Auth methods" value={capabilities.auth_methods.map(m => m.name).join(', ')} /> : null}
            {eff.provider === 'antigravity' && <p className="acp-cap-hint">Manage Antigravity plugins and external MCP servers with <code>agy plugin</code> or <code>agy mcp</code>.</p>}
          </AcpCapSection>
        </div>
      )}
    </div>
  )
}

function ExtensionsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const ext = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  return ext ? <AcpCustomizePanel snap={snap} binding={ext} /> : <NativeExtensionsPanel snap={snap} />
}

export function PluginSetup({ path, setPath, busy, offline, browse, create, install }: {
  path: string; setPath(value: string): void; busy: boolean; offline: boolean; browse?(): void; create(): void; install(): void
}) {
  const disabled = busy || offline || !path.trim()
  return (
    <div className="plugin-setup">
      <form onSubmit={e => { e.preventDefault(); if (!disabled) install() }}>
        <WorkspaceGlyph icon="folderOpen" />
        <div><h3>Install from disk</h3><p>Choose a plugin module you trust.</p></div>
        <div className="plugin-path">
          <input aria-label="Module path" value={path} spellCheck={false} autoComplete="off" placeholder="/path/to/plugin.ts" onChange={e => setPath(e.target.value)} />
          {browse && <button type="button" className="btn" disabled={busy} onClick={browse}>Browse…</button>}
        </div>
        <button type="submit" className="btn btn--solid studio-primary" disabled={disabled}>Install plugin</button>
      </form>
      <section>
        <WorkspaceGlyph icon="sparkles" />
        <div><h3>Create a plugin</h3><p>Describe a tool or command and build a plugin bundle with Xerxes.</p></div>
        <button type="button" className="btn" disabled={offline} onClick={create}>Open Creator mode <T3Icon name="arrowRight" /></button>
      </section>
    </div>
  )
}

function NativeExtensionsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const request = useDesktopRequest(snap.sessionKey)
  const library = hasPluginsLibrary(snap)
  const [catalog, setCatalog] = useState<RpcRecord | null>(null), [tab, setTab] = useState<'skills' | 'tools' | 'plugins' | 'hooks' | 'learned' | 'library'>(snap.learningOpen ? 'learned' : library ? 'library' : 'skills')
  const [detail, setDetail] = useState(''), [needle, setNeedle] = useState(''), [selectedRecord, setSelectedRecord] = useState<RpcRecord | null>(null), [path, setPath] = useState('')
  const [plugins, setPlugins] = useState<RpcRecord[] | null>(null), [inspected, setInspected] = useState(''), [confirmUninstall, setConfirmUninstall] = useState('')
  const [trustReview, setTrustReview] = useState<readonly string[] | null>(null), [trustSummary, setTrustSummary] = useState('')
  const [secretDrafts, setSecretDrafts] = useState<Record<string, { secret: string; value: string }>>({})
  const catalogSearch = useRef<HTMLInputElement>(null)
  useEffect(() => { if (snap.learningOpen) { setSelectedRecord(null); setTab('learned') } }, [snap.learningOpenRevision])
  useEffect(() => {
    if (snap.connection === 'online') void request.run(async () => { const r = await request.call('capabilities.list'); if (request.alive.current) setCatalog(r) })
  }, [snap.connection])
  const loadPlugins = async () => { const r = await request.call('slash', { command: '/plugins list', quiet: true }); if (request.alive.current) setPlugins(records(r.inventory)) }
  useEffect(() => { if (tab === 'plugins') void request.run(loadPlugins) }, [tab])
  let list: RpcRecord[] = [], catalogError = ''
  try { list = catalog && tab !== 'plugins' && tab !== 'learned' && tab !== 'hooks' ? records(catalog[tab === 'library' ? 'skills' : tab] ?? []) : [] } catch (f) { catalogError = desktopError(f) }
  const filter = needle.trim().toLowerCase()
  const matches = filter ? list.filter(r => [text(r.name), text(r.description), text(r.source)].join(' ').toLowerCase().includes(filter)) : list
  const available = plugins ?? []
  const visiblePlugins = filter ? available.filter(p => [text(p.name), text(p.description)].join(' ').toLowerCase().includes(filter)) : available
  const skillCount = (() => { try { return catalog ? records(catalog.skills).length : null } catch { return null } })()
  const navigate = (target: Destination | 'library') => {
    if (target === 'mcp' || target === 'google') { store.openSettings('mcp'); return }
    if (target === 'creator') { open(null); store.startCreatorMode(); return }
    setTab(target); setInspected(''); setConfirmUninstall(''); setSecretDrafts({}); setDetail(''); setSelectedRecord(null); setNeedle(''); setTrustReview(null); setTrustSummary('')
    if (target === 'learned') store.openLearning()
  }
  const reader = selectedRecord && <CapabilityReader row={selectedRecord} sessionKey={snap.sessionKey} onClose={() => setSelectedRecord(null)} {...(tab !== 'tools' ? { onUse: () => { window.dispatchEvent(new CustomEvent('xerxes:insert-command', { detail: '/skill ' + text(selectedRecord.name) })); open(null) } } : {})} />
  return <>
    {library && <PluginsLibrary snap={snap} skills={list} onNavigate={navigate} onSkill={setSelectedRecord} onSkillsChanged={() => void request.run(async () => { const r = await request.call('capabilities.list'); if (request.alive.current) setCatalog(r) })} hidden={tab !== 'library'} />}
    {tab !== 'library' && (
    <div className={'studio-form catalog-form' + (tab === 'plugins' || tab === 'learned' || tab === 'hooks' ? ' catalog-form--plugins' : '')}>
      <WorkspaceHeading title="Skills & tools" description={PAGE_NOTES.extensions}>
        {library && <button type="button" className="btn" onClick={() => navigate('library')}><T3Icon name="arrowLeft" />Back to Plugins</button>}
        {tab !== 'learned' && <button type="button" className="btn" onClick={() => navigate('mcp')}><T3Icon name="server" />Manage MCP servers</button>}
      </WorkspaceHeading>
      {catalogError && <p className="studio-error" role="alert">This runtime returned a {tab} catalog this app build does not understand. {catalogError}</p>}
      <div className="studio-tabs catalog-tabs" role="group" aria-label="Catalog views">
        {([['skills', 'Skills'], ['tools', 'Tools'], ['plugins', 'Plugins'], ['hooks', 'Hooks'], ['learned', 'Learned']] as const).map(([name, label]) => (
          <button type="button" className={name === tab ? 'is-selected' : ''} key={name} aria-pressed={name === tab} onClick={() => navigate(name)}>
            {label}{name === 'skills' && skillCount !== null && <span className="catalog-count"> {skillCount}</span>}{name === 'learned' && <LearnedBadge snap={snap} />}
          </button>
        ))}
      </div>
      {tab !== 'learned' && tab !== 'plugins' && tab !== 'hooks' && <Feedback {...request} />}
      {tab === 'learned' ? <LearnedPanel snap={snap} /> : tab === 'hooks' ? <HooksPanel snap={snap} /> : tab === 'plugins' ? (
        <>
          <PluginSetup path={path} setPath={setPath} busy={request.busy} offline={snap.connection !== 'online'}
            {...(!snap.storageScope?.startsWith('ssh:') && typeof window !== 'undefined' && window.xerxes?.pickFiles ? {
              browse: () => void request.run(async () => {
                const files = await window.xerxes.pickFiles?.()
                if (!request.alive.current || !files?.length) return
                if (files.length > 1) throw new Error('Choose one plugin module at a time.')
                setPath(files[0]!)
              }),
            } : {})}
            create={() => { open(null); store.startCreatorMode() }}
            install={() => void request.run(async () => {
              setDetail(''); const r = await request.call('slash', { command: '/plugins install ' + pluginArgument(path), quiet: true })
              if (!request.alive.current) return
              setDetail(text(r.output) || 'Plugin installed.'); await loadPlugins()
            })} />
          <div className="plugin-inventory">
            <div className="history-summary">
              <h3>Installed plugins{plugins && <span className="catalog-count">{plugins.length}</span>}</h3>
              <button type="button" className="btn btn--ghost" disabled={request.busy} aria-label="Refresh plugins" title="Refresh plugins" onClick={() => void request.run(loadPlugins)}><T3Icon name="refresh" /></button>
            </div>
            <Feedback {...request} />
            {detail && <div role="status" className="plugin-notice"><Markdown text={detail} /></div>}
            {plugins && !plugins.length && !request.busy && !request.error && <WorkspaceMessage icon="layers" title="No plugins installed">Install a module or create a plugin above. You can review its tools and permissions here.</WorkspaceMessage>}
            <ListFilter label="Filter plugins" value={needle} onChange={setNeedle} count={visiblePlugins.length} total={available.length} />
            {visiblePlugins.map(plugin => {
              const name = text(plugin.name), expanded = inspected === name, secrets = pluginSecretNames(plugin)
              const status = text(plugin.loadError) ? 'Failed to load' : plugin.trusted === false ? 'Untrusted' : plugin.enabled === false ? 'Disabled' : plugin.stale === true ? 'Reload available' : 'Registered'
              const update = (op: 'enable' | 'disable' | 'reload' | 'uninstall') => void request.run(async () => {
                setDetail(''); const r = await request.call('slash', { command: '/plugins ' + op + ' ' + pluginArgument(name), quiet: true })
                if (!request.alive.current) return
                setDetail(text(r.output))
                if (op === 'uninstall') { setConfirmUninstall(''); setInspected(''); setSecretDrafts({}) }
                await loadPlugins()
              })
              return (
                <article className="plugin-entry" key={name}>
                  <div className="history-row">
                    <WorkspaceGlyph icon="layers" />
                    <div className="history-row__body">
                      <div className="history-row__title">{name}</div>
                      <div className="history-row__meta"><span>{status}</span>{text(plugin.description)}</div>
                    </div>
                    <button type="button" className="btn" aria-expanded={expanded} onClick={() => { setInspected(expanded ? '' : name); setSecretDrafts({}) }}>{expanded ? 'Hide details' : 'Inspect'}</button>
                  </div>
                  {expanded && (
                    <div className="plugin-details">
                      <Markdown text={pluginDetail(plugin)} />
                      {typeof plugin.enabled === 'boolean' && (
                        <div className="workspace-buttons">
                          <button type="button" className="btn" disabled={request.busy} onClick={() => update(plugin.enabled ? 'disable' : 'enable')}>{plugin.enabled ? 'Disable' : 'Enable'}</button>
                          <button type="button" className="btn" disabled={request.busy} onClick={() => update('reload')}>Reload</button>
                          <button type="button" className="btn btn--danger" disabled={request.busy} onClick={() => setConfirmUninstall(name)}>Uninstall…</button>
                        </div>
                      )}
                      {confirmUninstall === name && (
                        <ActionDialog title={'Uninstall ' + name + '?'} destructive confirmLabel="Uninstall plugin" busy={request.busy} busyLabel="Uninstalling…" error={request.error} onCancel={() => setConfirmUninstall('')} onConfirm={() => update('uninstall')}>
                          <p>Xerxes will remove the plugin from its registry. The module file will stay on disk.</p>
                        </ActionDialog>
                      )}
                      {secrets.length > 0 && (
                        <form className="plugin-secret" onSubmit={e => {
                          e.preventDefault()
                          const draft = secretDrafts[name] ?? { secret: secrets[0]!, value: '' }
                          if (!draft.value) return
                          void request.run(async () => {
                            const r = await request.call('plugins.secret.set', { plugin: name, name: draft.secret, value: draft.value })
                            if (request.alive.current) {
                              setSecretDrafts(d => ({ ...d, [name]: { secret: draft.secret, value: '' } }))
                              setDetail(r.ok === true ? `Stored secret ${draft.secret} for ${name}.` : text(r.error) || 'The secret was not stored.')
                            }
                          })
                        }}>
                          <SelectField ariaLabel={`Secret of ${name}`} listLabel={`Secret of ${name}`} value={secretDrafts[name]?.secret ?? secrets[0] ?? ''} options={secrets.map(s => ({ value: s, label: s }))} onChange={secret => setSecretDrafts(d => ({ ...d, [name]: { secret, value: d[name]?.value ?? '' } }))} />
                          <input type="password" autoComplete="off" aria-label="Secret value" placeholder="Value (never shown again)" value={secretDrafts[name]?.value ?? ''} onChange={e => { const value = e.target.value; setSecretDrafts(d => ({ ...d, [name]: { secret: d[name]?.secret ?? secrets[0]!, value } })) }} />
                          <button type="submit" className="btn btn--solid" disabled={request.busy || !secretDrafts[name]?.value}>Set secret</button>
                        </form>
                      )}
                    </div>
                  )}
                </article>
              )
            })}
          </div>
        </>
      ) : (
        <>
          <div className="catalog-actions" role="group" aria-label={tab === 'skills' ? 'Skill actions' : 'Tool search'}>
            <div className="catalog-query">
              <T3Icon name="search" size={16} />
              <input ref={catalogSearch} type="search" className="catalog-search" aria-label="Search skills and tools" placeholder={'Search ' + tab + '…'} value={needle} onChange={e => setNeedle(e.target.value)} />
              {filter && <span role="status">{matches.length} of {list.length}</span>}
            </div>
            {tab === 'skills' && list.length > 0 && <button type="button" className="btn" disabled={request.busy} title="Review trusting all discovered skills after their security scans" onClick={() => setTrustReview(list.map(r => text(r.name)).filter(Boolean))}>{filter ? `Trust all ${list.length} skills…` : 'Trust all…'}</button>}
          </div>
          {trustReview && (
            <ActionDialog title={`Trust ${trustReview.length} skills?`} confirmLabel="Trust reviewed skills" busyLabel="Scanning and trusting…" busy={request.busy} onCancel={() => setTrustReview(null)} onConfirm={() => {
              const names = trustReview
              void request.run(async () => {
                const res = await trustAllSkills(names, async n => request.call('slash', { command: '/skills trust ' + pluginArgument(n), quiet: true }))
                if (request.alive.current) { setTrustSummary(`Trusted ${res.trusted.length} of ${names.length} skills.${res.failed.length ? ' Failed: ' + res.failed.map(r => `${r.name} (${r.error})`).join('; ') : ''}`); setTrustReview(null) }
              })
            }}>
              <p>Each skill’s current contents must pass its security scan. Skills discovered after this review are not included.</p>
              <details><summary>Skills included ({trustReview.length})</summary><pre className="studio-source">{trustReview.join('\n')}</pre></details>
            </ActionDialog>
          )}
          {trustSummary && <p className="studio-muted" role="status">{trustSummary}</p>}
          {catalog && !list.length && <Empty>No {tab} are available in this session.</Empty>}
          {matches.length > 0 && <CapabilityGrid key={tab} rows={matches} tools={tab === 'tools'} onPick={setSelectedRecord} />}
          {list.length > 0 && !matches.length && <Empty><span role="status">No matching {tab}.</span><button type="button" className="btn btn--ghost" onClick={() => { setNeedle(''); catalogSearch.current?.focus() }}>Clear search</button></Empty>}
        </>
      )}
    </div>
    )}
    {reader}
  </>
}

export function scheduleOptions(current: string) {
  const presets = ['0 8 * * 1-5', '0 2 * * *', '0 * * * *', ...scheduleStarters.map(i => i.schedule)]
  if (!presets.includes(current)) presets.unshift(current)
  return [...new Set(presets)].map(value => ({ value, label: cronInEnglish(value) || 'Custom expression' }))
}

function SchedulesPanel({ snap }: { snap: Snapshot }): ReactElement {
  const taskRef = useRef<HTMLTextAreaElement>(null), historyVersion = useRef(0), request = useDesktopRequest(snap.sessionKey)
  const [showTiming, setShowTiming] = useState(false), [allRuns, setAllRuns] = useState(false), [runNotice, setRunNotice] = useState(''), [deliverySchedule, setDeliverySchedule] = useState<string | null>(null)
  const [jobs, setJobs] = useState<RpcRecord[]>([]), [loaded, setLoaded] = useState(false), [creating, setCreating] = useState(false)
  const [prompt, setPrompt] = useState(''), [schedule, setSchedule] = useState('0 8 * * 1-5'), [timezone, setTimezone] = useState(Intl.DateTimeFormat().resolvedOptions().timeZone), [preview, setPreview] = useState('')
  const [history, setHistory] = useState<RunHistoryPage | null>(null), [runResult, setRunResult] = useState<RpcRecord | null>(null), [editing, setEditing] = useState<RpcRecord | null>(null)
  const [pendingRemoval, setPendingRemoval] = useState<string | null>(null), [filter, setFilter] = useState('')
  const load = async () => { const next = records((await request.call('schedule.list')).jobs); if (request.alive.current) { setJobs(next); setLoaded(true) } }
  useEffect(() => { void request.run(load) }, [])
  const query = filter.trim().toLowerCase()
  const matches = jobs.filter(j => [j.name, j.prompt, j.schedule, j.timezone, cronInEnglish(text(j.schedule)), j.paused ? 'paused' : 'active', j.execution_state].map(text).join(' ').toLowerCase().includes(query))
  const timing = { schedule, timezone }, editingTask = creating || (loaded && !jobs.length), viewingHistory = !!(history || allRuns || deliverySchedule)
  const resetDraft = () => { setEditing(null); setShowTiming(false); setPrompt(''); setSchedule('0 8 * * 1-5'); setTimezone(Intl.DateTimeFormat().resolvedOptions().timeZone); setPreview('') }
  const loadHistory = (job: RpcRecord, append = false) => request.run(async () => {
    const version = historyVersion.current, last = append ? history?.runs.at(-1) : undefined
    const res = await request.call('run.list', { scope: 'workspace', kind: 'schedule', source_id: job.id, ...(last ? { before_started_at: last.startedAt, before_id: last.id } : {}) })
    if (request.alive.current && version === historyVersion.current) {
      setHistory({ job, runs: [...(append ? history?.runs ?? [] : []), ...records(res.runs)], hasMore: res.has_more === true })
      if (!append) setRunResult(null)
    }
  })
  return (
    <div className="studio-form workspace-schedules">
      {!viewingHistory && (
        <WorkspaceHeading title={editing && creating ? 'Edit schedule' : 'Schedules'} description={PAGE_NOTES.schedules}>
          {!creating && <>
            <button type="button" className="workspace-refresh" aria-label="Refresh schedules" title="Refresh schedules" disabled={request.busy} onClick={() => void request.run(load)}><T3Icon name="refresh" /></button>
            <button type="button" className="btn" onClick={() => setAllRuns(true)}><T3Icon name="timer" />Run history</button>
            {jobs.length > 0 && <button type="button" className="btn btn--solid studio-primary" onClick={() => { resetDraft(); setCreating(true) }}><T3Icon name="plus" />New schedule</button>}
          </>}
        </WorkspaceHeading>
      )}
      <Feedback {...request} />
      {!viewingHistory && runNotice && <p role="status">{runNotice}</p>}
      {deliverySchedule ? <Deliveries key={snap.sessionKey + deliverySchedule} snap={snap} scheduleId={deliverySchedule} close={() => setDeliverySchedule(null)} />
        : allRuns ? <UnifiedRuns key={snap.sessionKey} snap={snap} close={() => setAllRuns(false)} />
        : history ? <RunHistory page={history} result={runResult} busy={request.busy} onClose={() => { historyVersion.current++; setHistory(null); setRunResult(null) }} onCollapse={() => setRunResult(null)} onMore={() => void loadHistory(history.job, true)} onInspect={run => void request.run(async () => { const v = historyVersion.current, r = await request.call('run.inspect', { scope: 'workspace', run_id: run.id }); if (request.alive.current && v === historyVersion.current) setRunResult(record(r.run)) })} />
        : editingTask ? (
          <>
            <form className="workspace-draft" onSubmit={e => {
              e.preventDefault(); if (request.busy || !prompt.trim()) return
              void request.run(async () => {
                if (!preview) { const r = await request.call('schedule.preview', timing); if (request.alive.current) setPreview(text(r.next_run_at)); return }
                await request.call(editing ? 'schedule.update' : 'schedule.create', editing ? { ...timing, prompt, paused: editing.paused, schedule_id: editing.id, revision: editing.revision } : { ...timing, prompt, paused: false, deliver: 'workspace', target: 'independent' })
                if (request.alive.current) { setCreating(false); resetDraft(); setFilter(''); await load() }
              })
            }}>
              <label htmlFor="schedule-task">What should run on a schedule?</label>
              <textarea id="schedule-task" ref={taskRef} disabled={request.busy} rows={3} value={prompt} onChange={e => { setPrompt(e.target.value); setPreview('') }} placeholder="Describe a recurring task, like checking last night’s test results…" />
              <div className="workspace-draft__bar">
                <div className="workspace-buttons">
                  <T3Icon name="alarmClock" />
                  <SelectField id="schedule-preset-select" listLabel="Schedule presets" ariaLabel="Schedule" disabled={request.busy} value={schedule} options={scheduleOptions(schedule)} onChange={n => { setSchedule(n); setPreview('') }} />
                  <button type="button" className="workspace-link" aria-expanded={showTiming} aria-controls="schedule-timing" title="Edit time zone and cron expression" onClick={() => setShowTiming(v => !v)}>{timezone || 'Time zone'}<T3Icon name="sliders" size={14} /></button>
                </div>
                <div className="workspace-buttons">
                  {creating && <button type="button" className="btn" disabled={request.busy} onClick={() => { setCreating(false); resetDraft() }}>Cancel</button>}
                  <button type="submit" disabled={request.busy || !prompt.trim() || !timezone.trim() || !schedule.trim()} className="btn btn--solid studio-primary">{preview ? (editing ? 'Save schedule' : 'Create schedule') : 'Preview schedule'}<T3Icon name="arrowRight" /></button>
                </div>
              </div>
              <div id="schedule-timing" hidden={!showTiming}>
                <label>Cron expression<input disabled={request.busy} value={schedule} spellCheck={false} onChange={e => { setSchedule(e.target.value); setPreview('') }} placeholder="0 8 * * 1-5" /></label>
                <label>Time zone<input disabled={request.busy} spellCheck={false} value={timezone} onChange={e => { setTimezone(e.target.value); setPreview('') }} placeholder="Europe/Amsterdam" /></label>
              </div>
              {preview && <p className="workspace-preview" role="status">Next run at {scheduleTime(preview, timezone)}. Results stay in this workspace.</p>}
            </form>
            {!editing && <WorkspaceStarters items={scheduleStarters} busy={request.busy} caption={item => cronInEnglish(item.schedule)} onPick={item => { setPrompt(item.prompt); setSchedule(item.schedule); setPreview(''); taskRef.current?.focus() }} />}
          </>
        ) : (
          <>
            <ListFilter label="Filter schedules by task, time or status" value={filter} onChange={setFilter} count={matches.length} total={jobs.length} />
            {matches.map(job => (
              <div className="studio-item schedule-row" key={text(job.id)} {...(job.paused ? { 'data-paused': 'true' } : {})}>
                <div>
                  <strong title={text(job.name) || text(job.prompt)}>{text(job.name) || text(job.prompt)}</strong>
                  {text(job.name) && text(job.prompt) ? <p className="schedule-row__prompt" title={text(job.prompt)}>{text(job.prompt)}</p> : null}
                  <p>{[cronInEnglish(text(job.schedule)), text(job.timezone), job.paused ? 'Paused' : text(job.execution_state)].filter(Boolean).join(' · ')}</p>
                  <small title={text(job.schedule)}>{job.paused ? 'Paused. It will not run until you resume it.' : text(job.next_run_at) ? `Next: ${scheduleTime(text(job.next_run_at), text(job.timezone))}` : 'Next run not scheduled yet'}</small>
                </div>
                <div className="studio-actions">
                  <button type="button" disabled={request.busy || job.execution_state === 'running'} onClick={() => {
                    setAllRuns(true); setRunNotice('')
                    void request.run(async () => {
                      try { await request.call('schedule.run', { schedule_id: job.id }) }
                      catch (err) { if (desktopError(err) !== `job ${text(job.id)} cancelled by operator`) throw err; if (request.alive.current) setRunNotice('Scheduled run cancelled.') }
                      await load()
                    })
                  }}>Run now</button>
                  {text(job.schedule) && <button type="button" disabled={request.busy} onClick={() => { setEditing(job); setShowTiming(true); setPrompt(text(job.prompt)); setSchedule(text(job.schedule)); setTimezone(text(job.timezone)); setPreview(''); setCreating(true) }}>Edit</button>}
                  <button type="button" disabled={request.busy} onClick={() => void request.run(async () => { await request.call(job.paused ? 'schedule.resume' : 'schedule.pause', { schedule_id: job.id }); await load() })}>{job.paused ? 'Resume' : 'Pause'}</button>
                  <ActionMenu label="More" name={`Actions for ${text(job.name) || text(job.prompt)}`} disabled={request.busy} items={[
                    { id: 'history', label: 'History', onSelect: () => void loadHistory(job) },
                    { id: 'deliveries', label: 'Deliveries', onSelect: () => setDeliverySchedule(text(job.id)) },
                    { id: 'remove', label: 'Remove', danger: true, onSelect: () => setPendingRemoval(text(job.id)) },
                  ]} />
                  {pendingRemoval === text(job.id) && (
                    <div className="schedule-confirmation" role="group" aria-label="Confirm schedule removal">
                      <p>Remove this schedule? Running work and retained history are kept.</p>
                      <button type="button" className="btn" disabled={request.busy} onClick={() => setPendingRemoval(null)}>Keep schedule</button>
                      <button type="button" className="btn btn--danger" disabled={request.busy} onClick={() => void request.run(async () => { await request.call('schedule.remove', { schedule_id: job.id, revision: job.revision }); if (request.alive.current) setPendingRemoval(null); await load() })}>Confirm removal</button>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </>
        )}
    </div>
  )
}

const finishedActivityStates = new Set(['completed', 'succeeded', 'failed', 'interrupted', 'cancelled', 'canceled', 'stopped', 'expired', 'archived'])
const RECENT_ACTIVITY = 3
const activityTone = (s: string): string => ['failed', 'error'].includes(s) ? 'failed' : ['running', 'working', 'watching', 'cancelling'].includes(s) ? 'working' : ['waiting', 'waiting_for_input', 'blocked'].includes(s) ? 'waiting' : 'done'

export function BackgroundActivity({ rows, renderRow }: { rows: readonly RpcRecord[]; renderRow: (row: RpcRecord) => ReactElement }): ReactElement {
  const current = rows.filter(r => !finishedActivityStates.has(text(r.state)))
  const finished = rows.filter(r => finishedActivityStates.has(text(r.state)))
  const failures = finished.filter(r => r.state === 'failed').length
  return (
    <>
      {current.length > 0 && <details className="activity-group-fold" open><summary><Icon name="chevron" size={12} />Running <span>{current.length}</span></summary><div className="activity-group-fold__rows" role="region" aria-label="Running background tasks">{current.map(renderRow)}</div></details>}
      {finished.length > 0 && <details className="activity-group-fold" open={finished.length <= RECENT_ACTIVITY}><summary><Icon name="chevron" size={12} />Finished <span>{finished.length}{failures ? ` · ${failures} failed` : ''}</span></summary><div className="activity-group-fold__rows" role="region" aria-label="Finished background tasks" tabIndex={0}>{finished.map(renderRow)}</div></details>}
    </>
  )
}

export function extractAcpBackgroundRowsFromBlocks(blocks: readonly Block[], existingRows: readonly RpcRecord[], turnActive: boolean, turnStartedAt?: number | null): RpcRecord[] {
  if (existingRows.some(r => text(r.source) === 'antigravity' || text(r.id).startsWith('agy-task:'))) return []
  const strArg = (a: Record<string, unknown>, ...keys: string[]): string => { for (const k of keys) if (typeof a[k] === 'string' && a[k].trim()) return a[k].trim(); return '' }
  const numArg = (a: Record<string, unknown>, ...keys: string[]): number | null => { for (const k of keys) if (typeof a[k] === 'number' && Number.isFinite(a[k])) return a[k]; return null }
  const byId = new Map<string, RpcRecord>()
  for (const block of blocks) {
    if (block.kind !== 'tools') continue
    for (const item of block.items) {
      const tail = (item.name || item.verb || '').split(/[.:/]/).pop()?.toLowerCase().trim() ?? ''
      const args = parseArgs(item.input)
      if (tail === 'manage_task') {
        const taskId = strArg(args, 'TaskId', 'task_id')
        if (strArg(args, 'Action', 'action').toLowerCase() === 'kill' && taskId) { const hit = byId.get(`agy-task:${taskId}`); if (hit) byId.set(`agy-task:${taskId}`, { ...hit, state: 'cancelled' }) }
        continue
      }
      const taskMatch = /background task with task id:\s*([^\s"'<>]+)/i.exec(item.output)
      const rawTaskId = taskMatch?.[1]?.replace(/[.,;:]+$/, '') || item.id
      if (/^(schedule|manage_schedule|cron|timer)$/.test(tail)) {
        const cronExpr = strArg(args, 'CronExpression', 'cron_expression')
        const durSec = numArg(args, 'DurationSeconds', 'duration_seconds') ?? (() => { const m = /\bin\s+(\d+)s\b/i.exec(item.arg); return m ? Number(m[1]) : null })()
        const title = strArg(args, 'Prompt', 'prompt') || item.arg.replace(/^in\s+\d+s\s*·\s*/i, '').trim() || 'Scheduled timer'
        const isLive = item.state === 'working' || (turnActive && Boolean(cronExpr || durSec !== null))
        byId.set(`agy-task:${rawTaskId}`, {
          id: `agy-task:${rawTaskId}`, rawTaskId, kind: 'schedule', source: 'antigravity', synthetic: true, title,
          label: cronExpr || (durSec !== null ? `in ${elapsedOf(durSec)}` : 'Schedule'),
          detail: cronExpr ? `Antigravity cron · ${cronExpr}` : durSec !== null ? `Antigravity timer · ${elapsedOf(durSec)}` : 'Antigravity schedule',
          state: item.state === 'failed' ? 'failed' : isLive ? 'scheduled' : 'completed',
          startedAt: turnStartedAt ?? null, endedAt: isLive ? null : Date.now(), nextRunAt: null,
          ...(durSec !== null ? { durationSeconds: durSec } : {}), ...(cronExpr ? { cronExpression: cronExpr } : {}), scope: 'session',
        })
      } else if (/^(run_?command|bash|exec_?command)$/.test(tail)) {
        const isDaemon = args.IsDaemon === true || args.is_daemon === true
        if (!taskMatch && !isDaemon) continue
        const cmd = strArg(args, 'CommandLine', 'command') || item.arg || rawTaskId
        byId.set(`agy-task:${rawTaskId}`, {
          id: `agy-task:${rawTaskId}`, rawTaskId, kind: 'shell', source: 'antigravity', synthetic: true, title: cmd,
          label: strArg(args, 'toolSummary') || cmd.slice(0, 120), detail: isDaemon ? 'Antigravity daemon' : 'Antigravity background command',
          state: item.state === 'failed' ? 'failed' : turnActive ? 'running' : 'completed',
          startedAt: turnStartedAt ?? null, endedAt: turnActive ? null : Date.now(), exitCode: null, scope: 'session',
        })
      }
    }
  }
  return [...byId.values()]
}

export const AGY_SCHEDULE_READ_ONLY_NOTICE = 'Antigravity manages this background task directly. Ask Antigravity in chat to stop it.'

export function ScheduleActivity({ row, online, busy, onCancel, readOnlyNotice }: {
  readonly row: RpcRecord; readonly online: boolean; readonly busy: boolean; readonly onCancel?: () => void; readonly readOnlyNotice?: string
}): ReactElement {
  const [open, setOpen] = useState(false), [now, setNow] = useState(() => Date.now())
  const state = text(row.state) || 'scheduled', live = state === 'scheduled' || state === 'running'
  const nextRunIso = text(row.nextRunAt), nextRunMs = nextRunIso ? Date.parse(nextRunIso) : NaN
  const timezone = text(row.timezone) || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
  useEffect(() => {
    if (!live || !Number.isFinite(nextRunMs)) return
    const tick = setInterval(() => { if (!pageIsInactive()) setNow(Date.now()) }, 1000)
    return () => clearInterval(tick)
  }, [live, nextRunMs])
  const rem = Number.isFinite(nextRunMs) ? Math.max(0, Math.ceil((nextRunMs - now) / 1000)) : null
  const badge = text(row.cronExpression) || (live && rem !== null ? (rem > 0 ? `in ${elapsedOf(rem)}` : 'firing…') : text(row.label) || (typeof row.durationSeconds === 'number' ? `in ${elapsedOf(row.durationSeconds)}` : state))
  const sourceLabel = text(row.source) === 'antigravity' ? 'Antigravity' : text(row.scope) === 'workspace' ? 'Workspace' : 'Session'
  return (
    <details className="command-activity schedule-activity" data-state={activityTone(state)} open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary title={`${text(row.title)}\n${text(row.detail)}`}><Icon name="chevron" size={12} /><span className="command-activity__preview">{text(row.title) || 'Scheduled task'}</span><span className="command-activity__state">{live ? badge : state}</span></summary>
      {open && (
        <div className="command-activity__body">
          <div className="command-activity__command" tabIndex={0}>{text(row.title)}</div>
          <div className="command-activity__foot">
            <span>{sourceLabel}{text(row.detail) ? ` · ${text(row.detail)}` : ''}{nextRunIso && Number.isFinite(nextRunMs) ? ` · next ${scheduleTime(nextRunIso, timezone)}` : ''}</span>
            {live && onCancel && <button type="button" disabled={!online || busy} onClick={onCancel}>Cancel</button>}
            {live && !onCancel && readOnlyNotice && <span className="studio-muted" role="note">{readOnlyNotice}</span>}
          </div>
        </div>
      )}
    </details>
  )
}

export function ActivityPanel({ snap, backgroundOnly = false }: { snap: Snapshot; backgroundOnly?: boolean }): ReactElement {
  const request = useDesktopRequest(snap.sessionKey)
  const [rows, setRows] = useState<RpcRecord[]>([]), [loaded, setLoaded] = useState(false), [terminals, setTerminals] = useState(false)
  useEffect(() => {
    let active = true, timer: ReturnType<typeof setTimeout> | undefined, lastJson = '[]'
    const load = async (silent = false) => {
      if (timer) clearTimeout(timer)
      let hasRunning = false
      const fetchRows = async () => {
        const now = Date.now()
        const next = records((await request.call('background.activity')).rows).map(row => { const endedAt = firedTimerEnd(row, now); return endedAt === undefined ? row : { ...row, state: 'completed', endedAt } })
        hasRunning = next.some(r => r.state === 'running' || r.state === 'watching' || r.state === 'scheduled')
        const nextJson = JSON.stringify(next)
        if (active && (nextJson !== lastJson || !silent)) { lastJson = nextJson; setRows(next); setLoaded(true) }
      }
      if (silent && pageIsInactive()) { /* skipped while inactive */ }
      else if (silent) await fetchRows().catch(() => {})
      else await request.run(fetchRows)
      if (active) { if (timer) clearTimeout(timer); timer = setTimeout(() => void load(true), hasRunning || snap.turnActive ? 3000 : 15_000) }
    }
    const unsub = window.xerxes.onEvent(({ type, payload }) => { if (type === 'background_changed' && (!payload.session_id || payload.session_id === snap.currentId)) void load() })
    const unsubPause = subscribePerfPaused(() => { if (!pageIsInactive()) void load(true) })
    void load()
    return () => { unsub(); unsubPause(); active = false; if (timer) clearTimeout(timer) }
  }, [snap.sessionKey, snap.currentId, snap.turnActive])
  const isAgy = snap.acpBinding?.provider === 'antigravity' || snap.savedAcpBinding?.provider === 'antigravity'
  const fallbackAgy = isAgy ? extractAcpBackgroundRowsFromBlocks(snap.blocks, rows, snap.turnActive, snap.turnStartedAt) : []
  const displayRows = fallbackAgy.length > 0 ? [...fallbackAgy, ...rows] : rows
  const renderRow = (row: RpcRecord): ReactElement => {
    if (row.kind === 'shell') return <CommandActivity key={text(row.id)} row={row} sessionKey={snap.sessionKey} online={snap.connection === 'online'} />
    if (row.kind === 'schedule') {
      const agyManaged = isAgy || row.synthetic === true || text(row.source) === 'antigravity' || text(row.id).startsWith('agy-task:')
      const live = row.state === 'scheduled' || row.state === 'running'
      return (
        <ScheduleActivity key={text(row.id)} row={row} online={snap.connection === 'online'} busy={request.busy}
          {...(live && !agyManaged ? { onCancel: () => { if (!agyManaged) void request.run(async () => { await request.call('schedule.cancel', { schedule_id: row.id }) }) } } : {})}
          {...(live && agyManaged ? { readOnlyNotice: AGY_SCHEDULE_READ_ONLY_NOTICE } : {})} />
      )
    }
    const tone = activityTone(text(row.state))
    return (
      <div className="railrow railrow--static" data-state={tone} key={text(row.id)} title={[text(row.title), text(row.kind), text(row.detail)].filter(Boolean).join(' · ')}>
        {tone === 'waiting' ? <AgentOrb state="needs" size={14} /> : <span className="railrow__dot" aria-hidden="true" />}<span className="railrow__name">{text(row.title)}</span><span className="railrow__meta">{text(row.state) || text(row.kind)}</span>
        {row.kind === 'watcher' && row.state === 'watching' && <button type="button" disabled={request.busy} onClick={() => void request.run(async () => { await request.call('monitor.stop', { monitor_id: row.id }) })}>Stop watcher</button>}
      </div>
    )
  }
  if (backgroundOnly) return (
    <div className="studio-form activity-panel background-panel">
      <Feedback {...request} />
      {displayRows.length > 0 ? <section className="railcard activity-tasks" aria-label="Background tasks"><BackgroundActivity rows={displayRows} renderRow={renderRow} /></section>
        : loaded && <div className="activity-idle" role="status"><T3Icon name="timer" size={20} /><strong>No background work</strong><p>Shells, timers and watchers the agent starts in the background appear here with their live output.</p></div>}
    </div>
  )
  const fmt = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
  return (
    <div className="studio-form activity-panel">
      <Feedback {...request} />
      {displayRows.length > 0 && <section className="railcard activity-tasks" aria-label="Background tasks"><BackgroundActivity rows={displayRows} renderRow={renderRow} /></section>}
      {loaded && !displayRows.length && !snap.fleet.length && !snap.changes.length && !snap.factory?.run && (
        <div className="activity-idle" role="status"><T3Icon name="activity" size={20} /><strong>{snap.turnActive ? 'Working on your request' : 'No active work'}</strong><p>{snap.turnActive ? 'Tools and background jobs appear here as they start.' : 'Agents and background jobs appear here when they run.'}</p></div>
      )}
      <details className="railcard rail-drawer">
        <summary><T3Icon name="chevronRight" size={13} /><span>Terminals, monitors and diagnostics</span></summary>
        <div className="rail-drawer__body">
          <div className="rail-drawer__actions">
            <button type="button" className="activity-terminal" onClick={() => store.setTab('log')}><T3Icon name="fileText" size={14} /><span>Event log</span></button>
            <button type="button" className="activity-terminal" disabled={!snap.currentId} onClick={() => void store.exportSessionTranscript(snap.sessionKey)}><T3Icon name="download" size={14} /><span>Export session log</span></button>
            <button type="button" className="activity-terminal" onClick={() => { store.loadTerminals(); setTerminals(v => !v) }}><T3Icon name="terminalSquare" size={14} /><span>Open terminals</span></button>
          </div>
          {terminals && <TerminalsCard snap={snap} />}
          <details className="activity-context">
            <summary>Conversation usage</summary>
            <div className="studio-item">
              <div><strong>Context</strong><p>{snap.contextMax ? `${fmt.format(snap.contextTokens ?? 0)} of ${fmt.format(snap.contextMax)} tokens` : 'Usage unavailable'}</p></div>
              <button type="button" disabled={snap.turnActive || !snap.contextTokens} onClick={() => void store.submit('/compact')}>Summarize</button>
            </div>
            <button type="button" className="context-breakdown-toggle" aria-expanded={snap.contextMenuOpen} onClick={() => store.toggleContextMenu()}>Estimated token breakdown</button>
            {snap.contextMenuOpen && (snap.contextBreakdownLoading ? <p role="status">Estimating token usage…</p> : snap.contextBreakdown ? (
              <dl className="context-breakdown"><dt>System prompt</dt><dd>{snap.contextBreakdown.systemPromptTokens.toLocaleString()}</dd><dt>Tools</dt><dd>{snap.contextBreakdown.toolsTokens.toLocaleString()}</dd><dt>Messages</dt><dd>{snap.contextBreakdown.messagesTokens.toLocaleString()}</dd></dl>
            ) : <p role="status">Token breakdown unavailable.</p>)}
          </details>
          <ContextInspectorDisclosure snap={snap} />
          <MonitorsDisclosure snap={snap} />
          {snap.skillSuggestions.length > 0 && (
            <details className="activity-context"><summary>Skills this task used · {snap.skillSuggestions.length}</summary>
              <div className="rail__skills">
                {snap.skillSuggestions.slice(-3).reverse().map(s => (
                  <div className="skillcard" key={s.skillName}>
                    <div className="skillcard__head"><span>{s.skillName}</span>{s.version && <span>v{s.version}</span>}</div>
                    {s.description && <div className="skillcard__desc">{s.description}</div>}
                    <div className="skillcard__meta">{s.toolCount} tool call{s.toolCount === 1 ? '' : 's'}{s.uniqueTools.length ? ` · ${s.uniqueTools.join(', ')}` : ''}</div>
                  </div>
                ))}
              </div>
            </details>
          )}
          {snap.creatorTrace.length > 0 && (
            <details className="activity-context"><summary>Template forge · legacy</summary>
              <div className="rail__creator">
                {snap.creatorTrace.slice(-4).reverse().map((t, i) => (
                  <div className="creatorrow" key={`${t.at}:${t.action}:${i}`}>
                    <span className="creatorrow__state" data-state={t.status}><Icon name={t.status === 'ok' ? 'check' : 'warning'} size={12} /></span>
                    <span className="creatorrow__body"><span>{t.action} · {t.name || 'forge'}{t.version ? `@${t.version}` : ''}</span>{t.detail && <span>{t.detail}</span>}</span>
                  </div>
                ))}
              </div>
            </details>
          )}
        </div>
      </details>
    </div>
  )
}

export const rendersAsDocument = (path: string): boolean => /\.(md|mdx|markdown)$/i.test(path)
export function frontMatter(source: string): { fields: Array<[string, string]>; body: string } {
  const m = /^---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/.exec(source)
  if (!m) return { fields: [], body: source }
  const fields: Array<[string, string]> = []
  for (const line of m[1]!.split(/\r?\n/)) {
    const f = /^([A-Za-z0-9_.-]+):\s?(.*)$/.exec(line)
    if (f) fields.push([f[1]!, f[2]!.trim()])
    else if (fields.length && line.trim()) fields[fields.length - 1]![1] = `${fields[fields.length - 1]![1]} ${line.trim()}`.trim()
  }
  return { fields, body: source.slice(m[0].length) }
}
export function workspaceFilePath(path: string, cwd: string): string {
  const root = cwd.replace(/\/+$/, ''), rel = root && path.startsWith(root + '/') ? path.slice(root.length + 1) : path
  return rel.startsWith('/') || rel.startsWith('./') ? rel : './' + rel
}
export interface OpenFile { readonly path: string; readonly content: string; readonly version: string | null; readonly truncated: boolean }
const unsavedFiles = new Map<string, { readonly file: OpenFile; readonly draft: string }>()
const unsavedKey = (cwd: string, path: string): string => `${cwd}\u0000${path}`
export function keepUnsavedFile(cwd: string, file: OpenFile, draft: string): void {
  const k = unsavedKey(cwd, file.path); unsavedFiles.delete(k); if (draft !== file.content) unsavedFiles.set(k, { file, draft })
}
export function unsavedFile(cwd: string, path: string): { readonly file: OpenFile; readonly draft: string } | undefined { return unsavedFiles.get(unsavedKey(cwd, path)) }
function lastUnsavedPath(cwd: string): string { let p = ''; for (const [k, { file }] of unsavedFiles) if (k === unsavedKey(cwd, file.path)) p = file.path; return p }

export function FilesPanel(props: {
  snap: Pick<Snapshot, 'cwd' | 'sessionKey'> & Partial<Pick<Snapshot, 'storageScope'>>; close: () => void
  target?: { readonly path: string; readonly count: number }; changes?: Snapshot['changes']; onOpen?: (path: string) => void
}): ReactElement {
  const workspace = (props.snap.storageScope ?? '') + props.snap.cwd
  return <WorkspaceFiles key={workspace} {...props} workspace={workspace} />
}

function WorkspaceFiles({ snap, close, target, changes = [], onOpen, workspace }: Parameters<typeof FilesPanel>[0] & { workspace: string }): ReactElement {
  const [menuOpen, setMenuOpen] = useState(false), moreRef = useRef<HTMLSpanElement>(null), [actionError, setActionError] = useState('')
  const [pendingSwitchPath, setPendingSwitchPath] = useState<string | null>(null), [changedOpen, setChangedOpen] = useState(false), [treeToggled, setTreeToggled] = useState(false)
  const changedMap = new Map(changes.map(c => [workspaceFilePath(c.path, snap.cwd).replace(/^\.\//, ''), c.isNew ? 'A' as const : 'M' as const]))
  const [selected, setSelectedPath] = useState(() => target?.path ? workspaceFilePath(target.path, snap.cwd) : lastUnsavedPath(workspace))
  const [sourceOf, setSourceOf] = useState(''), [sheetOf, setSheetOf] = useState({ path: '', index: 0 }), [rich, setRich] = useState<RichPreview | null>(null)
  const [file, setFile] = useState<OpenFile | null>(() => unsavedFile(workspace, selected)?.file ?? null)
  const [draft, setDraft] = useState(() => unsavedFile(workspace, selected)?.draft ?? '')
  const [previewError, setPreviewError] = useState(''), [reload, setReload] = useState(0), [formatting, setFormatting] = useState(false)
  const [save, setSave] = useState<{ state: 'idle' | 'saving' | 'saved' } | { state: 'error'; message: string; conflict: boolean }>({ state: 'idle' })
  const [needle, setNeedle] = useState(''), [debouncedNeedle, setDebouncedNeedle] = useState('')
  const selection = useRef({ path: selected, sessionKey: snap.sessionKey, cwd: snap.cwd })
  if (selection.current.path !== selected || selection.current.sessionKey !== snap.sessionKey || selection.current.cwd !== snap.cwd) selection.current = { path: selected, sessionKey: snap.sessionKey, cwd: snap.cwd }
  useEffect(() => () => { selection.current = { ...selection.current } }, [])
  useEffect(() => {
    if (!menuOpen || typeof document === 'undefined' || typeof window === 'undefined') return
    moreRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus()
    const onOutside = (e: MouseEvent): void => { if (e.target instanceof Node && !moreRef.current?.contains(e.target)) setMenuOpen(false) }
    const onEscape = (e: KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setMenuOpen(false); moreRef.current?.querySelector('button')?.focus() } }
    document.addEventListener('mousedown', onOutside)
    window.addEventListener('keydown', onEscape, true)
    return () => { document.removeEventListener('mousedown', onOutside); window.removeEventListener('keydown', onEscape, true) }
  }, [menuOpen])
  const dirty = file !== null && draft !== file.content, view = renderedViewOf(selected), serverRendered = view !== undefined && view !== 'markdown'
  const source = Boolean(selected) && (sourceOf === selected || (serverRendered && unsavedFile(workspace, selected) !== undefined))
  const serverSource = source && serverRendered, sheet = sheetOf.path === selected ? sheetOf.index : 0
  const commitSelected = (path: string): void => { if (file) keepUnsavedFile(workspace, file, file.content); setPendingSwitchPath(null); setSelectedPath(path) }
  const setSelected = (path: string): void => { if (path === selected) return; if (dirty) { setPendingSwitchPath(path); return } commitSelected(path) }
  const pick = (path: string): void => { setTreeToggled(false); if (path && onOpen && path !== selected) onOpen(path); else setSelected(path) }
  useEffect(() => { if (target?.path) setSelected(workspaceFilePath(target.path, snap.cwd)) }, [target?.count])
  useEffect(() => { setSave({ state: 'idle' }); setActionError(''); setPendingSwitchPath(null); setMenuOpen(false) }, [selected])
  useEffect(() => { if (file) keepUnsavedFile(workspace, file, draft) }, [file, draft, workspace])
  useEffect(() => {
    let current = true; setPreviewError('')
    const kept = selected ? unsavedFile(workspace, selected) : undefined
    if (kept) { setRich(null); setFile(kept.file); setDraft(kept.draft); return }
    setRich(prev => prev?.kind === 'sheet' && prev.path === selected ? prev : null); setFile(null)
    if (selected) void requestPreview(window.xerxes, snap.sessionKey, selected, { source: serverSource, sheet })
      .then(reply => { if (!current) return; setRich(reply.rich ?? null); if (reply.file) { setFile(reply.file); setDraft(reply.file.content) } })
      .catch(err => { if (current) { setRich(null); setPreviewError(desktopError(err)) } })
    return () => { current = false }
  }, [selected, snap.sessionKey, snap.cwd, reload, serverSource, sheet])
  useEffect(() => {
    const trimmed = needle.trim()
    if (!trimmed) { setDebouncedNeedle(''); return }
    const t = setTimeout(() => setDebouncedNeedle(trimmed), 160)
    return () => clearTimeout(t)
  }, [needle])
  const editable = file !== null && !file.truncated && file.version !== null
  const readOnlyReason = file === null || rich ? '' : file.truncated ? 'Only the first 128 KB is shown, so this file is read-only here.' : file.version === null ? 'Update the workspace runtime to edit files here.' : ''
  const saveFile = async (): Promise<void> => {
    if (!file || !editable || !dirty || save.state === 'saving') return
    const content = draft, savingSelection = selection.current
    setSave({ state: 'saving' })
    try {
      const res = await desktopCall(window.xerxes, snap.sessionKey, 'workspace.fileWrite', { path: file.path, content, base_version: file.version })
      if (selection.current !== savingSelection) return
      if (res.ok === true && typeof res.version === 'string') { setFile({ ...file, content, version: res.version }); setSave({ state: 'saved' }) }
      else setSave({ state: 'error', message: text(res.error) || 'The file could not be saved.', conflict: res.conflict === true })
    } catch (err) { if (selection.current !== savingSelection) return; setSave({ state: 'error', message: desktopError(err), conflict: false }) }
  }
  const formatFile = async (): Promise<void> => {
    if (!file || !editable || formatting || !/\.pyi?$/.test(selected)) return
    const fmtSel = selection.current, src = draft
    setFormatting(true)
    try {
      const res = await desktopCall(window.xerxes, snap.sessionKey, 'code.format', { path: file.path, text: src })
      if (selection.current !== fmtSel) return
      if (typeof res.text === 'string' && res.text !== src) setDraft(cur => cur === src ? (res.text as string) : cur)
    } catch (err) { if (selection.current === fmtSel) setSave({ state: 'error', message: desktopError(err), conflict: false }) } finally { setFormatting(false) }
  }
  const isDocument = rendersAsDocument(selected), selectedName = selected.split('/').at(-1) || selected, isRemote = Boolean(snap.storageScope?.startsWith('ssh:'))
  const selectedDir = selected.replace(/^\.\//, '').split('/').slice(0, -1).join('/')
  return (
    <div className={'file-browser' + (selected ? ' file-browser--preview' : '') + (treeToggled ? ' file-browser--tree' : '')}>
      <div className="file-browser__navigation">
        {selected && treeToggled && <button type="button" className="btn btn--ghost file-browser__back" onClick={() => setTreeToggled(false)}><T3Icon name="arrowLeft" size={13} /><span>Back to {selectedName}</span></button>}
        <div className="file-browser__location" title={snap.cwd}><T3Icon name="folder" size={15} /><strong>{snap.cwd.split('/').filter(Boolean).at(-1) || 'Workspace'}</strong></div>
        <label className="file-browser__search">
          <T3Icon name="search" size={14} />
          <input type="search" aria-label="Filter workspace files by path" value={needle} onChange={e => setNeedle(e.target.value)} placeholder="Find a file…" />
          {needle && <button type="button" className="file-browser__search-clear" aria-label="Clear file filter" title="Clear filter" onClick={() => setNeedle('')}><T3Icon name="close" size={12} /></button>}
        </label>
        <div className="file-browser__entries">
          {!debouncedNeedle && changes.length > 0 && (
            <div className="file-browser__changed" role="group" aria-label="Changed files">
              <button type="button" className="file-browser__changed-head" aria-expanded={changedOpen} onClick={() => setChangedOpen(v => !v)}><T3Icon name="chevronDown" size={11} /><span>Changed files</span><span className="file-browser__changed-count">{changes.length}</span></button>
              {changedOpen && changes.map(c => {
                const p = workspaceFilePath(c.path, snap.cwd), n = c.path.split('/').filter(Boolean).at(-1) ?? c.path
                return <button type="button" key={c.path} className="file-browser__entry file-browser__changed-row" data-change={c.isNew ? 'added' : 'modified'} aria-current={selected === p ? 'true' : undefined} title={c.path} onClick={() => pick(p)}><T3Icon name="fileText" size={13} /><span>{n}</span><span className="file-browser__badge" aria-label={c.isNew ? 'Added' : 'Modified'}>{c.isNew ? 'A' : 'M'}</span></button>
              })}
            </div>
          )}
          <div hidden={Boolean(debouncedNeedle)}><WorkspaceFileTree key={snap.cwd + snap.sessionKey} sessionKey={snap.sessionKey} selected={selected} select={pick} changed={changedMap} /></div>
          {debouncedNeedle && <WorkspaceFileTree key={snap.cwd + snap.sessionKey + ':search'} path={debouncedNeedle.startsWith('./') ? debouncedNeedle : './' + debouncedNeedle} sessionKey={snap.sessionKey} selected={selected} select={pick} />}
        </div>
      </div>
      {selected && (
        <div className="file-browser__document">
          <div className="file-browser__selection file-browser__pathbar">
            <button type="button" className="file-browser__treebtn" aria-label="Toggle file tree" title="Show or hide the file tree" aria-pressed={treeToggled} onClick={() => setTreeToggled(v => !v)}><T3Icon name="panelLeft" size={14} /></button>
            <p title={selected}><span className="file-browser__dir">{selectedDir ? selectedDir + '/' : ''}</span><strong>{selectedName}</strong>{dirty && <span className="file-browser__dirty" title="Unsaved changes"> ●</span>}</p>
            {dirty && <><button type="button" className="file-browser__save" disabled={save.state === 'saving'} title={isMacPlatform() ? 'Save (⌘S)' : 'Save (Ctrl+S)'} onClick={() => void saveFile()}>{save.state === 'saving' ? 'Saving…' : 'Save'}</button><button type="button" title="Review and discard your changes" disabled={save.state === 'saving'} onClick={() => setPendingSwitchPath(selected)}>Revert</button></>}
            {!dirty && save.state === 'saved' && <span className="file-browser__saved" role="status">Saved</span>}
            {editable && /\.pyi?$/.test(selected) && !rich && <button type="button" className="file-browser__format" disabled={formatting} title="Format with Ruff (⇧⌥F)" onClick={() => void formatFile()}>{formatting ? 'Formatting…' : 'Format'}</button>}
            {view && <button type="button" className="file-browser__mode" aria-pressed={source} disabled={dirty && serverRendered} onClick={() => setSourceOf(source ? '' : selected)}>{source ? 'Preview' : 'Source'}</button>}
            <span className="file-browser__more" ref={moreRef}>
              <button type="button" aria-label="File actions" title="File actions" aria-haspopup="menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(v => !v)}><T3Icon name="dots" size={14} /></button>
              {menuOpen && (
                <span className="file-browser__menu" role="menu" aria-label="File actions" onKeyDown={e => moveMenuFocus(e, e.currentTarget)}>
                  <FileActions path={selected} cwd={snap.cwd} remote={isRemote} onError={setActionError} onAction={() => setMenuOpen(false)} />
                  <button type="button" role="menuitem" onClick={() => { setMenuOpen(false); window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: '@' + JSON.stringify(selected.replace(/^@/, '')) })); if (!dirty) close() }}>Add to message</button>
                </span>
              )}
            </span>
            <button type="button" className="file-browser__close" aria-label="Close file" title="Close file" onClick={() => setSelected('')}><T3Icon name="close" size={14} /></button>
          </div>
          {dirty && pendingSwitchPath !== null && (
            <div className="file-browser__notice" role="alertdialog" aria-label="Unsaved file changes">
              <span>Discard your unsaved changes to {file?.path ?? selected}?</span>
              <button type="button" className="btn btn--ghost" onClick={() => setPendingSwitchPath(null)}>Keep editing</button>
              <button type="button" className="btn btn--danger" disabled={save.state === 'saving'} onClick={() => {
                if (pendingSwitchPath !== selected) return commitSelected(pendingSwitchPath)
                if (file) { keepUnsavedFile(workspace, file, file.content); setDraft(file.content) }
                if (save.state === 'error' && save.conflict) setReload(v => v + 1)
                setSave({ state: 'idle' }); setPendingSwitchPath(null)
              }}>Discard</button>
            </div>
          )}
          {actionError && <div className="file-browser__notice" role="alert"><span>{actionError}</span><button type="button" className="btn btn--ghost" aria-label="Dismiss error" onClick={() => setActionError('')}>Dismiss</button></div>}
          {save.state === 'error' && pendingSwitchPath === null && <div className="file-browser__notice" role="alert"><span>{save.message}</span>{save.conflict && <button type="button" onClick={() => setPendingSwitchPath(selected)}>Reload file</button>}</div>}
          {readOnlyReason && <p className="file-browser__notice file-browser__notice--quiet">{readOnlyReason}</p>}
          <section key={`${selected}:${source}:${reload}`} className="file-browser__preview" aria-label="File">
            {previewError ? <div className="file-browser__notice" role="alert"><span>{previewError}</span>
              <button type="button" className="btn" onClick={() => setReload(value => value + 1)}>Retry preview</button>
            </div> : <Feedback busy={!file && !rich} error="" />}
            {rich ? <RichFilePreview preview={rich} localRoot={isRemote ? '' : snap.cwd} requestedSheet={sheet} chooseSheet={index => setSheetOf({ path: selected, index })} actions={<FileActions path={selected} cwd={snap.cwd} remote={isRemote} />} />
              : file && (isDocument && !source ? <FileDocument source={draft} path={selected} />
                : <CodeEditor path={selected} value={draft} readOnly={!editable} onChange={v => { setDraft(v); if (save.state !== 'saving') setSave({ state: 'idle' }) }} onSave={() => void saveFile()} {...(/\.pyi?$/.test(selected) ? { complete: pythonCompleter(snap.sessionKey, selected), onFormat: () => void formatFile() } : {})} />)}
          </section>
        </div>
      )}
    </div>
  )
}

export function htmlToMarkdown(markdown: string): string {
  const attr = (tag: string, name: string): string => new RegExp(`\\b${name}\\s*=\\s*("([^"]*)"|'([^']*)')`, 'i').exec(tag)?.slice(2).find(v => v !== undefined) ?? ''
  const entity = (s: string): string => s.replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  return markdown.split(/(^\s*(?:```|~~~)[^\n]*\n[\s\S]*?^\s*(?:```|~~~)\s*$)/m).map((part, i) => i % 2 ? part : entity(part
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<img\b[^>]*>/gi, t => { const src = attr(t, 'src'); return src ? `![${attr(t, 'alt') || src.split('/').pop() || 'image'}](${src})` : '' })
    .replace(/<a\b[^>]*>([\s\S]*?)<\/a>/gi, (t, inner: string) => { const href = attr(t, 'href'); return href && !/\]\(/.test(inner) ? `[${inner.replace(/<[^>]+>/g, '').trim() || href}](${href})` : inner })
    .replace(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi, (_, lvl: string, inner: string) => `\n${'#'.repeat(Number(lvl))} ${inner.replace(/<[^>]+>/g, '').trim()}\n`)
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/?(p|div|center|picture|source|table|tr|td|th|tbody|thead|details|summary|span|sup|sub|b|i|strong|em)\b[^>]*>/gi, m => /^<\/?(p|div|center|table|tr|details)\b/i.test(m) ? '\n' : '')
    .replace(/\n{3,}/g, '\n\n'))).join('')
}

export function documentImages(markdown: string, documentPath: string): string {
  const dir = documentPath.replace(/^\.\//, '').split('/').slice(0, -1).join('/')
  const resolve = (src: string): string => {
    if (/^(?:[a-z]+:|\/|#)/i.test(src)) return src
    const out: string[] = []
    for (const part of (dir ? dir + '/' : '').concat(src.replace(/^\.\//, '')).split('/')) { if (part === '..') out.pop(); else if (part && part !== '.') out.push(part) }
    return out.join('/')
  }
  return markdown.split(/(^\s*(?:```|~~~)[^\n]*\n[\s\S]*?^\s*(?:```|~~~)\s*$)/m).map((part, i) => i % 2 ? part : part
    .replace(/\[!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)\]\(([^)\s]+)\)/g, (_, alt: string, _img: string, href: string) => `[${alt || 'badge'}](${href})`)
    .replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (_, alt: string, src: string) => /^https?:/i.test(src) ? `[${alt || 'image'}](${src})` : `![${alt}](${resolve(src)})`)).join('')
}

function FileDocument({ source, path = '' }: { source: string; path?: string }): ReactElement {
  const { fields, body: raw } = frontMatter(source)
  return (
    <article className="file-document" tabIndex={0} aria-label="Rendered document">
      {fields.length > 0 && <dl className="file-document__meta">{fields.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
      <Markdown text={documentImages(htmlToMarkdown(raw), path)} className="md--document" />
    </article>
  )
}

const WORKSPACE_ADD_SSH_EVENT = 'xerxes:workspace-add-ssh'
let pendingOpenWorkspaceSsh = false
export function requestWorkspaceSshForm(): void {
  pendingOpenWorkspaceSsh = true
  if (typeof window !== 'undefined' && typeof CustomEvent === 'function') window.dispatchEvent(new CustomEvent(WORKSPACE_ADD_SSH_EVENT))
}
const consumeWorkspaceSshForm = (): boolean => { if (!pendingOpenWorkspaceSsh) return false; pendingOpenWorkspaceSsh = false; return true }
const localMachineTitle = (): string => (isMacPlatform() ? 'This Mac' : 'This computer')

function WsCurrentCard({ eyebrow, title, path, status, online, busy, onReconnect }: { eyebrow: string; title: string; path: string; status: string; online: boolean; busy: boolean; onReconnect: () => void }): ReactElement {
  return (
    <div className="ws-card ws-current-card">
      <div className="ws-current-card__main"><span className="ws-eyebrow">{eyebrow}</span><h3 className="ws-current-card__title">{title}</h3><p className="ws-current-card__path">{path}</p><small className="workspace-status" data-online={online}>{status}</small></div>
      <button type="button" className="btn" disabled={busy} onClick={onReconnect}>Reconnect</button>
    </div>
  )
}

export function WorkspacePanel({ snap }: { snap: Snapshot }): ReactElement {
  const [managed, setManaged] = useState(false), open = useDesktopNavigation(), request = useDesktopRequest(snap.sessionKey)
  const openedForSsh = useRef<boolean | null>(null)
  if (openedForSsh.current === null) openedForSsh.current = consumeWorkspaceSshForm()
  const [tab, setTab] = useState<'ssh' | 'local'>(() => (openedForSsh.current || Boolean(snap.storageScope?.startsWith('ssh:')) ? 'ssh' : 'local'))
  const [machines, setMachines] = useState<RpcRecord[]>([]), [hosts, setHosts] = useState<string[]>([]), [hostsLoading, setHostsLoading] = useState(false), [hostsError, setHostsError] = useState(''), [remoteStatus, setRemoteStatus] = useState<RpcRecord | null>(null)
  const [adding, setAdding] = useState(() => Boolean(openedForSsh.current)), [alias, setAlias] = useState(''), [target, setTarget] = useState(''), [port, setPort] = useState(''), [path, setPath] = useState('')
  const [folders, setFolders] = useState<string[]>([]), [browsing, setBrowsing] = useState(false), [browsingBusy, setBrowsingBusy] = useState(false), [connecting, setConnecting] = useState(false), [removingAlias, setRemovingAlias] = useState<string | null>(null), [sshError, setSshError] = useState('')
  const sshSectionRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const onReq = () => {
      pendingOpenWorkspaceSsh = false; setManaged(false); setTab('ssh'); setAdding(true); setSshError('')
      const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      requestAnimationFrame(() => sshSectionRef.current?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }))
    }
    window.addEventListener(WORKSPACE_ADD_SSH_EVENT, onReq)
    return () => window.removeEventListener(WORKSPACE_ADD_SSH_EVENT, onReq)
  }, [])
  const native = async (action: string, params: RpcRecord = {}) => {
    if (!window.xerxes.remote) throw new Error('Remote workspaces require the current desktop build.')
    const res = record(await window.xerxes.remote(action, params))
    if (res.ok === false) throw new Error(text(res.error))
    return res
  }
  const load = async () => { const [res, st] = [await native('list'), await native('status')]; if (request.alive.current) { setMachines(records(res.machines)); setRemoteStatus(st) } }
  useEffect(() => { void request.run(load) }, [])
  useEffect(() => {
    if (!adding) return
    let active = true; setHostsLoading(true); setHostsError('')
    void native('hosts').then(r => { if (active) setHosts(Array.isArray(r.hosts) ? r.hosts.map(text) : []) }).catch(err => { if (active) setHostsError(desktopError(err)) }).finally(() => { if (active) setHostsLoading(false) })
    return () => { active = false }
  }, [adding])
  const destination = port.trim() && !/:[0-9]+$/.test(target.trim()) ? `${target.trim()}:${port.trim()}` : target.trim()
  const resetBrowse = () => { setPath(''); setFolders([]); setBrowsing(false); setSshError('') }
  const browse = async (folder: string) => {
    setSshError(''); setBrowsingBusy(true)
    try { const r = await native('browse', { target: destination, path: folder }); if (request.alive.current) { setPath(text(r.path)); setFolders(Array.isArray(r.directories) ? r.directories.map(text) : []); setBrowsing(true) } }
    catch (err) { if (request.alive.current) setSshError(desktopError(err)) } finally { if (request.alive.current) setBrowsingBusy(false) }
  }
  const connectNow = async (machine: RpcRecord): Promise<void> => {
    setSshError(''); setConnecting(true)
    try { await native('connect', { machine, resume_session_id: snap.currentId }) }
    catch (err) { if (request.alive.current) setSshError(desktopError(err)); throw err } finally { if (request.alive.current) setConnecting(false) }
  }
  const connect = (machine: RpcRecord) => request.run(() => connectNow(machine))
  const saveMachine = async (andConnect: boolean) => {
    setSshError('')
    const machine = { alias: alias.trim(), target: destination, workspacePath: path.trim() }
    try {
      await native('save', { machine })
      if (!request.alive.current) return
      await load(); setAdding(false)
      if (andConnect) await connectNow(machine)
      else { setAlias(''); setTarget(''); setPort(''); setPath(''); setFolders([]); setBrowsing(false) }
    } catch (err) { if (request.alive.current) setSshError(desktopError(err)) }
  }
  const hostNeedle = target.trim().toLowerCase()
  const suggestedHosts = hosts.filter(h => (!hostNeedle || h.toLowerCase().includes(hostNeedle)) && h.toLowerCase() !== hostNeedle).slice(0, 6)
  const formInvalid = request.busy || browsingBusy || !alias.trim() || !target.trim() || !path.trim()
  const localTiles: ReadonlyArray<{ icon: T3IconName; title: string; sub: string; disabled?: boolean; onClick: () => void }> = [
    { icon: 'folderPlus', title: 'Switch folder', sub: 'Open another folder in this window', onClick: () => store.chooseWorkspace() },
    { icon: 'folders', title: 'Open in new window', sub: 'Run a second workspace side by side', disabled: snap.workspaceBusy, onClick: () => void store.openWorkspaceWindow() },
    { icon: 'gitBranch', title: 'Review isolated work', sub: 'Inspect worktrees and managed diffs', onClick: () => setManaged(true) },
    { icon: 'timer', title: 'Recent workspaces', sub: 'Jump back to a recent project', onClick: () => { open(null); store.toggleWorkspaceMenu() } },
  ]
  const pickHost = (host: string) => { setTarget(host); if (!alias.trim()) setAlias(host); resetBrowse() }
  const remoteMachine = remoteStatus?.machine ? record(remoteStatus.machine) : null
  return (
    <div className="studio-form workspace-panel">
      {managed ? <WorkspaceReview key={snap.sessionKey} snap={snap} close={() => setManaged(false)} /> : <>
        <div className="seg ws-tabs" role="tablist" aria-label="Workspace mode" onKeyDown={e => moveTabKey(e, ['ssh', 'local'] as const, tab, setTab)}>
          <button type="button" role="tab" aria-selected={tab === 'ssh'} tabIndex={tab === 'ssh' ? 0 : -1} className={`ws-tab${tab === 'ssh' ? ' is-on is-active' : ''}`} onClick={() => setTab('ssh')}><T3Icon name="server" size={14} /><span>SSH &amp; Remote</span>{machines.length > 0 && <span className="ws-tab__count">{machines.length}</span>}</button>
          <button type="button" role="tab" aria-selected={tab === 'local'} tabIndex={tab === 'local' ? 0 : -1} className={`ws-tab${tab === 'local' ? ' is-on is-active' : ''}`} onClick={() => setTab('local')}><T3Icon name="monitor" size={14} /><span>{localMachineTitle()}</span></button>
        </div>
        {request.error && !sshError && <p className="studio-error ws-error" role="alert">{request.error}</p>}
        {tab === 'local' ? (
          <div className="ws-section" role="tabpanel" aria-label="Local workspace">
            <WsCurrentCard eyebrow="Current workspace" title={snap.cwd.split('/').at(-1) || 'Choose a workspace'} path={snap.cwd} status={`${remoteMachine ? 'SSH · local rendering' : 'Local workspace'} · ${snap.connection}`} online={snap.connection === 'online'} busy={request.busy} onReconnect={() => { if (remoteMachine) void connect(remoteMachine); else store.retryConnection() }} />
            <div className="ws-action-grid">
              {localTiles.map(t => <button key={t.title} type="button" className="ws-action-tile" disabled={t.disabled} onClick={t.onClick}><span className="ws-action-tile__icon" aria-hidden="true"><T3Icon name={t.icon} size={16} /></span><span className="ws-action-tile__text"><strong>{t.title}</strong><small>{t.sub}</small></span></button>)}
            </div>
          </div>
        ) : (
          <div className="ws-section" role="tabpanel" aria-label="SSH connections" ref={sshSectionRef}>
            {remoteMachine && <WsCurrentCard eyebrow="Connected over SSH" title={text(remoteMachine.alias) || snap.cwd.split('/').at(-1) || ''} path={`${text(remoteMachine.target)} · ${snap.cwd}`} status={`SSH · local rendering · ${snap.connection}`} online={snap.connection === 'online'} busy={request.busy} onReconnect={() => void connect(remoteMachine)} />}
            {remoteStatus?.error ? <p role="alert" className="studio-error ws-error">{text(remoteStatus.error)}</p> : null}
            {remoteMachine && <RemoteProviders key={snap.sessionKey} remote={window.xerxes.remote} accounts={window.xerxes.accounts} relay={snap.providerRelay} changed={() => store.loadModels(true)} />}
            {connecting && <div className="ws-status-banner" role="status"><span className="studio-spinner" aria-hidden="true" /><span>Preparing remote runtime and opening the SSH tunnel…</span><button type="button" className="btn btn--ghost" onClick={() => void native('cancel').catch(() => {})}>Cancel</button></div>}
            {adding ? (
              <form className="ws-card ws-composer-card" onSubmit={e => { e.preventDefault(); if (!formInvalid) void request.run(() => saveMachine(true)) }}>
                <div className="ws-composer-card__head"><div><h3 className="ws-composer-card__title">Connect over SSH</h3><p className="studio-muted ws-composer-card__sub">First-time hosts will prompt you to verify and trust their SSH fingerprint.</p></div></div>
                <div className="ws-field-grid">
                  <label className="field ws-field"><span>Name</span><input value={alias} onChange={e => setAlias(e.target.value)} placeholder="my-server" spellCheck={false} /></label>
                  <label className="field ws-field"><span>Port</span><input inputMode="numeric" value={port} onChange={e => { setPort(e.target.value.replace(/[^0-9]/g, '').slice(0, 5)); setPath(''); setFolders([]); setBrowsing(false) }} placeholder="22" /></label>
                </div>
                <div className="field ws-field">
                  <label htmlFor="ws-ssh-host-input">SSH host</label>
                  <ScrollableCombobox id="ws-ssh-host-input" variant="workspace" value={target} options={hosts} onChange={next => { setTarget(next); resetBrowse() }} onSelect={pickHost} placeholder="SSH alias, user@host or user@host:port" listLabel="SSH config hosts" toggleLabel="Show SSH config hosts" spellCheck={false} />
                </div>
                {suggestedHosts.length > 0 && <div className="ws-host-chips" aria-label="SSH config aliases">{suggestedHosts.map(h => <button type="button" key={h} className="ws-host-chip" onClick={() => pickHost(h)}>{h}</button>)}</div>}
                {hostsLoading && <p className="studio-muted ws-hint" role="status">Loading ~/.ssh/config aliases…</p>}
                {hostsError && <p className="studio-error ws-error" role="alert">{hostsError} You can still enter a host directly.</p>}
                <div className="field ws-field">
                  <label htmlFor="ws-ssh-folder">Project folder</label>
                  <div className="ws-input-row">
                    <input id="ws-ssh-folder" aria-label="Project folder" value={path} onChange={e => { setPath(e.target.value); setBrowsing(false); setSshError('') }} placeholder="/home/user/project" spellCheck={false} />
                    <button type="button" className="btn" disabled={request.busy || browsingBusy || !target.trim()} onClick={() => void browse(path)}>{browsingBusy ? 'Browsing…' : 'Browse'}</button>
                  </div>
                </div>
                {browsingBusy && <div className="ws-status-banner" role="status"><span className="studio-spinner" aria-hidden="true" /><span>Verifying SSH host key &amp; listing remote folders…</span></div>}
                {sshError && <p className="studio-error ws-error" role="alert">{sshError}</p>}
                {browsing && (
                  <div className="ws-folder-browser">
                    <div className="ws-folder-browser__head">
                      <button type="button" className="btn btn--ghost" disabled={browsingBusy} onClick={() => void browse(path.split('/').slice(0, -1).join('/') || '/')}><Icon name="arrowUp" size={12} /> Up</button>
                      <code className="ws-folder-browser__path" title={path}>{path}</code>
                      <button type="button" className="btn" onClick={() => setBrowsing(false)}>Use folder</button>
                    </div>
                    <div className="ws-folder-browser__list">
                      {folders.length === 0 ? <p className="studio-muted ws-hint">No subfolders here.</p> : folders.map(f => <button type="button" className="ws-folder-row" disabled={browsingBusy} key={f} onClick={() => void browse(path.replace(/\/$/, '') + '/' + f)}><Icon name="folder" size={13} /><span>{f}</span><Icon name="chevron" size={12} /></button>)}
                    </div>
                  </div>
                )}
                <div className="ws-composer-card__foot">
                  <button type="button" className="btn btn--ghost" disabled={request.busy || browsingBusy} onClick={() => { setAdding(false); setSshError('') }}>Cancel</button>
                  <div className="ws-composer-card__actions">
                    <button type="button" className="btn" disabled={formInvalid} onClick={() => void request.run(() => saveMachine(false))}>Save</button>
                    <button type="submit" className="btn btn--solid" disabled={formInvalid}>Save &amp; connect</button>
                  </div>
                </div>
              </form>
            ) : (
              <div className="ws-section-bar">
                <div><h4 className="ws-section-heading">Saved hosts</h4><p className="studio-muted ws-hint">Connect to any project over SSH with local rendering.</p></div>
                <button type="button" className="btn btn--solid" disabled={request.busy} onClick={() => { setAdding(true); setSshError('') }}><T3Icon name="plus" size={13} /> New SSH host</button>
              </div>
            )}
            {sshError && !adding && <p className="studio-error ws-error" role="alert">{sshError}</p>}
            {machines.length > 0 && <>
              {adding && <h4 className="ws-section-heading">Saved hosts</h4>}
              <div className="ws-host-list">
                {machines.map(m => {
                  const mAlias = text(m.alias)
                  return (
                    <div className="ws-host-row" key={mAlias}>
                      <span className="ws-host-row__badge" aria-hidden="true"><T3Icon name="server" size={15} /></span>
                      <div className="ws-host-row__main"><strong>{mAlias}</strong><p><span>{text(m.target)}</span><span className="ws-host-row__sep">·</span><span>{text(m.workspacePath)}</span></p></div>
                      <div className="ws-host-row__actions">
                        {removingAlias === mAlias ? <>
                          <button type="button" className="btn btn--ghost" disabled={request.busy} onClick={() => setRemovingAlias(null)}>Cancel</button>
                          <button type="button" className="btn btn--danger" disabled={request.busy} onClick={() => { setRemovingAlias(null); void request.run(async () => { await native('remove', { alias: m.alias }); await load() }) }}>Confirm remove</button>
                        </> : <>
                          <button type="button" className="btn" disabled={request.busy} onClick={() => void connect(m)}>Connect</button>
                          <button type="button" className="btn btn--ghost" disabled={request.busy} onClick={() => setRemovingAlias(mAlias)}>Remove</button>
                        </>}
                      </div>
                    </div>
                  )
                })}
              </div>
            </>}
            {machines.length === 0 && !adding && <div className="ws-empty-card"><p>No saved SSH hosts yet.</p><p className="studio-muted ws-hint">Add a remote server to run agents there while keeping the UI local and responsive.</p></div>}
          </div>
        )}
      </>}
    </div>
  )
}

function pluginDetail(plugin: RpcRecord): string {
  const list = (v: unknown): string[] => Array.isArray(v) ? v.filter((i): i is string => typeof i === 'string') : []
  const obj = (v: unknown): Record<string, unknown> => v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : {}
  const desc = obj(plugin.toolDescriptions), tools = list(plugin.tools), commands = list(plugin.commands), usage = obj(plugin.usage), perms = obj(plugin.permissions)
  const state = text(plugin.loadError) ? `Failed to load: ${text(plugin.loadError)}` : plugin.enabled === false ? 'Disabled' : plugin.stale === true ? 'Enabled (file on disk changed; reload to apply)' : 'Enabled'
  const used = (tool: string): string => {
    const st = obj(usage[tool]), calls = typeof st.calls === 'number' ? st.calls : 0
    if (!calls) return Object.keys(st).length ? ' · not called yet' : ''
    return ` · ${calls} call${calls === 1 ? '' : 's'}, ${String(st.failures ?? 0)} failed, mean ${String(st.meanMs ?? 0)} ms${text(st.lastUsedAt) ? `, last ${text(st.lastUsedAt)}` : ''}${text(st.lastError) ? `, last error: ${text(st.lastError)}` : ''}`
  }
  const notes: Record<string, string> = { network: 'fetch guard rail', env: 'only these reach its process', filesystem: 'declared, not enforced', secrets: 'set from a terminal' }
  const declared = (['network', 'env', 'filesystem', 'secrets'] as const).map(k => [k, list(perms[k])] as const).filter(([, v]) => v.length)
  return [
    `**${text(plugin.name)}**${text(plugin.version) ? ` · ${text(plugin.version)}` : ''}${text(plugin.scope) ? ` · ${text(plugin.scope)}` : ''}`,
    text(plugin.description),
    `State: ${plugin.trusted === false ? `Untrusted. Review it, then run /plugins trust ${text(plugin.name)}` : state}${typeof plugin.running === 'boolean' ? ` · process ${plugin.running ? 'running' : 'idle'}` : ''}`,
    text(plugin.module) ? `Module: \`${text(plugin.module)}\`` : '',
    tools.length ? ['Tools:', ...tools.map(t => `- \`plugin_${t}\`: ${typeof desc[t] === 'string' ? desc[t] : 'positional arguments ({"args": [...]})'}${used(t)}`)].join('\n') : 'Tools: none',
    commands.length ? `Commands: ${commands.map(c => `\`/${c}\``).join(', ')}` : '',
    declared.length ? ['Declared permissions:', ...declared.map(([k, v]) => `- ${k}: ${v.join(', ')} (${notes[k]})`), 'Plugins run in their own process with your user privileges; this is not a sandbox.'].join('\n') : 'Declared permissions: none',
  ].filter(Boolean).join('\n\n')
}
function pluginSecretNames(plugin: RpcRecord): string[] {
  const perms = plugin.permissions && typeof plugin.permissions === 'object' && !Array.isArray(plugin.permissions) ? plugin.permissions as Record<string, unknown> : {}
  return Array.isArray(perms.secrets) ? perms.secrets.filter((n): n is string => typeof n === 'string' && n.length > 0) : []
}
function pluginArgument(value: string): string {
  if (!value.trim() || /['\r\n\0]/.test(value)) throw new Error('Use a plugin path without quotes or control characters.')
  return "'" + value + "'"
}

export function BackgroundIndicator({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const [counts, setCounts] = useState<{ shells: number; watchers: number; schedules: number } | null>(null), [compacting, setCompacting] = useState('')
  useEffect(() => {
    let active = true, pending = false
    const load = async () => {
      if (pending) return
      pending = true
      try {
        const res = await desktopCall(window.xerxes, snap.sessionKey, 'background.status')
        if (typeof res.shells !== 'number' || typeof res.watchers !== 'number') throw new Error('Invalid activity counts')
        if (active) {
          const s = res.shells, w = res.watchers, sc = typeof res.schedules === 'number' ? res.schedules : 0
          setCounts(p => (p && p.shells === s && p.watchers === w && p.schedules === sc ? p : { shells: s, watchers: w, schedules: sc }))
        }
      } catch { if (active) setCounts(p => (p === null ? p : null)) } finally { pending = false }
    }
    const unsub = window.xerxes.onEvent(({ type, payload }) => {
      if (payload.session_id && payload.session_id !== snap.currentId) return
      if (type === 'background_changed') void load()
      if (type === 'status_update' && payload.kind === 'compressing') setCompacting(text(payload.text) || 'Compacting conversation…')
      if ((type === 'status_update' && payload.kind === 'compaction') || type === 'turn_end') setCompacting('')
    })
    void load()
    const timer = setInterval(() => { if (!pageIsInactive()) void load() }, 15_000)
    const unsubPause = subscribePerfPaused(() => { if (!pageIsInactive()) void load() })
    return () => { active = false; clearInterval(timer); unsubPause(); unsub() }
  }, [snap.sessionKey, snap.currentId])
  useEffect(() => { if (snap.connection !== 'online') setCompacting('') }, [snap.connection])
  const isAgy = snap.acpBinding?.provider === 'antigravity' || snap.savedAcpBinding?.provider === 'antigravity'
  const fbRows = isAgy && (!counts || (!counts.shells && !counts.watchers && !counts.schedules)) ? extractAcpBackgroundRowsFromBlocks(snap.blocks, [], snap.turnActive, snap.turnStartedAt) : []
  const fbShells = fbRows.filter(r => r.kind === 'shell' && r.state === 'running').length
  const fbSchedules = fbRows.filter(r => r.kind === 'schedule' && (r.state === 'scheduled' || r.state === 'running')).length
  const eff = counts ? { shells: counts.shells || fbShells, watchers: counts.watchers, schedules: counts.schedules || fbSchedules } : (fbShells || fbSchedules) ? { shells: fbShells, watchers: 0, schedules: fbSchedules } : null
  if (!compacting && !(eff && (eff.shells || eff.watchers || eff.schedules))) return <></>
  const summary = eff ? [eff.shells ? `${eff.shells} ${eff.shells === 1 ? 'shell running' : 'shells running'}` : '', eff.watchers ? `${eff.watchers} ${eff.watchers === 1 ? 'watcher' : 'watchers'}` : '', eff.schedules ? `${eff.schedules} ${eff.schedules === 1 ? 'timer' : 'timers'}` : ''].filter(Boolean).join(' · ') || 'Activity' : 'Activity'
  return (
    <button type="button" title="Background activity" aria-label="Activity" className="studio-background" onClick={() => open('activity')}>
      <Icon name="activity" /><span role="status" aria-live="polite">{compacting ? <><span className="studio-spinner" />{compacting}</> : summary}</span>
    </button>
  )
}

interface SnapshotSelection { id: string; title: string; files: string[]; overview: RpcRecord }
interface FilePreview { path: string; action: 'restore' | 'remove'; revision: string; diff: string; truncated: boolean }
export function readFilePreview(result: RpcRecord, id: string, path: string): FilePreview {
  const { action, revision } = result
  if (!path || result.snapshot_id !== id || (action !== 'restore' && action !== 'remove') || typeof revision !== 'string' || !/^[a-f0-9]{64}$/.test(revision) || typeof result.diff !== 'string') {
    throw new Error('This file preview is incomplete. Select the file again before making changes.')
  }
  return { path, action, revision, diff: result.diff, truncated: result.truncated === true }
}
export function SnapshotConfirmation({ file, busy, disabled, error, onCancel, onConfirm }: {
  file: FilePreview; busy: boolean; disabled: boolean; error: string; onCancel(): void; onConfirm(): void
}) {
  const rm = file.action === 'remove'
  return (
    <ActionDialog title={rm ? 'Remove file from workspace?' : 'Restore file from snapshot?'} confirmLabel={rm ? 'Remove file' : 'Restore file'} busyLabel={rm ? 'Removing…' : 'Restoring…'} busy={busy} disabled={disabled} error={error} destructive onCancel={onCancel} onConfirm={onConfirm}>
      {rm ? <p><code>{file.path}</code> did not exist in this snapshot. Applying the snapshot will remove this file from your workspace.</p> : <p>Replace <code>{file.path}</code> with the version in this snapshot?</p>}
      <p className="studio-muted">Xerxes saves a backup before making the change.</p>
    </ActionDialog>
  )
}

function SnapshotsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const request = useDesktopRequest(snap.sessionKey)
  const [rows, setRows] = useState<RpcRecord[] | null>(null), [needle, setNeedle] = useState(''), [selection, setSelection] = useState<SnapshotSelection | null>(null)
  const [file, setFile] = useState<FilePreview | null>(null), [path, setPath] = useState(''), [confirm, setConfirm] = useState(false), [notice, setNotice] = useState('')
  const online = snap.connection === 'online', blocked = request.busy || snap.turnActive || !online
  const load = async () => { const r = await request.call('snapshot.list'); if (request.alive.current) setRows(records(r.snapshots)) }
  useEffect(() => { if (online) void request.run(load) }, [online])
  const back = () => { setConfirm(false); setSelection(null); setPath(''); setFile(null) }
  const chooseFile = (sel: SnapshotSelection, next: string) => {
    setPath(next); setFile(null); setConfirm(false)
    if (!next) return
    void request.run(async () => { const r = await request.call('snapshot.preview', { snapshot_id: sel.id, path: next }); if (request.alive.current) setFile(readFilePreview(r, sel.id, next)) })
  }
  const query = needle.trim().toLowerCase()
  const matches = (rows ?? []).filter(r => [r.label, r.id, r.created_at].map(text).join(' ').toLowerCase().includes(query))
  return (
    <div className="studio-form snapshot-browser">
      {!online && <p role="status">Reconnect to view and restore snapshots.</p>}
      {snap.turnActive && <p className="studio-muted">When this turn ends, you can capture a snapshot or restore a file.</p>}
      {!confirm && <Feedback {...request} />}
      {notice && <p role="status">{notice}</p>}
      {selection ? <>
        <div className="snapshot-actions"><button type="button" className="btn" onClick={back}><T3Icon name="arrowLeft" />All snapshots</button><span>{selection.title}</span></div>
        {selection.files.length > 0 && (
          <div className="field">
            <label htmlFor="snapshot-restore-file">Preview changes</label>
            <SelectField id="snapshot-restore-file" listLabel="Files in snapshot" disabled={request.busy || !online} value={path} placeholder="All changed files" options={[{ value: '', label: 'All changed files (' + selection.files.length + ')' }, ...selection.files.map(v => ({ value: v, label: v }))]} onChange={next => chooseFile(selection, next)} />
          </div>
        )}
        {!path && selection.files.length > 0 && <p className="studio-muted">Select a file to review its changes before restoring it.</p>}
        {path && !file && request.error && <button type="button" className="btn" disabled={request.busy || !online} onClick={() => chooseFile(selection, path)}>Retry preview</button>}
        {(!path || file) && <><DiffPreview diff={file ? file.diff : text(selection.overview.diff)} label="Snapshot restore diff" />{(file ?? selection.overview).truncated === true && <p>Large preview truncated.</p>}</>}
        {file && path === file.path && <>
          {file.action === 'remove' && <p>This file is absent from the snapshot. Restoring this version would remove the file.</p>}
          <button type="button" className={file.action === 'remove' ? 'btn btn--danger' : 'btn btn--solid'} disabled={blocked} onClick={() => setConfirm(true)}>{file.action === 'remove' ? 'Remove file…' : 'Restore file…'}</button>
          {confirm && <SnapshotConfirmation file={file} busy={request.busy} disabled={blocked} error={request.error} onCancel={() => setConfirm(false)} onConfirm={() => {
            if (blocked) return
            void request.run(async () => {
              await request.call('snapshot.restoreFile', { snapshot_id: selection.id, path: file.path, revision: file.revision })
              if (request.alive.current) { back(); setNotice((file.action === 'remove' ? 'Removed ' : 'Restored ') + file.path + '. A backup was saved.'); await load() }
            })
          }} />}
        </>}
      </> : <>
        <div className="snapshot-actions">
          <button type="button" className="btn" disabled={request.busy || !online} onClick={() => void request.run(load)}><T3Icon name="refresh" />Refresh</button>
          <button type="button" className="btn btn--solid" disabled={blocked} onClick={() => void request.run(async () => { setNotice(''); await request.call('slash', { command: '/snapshot' }); await load() })}><T3Icon name="plus" />Capture snapshot</button>
        </div>
        {online && rows && !rows.length && !request.busy && !request.error && <WorkspaceMessage icon="layers" title="No saved file states yet.">Capture a snapshot before making changes. You can compare versions and restore one file at a time.</WorkspaceMessage>}
        <ListFilter label="Filter snapshots" value={needle} onChange={setNeedle} count={matches.length} total={rows?.length ?? 0} />
        {matches.map(r => {
          const id = text(r.id), title = text(r.label) || id, ts = text(r.created_at)
          return (
            <div className="history-row" key={id}>
              <WorkspaceGlyph icon="layers" />
              <div className="history-row__body"><div className="history-row__title">{title}</div><div className="history-row__meta">{Number.isFinite(Date.parse(ts)) ? new Date(ts).toLocaleString() : ts}</div></div>
              <button type="button" className="btn" disabled={request.busy || !online} onClick={() => void request.run(async () => {
                setNotice('')
                const overview = await request.call('snapshot.preview', { snapshot_id: id })
                if (!request.alive.current) return
                const files = Array.isArray(overview.files) ? overview.files.filter((i): i is string => typeof i === 'string') : []
                setFile(null); setPath(''); setSelection({ id, title, overview, files })
              })}>Preview</button>
            </div>
          )
        })}
      </>}
    </div>
  )
}
