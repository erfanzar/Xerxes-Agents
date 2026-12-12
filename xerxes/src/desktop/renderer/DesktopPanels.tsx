// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { agentStarters, CapabilityGrid, CapabilityReader, scheduleStarters, WorkspaceGlyph, WorkspaceMessage, WorkspaceHeading, WorkspaceStarters } from './WorkspaceLibrary.js'
import { WorkspaceFileTree } from './WorkspaceFileTree.js'
import { ArtifactsSection, SubagentsSection } from './RailSections.js'
import { railFitOf, tabKey, type RailFit, type RailPanel, type RailTab } from './railTabs.js'
import { activityFleetRows } from './AgentRoster.js'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'
import { RemoteProviders } from './RemoteProviders.js'
import { DiffPreview } from './DiffPreview.js'
import { WorkspaceReview } from "./WorkspaceReview.js"
import { CommandActivity } from './CommandActivity.js'
import { parseArgs } from './blocks.js'
import { elapsedOf } from './duration.js'
import type { Block } from './types.js'
import { Deliveries } from "./Deliveries.js"
import { MonitorsDisclosure } from "./Monitors.js"
import { UnifiedRuns } from "./UnifiedRuns.js"
import { ContextInspectorDisclosure } from "./ContextInspector.js"
import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from 'react'
import {
  desktopCall,
  desktopError,
  scheduleTime,
  cronInEnglish,
  record,
  records,
  specialistsOf,
  text,
  type RpcRecord,
  type Specialist,
} from './desktopRpc.js'
import {
  resolveExternalAcpCatalog,
  showsImmortalsForSession,
  store,
  type AcpAvailableCommand,
  type AcpCatalogResult,
  type AcpConfigOption,
  type AcpDiscoveredSkill,
  type AcpRuntimeCapabilities,
  type AcpSessionBinding,
  type Snapshot,
} from './store.js'
import {
  activeAcpConfigOptionLabel,
  activeAcpModeLabel,
  activeAcpModelKnown,
  activeAcpThoughtLevelLabel,
  extraAcpConfigOptions,
  groupAcpConfigSelectOptions,
  isAcpConfigOptionEnabled,
  isExternalAcpBinding,
  transportBadgeLabel,
} from './AcpRuntimePicker.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { Markdown } from './markdown.js'
import { CodeEditor } from './CodeEditor.js'
import { BrowserPanel } from './BrowserPanel.js'
import { completionItemsOf, type Completer } from './codeCompletion.js'

/** Completion for one Python file through the daemon's lsp.complete; a failure shows no popup. */
function pythonCompleter(sessionKey: string, path: string): Completer {
  return async (text, line, character) => {
    const result = await window.xerxes.call('lsp.complete', { session_key: sessionKey, path, text, line, character }) as { ok?: boolean; items?: unknown }
    return result && result.ok !== false ? completionItemsOf(result.items) : []
  }
}
import { FileActions, renderedViewOf, requestPreview, RichFilePreview, type RichPreview } from './FilePreview.js'
import { TerminalsCard } from './TerminalsPanel.js'
import { Icon, type IconName } from './Icon.js'
import { T3Icon, railT3IconOf } from './T3Icons.js'
import { GitPanel } from './GitPanel.js'
import { TerminalPanel } from './TerminalPanel.js'
import { UsagePanel } from './UsagePanel.js'
import { handleDialogEscape, useDialogFocus } from './dialogFocus.js'
import { OutputsList, OutputsPanel } from './OutputsPanel.js'
import { RunHistory, type RunHistoryPage } from './RunHistory.js'
import { LearnedBadge, LearnedPanel } from './LearnedPanel.js'
import { trustAllSkills } from './catalogBulk.js'
import { ActionDialog } from './ActionDialog.js'
import { isMacPlatform } from './runModeView.js'
import { SelectField } from './SelectField.js'
import { SideQuestionPanel } from './SideQuestion.js'
import { SwarmBoard } from './SwarmBoard.js'
import { ScrollableCombobox } from './ScrollableCombobox.js'
import { TaskViewList, XERXES_SURFACES } from './RightPanelLauncher.js'

export type DesktopPanel =
  | 'subagents'
  | 'swarm'
  | 'btw'
  | 'docs'
  | 'artifacts'
  | 'agents'
  | 'xerxes'
  | 'extensions'
  | 'schedules'
  | 'activity'
  | 'files'
  | 'review'
  | 'terminal'
  | 'background'
  | 'browser'
  | 'usage'
  | 'outputs'
  | 'workspace'
  | 'snapshots'
  | null
/** Full-page destinations: each replaces the conversation, its header and its composer. */
export type DesktopPageName = 'agents' | 'xerxes' | 'extensions' | 'artifacts' | 'schedules'
export const PAGE_TITLES: Readonly<Record<DesktopPageName, string>> = {
  agents: 'Agents', xerxes: 'XERXES', extensions: 'Skills & tools', artifacts: 'Artifacts', schedules: 'Scheduled jobs',
}
export function desktopPageTitle(page: DesktopPageName, snap: Snapshot): string {
  return page === 'extensions' && isExternalAcpBinding(snap.acpBinding) ? 'Customize' : PAGE_TITLES[page]
}
const PAGE_NOTES: Readonly<Record<Exclude<DesktopPageName, 'xerxes'>, string>> = {
  agents: 'Give an agent a role and reuse its instructions across conversations.',
  extensions: 'Browse the capabilities available in this workspace.',
  artifacts: 'Reports, plans and documents this task saved.',
  schedules: 'Run recurring tasks and review their results in this workspace.',
}
export type { RailPanel } from './railTabs.js'
/** Section order first (Subagents, Immortals, Artifacts, Changes, Files, Terminal), then Xerxes' extras. */
export const RAIL_PANELS: readonly RailPanel[] = ['subagents', 'swarm', 'btw', 'docs', 'review', 'files', 'terminal', 'browser', 'background', 'outputs', 'activity', 'usage']
/** Rail tabs are icons, as in Claude Code; the name is the tooltip and accessible label. */
const RAIL_ICONS: Record<RailPanel, IconName> = { subagents: 'agents', swarm: 'tree', btw: 'chat', docs: 'stack', files: 'folder', outputs: 'file', review: 'changes', terminal: 'terminal', browser: 'cloud', background: 'hourglass', activity: 'activity', usage: 'clock' }
/** Vibes draws Activity as a list, like Claude's side panel; other styles keep the pulse. */
const railIconOf = (panel: RailPanel, vibes: boolean): IconName => vibes && panel === 'activity' ? 'listBullets' : RAIL_ICONS[panel]
export const railTabName = (panel: RailPanel): string =>
  panel === 'subagents' ? 'Subagents' : panel === 'swarm' ? 'Immortals' : panel === 'btw' ? 'Side question' : panel === 'docs' ? 'Artifacts' : panel === 'review' ? 'Changes' : panel === 'files' ? 'Files' : panel === 'outputs' ? 'Outputs' : panel === 'terminal' ? 'Terminal' : panel === 'background' ? 'Background' : panel === 'browser' ? 'Browser' : panel === 'usage' ? 'Usage' : 'Activity'
export const DesktopNavigation = createContext<(panel: DesktopPanel, filePath?: string) => void>(() => {})
export const useDesktopNavigation = () => useContext(DesktopNavigation)

/** Whether the page carries one of these `data-style`s, following a switch made anywhere. */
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

/**
 * Whether the page uses Claude Code's layout: Vibes, and Neo, which shares it.
 * False only for VS Code high contrast, which stamps no style.
 */
export function useVibesStyle(): boolean { return useDataStyle(['vibes', 'neo']) }

function useRequest(snap: Snapshot) {
  const [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const alive = useRef(true),
    tail = useRef(Promise.resolve()),
    pending = useRef(0)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  const run = (work: () => Promise<void>): Promise<void> => {
    pending.current++
    setBusy(true)
    const next = tail.current.then(async () => {
      if (!alive.current) return
      setError('')
      try {
        await work()
      } catch (failure) {
        if (alive.current) setError(desktopError(failure))
      } finally {
        pending.current--
        if (alive.current) setBusy(pending.current > 0)
      }
    })
    tail.current = next
    return next
  }
  const call = (method: string, params: RpcRecord = {}) =>
    desktopCall(window.xerxes, snap.sessionKey, method, params)
  return { busy, error, run, call, alive }
}
function Feedback({ busy, error }: { busy: boolean; error: string }) {
  return (
    <>
      {busy && (
        <div className="studio-progress" role="status">
          <span className="studio-spinner" />
          Working…
        </div>
      )}
      {error && (
        <p className="studio-error" role="alert">
          {error}
        </p>
      )}
    </>
  )
}
function Empty({ children }: { children: ReactNode }) {
  return <div className="studio-empty">{children}</div>
}

/** Workspace page body. The shell owns the heading and return action. */
export function DesktopPage({ panel, snap }: { panel: Exclude<DesktopPageName, 'xerxes'>; snap: Snapshot }): ReactElement {
  const externalBinding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const pageTitle = desktopPageTitle(panel, snap)
  const pageNote = panel === 'extensions' && externalBinding
    ? `Discovered skills, commands and capabilities from ${externalBinding.name}.`
    : PAGE_NOTES[panel]
  return <section className={"desktop-page studio-sheet" + (panel === "extensions" ? (externalBinding ? " acp-customize-page" : " catalog-page") : "")} aria-label={pageTitle} aria-describedby="workspace-page-description">
    <div className="studio-sheet-content" key={`${panel}:${snap.cwd}:${snap.sessionKey}:${externalBinding?.agent_id ?? 'native'}`}>
      {panel === 'extensions' && externalBinding &&
        <p className="desktop-page__note" id="workspace-page-description">{pageNote}</p>}
      {panel === 'agents' ? <SpecialistsPanel snap={snap} /> : panel === 'artifacts' ? <ArtifactsPanel snap={snap} page /> : panel === 'schedules' ? <SchedulesPanel snap={snap} /> : <ExtensionsPanel snap={snap} />}
    </div>
  </section>
}

/** Open or focus a tab using the same view list as the empty rail. */
export function RailAddMenu({ onPick, hideSwarm = false, defaultOpen = false, current }: { current?: RailPanel; onPick: (panel: RailPanel) => void; hideSwarm?: boolean; defaultOpen?: boolean }): ReactElement {
  const [open, setOpen] = useState(defaultOpen)
  const root = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!open) return
    const away = (event: MouseEvent): void => { if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false) }
    const menu = root.current
    const active = menu?.querySelector<HTMLButtonElement>('[role="menuitem"][aria-current]')
    ;(active ?? menu?.querySelector<HTMLButtonElement>('[role="menuitem"]'))?.focus()
    // Escape closes the menu only; it must not reach the turn-cancel shortcut.
    const escape = (event: KeyboardEvent): void => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setOpen(false); trigger.current?.focus() } }
    document.addEventListener('mousedown', away)
    window.addEventListener('keydown', escape, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', escape, true) }
  }, [open])
  const items = hideSwarm ? XERXES_SURFACES.filter(item => item.panel !== 'swarm') : XERXES_SURFACES
  return <div className="rail-add" ref={root} onKeyDown={event => { if (open) moveMenuFocus(event, event.currentTarget) }}
    onBlur={event => { if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) setOpen(false) }}>
    <button ref={trigger} type="button" className="rail-add__trigger" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(value => !value)}>
      Views <T3Icon name="chevronDown" size={12} />
    </button>
    {open && (
      <div className="rail-add__menu" role="menu" aria-label="Views">
        <TaskViewList items={items} {...(current === undefined ? {} : { current })} onPick={value => { setOpen(false); onPick(value); trigger.current?.focus() }} />
      </div>
    )}
  </div>
}

export function DesktopRail({ panel, snap, close, activityDetails, filesExpanded = false, fullWidth = false, toggleFilesExpanded, setExpanded, reviewPath = '', onReviewPreviewChange, filesTarget, artifactTarget, tabs, activeKey, onSelectTab, onCloseTab, onRetitle }: {
  /** The open tabs (railTabs.ts) and the active one's key; without them the rail shows `panel` alone. */
  tabs?: readonly RailTab[]
  activeKey?: string
  onSelectTab?: (key: string) => void
  onCloseTab?: (key: string) => void
  onRetitle?: (key: string, title: string) => void
  /** A file to open in Files; a new `count` opens it again. */
  filesTarget?: { readonly path: string; readonly count: number }
  /** An artifact to open in Artifacts; a new `count` opens it again. */
  artifactTarget?: { readonly id: string; readonly count: number }
  panel: RailPanel; snap: Snapshot; close: () => void; activityDetails: ReactNode; filesExpanded?: boolean; toggleFilesExpanded?: () => void
  fullWidth?: boolean
  /** Present when the window is wide enough to choose between rail and full width. */
  setExpanded?: (value: boolean) => void
  reviewPath?: string
  onReviewPreviewChange?: (open: boolean) => void
}): ReactElement {
  const open = useDesktopNavigation()
  const vibes = useVibesStyle()
  // Without the toggle the window is too narrow for a side rail: it is already full width.
  const wide = filesExpanded || !toggleFilesExpanded
  // The open tabs: the default single section when the caller keeps none.
  const shownTabs: readonly RailTab[] = tabs && tabs.length ? tabs : [{ panel }]
  const currentKey = activeKey ?? panel
  const activeTab = shownTabs.find(tab => tabKey(tab) === currentKey)
  const item = activeTab?.item
  const expandLabel = filesExpanded ? 'Restore conversation' : `Expand ${activeTab?.title || railTabName(panel)}`
  // A tab strip wider than the rail scrolls; keep the active tab in view.
  const strip = useRef<HTMLElement>(null)
  const returnToTab = useRef(false)
  const closeTab = (key: string): void => {
    returnToTab.current = Boolean(onCloseTab && shownTabs.length > 1)
    if (onCloseTab) onCloseTab(key)
    else close()
  }
  useEffect(() => {
    const active = strip.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')
    if (returnToTab.current) {
      returnToTab.current = false
      active?.focus({ preventScroll: true })
    }
    active?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
  }, [currentKey, shownTabs.length])
  // The panel's own width, not the window's, decides how much its header shows.
  const aside = useRef<HTMLElement>(null)
  const [fit, setFit] = useState<RailFit>('wide')
  useEffect(() => {
    const element = aside.current
    if (!element) return
    const syncFit = (): void => {
      const width = element.getBoundingClientRect().width
      if (width > 0) setFit(railFitOf(width))
    }
    syncFit()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(syncFit)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return <aside ref={aside} data-fit={fit} className={`desktop-rail studio-sheet${panel === "review" ? ` desktop-rail--git${wide ? " desktop-rail--review" : ""}` : panel === "terminal" ? " desktop-rail--terminal" : ""}`} aria-label="Task context">
    <header>{fullWidth && <button type="button" className="workspace-page-nav__back" aria-label="Back to conversation" onClick={close}><span aria-hidden="true">←</span> Back to conversation</button>}<nav ref={strip} className="desktop-rail__tabs" role="tablist" aria-label="Open views" onKeyDown={event => {
      if (event.key === 'Delete' && onCloseTab && (event.target as HTMLElement).getAttribute('role') === 'tab') {
        event.preventDefault()
        closeTab(currentKey)
        return
      }
      if (shownTabs.length < 2) return
      if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') return
      if ((event.target as HTMLElement | null)?.getAttribute('role') !== 'tab') return
      event.preventDefault()
      const cur = shownTabs.findIndex(tab => tabKey(tab) === currentKey)
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? shownTabs.length - 1 : event.key === 'ArrowRight' ? (cur < 0 ? 0 : (cur + 1) % shownTabs.length) : (cur <= 0 ? shownTabs.length - 1 : cur - 1)
      const picked = shownTabs[next]
      if (!picked) return
      if (onSelectTab) onSelectTab(tabKey(picked)); else open(picked.panel)
      strip.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
    }}>{shownTabs.map(tab => {
      const key = tabKey(tab), name = tab.title || railTabName(tab.panel), selected = key === currentKey
      const isItemTab = Boolean(tab.item)
      const hasLabel = selected || isItemTab || fit !== 'narrow'
      return <div
        key={key}
        className="desktop-rail__tab"
        data-selected={selected || undefined}
        data-item-tab={isItemTab ? 'true' : undefined}
        data-has-label={hasLabel ? 'true' : undefined}
      >
        <button role="tab" aria-selected={selected} className="desktop-rail__tabmain" tabIndex={selected ? 0 : -1} aria-label={name} title={name} onClick={() => {
          if (onSelectTab) onSelectTab(key); else open(tab.panel)
        }} onAuxClick={event => {
          if (event.button === 1) { event.preventDefault(); if (onCloseTab) onCloseTab(key); else close() }
        }}>{vibes ? <T3Icon name={railT3IconOf(tab.panel)} size={15} /> : <Icon name={railIconOf(tab.panel, vibes)} size={14} />}<span className="desktop-rail__tablabel">{name}</span></button>
        <button type="button" className="desktop-rail__tabclose" aria-label={`Close ${name}`} title={`Close ${name}`} onClick={() => closeTab(key)}>{vibes ? <T3Icon name="close" size={11} /> : <Icon name="close" size={10} />}</button>
      </div>
    })}</nav><RailAddMenu current={panel} onPick={value => open(value)} hideSwarm={!showsImmortalsForSession(snap)} />{toggleFilesExpanded && <button type="button" aria-label={expandLabel} title={expandLabel} aria-pressed={filesExpanded} onClick={toggleFilesExpanded}>{vibes ? <T3Icon name={filesExpanded ? 'minimize' : 'maximize'} size={14} /> : <Icon name={filesExpanded ? 'collapse' : 'expand'} size={15} />}</button>}<button type="button" aria-label="Close task context" onClick={close}>{vibes ? <T3Icon name="close" size={14} /> : <Icon name="close" size={13} />}</button></header>
    <div className="studio-sheet-content" key={panel === 'browser' ? `${currentKey}:${snap.cwd}` : `${currentKey}:${snap.cwd}:${snap.sessionKey}`}>
      {panel === 'subagents' && <SubagentsSection rows={activityFleetRows(snap.fleet, snap.blocks)} sessionKey={snap.sessionKey} online={snap.connection === 'online'} swarm={snap.swarm ?? null} onOpenSwarm={() => { store.openSwarmBoard(); open('swarm') }} onInspect={id => open('activity', id)} />}
      {panel === 'swarm' && <SwarmBoard snap={snap} />}
      {panel === 'btw' && <SideQuestionPanel snap={snap} />}
      {/* An artifact tab shows that one artifact and takes its title; the Artifacts tab lists them. */}
      {panel === 'docs' && <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(item ? { target: { id: item, count: artifactTarget?.count ?? 0 }, onTitle: (title: string) => onRetitle?.(currentKey, title), onBack: () => open('docs') } : {})} />}
      {/* A file tab shows its own file; picking another file opens it in a new tab. */}
      {panel === 'files' && <FilesPanel snap={snap} close={close} changes={snap.changes} onOpen={path => open('files', path)} {...(item ? { target: { path: item, count: 0 } } : filesTarget ? { target: filesTarget } : {})} />}
      {panel === 'review' && <GitPanel snap={snap} initialPath={reviewPath} {...(onReviewPreviewChange ? { onPreviewChange: onReviewPreviewChange } : {})} onSnapshots={() => open('snapshots')} onReviewSent={() => { setExpanded?.(false); open('activity') }} />}
      {panel === 'terminal' && <TerminalPanel snap={snap} />}
      {panel === 'usage' && <UsagePanel snap={snap} />}
      {panel === 'outputs' && <OutputsPanel snap={snap} />}
      {panel === 'background' && <ActivityPanel snap={snap} backgroundOnly />}
      {panel === 'browser' && <BrowserPanel />}
      {panel === 'activity' && <>{activityDetails}<ActivityPanel snap={snap} /></>}
    </div>
  </aside>
}

export function DesktopSheet({
  panel,
  snap,
  close,
  activityDetails,
  target,
  onBack,
  onSelectPanel,
}: {
  activityDetails?: ReactNode
  panel: Exclude<DesktopPanel, null>
  snap: Snapshot
  close: () => void
  target?: string
  onBack?: () => void
  onSelectPanel?: (next: Exclude<DesktopPanel, null>, nextTarget?: string) => void
}): ReactElement {
  const ref = useRef<HTMLDivElement>(null)
  useDialogFocus(ref)
  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      handleDialogEscape(event, close, ref.current?.contains(document.activeElement) ?? false)
    }
    document.addEventListener('keydown', key, true)
    return () => {
      document.removeEventListener('keydown', key, true)
    }
  }, [])
  const externalSheetBinding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const names = {
    subagents: 'Subagents',
    swarm: 'Immortals Board',
    btw: 'Side question',
    docs: 'Artifacts',
    artifacts: 'Artifacts',
    agents: 'Specialists',
    xerxes: 'XERXES',
    extensions: externalSheetBinding ? 'Customize' : 'Skills & tools',
    schedules: 'Scheduled jobs',
    activity: 'Activity',
    files: 'Project files',
    review: 'Git',
    terminal: 'Terminal',
    usage: 'Usage',
    outputs: 'Outputs',
    workspace: 'Workspace',
    snapshots: 'Snapshots',
    background: 'Background',
    browser: 'Browser',
  }
  return (
    <div
      className="studio-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) close()
      }}
      onKeyDown={(event) => {
        event.stopPropagation()
        if (event.key === 'Escape') close()
      }}
    >
      <div
        className={"studio-sheet" + (panel === "workspace" ? " workspace-sheet" : "")}
        ref={ref}
        role="dialog"
        aria-modal="true"
        aria-label={names[panel]}
      >
        <header>
          <h2>{names[panel]}</h2>
          <button type="button" aria-label="Close dialog" onClick={close}>
            <Icon name="close" size={13} />
          </button>
        </header>
        <div className="studio-sheet-content" key={`${panel}:${snap.cwd}:${snap.sessionKey}`}>
          {panel === 'artifacts' && <ArtifactsPanel snap={snap} {...(target ? { target, onBack } : {})} />}
          {panel === 'docs' && <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(target ? { target: { id: target, count: 0 }, ...(onBack ? { onBack } : {}) } : {})} />}
          {panel === 'subagents' && <SubagentsSection rows={activityFleetRows(snap.fleet, snap.blocks)} sessionKey={snap.sessionKey} online={snap.connection === 'online'} swarm={snap.swarm ?? null} onOpenSwarm={() => { store.openSwarmBoard(); if (onSelectPanel) onSelectPanel('swarm'); else close() }} onInspect={id => { if (onSelectPanel) onSelectPanel('activity', id) }} />}
          {panel === 'swarm' && <SwarmBoard snap={snap} onPrepared={close} />}
          {panel === 'btw' && <SideQuestionPanel snap={snap} />}
          {panel === 'agents' && <SpecialistsPanel snap={snap} />}
          {panel === 'extensions' && <ExtensionsPanel snap={snap} />}
          {panel === 'schedules' && <SchedulesPanel snap={snap} />}
          {panel === 'activity' && (
            <>
              {activityDetails}
              <ActivityPanel snap={snap} />
            </>
          )}
          {panel === 'background' && <ActivityPanel snap={snap} backgroundOnly />}
          {panel === 'snapshots' && <SnapshotsPanel snap={snap} />}
          {panel === 'review' && <GitPanel snap={snap} onReviewSent={close} />}
          {panel === 'browser' && <BrowserPanel />}
          {panel === 'terminal' && <TerminalPanel snap={snap} />}
          {panel === 'usage' && <UsagePanel snap={snap} />}
          {panel === 'outputs' && <OutputsPanel snap={snap} />}
          {panel === 'files' && <FilesPanel snap={snap} close={close} />}
          {panel === 'workspace' && <WorkspacePanel snap={snap} />}
        </div>
      </div>
    </div>
  )
}

/**
 * The Artifacts page lists the documents the agent saved with ArtifactTool
 * (reports, plans, specs) and opens each as a document. Changed files belong
 * to the Changes panel, not here.
 */
function ArtifactsPanel({ snap, target, onBack, page }: { snap: Snapshot; page?: boolean; target?: string; onBack?: () => void }): ReactElement {
  const request = useRequest(snap)
  const exportTranscript = <button type="button" className="btn btn--ghost artifacts-page__export" disabled={!snap.currentId || request.busy || snap.connection !== 'online'} onClick={() => void request.run(() => store.downloadSessionTranscript(snap.sessionKey))}><Icon name="download" size={13} /> Export session transcript</button>
  return <div className="studio-form artifacts-page">
    {page && <WorkspaceHeading title="Artifacts" description={PAGE_NOTES.artifacts}>{exportTranscript}</WorkspaceHeading>}
    <ArtifactsSection key={snap.currentId} sessionKey={snap.sessionKey} sessionId={snap.currentId} online={snap.connection === 'online'} {...(target ? { target: { id: target, count: 0 }, ...(onBack ? { onBack } : {}) } : {})} />
    <Feedback {...request} />
    {!page && <div className="artifacts-page__footer">{exportTranscript}</div>}
  </div>
}

function ListFilter({ label, value, onChange, total, count }: {
  label: string; value: string; onChange: (value: string) => void; total: number; count: number
}): ReactElement | null {
  const input = useRef<HTMLInputElement>(null)
  if (total <= 5 && !value) return null
  return <div className="studio-filter-row">
    <input ref={input} type="search" className="studio-filter" placeholder={label} aria-label={label}
      value={value} onChange={event => onChange(event.target.value)} />
    {value && <span role="status">{count ? `${count} of ${total}` : 'No matches'}</span>}
    {value && !count && <button type="button" className="btn" onClick={() => { onChange(''); input.current?.focus() }}>Clear filter</button>}
  </div>
}

export function SpecialistsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const request = useRequest(snap)
  const [rows, setRows] = useState<Specialist[]>([]),
    [selected, setSelected] = useState('')
  const [loaded, setLoaded] = useState(false),
    [mode, setMode] = useState<'list' | 'generate' | 'edit'>('list')
  const [description, setDescription] = useState(''),
    [content, setContent] = useState(''),
    [revision, setRevision] = useState<string | null>(null)
  const load = async () => {
    const result = await request.call('agentPreset.projectList')
    const next = specialistsOf(result.agents)
    if (!request.alive.current) return
    setRows(next)
    setSelected((id) => (next.some((row) => row.id === id) ? id : (next[0]?.id ?? '')))
    setLoaded(true)
  }
  useEffect(() => {
    void request.run(load)
  }, [])
  const [filter, setFilter] = useState('')
  const query = filter.trim().toLowerCase()
  const matches = rows.filter(row => `${row.id} ${row.description}`.toLowerCase().includes(query))
  const active = matches.find(row => row.id === selected) ?? matches[0]
  const promptRef = useRef<HTMLTextAreaElement>(null)
  const write = () => {
    setSelected('new-agent')
    setContent('---\nname: new-agent\ndescription: Describe when to delegate to this specialist.\n---\n' + (description.trim() || 'You are a specialist.') + '\n')
    setRevision(null)
    setMode('edit')
  }
  const edit = () =>
    request.run(async () => {
      if (!active) return
      const result = await request.call('agentPreset.projectRead', { id: active.id })
      if (typeof result.content !== 'string' || typeof result.revision !== 'string')
        throw new Error('Invalid specialist draft')
      if (request.alive.current) {
        setSelected(active.id)
        setContent(result.content)
        setRevision(result.revision)
        setMode('edit')
      }
    })
  const generate = () =>
    request.run(async () => {
      if (!description.trim()) throw new Error('Describe the specialist first.')
      const result = await request.call('agentPreset.projectGenerate', { description })
      if (!text(result.id) || typeof result.content !== 'string')
        throw new Error('Invalid generated specialist')
      if (request.alive.current) {
        setSelected(text(result.id))
        setContent(result.content)
        setRevision(null)
        setMode('edit')
      }
    })
  const save = () =>
    request.run(async () => {
      await request.call('agentPreset.projectWrite', {
        id: revision === null ? '' : selected,
        content,
        revision,
      })
      if (!request.alive.current) return
      setFilter('')
      setDescription('')
      setMode('list')
      await load()
    })
  return (
    <div
      className="specialists"
      onKeyDown={(event) => {
        if (
          !event.nativeEvent.isComposing && !event.ctrlKey && !event.altKey && !event.metaKey &&
          event.key.toLowerCase() === 'g' &&
          mode === 'list' &&
          !(event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) &&
          !request.busy
        ) {
          event.preventDefault()
          if (!rows.length) promptRef.current?.focus()
          else setMode('generate')
        }
      }}
    >
      <WorkspaceHeading title="Project agents" description={PAGE_NOTES.agents}>
        <button className="workspace-scope" type="button" disabled={request.busy} title={snap.cwd} aria-label={'Change workspace… ' + snap.cwd} onClick={() => store.chooseWorkspace()}>
          <T3Icon name="folder" /><span>{snap.cwd.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, '~')}</span><T3Icon name="chevronDown" size={13} />
        </button>
        {mode === 'list' && rows.length > 0 &&
          <button type="button" className="btn btn--solid studio-primary" disabled={request.busy} onClick={() => setMode('generate')}><T3Icon name="plus" />New agent</button>}
      </WorkspaceHeading>
      <Feedback {...request} />
      {mode === 'generate' || (mode === 'list' && !rows.length) ? (
        <>
          <form className="workspace-draft" onSubmit={event => { event.preventDefault(); if (!request.busy && description.trim()) void generate() }}>
            <label htmlFor="agent-description">What should this agent do?</label>
            <textarea id="agent-description" ref={promptRef} rows={3} disabled={request.busy} value={description}
              onChange={event => setDescription(event.target.value)} placeholder="Describe its role, when to use it and what it should deliver…" />
            <div className="workspace-draft__bar">
              <button type="button" className="workspace-link" disabled={request.busy} onClick={write}><T3Icon name="squarePen" />Write instructions</button>
              <div className="workspace-buttons">
                {rows.length > 0 && <button type="button" className="btn" disabled={request.busy} onClick={() => setMode('list')}>Cancel</button>}
                <button type="submit" className="btn btn--solid studio-primary" disabled={request.busy || !description.trim()}>
                  <T3Icon name="sparkles" />{request.busy && loaded ? 'Drafting…' : 'Draft agent'}
                </button>
              </div>
            </div>
          </form>
          <WorkspaceStarters items={agentStarters} busy={request.busy} onPick={item => {
            setDescription(item.prompt)
            promptRef.current?.focus()
          }} />
        </>
      ) : mode === 'edit' ? (
        <form className="studio-form agent-editor" onSubmit={event => { event.preventDefault(); if (!request.busy) void save() }}>
          <label>
            Instructions · {selected}
            <textarea
              className="studio-source"
              rows={18}
              disabled={request.busy}
              value={content}
              onChange={(event) => setContent(event.target.value)}
            />
          </label>
          <p className="studio-muted">
            The name and description are exposed to the model for delegation. Full instructions load
            when used.
          </p>
          <div className="studio-actions">
            <button type="button" className="btn" disabled={request.busy} onClick={() => setMode('list')}>
              Cancel
            </button>
            <button type="submit" className="btn btn--solid studio-primary" disabled={request.busy}>
              Save agent
            </button>
          </div>
        </form>
      ) : (
        <>
          <ListFilter label="Filter agents by name or description" value={filter} onChange={setFilter} total={rows.length} count={matches.length} />
          {active && <div className="studio-split">
            <nav aria-label="Project agents">
              {matches.map((row) => (
                <button
                  type="button"
                  key={row.id}
                  aria-current={row.id === active?.id || undefined}
                  className={row.id === active?.id ? 'is-selected' : ''}
                  disabled={request.busy}
                  onClick={() => setSelected(row.id)}
                >
                  {row.id}
                  {row.error ? <span className="agent-list__warn" title={row.error} aria-label="Needs fixing"><Icon name="warning" size={13} /></span> : null}
                </button>
              ))}
            </nav>
            <section className="agent-detail">
              <div className="agent-detail__heading"><h3>{active.id}</h3></div>
                  <div className="studio-label">When to delegate</div>
                  <p>{active.description}</p>
                  {active.error && <p role="alert">{active.error}</p>}
                  <p className="studio-muted">Project agent · .xerxes/agents</p>
                  <button type="button" className="btn btn--solid" disabled={request.busy || !!active.error} onClick={() => {
                    window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: 'Ask the ' + active.id + ' agent to ' }))
                    open(null)
                  }}>Use in conversation <Icon name="arrow" size={12} /></button>
                  <button type="button" className="btn" disabled={request.busy} onClick={() => void edit()}>
                    Edit instructions
                  </button>
            </section>
          </div>}
        </>
      )}
    </div>
  )
}

export type AcpCustomizeTab = 'skills' | 'commands' | 'capabilities'

export interface AcpCustomizePanelProps {
  readonly snap: Snapshot
  readonly binding: AcpSessionBinding
  readonly initialTab?: AcpCustomizeTab
  readonly onDisconnect?: () => Promise<boolean> | boolean
  readonly onInsertCommand?: (command: string) => void
  readonly onApplyLaunchOptions?: (options: {
    readonly additionalDirectories: readonly string[]
    readonly agent: string
    readonly sandbox: boolean
  }) => Promise<boolean> | boolean
}

/**
 * Claude Code-style Customize surface for an active external ACP runtime.
 * Automatically surfaces the connected runtime's discovered skills, commands,
 * models, modes, config options, and capabilities (`acp.catalog` + `snap.acpBinding`)
 * while completely isolating away Xerxes native skills (`immortals-*`, Learned, etc.).
 */
export function AcpCustomizePanel({
  snap,
  binding,
  initialTab = 'skills',
  onDisconnect,
  onInsertCommand,
  onApplyLaunchOptions,
}: AcpCustomizePanelProps): ReactElement {
  const open = useDesktopNavigation()
  const [tab, setTab] = useState<AcpCustomizeTab>(initialTab)
  const [needle, setNeedle] = useState('')
  const [catalog, setCatalog] = useState<AcpCatalogResult | null>(null)
  const [loading, setLoading] = useState(snap.connection === 'online')
  const [disconnecting, setDisconnecting] = useState(false)
  const [sandboxDraft, setSandboxDraft] = useState<boolean>(binding.sandbox === true)
  const [dirsDraft, setDirsDraft] = useState<string[]>([...(binding.additional_directories ?? [])])
  const [dirInput, setDirInput] = useState('')
  const [agentDraft, setAgentDraft] = useState<string>(binding.agent_override ?? '')
  const [applyingLaunch, setApplyingLaunch] = useState(false)
  const [launchError, setLaunchError] = useState('')

  useEffect(() => {
    if (snap.connection !== 'online') return
    let active = true
    setLoading(true)
    void store.loadAcpCatalog({ silent: true })
      .then(result => {
        if (active && result) setCatalog(result)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [snap.connection, snap.cwd, snap.sessionKey, binding.agent_id, binding.external_session_id])

  const effectiveBinding: AcpSessionBinding = catalog?.binding && catalog.binding.agent_id === binding.agent_id
    ? { ...binding, ...catalog.binding }
    : binding
  const bindingDirsKey = (effectiveBinding.additional_directories ?? []).join('\0')
  const bindingSandbox = effectiveBinding.sandbox === true
  const bindingAgentOverride = effectiveBinding.agent_override ?? ''
  useEffect(() => {
    setSandboxDraft(bindingSandbox)
    setDirsDraft(bindingDirsKey ? bindingDirsKey.split('\0') : [])
    setAgentDraft(bindingAgentOverride)
    setLaunchError('')
  }, [effectiveBinding.agent_id, effectiveBinding.external_session_id, bindingDirsKey, bindingSandbox, bindingAgentOverride])
  const resolved = resolveExternalAcpCatalog(effectiveBinding)
  const skills: readonly AcpDiscoveredSkill[] = catalog?.skills.length ? catalog.skills : resolved.skills
  const commands: readonly AcpAvailableCommand[] = catalog?.commands.length ? catalog.commands : resolved.commands
  const discoveryStatus = loading && snap.connection === 'online' ? (
    <div className="studio-progress" role="status"><span className="studio-spinner" />Discovering {effectiveBinding.name} features…</div>
  ) : null
  const capabilities: AcpRuntimeCapabilities | undefined = catalog?.capabilities ?? effectiveBinding.capabilities
  const configOptions: readonly AcpConfigOption[] = catalog?.config_options.length
    ? catalog.config_options
    : (effectiveBinding.config_options ?? [])

  const query = needle.trim().toLowerCase()
  const filteredSkills = query
    ? skills.filter(skill =>
        skill.name.toLowerCase().includes(query)
        || (skill.description?.toLowerCase().includes(query) ?? false)
        || (skill.source?.toLowerCase().includes(query) ?? false)
        || (skill.path?.toLowerCase().includes(query) ?? false),
      )
    : skills
  const filteredCommands = query
    ? commands.filter(cmd =>
        cmd.name.toLowerCase().includes(query)
        || (cmd.description?.toLowerCase().includes(query) ?? false)
        || (cmd.source?.toLowerCase().includes(query) ?? false)
        || (cmd.input_hint?.toLowerCase().includes(query) ?? false),
      )
    : commands

  const insertInChat = (slashCommand: string): void => {
    const clean = slashCommand.startsWith('/') ? slashCommand : `/${slashCommand}`
    if (onInsertCommand) {
      onInsertCommand(clean)
      return
    }
    window.dispatchEvent(new CustomEvent('xerxes:insert-command', { detail: clean }))
    open(null)
  }

  const switchToXerxes = async (): Promise<void> => {
    if (disconnecting || snap.acpConnecting) return
    setDisconnecting(true)
    try {
      await (onDisconnect ? onDisconnect() : store.disconnectAcpAgent())
    } finally {
      setDisconnecting(false)
    }
  }

  const versionText = effectiveBinding.agent_version
    ? effectiveBinding.agent_version.startsWith('v')
      ? effectiveBinding.agent_version
      : `v${effectiveBinding.agent_version}`
    : ''
  const activeModel = activeAcpModelKnown(effectiveBinding)
  const activeThinking = activeAcpThoughtLevelLabel(effectiveBinding)
  const activeMode = effectiveBinding.modes?.length ? activeAcpModeLabel(effectiveBinding) : null
  const extraConfigs = extraAcpConfigOptions(effectiveBinding)
  const extraConfigIds = new Set(extraConfigs.map(opt => opt.id))
  const standardConfigIds = new Set([
    (effectiveBinding.model_config_id ?? 'model').trim().toLowerCase(),
    'model',
    (effectiveBinding.thought_level_config_id ?? 'thought_level').trim().toLowerCase(),
    'thought_level',
    (effectiveBinding.mode_config_id ?? 'mode').trim().toLowerCase(),
    'mode',
  ])
  const otherConfigs = configOptions.filter(opt => {
    if (extraConfigIds.has(opt.id)) return false
    const id = opt.id.trim().toLowerCase()
    const cat = opt.category?.trim().toLowerCase() ?? ''
    if (standardConfigIds.has(id) || cat === 'model' || cat === 'thought_level' || cat === 'mode') return false
    return opt.type !== 'select' && opt.type !== 'boolean'
  })
  const controlsDisabled = snap.connection !== 'online' || snap.turnActive || Boolean(snap.acpConnecting)
  const supportsLaunchOptions =
    effectiveBinding.provider === 'antigravity' || capabilities?.session.additional_directories === true
  const launchDirty =
    sandboxDraft !== bindingSandbox
    || agentDraft.trim() !== bindingAgentOverride
    || dirsDraft.join('\0') !== bindingDirsKey
  const mcpServerNames = effectiveBinding.mcp_server_names ?? []

  const addExtraDir = (): void => {
    const clean = dirInput.trim()
    if (!clean) return
    if (!dirsDraft.includes(clean)) {
      setDirsDraft(prev => [...prev, clean])
    }
    setDirInput('')
  }

  const removeExtraDir = (targetDir: string): void => {
    setDirsDraft(prev => prev.filter(dir => dir !== targetDir))
  }

  const applyLaunchOptions = async (): Promise<void> => {
    if (applyingLaunch || controlsDisabled) return
    setApplyingLaunch(true)
    setLaunchError('')
    try {
      const nextAgent = agentDraft.trim()
      const ok = onApplyLaunchOptions
        ? await onApplyLaunchOptions({
            additionalDirectories: dirsDraft,
            sandbox: sandboxDraft,
            agent: nextAgent,
          })
        : await store.connectAcpAgent(effectiveBinding.agent_id, undefined, {
            ...(effectiveBinding.current_mode ? { modeId: effectiveBinding.current_mode } : {}),
            ...(effectiveBinding.external_session_id ? { resumeSessionId: effectiveBinding.external_session_id } : {}),
            additionalDirectories: dirsDraft,
            sandbox: sandboxDraft,
            agent: nextAgent,
          })
      if (!ok) {
        setLaunchError(`Could not reconnect ${effectiveBinding.name} with the updated launch options.`)
      }
    } catch (error) {
      setLaunchError(desktopError(error))
    } finally {
      setApplyingLaunch(false)
    }
  }

  const capabilityFlag = (label: string, supported: boolean): ReactElement => (
    <div className="acp-cap-row" key={label} data-supported={supported ? 'true' : 'false'}>
      <span className="acp-cap-row__label">{label}</span>
      <span className="acp-cap-row__value">
        <span className="acp-cap-row__dot" aria-hidden="true" />
        <span>{supported ? 'Supported' : 'Not advertised'}</span>
      </span>
    </div>
  )

  return (
    <div className="studio-form acp-customize" data-provider={effectiveBinding.provider}>
      <header className="acp-customize__head">
        <div className="acp-customize__heading">
          <h1>Customize</h1>
          <span className="acp-customize__runtime-pill" data-provider={effectiveBinding.provider}>
            <RuntimeBrandIcon provider={effectiveBinding.provider} size={14} />
            <span>
              {effectiveBinding.name} {transportBadgeLabel(effectiveBinding.transport)}
              {versionText ? ` · ${versionText}` : ''}
            </span>
          </span>
        </div>
        <button
          type="button"
          className="btn acp-customize__switch"
          disabled={disconnecting || Boolean(snap.acpConnecting)}
          onClick={() => void switchToXerxes()}
        >
          {disconnecting ? 'Switching…' : 'Switch to Xerxes'}
        </button>
      </header>

      <div className="acp-customize__bar">
        <div
          className="acp-customize__tabs"
          role="tablist"
          aria-label={`${effectiveBinding.name} runtime views`}
          onKeyDown={event => {
            const order: readonly AcpCustomizeTab[] = ['skills', 'commands', 'capabilities']
            if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') return
            event.preventDefault()
            const cur = order.indexOf(tab)
            const next = event.key === 'Home' ? 0 : event.key === 'End' ? order.length - 1 : event.key === 'ArrowRight' ? (cur + 1) % order.length : (cur <= 0 ? order.length - 1 : cur - 1)
            setTab(order[next]!)
            setNeedle('')
            event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
          }}
        >
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'skills'}
            tabIndex={tab === 'skills' ? 0 : -1}
            className={`acp-customize__tab${tab === 'skills' ? ' is-selected' : ''}`}
            onClick={() => { setTab('skills'); setNeedle('') }}
          >
            <span>Skills</span>
            <span className="acp-customize__count">{skills.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'commands'}
            tabIndex={tab === 'commands' ? 0 : -1}
            className={`acp-customize__tab${tab === 'commands' ? ' is-selected' : ''}`}
            onClick={() => { setTab('commands'); setNeedle('') }}
          >
            <span>Commands</span>
            <span className="acp-customize__count">{commands.length}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'capabilities'}
            tabIndex={tab === 'capabilities' ? 0 : -1}
            className={`acp-customize__tab${tab === 'capabilities' ? ' is-selected' : ''}`}
            onClick={() => { setTab('capabilities'); setNeedle('') }}
          >
            <span>Capabilities</span>
          </button>
        </div>

        {tab !== 'capabilities' && (
          <label className="acp-catalog__search">
            <Icon name="search" size={13} />
            <input
              type="search"
              aria-label={`Search ${effectiveBinding.name} ${tab}`}
              placeholder="Search"
              spellCheck={false}
              value={needle}
              onChange={event => setNeedle(event.target.value)}
            />
          </label>
        )}
      </div>

      {tab === 'skills' && (
        <div className="acp-customize__pane" role="tabpanel" aria-label={`${effectiveBinding.name} skills`}>
          {discoveryStatus && !skills.length ? discoveryStatus : filteredSkills.length === 0 ? (
            <Empty>
              {query
                ? `No skills match “${needle.trim()}”.`
                : `No skills discovered from ${effectiveBinding.name} in this workspace yet.`}
            </Empty>
          ) : (
            <div className="acp-customize__list" role="list">
              {filteredSkills.map(skill => {
                const slash = skill.slash_command?.startsWith('/') ? skill.slash_command : `/${skill.name}`
                return (
                  <div className="acp-customize__row" role="listitem" key={skill.name}>
                    <span className="acp-customize__icon" aria-hidden="true">
                      <Icon name="spark" size={14} />
                    </span>
                    <div className="acp-customize__body">
                      <div className="acp-customize__row-top">
                        <strong className="acp-customize__name">{skill.name}</strong>
                        {skill.source && <span className="acp-customize__source">{skill.source}</span>}
                      </div>
                      <p className="acp-customize__desc" title={skill.path || skill.description || slash}>
                        {skill.description || skill.path || `Use ${slash} in chat`}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="acp-customize__use"
                      onClick={() => insertInChat(slash)}
                    >
                      Use in chat
                    </button>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {tab === 'commands' && (
        <div className="acp-customize__pane" role="tabpanel" aria-label={`${effectiveBinding.name} commands`}>
          {discoveryStatus && !commands.length ? discoveryStatus : filteredCommands.length === 0 ? (
            <Empty>
              {query
                ? `No commands match “${needle.trim()}”.`
                : `No slash commands advertised by ${effectiveBinding.name} yet.`}
            </Empty>
          ) : (
            <div className="acp-customize__list" role="list">
              {filteredCommands.map(cmd => {
                const slash = `/${cmd.name}`
                return (
                  <div className="acp-customize__row" role="listitem" key={cmd.name}>
                    <span className="acp-customize__icon" aria-hidden="true">
                      <Icon name="terminal" size={14} />
                    </span>
                    <div className="acp-customize__body">
                      <div className="acp-customize__row-top">
                        <strong className="acp-customize__name">{slash}</strong>
                        <span className="acp-customize__source">{cmd.source || effectiveBinding.name}</span>
                        {cmd.input_hint && <span className="acp-customize__hint">{cmd.input_hint}</span>}
                      </div>
                      <p className="acp-customize__desc" title={cmd.description || slash}>
                        {cmd.description || `${effectiveBinding.name} slash command`}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="acp-customize__use"
                      onClick={() => insertInChat(slash)}
                    >
                      Use in chat
                    </button>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {tab === 'capabilities' && (
        <div className="acp-customize__pane acp-customize__caps" role="tabpanel" aria-label={`${effectiveBinding.name} capabilities`}>
          <section className="acp-cap-section">
            <h3>Runtime</h3>
            <div className="acp-cap-group">
              <div className="acp-cap-row">
                <span className="acp-cap-row__label">Agent</span>
                <span className="acp-cap-row__value">
                  {effectiveBinding.agent_title || effectiveBinding.name}
                  {versionText ? ` · ${versionText}` : ''}
                </span>
              </div>
              <div className="acp-cap-row">
                <span className="acp-cap-row__label">Transport</span>
                <span className="acp-cap-row__value">{transportBadgeLabel(effectiveBinding.transport)}</span>
              </div>
              {effectiveBinding.external_session_id && (
                <div className="acp-cap-row">
                  <span className="acp-cap-row__label">Session</span>
                  <span className="acp-cap-row__value acp-cap-row__mono" title={effectiveBinding.external_session_id}>
                    {effectiveBinding.external_session_id.slice(0, 12)}
                  </span>
                </div>
              )}
            </div>
          </section>

          <section className="acp-cap-section">
            <h3>Models & controls</h3>
            <div className="acp-cap-group">
              <div className="acp-cap-row">
                <span className="acp-cap-row__label">Models</span>
                <span className="acp-cap-row__value">
                  {effectiveBinding.models?.length
                    ? `${activeModel ?? effectiveBinding.models[0]!.name} · ${effectiveBinding.models.length} available`
                    : `${effectiveBinding.name} managed`}
                </span>
              </div>
              {effectiveBinding.thought_levels && effectiveBinding.thought_levels.length > 0 && (
                <div className="acp-cap-row">
                  <span className="acp-cap-row__label">Thinking level</span>
                  <span className="acp-cap-row__value">
                    {activeThinking} ({effectiveBinding.thought_levels.map(level => level.name).join(', ')})
                  </span>
                </div>
              )}
              {effectiveBinding.modes && effectiveBinding.modes.length > 0 && (
                <div className="acp-cap-row">
                  <span className="acp-cap-row__label">Modes</span>
                  <span className="acp-cap-row__value">
                    {activeMode} ({effectiveBinding.modes.map(mode => mode.name).join(', ')})
                  </span>
                </div>
              )}
              {extraConfigs.map(option => {
                if (option.type === 'boolean') {
                  const enabled = isAcpConfigOptionEnabled(option)
                  return (
                    <div className="acp-cap-row" key={option.id} data-config-id={option.id} data-config-type="boolean">
                      <span className="acp-cap-row__label" title={option.description || option.name}>{option.name}</span>
                      <span className="acp-cap-row__value">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={enabled}
                          aria-label={option.name}
                          className={`acp-cap-toggle${enabled ? ' is-on' : ''}`}
                          disabled={controlsDisabled}
                          onClick={() => void store.setAcpConfigOption(option.id, !enabled)}
                        >
                          <span className="acp-cap-toggle__track" aria-hidden="true">
                            <span className="acp-cap-toggle__thumb" />
                          </span>
                          <span className="acp-cap-toggle__text">{activeAcpConfigOptionLabel(option)}</span>
                        </button>
                      </span>
                    </div>
                  )
                }
                const grouped = groupAcpConfigSelectOptions(option.options)
                const hasNamedGroups = grouped.some(bucket => bucket.group !== null)
                const currentVal = String(option.current_value ?? '')
                return (
                  <div className="acp-cap-row" key={option.id} data-config-id={option.id} data-config-type={option.type}>
                    <span className="acp-cap-row__label" title={option.description || option.name}>{option.name}</span>
                    <span className="acp-cap-row__value">
                      <select
                        className="acp-cap-select"
                        aria-label={option.name}
                        value={currentVal}
                        disabled={controlsDisabled}
                        onChange={event => void store.setAcpConfigOption(option.id, event.target.value)}
                      >
                        {hasNamedGroups
                          ? grouped.map(bucket =>
                              bucket.group ? (
                                <optgroup key={bucket.group} label={bucket.group}>
                                  {bucket.options.map(choice => (
                                    <option key={choice.value} value={choice.value}>{choice.name}</option>
                                  ))}
                                </optgroup>
                              ) : (
                                bucket.options.map(choice => (
                                  <option key={choice.value} value={choice.value}>{choice.name}</option>
                                ))
                              ),
                            )
                          : option.options.map(choice => (
                              <option key={choice.value} value={choice.value}>{choice.name}</option>
                            ))}
                      </select>
                    </span>
                  </div>
                )
              })}
              {otherConfigs.map(option => (
                <div className="acp-cap-row" key={option.id} data-config-id={option.id} data-config-type={option.type}>
                  <span className="acp-cap-row__label">{option.name}</span>
                  <span className="acp-cap-row__value">{String(option.current_value) || option.type}</span>
                </div>
              ))}
            </div>
          </section>

          {supportsLaunchOptions && (
            <section className="acp-cap-section" aria-label="Launch options">
              <h3>Launch options</h3>
              <div className="acp-cap-group">
                <div className="acp-cap-row">
                  <span className="acp-cap-row__label" title="Run Antigravity terminal commands inside a sandbox (--sandbox)">
                    Terminal sandbox
                  </span>
                  <span className="acp-cap-row__value">
                    <button
                      type="button"
                      role="switch"
                      aria-checked={sandboxDraft}
                      aria-label="Terminal sandbox"
                      className={`acp-cap-toggle${sandboxDraft ? ' is-on' : ''}`}
                      disabled={controlsDisabled || applyingLaunch}
                      onClick={() => setSandboxDraft(value => !value)}
                    >
                      <span className="acp-cap-toggle__track" aria-hidden="true">
                        <span className="acp-cap-toggle__thumb" />
                      </span>
                      <span className="acp-cap-toggle__text">{sandboxDraft ? 'On' : 'Off'}</span>
                    </button>
                  </span>
                </div>

                <div className="acp-cap-row acp-cap-row--stack">
                  <div className="acp-cap-row__head">
                    <label htmlFor="acp-launch-add-dir" className="acp-cap-row__label" title="Additional workspace folders passed via --add-dir">
                      Additional directories
                    </label>
                    <span className="acp-cap-row__mono">--add-dir</span>
                  </div>
                  {dirsDraft.length > 0 && (
                    <div className="acp-launch-dirs" role="list" aria-label="Additional directories">
                      {dirsDraft.map(dir => (
                        <span className="acp-launch-chip" role="listitem" key={dir}>
                          <span className="acp-cap-row__mono" title={dir}>{dir}</span>
                          <button
                            type="button"
                            className="acp-launch-chip__rm"
                            aria-label={`Remove ${dir}`}
                            disabled={controlsDisabled || applyingLaunch}
                            onClick={() => removeExtraDir(dir)}
                          >
                            <Icon name="close" size={10} />
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                  <form className="acp-launch-add" onSubmit={event => { event.preventDefault(); addExtraDir() }}>
                    <input
                      id="acp-launch-add-dir"
                      type="text"
                      className="acp-launch-input"
                      aria-label="Add additional directory"
                      placeholder="/path/to/extra-directory"
                      spellCheck={false}
                      value={dirInput}
                      disabled={controlsDisabled || applyingLaunch}
                      onChange={event => setDirInput(event.target.value)}
                    />
                    <button
                      type="submit"
                      className="acp-customize__use"
                      disabled={controlsDisabled || applyingLaunch || !dirInput.trim()}
                    >
                      Add
                    </button>
                  </form>
                </div>

                {effectiveBinding.provider === 'antigravity' && (
                  <div className="acp-cap-row">
                    <label htmlFor="acp-launch-agent" className="acp-cap-row__label" title="Optional Antigravity agent profile passed via --agent">
                      Agent override
                    </label>
                    <span className="acp-cap-row__value">
                      <input
                        id="acp-launch-agent"
                        type="text"
                        className="acp-launch-input acp-launch-input--compact"
                        aria-label="Agent override"
                        placeholder="Default (--agent)"
                        spellCheck={false}
                        value={agentDraft}
                        disabled={controlsDisabled || applyingLaunch}
                        onChange={event => setAgentDraft(event.target.value)}
                      />
                    </span>
                  </div>
                )}

                <div className="acp-launch-footer">
                  <span className="acp-cap-hint">
                    Changes restart the {effectiveBinding.name} process and resume this session.
                  </span>
                  <button
                    type="button"
                    className="btn btn--solid acp-customize__switch"
                    disabled={controlsDisabled || applyingLaunch || !launchDirty}
                    onClick={() => void applyLaunchOptions()}
                  >
                    {applyingLaunch ? 'Reconnecting…' : 'Apply & reconnect'}
                  </button>
                </div>
                {launchError && <p className="studio-error" role="alert">{launchError}</p>}
              </div>
            </section>
          )}

          <section className="acp-cap-section">
            <h3>Prompt capabilities</h3>
            <div className="acp-cap-group">
              {capabilityFlag('Images', capabilities?.prompt.image === true)}
              {capabilityFlag('Embedded context', capabilities?.prompt.embedded_context === true)}
              {capabilityFlag('Audio', capabilities?.prompt.audio === true)}
            </div>
          </section>

          <section className="acp-cap-section">
            <h3>Session capabilities</h3>
            <div className="acp-cap-group">
              {capabilityFlag('Resume', capabilities?.session.resume === true)}
              {capabilityFlag('Load', capabilities?.session.load === true)}
              {capabilityFlag('List', capabilities?.session.list === true)}
              {capabilityFlag('Fork', capabilities?.session.fork === true)}
              {capabilityFlag('Close', capabilities?.session.close === true)}
              {capabilityFlag('Additional directories', capabilities?.session.additional_directories === true)}
            </div>
          </section>

          <section className="acp-cap-section">
            <h3>MCP & authentication</h3>
            <div className="acp-cap-group">
              {capabilityFlag('MCP over HTTP', capabilities?.mcp.http === true)}
              {capabilityFlag('MCP over SSE', capabilities?.mcp.sse === true)}
              <div className="acp-cap-row">
                <span className="acp-cap-row__label">MCP servers</span>
                <span className="acp-cap-row__value">
                  {mcpServerNames.length > 0
                    ? `${mcpServerNames.length} passed through (${mcpServerNames.join(', ')})`
                    : 'None configured in Xerxes'}
                </span>
              </div>
              {capabilities?.auth_methods && capabilities.auth_methods.length > 0 && (
                <div className="acp-cap-row">
                  <span className="acp-cap-row__label">Auth methods</span>
                  <span className="acp-cap-row__value">
                    {capabilities.auth_methods.map(method => method.name).join(', ')}
                  </span>
                </div>
              )}
              {effectiveBinding.provider === 'antigravity' && (
                <p className="acp-cap-hint">
                  Manage Antigravity plugins and external MCP servers with <code>agy plugin</code> or <code>agy mcp</code>.
                </p>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  )
}

function ExtensionsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const externalBinding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  if (externalBinding) {
    return <AcpCustomizePanel snap={snap} binding={externalBinding} />
  }
  return <NativeExtensionsPanel snap={snap} />
}

export function PluginSetup({ path, setPath, busy, offline, browse, create, install }: {
  path: string; setPath(value: string): void; busy: boolean; offline: boolean
  browse?(): void; create(): void; install(): void
}) {
  const disabled = busy || offline || !path.trim()
  return <div className="plugin-setup">
    <form onSubmit={event => { event.preventDefault(); if (!disabled) install() }}>
      <WorkspaceGlyph icon="folderOpen" />
      <div>
        <h3>Install from disk</h3>
        <p>Choose a plugin module you trust.</p>
      </div>
      <div className="plugin-path">
        <input aria-label="Module path" value={path} spellCheck={false} autoComplete="off"
          placeholder="/path/to/plugin.ts" onChange={event => setPath(event.target.value)} />
        {browse && <button type="button" className="btn" disabled={busy} onClick={browse}>Browse…</button>}
      </div>
      <button type="submit" className="btn btn--solid studio-primary" disabled={disabled}>Install plugin</button>
    </form>
    <section>
      <WorkspaceGlyph icon="sparkles" />
      <div>
        <h3>Create a plugin</h3>
        <p>Describe a tool or command and build a plugin bundle with Xerxes.</p>
      </div>
      <button type="button" className="btn" disabled={offline} onClick={create}>
        Open Creator mode <T3Icon name="arrowRight" />
      </button>
    </section>
  </div>
}

function NativeExtensionsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const request = useRequest(snap),
    [catalog, setCatalog] = useState<RpcRecord | null>(null),
    [tab, setTab] = useState<'skills' | 'tools' | 'plugins' | 'learned'>(snap.learningOpen ? 'learned' : 'skills'),
    [detail, setDetail] = useState(''),
    [needle, setNeedle] = useState(''),
    [selectedRecord, setSelectedRecord] = useState<RpcRecord | null>(null),
    [path, setPath] = useState(''),
    [plugins, setPlugins] = useState<RpcRecord[] | null>(null),
    [inspected, setInspected] = useState(''),
    [confirmUninstall, setConfirmUninstall] = useState(''),
    [trustReview, setTrustReview] = useState<readonly string[] | null>(null),
    [trustSummary, setTrustSummary] = useState(''),
    [secretDrafts, setSecretDrafts] = useState<Record<string, { secret: string; value: string }>>({})
  useEffect(() => { if (snap.learningOpen) { setSelectedRecord(null); setTab('learned') } }, [snap.learningOpenRevision])
  useEffect(() => {
    void request.run(async () => {
      const result = await request.call('capabilities.list')
      if (request.alive.current) setCatalog(result)
    })
  }, [])
  const loadPlugins = async () => {
    const result = await request.call('slash', { command: '/plugins list' })
    if (request.alive.current) setPlugins(records(result.inventory))
  }
  useEffect(() => {
    if (tab === 'plugins') void request.run(loadPlugins)
  }, [tab])
  // These ran inside render, so an unexpected daemon shape threw during
  // the render pass and (with no boundary above) blanked the window. The
  // panel now degrades to its own error state instead.
  let list: RpcRecord[] = []
  let catalogError = ''
  try { list = catalog && tab !== 'plugins' && tab !== 'learned' ? records(catalog[tab] ?? []) : [] }
  catch (failure) { catalogError = desktopError(failure) }
  const catalogSearch = useRef<HTMLInputElement>(null)
  const filter = needle.trim().toLowerCase()
  const matches = filter
    ? list.filter(row => [text(row.name), text(row.description), text(row.source)].join(' ').toLowerCase().includes(filter))
    : list
  const available = plugins ?? []
  const visiblePlugins = filter ? available.filter(plugin =>
    [text(plugin.name), text(plugin.description)].join(' ').toLowerCase().includes(filter)) : available
  const skillCount = ((): number | null => {
    try { return catalog ? records(catalog.skills).length : null } catch { return null }
  })()
  return (
    <div className={"studio-form catalog-form" + (tab === "plugins" || tab === "learned" ? " catalog-form--plugins" : "")}>
      <WorkspaceHeading title="Skills & tools" description={PAGE_NOTES.extensions}>
        {tab !== 'learned' && <button type="button" className="btn" onClick={() => { open(null); store.openSettings('mcp') }}>
          <T3Icon name="server" />Manage MCP servers
        </button>}
      </WorkspaceHeading>
      {catalogError && <p className="studio-error" role="alert">This runtime returned a {tab} catalog this app build does not understand. {catalogError}</p>}
      <div className="studio-tabs catalog-tabs" role="group" aria-label="Catalog views">
        {([
          { id: 'skills', label: 'Skills' },
          { id: 'tools', label: 'Tools' },
          { id: 'plugins', label: 'Plugins' },
          { id: 'learned', label: 'Learned' },
        ] as const).map(({ id: name, label }) => (
          <button
            type="button"
            className={name === tab ? 'is-selected' : ''}
            key={name}
            onClick={() => {
              setTab(name)
              setInspected('')
              setConfirmUninstall('')
              setSecretDrafts({})
              setDetail('')
              setSelectedRecord(null)
              setNeedle('')
              setTrustReview(null)
              setTrustSummary('')
              if (name === 'learned') store.openLearning()
            }}
            aria-pressed={name === tab}
          >
            {label}{name === 'skills' && skillCount !== null && <span className="catalog-count"> {skillCount}</span>}{name === 'learned' && <LearnedBadge snap={snap} />}
          </button>
        ))}
      </div>
      {tab !== 'learned' && tab !== 'plugins' && <Feedback {...request} />}
      {tab === 'learned' ? <LearnedPanel snap={snap} /> : tab === 'plugins' ? (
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
              setDetail('')
              const result = await request.call('slash', { command: '/plugins install ' + pluginArgument(path) })
              if (!request.alive.current) return
              setDetail(text(result.output) || 'Plugin installed.')
              await loadPlugins()
            })} />
          <div className="plugin-inventory">
            <div className="history-summary">
              <h3>Installed plugins{plugins && <span className="catalog-count">{plugins.length}</span>}</h3>
              <button type="button" className="btn btn--ghost" disabled={request.busy} aria-label="Refresh plugins"
                title="Refresh plugins" onClick={() => void request.run(loadPlugins)}><T3Icon name="refresh" /></button>
            </div>
            <Feedback {...request} />
            {detail && <div role="status" className="plugin-notice"><Markdown text={detail} /></div>}
            {plugins && !plugins.length && !request.busy && !request.error &&
              <WorkspaceMessage icon="layers" title="No plugins installed">
                Install a module or create a plugin above. You can review its tools and permissions here.
              </WorkspaceMessage>}
            <ListFilter label="Filter plugins" value={needle} onChange={setNeedle} count={visiblePlugins.length} total={available.length} />
            {visiblePlugins.map(plugin => {
              const name = text(plugin.name)
              const expanded = inspected === name
              const status = text(plugin.loadError) ? 'Failed to load' : plugin.trusted === false ? 'Untrusted'
                : plugin.enabled === false ? 'Disabled' : plugin.stale === true ? 'Reload available' : 'Registered'
              const update = (operation: 'enable' | 'disable' | 'reload' | 'uninstall') => void request.run(async () => {
                setDetail('')
                const result = await request.call('slash', { command: '/plugins ' + operation + ' ' + pluginArgument(name) })
                if (!request.alive.current) return
                setDetail(text(result.output))
                if (operation === 'uninstall') {
                  setConfirmUninstall('')
                  setInspected('')
                  setSecretDrafts({})
                }
                await loadPlugins()
              })
              return <article className="plugin-entry" key={name}>
                <div className="history-row">
                  <WorkspaceGlyph icon="layers" />
                  <div className="history-row__body">
                    <div className="history-row__title">{name}</div>
                    <div className="history-row__meta"><span>{status}</span>{text(plugin.description)}</div>
                  </div>
                  <button type="button" className="btn" aria-expanded={expanded} onClick={() => {
                    setInspected(expanded ? '' : name)
                    setSecretDrafts({})
                  }}>{expanded ? 'Hide details' : 'Inspect'}</button>
                </div>
                {expanded && <div className="plugin-details">
                  <Markdown text={pluginDetail(plugin)} />
                  {typeof plugin.enabled === 'boolean' && <div className="workspace-buttons">
                    <button type="button" className="btn" disabled={request.busy} onClick={() => update(plugin.enabled ? 'disable' : 'enable')}>
                      {plugin.enabled ? 'Disable' : 'Enable'}
                    </button>
                    <button type="button" className="btn" disabled={request.busy} onClick={() => update('reload')}>Reload</button>
                    <button type="button" className="btn btn--danger" disabled={request.busy} onClick={() => setConfirmUninstall(name)}>Uninstall…</button>
                  </div>}
                  {confirmUninstall === name && <ActionDialog title={'Uninstall ' + name + '?'} destructive
                    confirmLabel="Uninstall plugin" busy={request.busy} busyLabel="Uninstalling…" error={request.error}
                    onCancel={() => setConfirmUninstall('')} onConfirm={() => update('uninstall')}>
                    <p>Xerxes will remove the plugin from its registry. The module file will stay on disk.</p>
                  </ActionDialog>}
                  {pluginSecretNames(plugin).length > 0 && (
                    <form
                      className="plugin-secret"
                      onSubmit={event => {
                        event.preventDefault()
                        const draft = secretDrafts[name] ?? { secret: pluginSecretNames(plugin)[0]!, value: '' }
                        if (!draft.value) return
                        void request.run(async () => {
                          // The value goes only to plugins.secret.set: never a slash command, the transcript or the detail pane.
                          const result = await request.call('plugins.secret.set', { plugin: name, name: draft.secret, value: draft.value })
                          if (request.alive.current) {
                            setSecretDrafts(drafts => ({ ...drafts, [name]: { secret: draft.secret, value: '' } }))
                            setDetail(result.ok === true ? `Stored secret ${draft.secret} for ${name}.` : text(result.error) || 'The secret was not stored.')
                          }
                        })
                      }}
                    >
                      <SelectField
                        ariaLabel={`Secret of ${name}`}
                        listLabel={`Secret of ${name}`}
                        value={secretDrafts[name]?.secret ?? pluginSecretNames(plugin)[0] ?? ''}
                        options={pluginSecretNames(plugin).map(secret => ({ value: secret, label: secret }))}
                        onChange={secret => { setSecretDrafts(drafts => ({ ...drafts, [name]: { secret, value: drafts[name]?.value ?? '' } })) }}
                      />
                      <input
                        type="password"
                        autoComplete="off"
                        aria-label="Secret value"
                        placeholder="Value (never shown again)"
                        value={secretDrafts[name]?.value ?? ''}
                        onChange={event => { const value = event.target.value; setSecretDrafts(drafts => ({ ...drafts, [name]: { secret: drafts[name]?.secret ?? pluginSecretNames(plugin)[0]!, value } })) }}
                      />
                      <button type="submit" className="btn btn--solid" disabled={request.busy || !(secretDrafts[name]?.value)}>Set secret</button>
                    </form>
                  )}
                </div>}
              </article>
            })}
          </div>
        </>
      ) : (
        <>
          <div className="catalog-actions" role="group" aria-label={tab === 'skills' ? 'Skill actions' : 'Tool search'}>
            <div className="catalog-query">
              <T3Icon name="search" size={16} />
              <input ref={catalogSearch} type="search" className="catalog-search" aria-label="Search skills and tools" placeholder={'Search ' + tab + '…'} value={needle} onChange={event => setNeedle(event.target.value)} />
              {filter && <span role="status">{matches.length} of {list.length}</span>}
            </div>
            {tab === 'skills' && list.length > 0 && <button type="button" className="btn" disabled={request.busy} title="Review trusting all discovered skills after their security scans" onClick={() => setTrustReview(list.map(row => text(row.name)).filter(Boolean))}>{filter ? `Trust all ${list.length} skills…` : 'Trust all…'}</button>}
          </div>
          {trustReview && <ActionDialog title={`Trust ${trustReview.length} skills?`} confirmLabel="Trust reviewed skills" busyLabel="Scanning and trusting…" busy={request.busy} onCancel={() => setTrustReview(null)} onConfirm={() => {
            const names = trustReview
            void request.run(async () => {
              const result = await trustAllSkills(names, async name => request.call('slash', { command: '/skills trust ' + pluginArgument(name) }))
              if (request.alive.current) {
                setTrustSummary(`Trusted ${result.trusted.length} of ${names.length} skills.${result.failed.length ? ' Failed: ' + result.failed.map(row => `${row.name} (${row.error})`).join('; ') : ''}`)
                setTrustReview(null)
              }
            })
          }}><p>Each skill’s current contents must pass its security scan. Skills discovered after this review are not included.</p><details><summary>Skills included ({trustReview.length})</summary><pre className="studio-source">{trustReview.join('\n')}</pre></details></ActionDialog>}
          {trustSummary && <p className="studio-muted" role="status">{trustSummary}</p>}
          {catalog && !list.length && <Empty>No {tab} are available in this session.</Empty>}
          {matches.length > 0 && <CapabilityGrid key={tab} rows={matches} tools={tab === 'tools'} onPick={setSelectedRecord} />}
          {list.length > 0 && !matches.length && <Empty>
            <span role="status">No matching {tab}.</span>
            <button type="button" className="btn btn--ghost" onClick={() => { setNeedle(''); catalogSearch.current?.focus() }}>Clear search</button>
          </Empty>}
          {selectedRecord && <CapabilityReader row={selectedRecord} sessionKey={snap.sessionKey} onClose={() => setSelectedRecord(null)}
            {...(tab === 'skills' ? { onUse: () => {
              window.dispatchEvent(new CustomEvent('xerxes:insert-command', { detail: '/skill ' + text(selectedRecord.name) }))
              open(null)
            } } : {})} />}
        </>
      )}
    </div>
  )
}

export function scheduleOptions(current: string) {
  const presets = ['0 8 * * 1-5', '0 2 * * *', '0 * * * *', ...scheduleStarters.map(item => item.schedule)]
  if (!presets.includes(current)) presets.unshift(current)
  return [...new Set(presets)].map(value => ({
    value, label: value === '0 * * * *' ? 'Every hour' : cronInEnglish(value) || 'Custom expression',
  }))
}

function SchedulesPanel({ snap }: { snap: Snapshot }): ReactElement {
  const taskRef = useRef<HTMLTextAreaElement>(null)
  const [showTiming, setShowTiming] = useState(false)
  const [allRuns,setAllRuns]=useState(false)
  const [runNotice,setRunNotice]=useState('')
  const [deliverySchedule,setDeliverySchedule]=useState<string|null>(null)
  const request = useRequest(snap),
    [jobs, setJobs] = useState<RpcRecord[]>([]),
    [loaded, setLoaded] = useState(false),
    [creating, setCreating] = useState(false)
  const [prompt, setPrompt] = useState(''),
    [schedule, setSchedule] = useState('0 8 * * 1-5'),
    [timezone, setTimezone] = useState(Intl.DateTimeFormat().resolvedOptions().timeZone),
    [preview, setPreview] = useState('')
  const historyVersion = useRef(0)
  const [history, setHistory] = useState<RunHistoryPage | null>(null),
    [runResult, setRunResult] = useState<RpcRecord | null>(null),
    [editing, setEditing] = useState<RpcRecord | null>(null)
  const [pendingRemoval, setPendingRemoval] = useState<string | null>(null)
  const load = async () => {
    const result = await request.call('schedule.list')
    const next = records(result.jobs)
    if (request.alive.current) {
      setJobs(next)
      setLoaded(true)
    }
  }
  useEffect(() => {
    void request.run(load)
  }, [])
  const [filter, setFilter] = useState('')
  const query = filter.trim().toLowerCase()
  const matches = jobs.filter(job => [job.name, job.prompt, job.schedule, job.timezone, cronInEnglish(text(job.schedule)),
    job.paused ? 'paused' : 'active', job.execution_state].map(value => text(value)).join(' ').toLowerCase().includes(query))
  const timing = { schedule, timezone }
  const empty = loaded && !jobs.length
  const editingTask = creating || empty
  const viewingHistory = !!(history || allRuns || deliverySchedule)
  const resetDraft = () => {
    setEditing(null)
    setShowTiming(false)
    setPrompt('')
    setSchedule('0 8 * * 1-5')
    setTimezone(Intl.DateTimeFormat().resolvedOptions().timeZone)
    setPreview('')
  }
  const loadHistory = (job: RpcRecord, append = false) => request.run(async () => {
    const version = historyVersion.current
    const last = append ? history?.runs.at(-1) : undefined
    const result = await request.call('run.list', {
      scope: 'workspace', kind: 'schedule', source_id: job.id,
      ...(last ? { before_started_at: last.startedAt, before_id: last.id } : {}),
    })
    if (request.alive.current && version === historyVersion.current) {
      setHistory({ job, runs: [...(append ? history?.runs ?? [] : []), ...records(result.runs)], hasMore: result.has_more === true })
      if (!append) setRunResult(null)
    }
  })
  return (
    <div className="studio-form workspace-schedules">
      {!viewingHistory && <WorkspaceHeading title={editing && creating ? 'Edit schedule' : 'Schedules'} description={PAGE_NOTES.schedules}>
        {!creating && <>
          <button type="button" className="workspace-refresh" aria-label="Refresh schedules" title="Refresh schedules" disabled={request.busy} onClick={() => void request.run(load)}><T3Icon name="refresh" /></button>
          <button type="button" className="btn" onClick={() => setAllRuns(true)}><T3Icon name="timer" />Run history</button>
          {jobs.length > 0 && <button type="button" className="btn btn--solid studio-primary" onClick={() => { resetDraft(); setCreating(true) }}><T3Icon name="plus" />New schedule</button>}
        </>}
      </WorkspaceHeading>}
      <Feedback {...request} />
      {!viewingHistory && runNotice && <p role="status">{runNotice}</p>}
      {deliverySchedule ? <Deliveries key={snap.sessionKey+deliverySchedule} snap={snap} scheduleId={deliverySchedule} close={()=>setDeliverySchedule(null)} /> : allRuns ? <UnifiedRuns key={snap.sessionKey} snap={snap} close={()=>setAllRuns(false)} /> : history ? <RunHistory page={history} result={runResult} busy={request.busy}
        onClose={() => { historyVersion.current++; setHistory(null); setRunResult(null) }}
        onCollapse={() => setRunResult(null)}
        onMore={() => void loadHistory(history.job, true)}
        onInspect={run => void request.run(async () => {
          const version = historyVersion.current
          const result = await request.call('run.inspect', { scope: 'workspace', run_id: run.id })
          if (request.alive.current && version === historyVersion.current) setRunResult(record(result.run))
        })}
      /> : editingTask ? (
        <>
        <form className="workspace-draft" onSubmit={event => {
          event.preventDefault()
          if (request.busy || !prompt.trim()) return
          void request.run(async () => {
            if (!preview) {
              const result = await request.call('schedule.preview', timing)
              if (request.alive.current) setPreview(text(result.next_run_at))
              return
            }
            await request.call(
              editing ? 'schedule.update' : 'schedule.create',
              editing
                ? {
                    ...timing,
                    prompt,
                    paused: editing.paused,
                    schedule_id: editing.id,
                    revision: editing.revision,
                  }
                : {
                    ...timing,
                    prompt,
                    paused: false,
                    deliver: 'workspace',
                    target: 'independent',
                  },
            )
            if (request.alive.current) {
              setCreating(false)
              resetDraft()
              setFilter('')
              await load()
            }
          })
        }}>
          <label htmlFor="schedule-task">What should run on a schedule?</label>
          <textarea id="schedule-task" ref={taskRef} disabled={request.busy} rows={3} value={prompt}
            onChange={event => { setPrompt(event.target.value); setPreview('') }}
            placeholder="Describe a recurring task, like checking last night’s test results…" />
          <div className="workspace-draft__bar">
            <div className="workspace-buttons">
              <T3Icon name="alarmClock" />
              <SelectField id="schedule-preset-select" listLabel="Schedule presets" ariaLabel="Schedule" disabled={request.busy}
                value={schedule} options={scheduleOptions(schedule)} onChange={next => { setSchedule(next); setPreview('') }} />
              <button type="button" className="workspace-link" aria-expanded={showTiming} aria-controls="schedule-timing"
                title="Edit time zone and cron expression" onClick={() => setShowTiming(value => !value)}>
                {timezone || 'Time zone'}<T3Icon name="sliders" size={14} />
              </button>
            </div>
            <div className="workspace-buttons">
              {creating && <button type="button" className="btn" disabled={request.busy} onClick={() => { setCreating(false); resetDraft() }}>Cancel</button>}
              <button type="submit" disabled={request.busy || !prompt.trim() || !timezone.trim() || !schedule.trim()} className="btn btn--solid studio-primary">
                {preview ? (editing ? 'Save schedule' : 'Create schedule') : 'Preview schedule'}<T3Icon name="arrowRight" />
              </button>
            </div>
          </div>
          <div id="schedule-timing" hidden={!showTiming}>
            <label>Cron expression<input disabled={request.busy} value={schedule} spellCheck={false} onChange={event => { setSchedule(event.target.value); setPreview('') }} placeholder="0 8 * * 1-5" /></label>
            <label>Time zone<input disabled={request.busy} spellCheck={false} value={timezone} onChange={event => { setTimezone(event.target.value); setPreview('') }} placeholder="Europe/Amsterdam" /></label>
          </div>
          {preview && <p className="workspace-preview" role="status">Next run at {scheduleTime(preview, timezone)}. Results stay in this workspace.</p>}
        </form>
        {!editing && <WorkspaceStarters items={scheduleStarters} busy={request.busy} caption={item => cronInEnglish(item.schedule)}
          onPick={item => {
            setPrompt(item.prompt)
            setSchedule(item.schedule)
            setPreview('')
            taskRef.current?.focus()
          }} />}
        </>
      ) : (
        <>
          <ListFilter label="Filter schedules by task, time or status" value={filter} onChange={setFilter} count={matches.length} total={jobs.length} />
          {matches.map((job) => (
            <div className="studio-item schedule-row" key={text(job.id)} {...(job.paused ? { 'data-paused': 'true' } : {})}>
              {/* The heading was the whole prompt, the schedule was a raw
                  cron expression, and an empty execution_state left a
                  dangling separator at the end of the line. */}
              <div>
                <strong title={text(job.name) || text(job.prompt)}>{text(job.name) || text(job.prompt)}</strong>
                {text(job.name) && text(job.prompt) ? <p className="schedule-row__prompt" title={text(job.prompt)}>{text(job.prompt)}</p> : null}
                <p>
                  {[cronInEnglish(text(job.schedule)), text(job.timezone), job.paused ? 'Paused' : text(job.execution_state)].filter(Boolean).join(' · ')}
                </p>
                <small title={text(job.schedule)}>
                  {job.paused ? 'Paused. It will not run until you resume it.'
                    : text(job.next_run_at) ? `Next: ${scheduleTime(text(job.next_run_at), text(job.timezone))}`
                    : 'Next run not scheduled yet'}
                </small>
              </div>
              <div className="studio-actions">
                <button
                  type="button"
                  disabled={request.busy || job.execution_state === 'running'}
                  onClick={() => {
                    setAllRuns(true)
                    setRunNotice('')
                    void request.run(async () => {
                      try {
                        await request.call('schedule.run', { schedule_id: job.id })
                      } catch (error) {
                        if (desktopError(error) !== `job ${text(job.id)} cancelled by operator`) throw error
                        if (request.alive.current) setRunNotice('Scheduled run cancelled.')
                      }
                      await load()
                    })
                  }}
                >
                  Run now
                </button>
                {text(job.schedule) && (
                  <button
                    type="button"
                    disabled={request.busy}
                    onClick={() => {
                      setEditing(job)
                      setShowTiming(true)
                      setPrompt(text(job.prompt))
                      setSchedule(text(job.schedule))
                      setTimezone(text(job.timezone))
                      setPreview('')
                      setCreating(true)
                    }}
                  >
                    Edit
                  </button>
                )}
                <button
                  type="button"
                  disabled={request.busy}
                  onClick={() =>
                    void request.run(async () => {
                      await request.call(job.paused ? 'schedule.resume' : 'schedule.pause', {
                        schedule_id: job.id,
                      })
                      await load()
                    })
                  }
                >
                  {job.paused ? 'Resume' : 'Pause'}
                </button>
                <button
                  type="button"
                  disabled={request.busy}
                  onClick={() => void loadHistory(job)}
                >
                  History
                </button>
                <button type="button" disabled={request.busy} onClick={()=>setDeliverySchedule(text(job.id))}>Deliveries</button>
                <button
                  type="button"
                  className="schedule-row__remove"
                  disabled={request.busy}
                  onClick={() => {
                    setPendingRemoval(text(job.id))
                  }}
                >
                  Remove
                </button>
                {pendingRemoval === text(job.id) && <div className="schedule-confirmation" role="group" aria-label="Confirm schedule removal">
                  <p>Remove this schedule? Running work and retained history are kept.</p>
                  <button type="button" className="btn" disabled={request.busy} onClick={() => setPendingRemoval(null)}>Keep schedule</button>
                  <button type="button" className="btn btn--danger" disabled={request.busy} onClick={() => {
                      void request.run(async () => {
                        await request.call('schedule.remove', {
                          schedule_id: job.id,
                          revision: job.revision,
                        })
                        if (request.alive.current) setPendingRemoval(null)
                        await load()
                      })
                  }}>Confirm removal</button>
                </div>}
              </div>
            </div>
          ))}
        </>
      )}
    </div>
  )
}

const finishedActivityStates = new Set(['completed', 'succeeded', 'failed', 'interrupted', 'cancelled', 'canceled', 'stopped', 'expired', 'archived'])

/** How many finished rows stay visible once nothing is running. */
const RECENT_ACTIVITY = 3

/** Map the daemon's activity states onto the rail's four status colours. */
function activityTone(state: string): string {
  if (['failed', 'error'].includes(state)) return 'failed'
  if (['running', 'working', 'watching', 'cancelling'].includes(state)) return 'working'
  if (['waiting', 'waiting_for_input', 'blocked'].includes(state)) return 'waiting'
  return 'done'
}

export function BackgroundActivity({ rows, renderRow }: {
  rows: readonly RpcRecord[]
  renderRow: (row: RpcRecord) => ReactElement
}): ReactElement {
  // Unknown states remain visible: a new daemon state must not silently hide work.
  const current = rows.filter(row => !finishedActivityStates.has(text(row.state)))
  const finished = rows.filter(row => finishedActivityStates.has(text(row.state)))
  // Claude Code's task list: a "Running N" group and a "Finished N" group, each
  // a fold of cards. Finished stays open while nothing runs, so the panel is
  // never a single closed triangle.
  const failures = finished.filter(row => row.state === 'failed').length
  return <>
    {current.length > 0 && <details className="activity-group-fold" open>
      <summary><Icon name="chevron" size={12} />Running <span>{current.length}</span></summary>
      <div className="activity-group-fold__rows" role="region" aria-label="Running background tasks">{current.map(renderRow)}</div>
    </details>}
    {finished.length > 0 && <details className="activity-group-fold" open={current.length === 0 || finished.length <= RECENT_ACTIVITY}>
      <summary><Icon name="chevron" size={12} />Finished <span>{finished.length}{failures ? ` · ${failures} failed` : ''}</span></summary>
      <div className="activity-group-fold__rows" role="region" aria-label="Finished background tasks" tabIndex={0}>{finished.map(renderRow)}</div>
    </details>}
  </>
}

/**
 * Fallback background-task projection from live transcript blocks when attached
 * to an Antigravity (`agy acp`) session on an older remote daemon that does not
 * yet project AGY `schedule` timers or backgrounded `run_command` tasks into
 * `background.activity`. Never duplicates rows already reported by the daemon.
 */
export function extractAcpBackgroundRowsFromBlocks(
  blocks: readonly Block[],
  existingRows: readonly RpcRecord[],
  turnActive: boolean,
  turnStartedAt?: number | null,
): RpcRecord[] {
  const hasDaemonAgyRows = existingRows.some(
    row => text(row.source) === 'antigravity' || text(row.id).startsWith('agy-task:'),
  )
  if (hasDaemonAgyRows) return []

  const byId = new Map<string, RpcRecord>()
  for (const block of blocks) {
    if (block.kind !== 'tools') continue
    for (const item of block.items) {
      const tail = (item.name || item.verb || '').split(/[.:/]/).pop()?.toLowerCase().trim() ?? ''
      const args = parseArgs(item.input)
      if (tail === 'manage_task') {
        const action = typeof args.Action === 'string' ? args.Action.toLowerCase() : typeof args.action === 'string' ? args.action.toLowerCase() : ''
        const taskId = typeof args.TaskId === 'string' ? args.TaskId.trim() : typeof args.task_id === 'string' ? args.task_id.trim() : ''
        if (action === 'kill' && taskId) {
          const hit = byId.get(`agy-task:${taskId}`)
          if (hit) byId.set(`agy-task:${taskId}`, { ...hit, state: 'cancelled' })
        }
        continue
      }
      if (/^(schedule|manage_schedule|cron|timer)$/.test(tail)) {
        const cronExpr = typeof args.CronExpression === 'string'
          ? args.CronExpression.trim()
          : typeof args.cron_expression === 'string'
            ? args.cron_expression.trim()
            : ''
        const durSec = typeof args.DurationSeconds === 'number' && Number.isFinite(args.DurationSeconds)
          ? args.DurationSeconds
          : typeof args.duration_seconds === 'number' && Number.isFinite(args.duration_seconds)
            ? args.duration_seconds
            : (() => {
                const m = /\bin\s+(\d+)s\b/i.exec(item.arg)
                return m ? Number(m[1]) : null
              })()
        const prompt = (typeof args.Prompt === 'string' && args.Prompt.trim())
          || (typeof args.prompt === 'string' && args.prompt.trim())
          || item.arg.replace(/^in\s+\d+s\s*·\s*/i, '').trim()
          || 'Scheduled timer'
        const taskMatch = /background task with task id:\s*([^\s"'<>]+)/i.exec(item.output)
        const rawTaskId = taskMatch?.[1]?.replace(/[.,;:]+$/, '') || item.id
        const id = `agy-task:${rawTaskId}`
        const isLive = item.state === 'working' || (turnActive && Boolean(cronExpr || durSec !== null))
        const state = item.state === 'failed'
          ? 'failed'
          : isLive
            ? 'scheduled'
            : 'completed'
        const detail = cronExpr
          ? `Antigravity cron · ${cronExpr}`
          : durSec !== null
            ? `Antigravity timer · ${elapsedOf(durSec)}`
            : 'Antigravity schedule'
        byId.set(id, {
          id,
          rawTaskId,
          kind: 'schedule',
          source: 'antigravity',
          synthetic: true,
          title: prompt,
          label: cronExpr || (durSec !== null ? `in ${elapsedOf(durSec)}` : 'Schedule'),
          detail,
          state,
          startedAt: turnStartedAt ?? null,
          endedAt: isLive ? null : Date.now(),
          nextRunAt: null,
          ...(durSec !== null ? { durationSeconds: durSec } : {}),
          ...(cronExpr ? { cronExpression: cronExpr } : {}),
          scope: 'session',
        })
        continue
      }
      if (/^(run_?command|bash|exec_?command)$/.test(tail)) {
        const taskMatch = /background task with task id:\s*([^\s"'<>]+)/i.exec(item.output)
        const isDaemon = args.IsDaemon === true || args.is_daemon === true
        if (!taskMatch && !isDaemon) continue
        const rawTaskId = taskMatch?.[1]?.replace(/[.,;:]+$/, '') || item.id
        const id = `agy-task:${rawTaskId}`
        const cmd = (typeof args.CommandLine === 'string' && args.CommandLine.trim())
          || (typeof args.command === 'string' && args.command.trim())
          || item.arg
          || rawTaskId
        const label = (typeof args.toolSummary === 'string' && args.toolSummary.trim()) || cmd.slice(0, 120)
        byId.set(id, {
          id,
          rawTaskId,
          kind: 'shell',
          source: 'antigravity',
          synthetic: true,
          title: cmd,
          label,
          detail: isDaemon ? 'Antigravity daemon' : 'Antigravity background command',
          state: item.state === 'failed' ? 'failed' : turnActive ? 'running' : 'completed',
          startedAt: turnStartedAt ?? null,
          endedAt: turnActive ? null : Date.now(),
          exitCode: null,
          scope: 'session',
        })
      }
    }
  }
  return [...byId.values()]
}

export const AGY_SCHEDULE_READ_ONLY_NOTICE =
  'Antigravity manages this background task directly. Ask Antigravity in chat to stop it.'

export function ScheduleActivity({
  row,
  online,
  busy,
  onCancel,
  readOnlyNotice,
}: {
  readonly row: RpcRecord
  readonly online: boolean
  readonly busy: boolean
  readonly onCancel?: () => void
  readonly readOnlyNotice?: string
}): ReactElement {
  const [open, setOpen] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const state = text(row.state) || 'scheduled'
  const live = state === 'scheduled' || state === 'running'
  const nextRunIso = text(row.nextRunAt)
  const nextRunMs = nextRunIso ? Date.parse(nextRunIso) : NaN
  const timezone = text(row.timezone) || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
  useEffect(() => {
    if (!live || !Number.isFinite(nextRunMs)) return
    const tick = setInterval(() => {
      if (!pageIsInactive()) setNow(Date.now())
    }, 1000)
    return () => clearInterval(tick)
  }, [live, nextRunMs])
  const remainingSec = Number.isFinite(nextRunMs) ? Math.max(0, Math.ceil((nextRunMs - now) / 1000)) : null
  const timingBadge =
    text(row.cronExpression)
    || (live && remainingSec !== null
      ? (remainingSec > 0 ? `in ${elapsedOf(remainingSec)}` : 'firing…')
      : text(row.label) || (typeof row.durationSeconds === 'number' ? `in ${elapsedOf(row.durationSeconds)}` : state))
  const sourceLabel = text(row.source) === 'antigravity' ? 'Antigravity' : text(row.scope) === 'workspace' ? 'Workspace' : 'Session'
  return (
    <details className="command-activity schedule-activity" data-state={activityTone(state)} open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary title={`${text(row.title)}\n${text(row.detail)}`}>
        <Icon name="chevron" size={12} />
        <span className="command-activity__preview">{text(row.title) || 'Scheduled task'}</span>
        <span className="command-activity__state">{live ? timingBadge : state}</span>
      </summary>
      {open && (
        <div className="command-activity__body">
          <div className="command-activity__command" tabIndex={0}>{text(row.title)}</div>
          <div className="command-activity__foot">
            <span>
              {sourceLabel}
              {text(row.detail) ? ` · ${text(row.detail)}` : ''}
              {nextRunIso && Number.isFinite(nextRunMs) ? ` · next ${scheduleTime(nextRunIso, timezone)}` : ''}
            </span>
            {live && onCancel && (
              <button type="button" disabled={!online || busy} onClick={onCancel}>
                Cancel
              </button>
            )}
            {live && !onCancel && readOnlyNotice && (
              <span className="studio-muted" role="note">{readOnlyNotice}</span>
            )}
          </div>
        </div>
      )}
    </details>
  )
}

/** `backgroundOnly`: the Background tab — every shell and watcher with live output, nothing else. */
export function ActivityPanel({ snap, backgroundOnly = false }: { snap: Snapshot; backgroundOnly?: boolean }): ReactElement {
  const request = useRequest(snap),
    [rows, setRows] = useState<RpcRecord[]>([]),
    [loaded, setLoaded] = useState(false),
    [terminals, setTerminals] = useState(false)
  useEffect(() => {
    let active = true,
      timer: ReturnType<typeof setTimeout> | undefined,
      lastRowsJson = '[]'
    // The periodic refresh must not reuse request.run: that flips the shared busy
    // flag, so an unreserved "Working…" row entered layout every few seconds
    // and re-disabled the row buttons under the pointer.
    const load = async (silent = false) => {
      if (timer) clearTimeout(timer)
      let hasRunning = false
      const fetchRows = async () => {
        const result = await request.call('background.activity')
        const next = records(result.rows)
        hasRunning = next.some(row => row.state === 'running' || row.state === 'watching' || row.state === 'scheduled')
        const nextJson = JSON.stringify(next)
        if (active && (nextJson !== lastRowsJson || !silent)) {
          lastRowsJson = nextJson
          setRows(next)
          setLoaded(true)
        }
      }
      // Out of sight or unfocused, a background refresh skips the runtime call.
      if (silent && pageIsInactive()) { /* skipped while hidden/unfocused */ }
      else if (silent) await fetchRows().catch(() => {})
      else await request.run(fetchRows)
      if (active) {
        if (timer) clearTimeout(timer)
        const nextDelay = hasRunning || snap.turnActive ? 3000 : 15_000
        timer = setTimeout(() => void load(true), nextDelay)
      }
    }
    const unsubscribe = window.xerxes.onEvent(({ type, payload }) => {
      if (type === 'background_changed' && (!payload.session_id || payload.session_id === snap.currentId)) void load()
    })
    const unsubPause = subscribePerfPaused(() => {
      if (!pageIsInactive()) void load(true)
    })
    void load()
    return () => {
      unsubscribe()
      unsubPause()
      active = false
      if (timer) clearTimeout(timer)
    }
  }, [snap.sessionKey, snap.currentId, snap.turnActive])

  const isAgySession =
    snap.acpBinding?.provider === 'antigravity' ||
    snap.savedAcpBinding?.provider === 'antigravity'
  const fallbackAgyRows = isAgySession
    ? extractAcpBackgroundRowsFromBlocks(snap.blocks, rows, snap.turnActive, snap.turnStartedAt)
    : []
  const displayRows = fallbackAgyRows.length > 0 ? [...fallbackAgyRows, ...rows] : rows

  // Same row grammar as the agents above: dot, name, state. These used to
  // be two-line blocks whose second line was a whole sentence from the
  // daemon, so a finished watcher carried more visual weight than a
  // running agent.
  const renderRow = (row: RpcRecord): ReactElement => {
    if (row.kind === 'shell') {
      return <CommandActivity key={text(row.id)} row={row} sessionKey={snap.sessionKey} online={snap.connection === 'online'} />
    }
    if (row.kind === 'schedule') {
      const isAgyManaged =
        isAgySession
        || row.synthetic === true
        || text(row.source) === 'antigravity'
        || text(row.id).startsWith('agy-task:')
      const liveSchedule = row.state === 'scheduled' || row.state === 'running'
      const canCancel = liveSchedule && !isAgyManaged
      const cancelSchedule = () => {
        if (isAgyManaged) return
        void request.run(async () => {
          await request.call('schedule.cancel', { schedule_id: row.id })
        })
      }
      return (
        <ScheduleActivity
          key={text(row.id)}
          row={row}
          online={snap.connection === 'online'}
          busy={request.busy}
          {...(canCancel ? { onCancel: cancelSchedule } : {})}
          {...(liveSchedule && isAgyManaged ? { readOnlyNotice: AGY_SCHEDULE_READ_ONLY_NOTICE } : {})}
        />
      )
    }
    return (
      <div className="railrow railrow--static" data-state={activityTone(text(row.state))} key={text(row.id)} title={[text(row.title), text(row.kind), text(row.detail)].filter(Boolean).join(' · ')}>
        <span className="railrow__dot" aria-hidden="true" />
        <span className="railrow__name">{text(row.title)}</span>
        <span className="railrow__meta">{text(row.state) || text(row.kind)}</span>
        {row.kind === 'watcher' && row.state === 'watching' && (
          <button
            type="button"
            disabled={request.busy}
            onClick={() =>
              void request.run(async () => {
                await request.call('monitor.stop', { monitor_id: row.id })
              })
            }
          >
            Stop watcher
          </button>
        )}
      </div>
    )
  }

  if (backgroundOnly) return <div className="studio-form activity-panel background-panel">
    <Feedback {...request} />
    {displayRows.length > 0
      ? <section className="railcard activity-tasks" aria-label="Background tasks"><BackgroundActivity rows={displayRows} renderRow={renderRow} /></section>
      : loaded && <div className="activity-idle" role="status"><T3Icon name="timer" size={20} /><strong>No background work</strong><p>Shells, timers and watchers the agent starts in the background appear here with their live output.</p></div>}
  </div>
  return (
    <div className="studio-form activity-panel">
      <Feedback {...request} />
      {displayRows.length > 0 && (
        <section className="railcard activity-tasks" aria-label="Background tasks">
          <BackgroundActivity rows={displayRows} renderRow={renderRow} />
        </section>
      )}
      {loaded && !displayRows.length && !snap.fleet.length && !snap.changes.length && (
        <div className="activity-idle" role="status"><T3Icon name="activity" size={20} /><strong>{snap.turnActive ? "Working on your request" : "No active work"}</strong><p>{snap.turnActive ? "Tools and background jobs appear here as they start." : "Agents and background jobs appear here when they run."}</p></div>
      )}
      {/* Zone 3 — one drawer. These were six sibling sections, each
          collapsed, each competing for attention with the live status
          above. They are the things you reach for roughly twice a month;
          one closed row is the honest amount of space for that. */}
      <details className="railcard rail-drawer">
        <summary>
          <T3Icon name="chevronRight" size={13} />
          <span>Terminals, monitors and diagnostics</span>
        </summary>
        <div className="rail-drawer__body">
          <div className="rail-drawer__actions">
            <button type="button" className="activity-terminal" onClick={() => store.setTab('log')}><T3Icon name="fileText" size={14} /><span>Event log</span></button>
            <button type="button" className="activity-terminal" disabled={!snap.currentId} onClick={() => void store.exportSessionTranscript(snap.sessionKey)}><T3Icon name="download" size={14} /><span>Export session log</span></button>
            <button type="button" className="activity-terminal"
              onClick={() => {
                store.loadTerminals()
                setTerminals((value) => !value)
              }}
            >
              <T3Icon name="terminalSquare" size={14} /><span>Open terminals</span>
            </button>
          </div>
          {terminals && <TerminalsCard snap={snap} />}
          <details className="activity-context"><summary>Conversation usage</summary>
          <div className="studio-item">
            <div>
              <strong>Context</strong>
              <p>
                {snap.contextMax
                  ? `${new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(snap.contextTokens ?? 0)} of ${new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(snap.contextMax)} tokens`
                  : 'Usage unavailable'}
              </p>
            </div>
            <button
              type="button"
              disabled={snap.turnActive || !snap.contextTokens}
              onClick={() => {
                void store.submit('/compact')
              }}
            >
              Summarize
            </button>
          </div>
          <button type="button" className="context-breakdown-toggle" aria-expanded={snap.contextMenuOpen} onClick={() => store.toggleContextMenu()}>Estimated token breakdown</button>
          {snap.contextMenuOpen && (snap.contextBreakdownLoading ? <p role="status">Estimating token usage…</p> : snap.contextBreakdown ? <dl className="context-breakdown">
            <dt>System prompt</dt><dd>{snap.contextBreakdown.systemPromptTokens.toLocaleString()}</dd>
            <dt>Tools</dt><dd>{snap.contextBreakdown.toolsTokens.toLocaleString()}</dd>
            <dt>Messages</dt><dd>{snap.contextBreakdown.messagesTokens.toLocaleString()}</dd>
          </dl> : <p role="status">Token breakdown unavailable.</p>)}
          </details>
          <ContextInspectorDisclosure snap={snap} />
          <MonitorsDisclosure snap={snap} />
          {snap.skillSuggestions.length > 0 && (
            <details className="activity-context"><summary>Skills this task used · {snap.skillSuggestions.length}</summary>
              <div className="rail__skills">
                {snap.skillSuggestions.slice(-3).reverse().map(suggestion => (
                  <div className="skillcard" key={suggestion.skillName}>
                    <div className="skillcard__head">
                      <span>{suggestion.skillName}</span>
                      {suggestion.version && <span>v{suggestion.version}</span>}
                    </div>
                    {suggestion.description && <div className="skillcard__desc">{suggestion.description}</div>}
                    <div className="skillcard__meta">
                      {suggestion.toolCount} tool call{suggestion.toolCount === 1 ? '' : 's'}
                      {suggestion.uniqueTools.length ? ` · ${suggestion.uniqueTools.join(', ')}` : ''}
                    </div>
                  </div>
                ))}
              </div>
            </details>
          )}
          {snap.creatorTrace.length > 0 && (
            <details className="activity-context"><summary>Template forge · legacy</summary>
              <div className="rail__creator">
                {snap.creatorTrace.slice(-4).reverse().map((trace, index) => (
                  <div className="creatorrow" key={`${trace.at}:${trace.action}:${index}`}>
                    <span className="creatorrow__state" data-state={trace.status}>{trace.status === 'ok' ? <Icon name="check" size={12} /> : <Icon name="warning" size={12} />}</span>
                    <span className="creatorrow__body">
                      <span>{trace.action} · {trace.name || 'forge'}{trace.version ? `@${trace.version}` : ''}</span>
                      {trace.detail && <span>{trace.detail}</span>}
                    </span>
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

/** Markdown opens rendered (Claude's view mode); anything else as source. */
export const rendersAsDocument = (path: string): boolean => /\.(md|mdx|markdown)$/i.test(path)

/**
 * A leading YAML front matter block, split into its top-level fields (shown
 * as a table above the rendered document, as Claude does) and the body.
 * Nested values are kept as written. Anything that is not a closed `---`
 * block at the very start is body.
 */
export function frontMatter(source: string): { fields: Array<[string, string]>; body: string } {
  const match = /^---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/.exec(source)
  if (!match) return { fields: [], body: source }
  const fields: Array<[string, string]> = []
  for (const line of match[1]!.split(/\r?\n/)) {
    const field = /^([A-Za-z0-9_.-]+):\s?(.*)$/.exec(line)
    if (field) fields.push([field[1]!, field[2]!.trim()])
    else if (fields.length && line.trim()) fields[fields.length - 1]![1] = `${fields[fields.length - 1]![1]} ${line.trim()}`.trim()
  }
  return { fields, body: source.slice(match[0].length) }
}

/** A tool's path as the file tree names it: `./` + workspace-relative. */
export function workspaceFilePath(path: string, cwd: string): string {
  const root = cwd.replace(/\/+$/, '')
  const relative = root && path.startsWith(root + '/') ? path.slice(root.length + 1) : path
  return relative.startsWith('/') || relative.startsWith('./') ? relative : './' + relative
}

/** The file as last read or saved: what the editor's draft is compared against. */
export interface OpenFile { readonly path: string; readonly content: string; readonly version: string | null; readonly truncated: boolean }

/**
 * Unsaved Files edits, by workspace and path. The rail remounts the panel on
 * every tab switch, close, "Add to message" and chat change, and edits held
 * only in its state vanished with it. The kept base version still guards the
 * save, so a file changed on disk meanwhile is a conflict, not an overwrite.
 */
const unsavedFiles = new Map<string, { readonly file: OpenFile; readonly draft: string }>()
const unsavedKey = (cwd: string, path: string): string => `${cwd}\u0000${path}`

export function keepUnsavedFile(cwd: string, file: OpenFile, draft: string): void {
  const key = unsavedKey(cwd, file.path)
  unsavedFiles.delete(key)
  if (draft !== file.content) unsavedFiles.set(key, { file, draft })
}

export function unsavedFile(cwd: string, path: string): { readonly file: OpenFile; readonly draft: string } | undefined {
  return unsavedFiles.get(unsavedKey(cwd, path))
}

/** The most recently edited unsaved file of a workspace, to reopen on remount. */
function lastUnsavedPath(cwd: string): string {
  let path = ''
  for (const [key, { file }] of unsavedFiles) if (key === unsavedKey(cwd, file.path)) path = file.path
  return path
}

export function FilesPanel({ snap, close, target, changes = [], onOpen }: { snap: Pick<Snapshot, 'cwd' | 'sessionKey'> & Partial<Pick<Snapshot, 'storageScope'>>; close: () => void; target?: { readonly path: string; readonly count: number }; changes?: Snapshot['changes']
  /** Open a picked file in its own tab instead of replacing the one shown here. */
  onOpen?: (path: string) => void }): ReactElement {
  const [menuOpen, setMenuOpen] = useState(false)
  const moreRef = useRef<HTMLSpanElement>(null)
  const [actionError, setActionError] = useState('')
  const [pendingSwitchPath, setPendingSwitchPath] = useState<string | null>(null)
  const [changedOpen, setChangedOpen] = useState(false)
  // Shading: narrow card shows only the open file until this flips the tree in; a wide card hides the tree with it.
  const [treeToggled, setTreeToggled] = useState(false)
  // Changed files keyed workspace-relative (no `./`), for badges and folder dots in the tree.
  const changedMap = new Map(changes.map(change => [workspaceFilePath(change.path, snap.cwd).replace(/^\.\//, ''), change.isNew ? 'A' as const : 'M' as const]))
  const [selected, setSelectedPath] = useState(() => target?.path ? workspaceFilePath(target.path, snap.cwd) : lastUnsavedPath(snap.cwd))
  // The path whose Source view is on, and the workbook sheet chosen for a path: both reset with the selection.
  const [sourceOf, setSourceOf] = useState('')
  const [sheetOf, setSheetOf] = useState({ path: '', index: 0 })
  const [rich, setRich] = useState<RichPreview | null>(null)
  const [file, setFile] = useState<OpenFile | null>(() => unsavedFile(snap.cwd, selected)?.file ?? null)
  const [draft, setDraft] = useState(() => unsavedFile(snap.cwd, selected)?.draft ?? '')
  const [previewError, setPreviewError] = useState('')
  const [save, setSave] = useState<{ state: 'idle' | 'saving' | 'saved' } | { state: 'error'; message: string; conflict: boolean }>({ state: 'idle' })
  const [reload, setReload] = useState(0)
  const selection = useRef({ path: selected, sessionKey: snap.sessionKey, cwd: snap.cwd })
  if (selection.current.path !== selected || selection.current.sessionKey !== snap.sessionKey || selection.current.cwd !== snap.cwd) {
    selection.current = { path: selected, sessionKey: snap.sessionKey, cwd: snap.cwd }
  }
  useEffect(() => () => { selection.current = { ...selection.current } }, [])
  useEffect(() => {
    if (!menuOpen || typeof document === 'undefined' || typeof window === 'undefined') return
    moreRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus()
    const onOutside = (event: MouseEvent): void => {
      if (event.target instanceof Node && !moreRef.current?.contains(event.target)) setMenuOpen(false)
    }
    const onEscape = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        setMenuOpen(false)
        moreRef.current?.querySelector('button')?.focus()
      }
    }
    document.addEventListener('mousedown', onOutside)
    window.addEventListener('keydown', onEscape, true)
    return () => {
      document.removeEventListener('mousedown', onOutside)
      window.removeEventListener('keydown', onEscape, true)
    }
  }, [menuOpen])
  const dirty = file !== null && draft !== file.content
  const view = renderedViewOf(selected)
  const serverRendered = view !== undefined && view !== 'markdown'
  // A table, SVG or page with unsaved edits stays in Source view until they are saved or reverted.
  const source = Boolean(selected) && (sourceOf === selected || (serverRendered && unsavedFile(snap.cwd, selected) !== undefined))
  const serverSource = source && serverRendered
  const sheet = sheetOf.path === selected ? sheetOf.index : 0
  /** Leaving a file with unsaved edits asks first inline (never blocking window.confirm). */
  const commitSelected = (path: string): void => {
    if (file) keepUnsavedFile(snap.cwd, file, file.content)
    setPendingSwitchPath(null)
    setSelectedPath(path)
  }
  const setSelected = (path: string): void => {
    if (path === selected) return
    if (dirty) {
      setPendingSwitchPath(path)
      return
    }
    commitSelected(path)
  }
  /** A file picked in the tree or the changed list: always return from narrow tree view even if re-picking current file. */
  const pick = (path: string): void => {
    setTreeToggled(false)
    if (path && onOpen && path !== selected) onOpen(path)
    else setSelected(path)
  }
  useEffect(() => { if (target?.path) setSelected(workspaceFilePath(target.path, snap.cwd)) }, [target?.count])
  useEffect(() => { setSave({ state: 'idle' }); setActionError(''); setPendingSwitchPath(null); setMenuOpen(false) }, [selected])
  useEffect(() => { if (file) keepUnsavedFile(snap.cwd, file, draft) }, [file, draft, snap.cwd])
  useEffect(() => {
    let current = true
    setPreviewError('')
    // Reopened with edits still unsaved: show those, not the file on disk.
    const kept = selected ? unsavedFile(snap.cwd, selected) : undefined
    if (kept) {
      setRich(null)
      setFile(kept.file)
      setDraft(kept.draft)
      return
    }
    // Choosing another sheet keeps the workbook on screen until that sheet arrives.
    setRich(previous => previous?.kind === 'sheet' && previous.path === selected ? previous : null)
    setFile(null)
    if (selected) void requestPreview(window.xerxes, snap.sessionKey, selected, { source: serverSource, sheet })
      .then(reply => {
        if (!current) return
        setRich(reply.rich ?? null)
        if (reply.file) { setFile(reply.file); setDraft(reply.file.content) }
      })
      .catch(error => { if (current) { setRich(null); setPreviewError(desktopError(error)) } })
    return () => { current = false }
  }, [selected, snap.sessionKey, snap.cwd, reload, serverSource, sheet])
  const editable = file !== null && !file.truncated && file.version !== null
  const readOnlyReason = file === null || rich ? '' : file.truncated ? 'Only the first 128 KB is shown, so this file is read-only here.' : file.version === null ? 'Update the workspace runtime to edit files here.' : ''
  const saveFile = async (): Promise<void> => {
    if (!file || !editable || !dirty || save.state === 'saving') return
    const content = draft
    const savingSelection = selection.current
    setSave({ state: 'saving' })
    try {
      const result = await desktopCall(window.xerxes, snap.sessionKey, 'workspace.fileWrite', { path: file.path, content, base_version: file.version })
      if (selection.current !== savingSelection) return
      if (result.ok === true && typeof result.version === 'string') {
        setFile({ ...file, content, version: result.version })
        setSave({ state: 'saved' })
      } else setSave({ state: 'error', message: text(result.error) || 'The file could not be saved.', conflict: result.conflict === true })
    } catch (error) {
      if (selection.current !== savingSelection) return
      setSave({ state: 'error', message: desktopError(error), conflict: false })
    }
  }
  /** Ruff on the workspace's machine; the result replaces the draft (unsaved) so Revert and undo still apply. */
  const [formatting, setFormatting] = useState(false)
  const formatFile = async (): Promise<void> => {
    if (!file || !editable || formatting || !/\.pyi?$/.test(selected)) return
    const formatSelection = selection.current, source = draft
    setFormatting(true)
    try {
      const result = await desktopCall(window.xerxes, snap.sessionKey, 'code.format', { path: file.path, text: source })
      if (selection.current !== formatSelection) return
      const formatted = result.text
      if (typeof formatted === 'string' && formatted !== source) {
        // A slow formatter must not overwrite edits made while it ran.
        setDraft(current => current === source ? formatted : current)
      }
    } catch (error) {
      if (selection.current === formatSelection) setSave({ state: 'error', message: desktopError(error), conflict: false })
    } finally { setFormatting(false) }
  }
  const [needle, setNeedle] = useState('')
  const [debouncedNeedle, setDebouncedNeedle] = useState('')
  useEffect(() => {
    const trimmed = needle.trim()
    if (!trimmed) {
      setDebouncedNeedle('')
      return
    }
    const timer = setTimeout(() => setDebouncedNeedle(trimmed), 160)
    return () => clearTimeout(timer)
  }, [needle])
  const isDocument = rendersAsDocument(selected)
  const selectedName = selected.split('/').at(-1) || selected
  const menuFileActions = (
    <FileActions
      path={selected}
      cwd={snap.cwd}
      remote={Boolean(snap.storageScope?.startsWith('ssh:'))}
      onError={setActionError}
      onAction={() => setMenuOpen(false)}
    />
  )
  const unavailableFileActions = (
    <FileActions
      path={selected}
      cwd={snap.cwd}
      remote={Boolean(snap.storageScope?.startsWith('ssh:'))}
    />
  )
  return (
    <div className={'file-browser' + (selected ? ' file-browser--preview' : '') + (treeToggled ? ' file-browser--tree' : '')}>
      <div className="file-browser__navigation">
      {selected && treeToggled && (
        <button
          type="button"
          className="btn btn--ghost file-browser__back"
          onClick={() => setTreeToggled(false)}
        >
          <T3Icon name="arrowLeft" size={13} />
          <span>Back to {selectedName}</span>
        </button>
      )}
      <div className="file-browser__location" title={snap.cwd}><T3Icon name="folder" size={15} /><strong>{snap.cwd.split('/').filter(Boolean).at(-1) || 'Workspace'}</strong></div>
      <label className="file-browser__search"><T3Icon name="search" size={14} />
        <input type="search" aria-label="Filter workspace files by path" value={needle} onChange={(event) => setNeedle(event.target.value)} placeholder="Find a file…" />
        {needle && (
          <button
            type="button"
            className="file-browser__search-clear"
            aria-label="Clear file filter"
            title="Clear filter"
            onClick={() => setNeedle('')}
          >
            <T3Icon name="close" size={12} />
          </button>
        )}
      </label>
      <div className="file-browser__entries">
        {!debouncedNeedle && changes.length > 0 && <div className="file-browser__changed" role="group" aria-label="Changed files">
          <button type="button" className="file-browser__changed-head" aria-expanded={changedOpen} onClick={() => setChangedOpen(value => !value)}>
            <T3Icon name="chevronDown" size={11} /><span>Changed files</span><span className="file-browser__changed-count">{changes.length}</span>
          </button>
          {changedOpen && changes.map(change => {
            const path = workspaceFilePath(change.path, snap.cwd)
            const name = change.path.split('/').filter(Boolean).at(-1) ?? change.path
            return <button type="button" key={change.path} className="file-browser__entry file-browser__changed-row" data-change={change.isNew ? 'added' : 'modified'} aria-current={selected === path ? 'true' : undefined} title={change.path} onClick={() => pick(path)}>
              <T3Icon name="fileText" size={13} /><span>{name}</span><span className="file-browser__badge" aria-label={change.isNew ? 'Added' : 'Modified'}>{change.isNew ? 'A' : 'M'}</span>
            </button>
          })}
        </div>}
        <div hidden={Boolean(debouncedNeedle)}><WorkspaceFileTree key={snap.cwd + snap.sessionKey} sessionKey={snap.sessionKey} selected={selected} select={pick} changed={changedMap} /></div>
        {debouncedNeedle && <WorkspaceFileTree key={snap.cwd + snap.sessionKey + ':search'} path={debouncedNeedle.startsWith('./') ? debouncedNeedle : './' + debouncedNeedle} sessionKey={snap.sessionKey} selected={selected} select={pick} />}
      </div>
      </div>
      {selected && <div className="file-browser__document"><div className="file-browser__selection file-browser__pathbar">
        <button type="button" className="file-browser__treebtn" aria-label="Toggle file tree" title="Show or hide the file tree" aria-pressed={treeToggled} onClick={() => setTreeToggled(value => !value)}><T3Icon name="panelLeft" size={14} /></button>
        <p title={selected}><span className="file-browser__dir">{(() => { const dir = selected.replace(/^\.\//, '').split('/').slice(0, -1).join('/'); return dir ? dir + '/' : '' })()}</span><strong>{selectedName}</strong>{dirty && <span className="file-browser__dirty" title="Unsaved changes"> ●</span>}</p>
        {dirty && <><button type="button" className="file-browser__save" disabled={save.state === 'saving'} title={isMacPlatform() ? 'Save (⌘S)' : 'Save (Ctrl+S)'} onClick={() => void saveFile()}>{save.state === 'saving' ? 'Saving…' : 'Save'}</button><button type="button" title="Review and discard your changes" disabled={save.state === 'saving'} onClick={() => setPendingSwitchPath(selected)}>Revert</button></>}
        {!dirty && save.state === 'saved' && <span className="file-browser__saved" role="status">Saved</span>}
        {editable && /\.pyi?$/.test(selected) && !rich && <button type="button" className="file-browser__format" disabled={formatting} title="Format with Ruff (⇧⌥F)" onClick={() => void formatFile()}>{formatting ? 'Formatting…' : 'Format'}</button>}
        {view && <button type="button" className="file-browser__mode" aria-pressed={source} disabled={dirty && serverRendered} onClick={() => setSourceOf(source ? '' : selected)}>{source ? 'Preview' : 'Source'}</button>}
        <span className="file-browser__more" ref={moreRef}>
          <button type="button" aria-label="File actions" title="File actions" aria-haspopup="menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(value => !value)}><T3Icon name="dots" size={14} /></button>
          {menuOpen && <span className="file-browser__menu" role="menu" aria-label="File actions" onKeyDown={event => moveMenuFocus(event, event.currentTarget)}>
            {menuFileActions}
            <button type="button" role="menuitem" onClick={() => { setMenuOpen(false); window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: '@' + JSON.stringify(selected.replace(/^@/, '')) })); if (!dirty) close() }}>Add to message</button>
          </span>}
        </span>
        <button type="button" className="file-browser__close" aria-label="Close file" title="Close file" onClick={() => setSelected('')}><T3Icon name="close" size={14} /></button>
      </div>
      {dirty && pendingSwitchPath !== null && (
        <div className="file-browser__notice" role="alertdialog" aria-label="Unsaved file changes">
          <span>Discard your unsaved changes to {file?.path ?? selected}?</span>
          <button type="button" className="btn btn--ghost" onClick={() => setPendingSwitchPath(null)}>Keep editing</button>
          <button type="button" className="btn btn--danger" disabled={save.state === 'saving'} onClick={() => {
            if (pendingSwitchPath !== selected) return commitSelected(pendingSwitchPath)
            if (file) setDraft(file.content)
            setSave({ state: 'idle' })
            setPendingSwitchPath(null)
          }}>Discard</button>
        </div>
      )}
      {actionError && (
        <div className="file-browser__notice" role="alert">
          <span>{actionError}</span>
          <button type="button" className="btn btn--ghost" aria-label="Dismiss error" onClick={() => setActionError('')}>Dismiss</button>
        </div>
      )}
      {save.state === 'error' && <div className="file-browser__notice" role="alert"><span>{save.message}</span>{save.conflict && <button type="button" onClick={() => { if (file) keepUnsavedFile(snap.cwd, file, file.content); setSave({ state: 'idle' }); setReload(value => value + 1) }}>Reload file</button>}</div>}
      {readOnlyReason && <p className="file-browser__notice file-browser__notice--quiet">{readOnlyReason}</p>}
      <section key={`${selected}:${source}:${reload}`} className="file-browser__preview" aria-label="File">
        <Feedback busy={!file && !rich && !previewError} error={previewError} />
        {rich ? <RichFilePreview preview={rich} requestedSheet={sheet} chooseSheet={index => setSheetOf({ path: selected, index })} actions={unavailableFileActions} />
          : file && (isDocument && !source
          ? <FileDocument source={draft} path={selected} />
          : <CodeEditor path={selected} value={draft} readOnly={!editable} onChange={value => { setDraft(value); if (save.state !== 'saving') setSave({ state: 'idle' }) }} onSave={() => void saveFile()}
            {...(/\.pyi?$/.test(selected) ? { complete: pythonCompleter(snap.sessionKey, selected), onFormat: () => void formatFile() } : {})} />)}
      </section></div>}
    </div>
  )
}

/**
 * The HTML READMEs embed (centred logo blocks, badge links), as Markdown the
 * renderer draws: the renderer never renders raw HTML and loads no remote
 * images, so an image becomes a link to it, an anchor a link, a heading a
 * heading; comments and layout tags go. Fenced code is left untouched.
 */
export function htmlToMarkdown(markdown: string): string {
  const attribute = (tag: string, name: string): string => new RegExp(`\\b${name}\\s*=\\s*("([^"]*)"|'([^']*)')`, 'i').exec(tag)?.slice(2).find(value => value !== undefined) ?? ''
  const entity = (text: string): string => text.replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  return markdown.split(/(^\s*(?:```|~~~)[^\n]*\n[\s\S]*?^\s*(?:```|~~~)\s*$)/m).map((part, index) => index % 2 ? part : entity(part
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<img\b[^>]*>/gi, tag => { const src = attribute(tag, 'src'); const alt = attribute(tag, 'alt') || src.split('/').pop() || 'image'; return src ? `![${alt}](${src})` : '' })
    .replace(/<a\b[^>]*>([\s\S]*?)<\/a>/gi, (tag, inner: string) => { const href = attribute(tag, 'href'); const label = inner.replace(/<[^>]+>/g, '').trim() || href; return href && !/\]\(/.test(inner) ? `[${label}](${href})` : inner })
    .replace(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi, (_, level: string, inner: string) => `\n${'#'.repeat(Number(level))} ${inner.replace(/<[^>]+>/g, '').trim()}\n`)
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/?(p|div|center|picture|source|table|tr|td|th|tbody|thead|details|summary|span|sup|sub|b|i|strong|em)\b[^>]*>/gi, match => /^<\/?(p|div|center|table|tr|details)\b/i.test(match) ? '\n' : '')
    .replace(/\n{3,}/g, '\n\n'))).join('')
}

/**
 * README images: a badge (`[![alt](img)](href)`) becomes a compact link chip,
 * a remote image becomes a link (the renderer loads no remote images), and a
 * relative image path resolves against the document's folder so it loads
 * from the workspace like a chat image.
 */
export function documentImages(markdown: string, documentPath: string): string {
  const dir = documentPath.replace(/^\.\//, '').split('/').slice(0, -1).join('/')
  const resolve = (src: string): string => {
    if (/^(?:[a-z]+:|\/|#)/i.test(src)) return src
    const parts = (dir ? dir + '/' : '').concat(src.replace(/^\.\//, '')).split('/')
    const out: string[] = []
    for (const part of parts) { if (part === '..') out.pop(); else if (part && part !== '.') out.push(part) }
    return out.join('/')
  }
  return markdown.split(/(^\s*(?:```|~~~)[^\n]*\n[\s\S]*?^\s*(?:```|~~~)\s*$)/m).map((part, index) => index % 2 ? part : part
    .replace(/\[!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)\]\(([^)\s]+)\)/g, (_, alt: string, _img: string, href: string) => `[${alt || 'badge'}](${href})`)
    .replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (_, alt: string, src: string) => /^https?:/i.test(src) ? `[${alt || 'image'}](${src})` : `![${alt}](${resolve(src)})`)).join('')
}

function FileDocument({ source, path = '' }: { source: string; path?: string }): ReactElement {
  const { fields, body: raw } = frontMatter(source)
  const body = documentImages(htmlToMarkdown(raw), path)
  return <article className="file-document" tabIndex={0} aria-label="Rendered document">
    {fields.length > 0 && <dl className="file-document__meta">{fields.map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>}
    <Markdown text={body} className="md--document" />
  </article>
}

const WORKSPACE_ADD_SSH_EVENT = 'xerxes:workspace-add-ssh'
let pendingOpenWorkspaceSsh = false

/**
 * Signal `WorkspacePanel` to open with the SSH connection form expanded.
 * Works both before the panel mounts and when it is already visible.
 */
export function requestWorkspaceSshForm(): void {
  pendingOpenWorkspaceSsh = true
  if (typeof window !== 'undefined' && typeof CustomEvent === 'function') {
    window.dispatchEvent(new CustomEvent(WORKSPACE_ADD_SSH_EVENT))
  }
}

function consumeWorkspaceSshForm(): boolean {
  if (!pendingOpenWorkspaceSsh) return false
  pendingOpenWorkspaceSsh = false
  return true
}

function localMachineTitle(): string {
  return isMacPlatform() ? 'This Mac' : 'This computer'
}

export function WorkspacePanel({ snap }: { snap: Snapshot }): ReactElement {
  const [managed, setManaged] = useState(false)
  const open = useDesktopNavigation(),
    request = useRequest(snap)
  const openedForSsh = useRef<boolean | null>(null)
  if (openedForSsh.current === null) openedForSsh.current = consumeWorkspaceSshForm()
  const isRemoteCurrent = Boolean(snap.storageScope?.startsWith('ssh:'))
  const [tab, setTab] = useState<'ssh' | 'local'>(() => (openedForSsh.current || isRemoteCurrent ? 'ssh' : 'local'))
  const [machines, setMachines] = useState<RpcRecord[]>([]),
    [hosts, setHosts] = useState<string[]>([]),
    [hostsLoading, setHostsLoading] = useState(false),
    [hostsError, setHostsError] = useState(''),
    [remoteStatus, setRemoteStatus] = useState<RpcRecord | null>(null)
  const [adding, setAdding] = useState<boolean>(() => Boolean(openedForSsh.current)),
    [alias, setAlias] = useState(''),
    [target, setTarget] = useState(''),
    [port, setPort] = useState(''),
    [path, setPath] = useState(''),
    [folders, setFolders] = useState<string[]>([]),
    [browsing, setBrowsing] = useState(false),
    [browsingBusy, setBrowsingBusy] = useState(false),
    [connecting, setConnecting] = useState(false),
    [removingAlias, setRemovingAlias] = useState<string | null>(null),
    [sshError, setSshError] = useState('')
  const sshSectionRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const onRequestSsh = () => {
      pendingOpenWorkspaceSsh = false
      setManaged(false)
      setTab('ssh')
      setAdding(true)
      setSshError('')
      const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      requestAnimationFrame(() => sshSectionRef.current?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }))
    }
    window.addEventListener(WORKSPACE_ADD_SSH_EVENT, onRequestSsh)
    return () => window.removeEventListener(WORKSPACE_ADD_SSH_EVENT, onRequestSsh)
  }, [])
  const native = async (action: string, params: RpcRecord = {}) => {
    if (!window.xerxes.remote)
      throw new Error('Remote workspaces require the current desktop build.')
    const result = record(await window.xerxes.remote(action, params))
    if (result.ok === false) throw new Error(text(result.error))
    return result
  }
  const load = async () => {
    const result = await native('list'),
      status = await native('status')
    if (request.alive.current) {
      setMachines(records(result.machines))
      setRemoteStatus(status)
    }
  }
  useEffect(() => {
    void request.run(load)
  }, [])
  useEffect(() => {
    if (!adding) return
    let active = true
    setHostsLoading(true)
    setHostsError('')
    void native('hosts').then(result => {
      if (active) setHosts(Array.isArray(result.hosts) ? result.hosts.map(text) : [])
    }).catch(error => {
      if (active) setHostsError(desktopError(error))
    }).finally(() => {
      if (active) setHostsLoading(false)
    })
    return () => { active = false }
  }, [adding])
  // A port typed into its own field joins the host the way ssh targets carry it: user@host:port.
  const destination = port.trim() && !/:[0-9]+$/.test(target.trim()) ? `${target.trim()}:${port.trim()}` : target.trim()
  const browse = async (folder: string) => {
    setSshError('')
    setBrowsingBusy(true)
    try {
      const result = await native('browse', { target: destination, path: folder })
      if (request.alive.current) {
        setPath(text(result.path))
        setFolders(Array.isArray(result.directories) ? result.directories.map(text) : [])
        setBrowsing(true)
      }
    } catch (error) {
      if (request.alive.current) setSshError(desktopError(error))
    } finally {
      if (request.alive.current) setBrowsingBusy(false)
    }
  }
  // Unwrapped helper so saveMachine(true) (which already runs inside request.run)
  // never chains a re-entrant request.run onto itself and deadlocks tail.current.
  const connectNow = async (machine: RpcRecord): Promise<void> => {
    setSshError('')
    setConnecting(true)
    try {
      await native('connect', { machine, resume_session_id: snap.currentId })
    } catch (error) {
      if (request.alive.current) setSshError(desktopError(error))
      throw error
    } finally {
      if (request.alive.current) setConnecting(false)
    }
  }
  const connect = (machine: RpcRecord) => request.run(() => connectNow(machine))
  const saveMachine = async (andConnect: boolean) => {
    setSshError('')
    const machine = { alias: alias.trim(), target: destination, workspacePath: path.trim() }
    try {
      await native('save', { machine })
      if (!request.alive.current) return
      await load()
      if (andConnect) {
        setAdding(false)
        await connectNow(machine)
      } else {
        setAdding(false)
        setAlias('')
        setTarget('')
        setPort('')
        setPath('')
        setFolders([])
        setBrowsing(false)
      }
    } catch (error) {
      if (request.alive.current) setSshError(desktopError(error))
    }
  }
  const hostNeedle = target.trim().toLowerCase()
  const suggestedHosts = hosts
    .filter(host => !hostNeedle || host.toLowerCase().includes(hostNeedle))
    .filter(host => host.toLowerCase() !== hostNeedle)
    .slice(0, 6)

  return (
    <div className="studio-form workspace-panel">
      {managed ? <WorkspaceReview key={snap.sessionKey} snap={snap} close={() => setManaged(false)} /> : <>
        <div
          className="seg ws-tabs"
          role="tablist"
          aria-label="Workspace mode"
          onKeyDown={event => {
            if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight' && event.key !== 'Home' && event.key !== 'End') return
            event.preventDefault()
            const next: 'ssh' | 'local' = event.key === 'Home' ? 'ssh' : event.key === 'End' ? 'local' : tab === 'ssh' ? 'local' : 'ssh'
            setTab(next)
            event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next === 'ssh' ? 0 : 1]?.focus()
          }}
        >
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'ssh'}
            tabIndex={tab === 'ssh' ? 0 : -1}
            className={`ws-tab${tab === 'ssh' ? ' is-on is-active' : ''}`}
            onClick={() => setTab('ssh')}
          >
            <T3Icon name="server" size={14} />
            <span>SSH &amp; Remote</span>
            {machines.length > 0 && <span className="ws-tab__count">{machines.length}</span>}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'local'}
            tabIndex={tab === 'local' ? 0 : -1}
            className={`ws-tab${tab === 'local' ? ' is-on is-active' : ''}`}
            onClick={() => setTab('local')}
          >
            <T3Icon name="monitor" size={14} />
            <span>{localMachineTitle()}</span>
          </button>
        </div>

        {request.error && !sshError && <p className="studio-error ws-error" role="alert">{request.error}</p>}

        {tab === 'local' ? (
          <div className="ws-section" role="tabpanel" aria-label="Local workspace">
            <div className="ws-card ws-current-card">
              <div className="ws-current-card__main">
                <span className="ws-eyebrow">Current workspace</span>
                <h3 className="ws-current-card__title">{snap.cwd.split('/').at(-1) || 'Choose a workspace'}</h3>
                <p className="ws-current-card__path">{snap.cwd}</p>
                <small className="workspace-status" data-online={snap.connection === 'online'}>
                  {remoteStatus?.machine ? 'SSH · local rendering' : 'Local workspace'} · {snap.connection}
                </small>
              </div>
              <button
                type="button"
                className="btn"
                disabled={request.busy}
                onClick={() => {
                  if (remoteStatus?.machine) void connect(record(remoteStatus.machine))
                  else store.retryConnection()
                }}
              >
                Reconnect
              </button>
            </div>

            <div className="ws-action-grid">
              <button type="button" className="ws-action-tile" onClick={() => store.chooseWorkspace()}>
                <span className="ws-action-tile__icon" aria-hidden="true"><T3Icon name="folderPlus" size={16} /></span>
                <span className="ws-action-tile__text">
                  <strong>Switch folder</strong>
                  <small>Open another folder in this window</small>
                </span>
              </button>
              <button type="button" className="ws-action-tile" disabled={snap.workspaceBusy} onClick={() => void store.openWorkspaceWindow()}>
                <span className="ws-action-tile__icon" aria-hidden="true"><T3Icon name="folders" size={16} /></span>
                <span className="ws-action-tile__text">
                  <strong>Open in new window</strong>
                  <small>Run a second workspace side by side</small>
                </span>
              </button>
              <button type="button" className="ws-action-tile" onClick={() => setManaged(true)}>
                <span className="ws-action-tile__icon" aria-hidden="true"><T3Icon name="gitBranch" size={16} /></span>
                <span className="ws-action-tile__text">
                  <strong>Review isolated work</strong>
                  <small>Inspect worktrees and managed diffs</small>
                </span>
              </button>
              <button
                type="button"
                className="ws-action-tile"
                onClick={() => {
                  open(null)
                  store.toggleWorkspaceMenu()
                }}
              >
                <span className="ws-action-tile__icon" aria-hidden="true"><T3Icon name="timer" size={16} /></span>
                <span className="ws-action-tile__text">
                  <strong>Recent workspaces</strong>
                  <small>Jump back to a recent project</small>
                </span>
              </button>
            </div>
          </div>
        ) : (
          <div className="ws-section" role="tabpanel" aria-label="SSH connections" ref={sshSectionRef}>
            {remoteStatus?.machine ? (
              <div className="ws-card ws-current-card">
                <div className="ws-current-card__main">
                  <span className="ws-eyebrow">Connected over SSH</span>
                  <h3 className="ws-current-card__title">{text(record(remoteStatus.machine).alias) || snap.cwd.split('/').at(-1)}</h3>
                  <p className="ws-current-card__path">{text(record(remoteStatus.machine).target)} · {snap.cwd}</p>
                  <small className="workspace-status" data-online={snap.connection === 'online'}>
                    SSH · local rendering · {snap.connection}
                  </small>
                </div>
                <button
                  type="button"
                  className="btn"
                  disabled={request.busy}
                  onClick={() => void connect(record(remoteStatus.machine))}
                >
                  Reconnect
                </button>
              </div>
            ) : null}

            {remoteStatus?.error ? (
              <p role="alert" className="studio-error ws-error">{text(remoteStatus.error)}</p>
            ) : null}

            {Boolean(remoteStatus?.machine) && (
              <RemoteProviders
                key={snap.sessionKey}
                remote={window.xerxes.remote}
                accounts={window.xerxes.accounts}
                relay={snap.providerRelay}
                changed={() => store.loadModels(true)}
              />
            )}

            {connecting && (
              <div className="ws-status-banner" role="status">
                <span className="studio-spinner" aria-hidden="true" />
                <span>Preparing remote runtime and opening the SSH tunnel…</span>
                <button type="button" className="btn btn--ghost" onClick={() => void native('cancel').catch(() => {})}>Cancel</button>
              </div>
            )}

            {adding ? (
              <form
                className="ws-card ws-composer-card"
                onSubmit={event => {
                  event.preventDefault()
                  if (request.busy || browsingBusy || !alias.trim() || !target.trim() || !path.trim()) return
                  void request.run(() => saveMachine(true))
                }}
              >
                <div className="ws-composer-card__head">
                  <div>
                    <h3 className="ws-composer-card__title">Connect over SSH</h3>
                    <p className="studio-muted ws-composer-card__sub">First-time hosts will prompt you to verify and trust their SSH fingerprint.</p>
                  </div>
                </div>

                <div className="ws-field-grid">
                  <label className="field ws-field">
                    <span>Name</span>
                    <input
                      value={alias}
                      onChange={(e) => setAlias(e.target.value)}
                      placeholder="my-server"
                      spellCheck={false}
                    />
                  </label>
                  <label className="field ws-field">
                    <span>Port</span>
                    <input
                      inputMode="numeric"
                      value={port}
                      onChange={(e) => {
                        setPort(e.target.value.replace(/[^0-9]/g, '').slice(0, 5))
                        setPath('')
                        setFolders([])
                        setBrowsing(false)
                      }}
                      placeholder="22"
                    />
                  </label>
                </div>

                <div className="field ws-field">
                  <label htmlFor="ws-ssh-host-input">SSH host</label>
                  <ScrollableCombobox
                    id="ws-ssh-host-input"
                    variant="workspace"
                    value={target}
                    options={hosts}
                    onChange={(nextTarget) => {
                      setTarget(nextTarget)
                      setPath('')
                      setFolders([])
                      setBrowsing(false)
                      setSshError('')
                    }}
                    onSelect={(host) => {
                      setTarget(host)
                      if (!alias.trim()) setAlias(host)
                      setPath('')
                      setFolders([])
                      setBrowsing(false)
                      setSshError('')
                    }}
                    placeholder="SSH alias, user@host or user@host:port"
                    listLabel="SSH config hosts"
                    toggleLabel="Show SSH config hosts"
                    spellCheck={false}
                  />
                </div>

                {suggestedHosts.length > 0 && (
                  <div className="ws-host-chips" aria-label="SSH config aliases">
                    {suggestedHosts.map((host) => (
                      <button
                        type="button"
                        key={host}
                        className="ws-host-chip"
                        onClick={() => {
                          setTarget(host)
                          if (!alias.trim()) setAlias(host)
                          setPath('')
                          setFolders([])
                          setBrowsing(false)
                          setSshError('')
                        }}
                      >
                        {host}
                      </button>
                    ))}
                  </div>
                )}

                {hostsLoading && <p className="studio-muted ws-hint" role="status">Loading ~/.ssh/config aliases…</p>}
                {hostsError && <p className="studio-error ws-error" role="alert">{hostsError} You can still enter a host directly.</p>}

                <div className="field ws-field">
                  <label htmlFor="ws-ssh-folder">Project folder</label>
                  <div className="ws-input-row">
                    <input
                      id="ws-ssh-folder"
                      aria-label="Project folder"
                      value={path}
                      onChange={(e) => {
                        setPath(e.target.value)
                        setBrowsing(false)
                        setSshError('')
                      }}
                      placeholder="/home/user/project"
                      spellCheck={false}
                    />
                    <button
                      type="button"
                      className="btn"
                      disabled={request.busy || browsingBusy || !target.trim()}
                      onClick={() => void browse(path)}
                    >
                      {browsingBusy ? 'Browsing…' : 'Browse'}
                    </button>
                  </div>
                </div>

                {browsingBusy && (
                  <div className="ws-status-banner" role="status">
                    <span className="studio-spinner" aria-hidden="true" />
                    <span>Verifying SSH host key &amp; listing remote folders…</span>
                  </div>
                )}

                {sshError && <p className="studio-error ws-error" role="alert">{sshError}</p>}

                {browsing && (
                  <div className="ws-folder-browser">
                    <div className="ws-folder-browser__head">
                      <button
                        type="button"
                        className="btn btn--ghost"
                        disabled={browsingBusy}
                        onClick={() => void browse(path.split('/').slice(0, -1).join('/') || '/')}
                      >
                        <Icon name="arrowUp" size={12} /> Up
                      </button>
                      <code className="ws-folder-browser__path" title={path}>{path}</code>
                      <button type="button" className="btn" onClick={() => setBrowsing(false)}>
                        Use folder
                      </button>
                    </div>
                    <div className="ws-folder-browser__list">
                      {folders.length === 0 ? (
                        <p className="studio-muted ws-hint">No subfolders here.</p>
                      ) : (
                        folders.map((folder) => (
                          <button
                            type="button"
                            className="ws-folder-row"
                            disabled={browsingBusy}
                            key={folder}
                            onClick={() => void browse(path.replace(/\/$/, '') + '/' + folder)}
                          >
                            <Icon name="folder" size={13} />
                            <span>{folder}</span>
                            <Icon name="chevron" size={12} />
                          </button>
                        ))
                      )}
                    </div>
                  </div>
                )}

                <div className="ws-composer-card__foot">
                  <button
                    type="button"
                    className="btn btn--ghost"
                    disabled={request.busy || browsingBusy}
                    onClick={() => {
                      setAdding(false)
                      setSshError('')
                    }}
                  >
                    Cancel
                  </button>
                  <div className="ws-composer-card__actions">
                    <button
                      type="button"
                      className="btn"
                      disabled={request.busy || browsingBusy || !alias.trim() || !target.trim() || !path.trim()}
                      onClick={() => void request.run(() => saveMachine(false))}
                    >
                      Save
                    </button>
                    <button
                      type="submit"
                      className="btn btn--solid"
                      disabled={request.busy || browsingBusy || !alias.trim() || !target.trim() || !path.trim()}
                    >
                      Save &amp; connect
                    </button>
                  </div>
                </div>
              </form>
            ) : (
              <div className="ws-section-bar">
                <div>
                  <h4 className="ws-section-heading">Saved hosts</h4>
                  <p className="studio-muted ws-hint">Connect to any project over SSH with local rendering.</p>
                </div>
                <button
                  type="button"
                  className="btn btn--solid"
                  disabled={request.busy}
                  onClick={() => {
                    setAdding(true)
                    setSshError('')
                  }}
                >
                  <T3Icon name="plus" size={13} /> New SSH host
                </button>
              </div>
            )}

            {sshError && !adding && <p className="studio-error ws-error" role="alert">{sshError}</p>}

            {machines.length > 0 && (
              <>
                {adding && <h4 className="ws-section-heading">Saved hosts</h4>}
                <div className="ws-host-list">
                  {machines.map((machine) => {
                    const machineAlias = text(machine.alias)
                    const confirmingRemove = removingAlias === machineAlias
                    return (
                      <div className="ws-host-row" key={machineAlias}>
                        <span className="ws-host-row__badge" aria-hidden="true">
                          <T3Icon name="server" size={15} />
                        </span>
                        <div className="ws-host-row__main">
                          <strong>{machineAlias}</strong>
                          <p>
                            <span>{text(machine.target)}</span>
                            <span className="ws-host-row__sep">·</span>
                            <span>{text(machine.workspacePath)}</span>
                          </p>
                        </div>
                        <div className="ws-host-row__actions">
                          {confirmingRemove ? (
                            <>
                              <button
                                type="button"
                                className="btn btn--ghost"
                                disabled={request.busy}
                                onClick={() => setRemovingAlias(null)}
                              >
                                Cancel
                              </button>
                              <button
                                type="button"
                                className="btn btn--danger"
                                disabled={request.busy}
                                onClick={() => {
                                  setRemovingAlias(null)
                                  void request.run(async () => {
                                    await native('remove', { alias: machine.alias })
                                    await load()
                                  })
                                }}
                              >
                                Confirm remove
                              </button>
                            </>
                          ) : (
                            <>
                              <button type="button" className="btn" disabled={request.busy} onClick={() => void connect(machine)}>
                                Connect
                              </button>
                              <button
                                type="button"
                                className="btn btn--ghost"
                                disabled={request.busy}
                                onClick={() => setRemovingAlias(machineAlias)}
                              >
                                Remove
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </>
            )}

            {machines.length === 0 && !adding && (
              <div className="ws-empty-card">
                <p>No saved SSH hosts yet.</p>
                <p className="studio-muted ws-hint">Add a remote server to run agents there while keeping the UI local and responsive.</p>
              </div>
            )}
          </div>
        )}
      </>}
    </div>
  )
}

/** A plugin's inventory entry as readable Markdown: state, tools with their descriptions, commands. */
function pluginDetail(plugin: RpcRecord): string {
  const list = (value: unknown): string[] => Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
  const descriptions = plugin.toolDescriptions && typeof plugin.toolDescriptions === 'object' && !Array.isArray(plugin.toolDescriptions)
    ? plugin.toolDescriptions as Record<string, unknown> : {}
  const tools = list(plugin.tools)
  const commands = list(plugin.commands)
  const state = text(plugin.loadError) ? `Failed to load: ${text(plugin.loadError)}`
    : plugin.enabled === false ? 'Disabled' : plugin.stale === true ? 'Enabled (file on disk changed; reload to apply)' : 'Enabled'
  const record = (value: unknown): Record<string, unknown> => value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
  const usage = record(plugin.usage)
  const used = (tool: string): string => {
    const stats = record(usage[tool])
    const calls = typeof stats.calls === 'number' ? stats.calls : 0
    if (!calls) return Object.keys(stats).length ? ' · not called yet' : ''
    return ` · ${calls} call${calls === 1 ? '' : 's'}, ${String(stats.failures ?? 0)} failed, mean ${String(stats.meanMs ?? 0)} ms`
      + (text(stats.lastUsedAt) ? `, last ${text(stats.lastUsedAt)}` : '')
      + (text(stats.lastError) ? `, last error: ${text(stats.lastError)}` : '')
  }
  const permissions = record(plugin.permissions)
  const declared = (['network', 'env', 'filesystem', 'secrets'] as const)
    .map(key => [key, list(permissions[key])] as const)
    .filter(([, values]) => values.length)
  const notes: Record<string, string> = { network: 'fetch guard rail', env: 'only these reach its process', filesystem: 'declared, not enforced', secrets: 'set from a terminal' }
  return [
    `**${text(plugin.name)}**${text(plugin.version) ? ` · ${text(plugin.version)}` : ''}${text(plugin.scope) ? ` · ${text(plugin.scope)}` : ''}`,
    text(plugin.description),
    `State: ${plugin.trusted === false ? `Untrusted. Review it, then run /plugins trust ${text(plugin.name)}` : state}${typeof plugin.running === 'boolean' ? ` · process ${plugin.running ? 'running' : 'idle'}` : ''}`,
    text(plugin.module) ? `Module: \`${text(plugin.module)}\`` : '',
    tools.length ? ['Tools:', ...tools.map(tool => `- \`plugin_${tool}\`: ${typeof descriptions[tool] === 'string' ? descriptions[tool] : 'positional arguments ({"args": [...]})'}${used(tool)}`)].join('\n') : 'Tools: none',
    commands.length ? `Commands: ${commands.map(command => `\`/${command}\``).join(', ')}` : '',
    declared.length
      ? ['Declared permissions:', ...declared.map(([key, values]) => `- ${key}: ${values.join(', ')} (${notes[key]})`), 'Plugins run in their own process with your user privileges; this is not a sandbox.'].join('\n')
      : 'Declared permissions: none',
  ].filter(Boolean).join('\n\n')
}

/** Secret names a plugin declares in `permissions.secrets`, from its inventory row. */
function pluginSecretNames(plugin: RpcRecord): string[] {
  const permissions = plugin.permissions && typeof plugin.permissions === 'object' && !Array.isArray(plugin.permissions)
    ? plugin.permissions as Record<string, unknown> : {}
  return Array.isArray(permissions.secrets) ? permissions.secrets.filter((name): name is string => typeof name === 'string' && name.length > 0) : []
}

function pluginArgument(value: string): string {
  if (!value.trim() || /['\r\n\0]/.test(value))
    throw new Error('Use a plugin path without quotes or control characters.')
  return "'" + value + "'"
}

export function BackgroundIndicator({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  const [counts, setCounts] = useState<{ shells: number; watchers: number; schedules: number } | null>(null)
  const [compacting, setCompacting] = useState('')
  useEffect(() => {
    let active = true,
      pending = false
    const load = async () => {
      if (pending) return
      pending = true
      try {
        const result = await desktopCall(window.xerxes, snap.sessionKey, 'background.status')
        if (typeof result.shells !== 'number' || typeof result.watchers !== 'number')
          throw new Error('Invalid activity counts')
        if (active) {
          const shells = result.shells
          const watchers = result.watchers
          const schedules = typeof result.schedules === 'number' ? result.schedules : 0
          setCounts(prev => (prev && prev.shells === shells && prev.watchers === watchers && prev.schedules === schedules ? prev : { shells, watchers, schedules }))
        }
      } catch {
        if (active) setCounts(prev => (prev === null ? prev : null))
      } finally {
        pending = false
      }
    }
    const unsubscribe = window.xerxes.onEvent(({ type, payload }) => {
      if (payload.session_id && payload.session_id !== snap.currentId) return
      if (type === 'background_changed') void load()
      if (type === 'status_update' && payload.kind === 'compressing')
        setCompacting(text(payload.text) || 'Compacting conversation…')
      if ((type === 'status_update' && payload.kind === 'compaction') || type === 'turn_end')
        setCompacting('')
    })
    void load()
    const timer = setInterval(() => { if (!pageIsInactive()) void load() }, 15_000)
    const unsubPause = subscribePerfPaused(() => { if (!pageIsInactive()) void load() })
    return () => {
      active = false
      clearInterval(timer)
      unsubPause()
      unsubscribe()
    }
  }, [snap.sessionKey, snap.currentId])
  useEffect(() => {
    if (snap.connection !== 'online') setCompacting('')
  }, [snap.connection])
  const isAgySession =
    snap.acpBinding?.provider === 'antigravity' ||
    snap.savedAcpBinding?.provider === 'antigravity'
  const fallbackRows = isAgySession && (!counts || (counts.shells === 0 && counts.watchers === 0 && counts.schedules === 0))
    ? extractAcpBackgroundRowsFromBlocks(snap.blocks, [], snap.turnActive, snap.turnStartedAt)
    : []
  const fallbackShells = fallbackRows.filter(row => row.kind === 'shell' && row.state === 'running').length
  const fallbackSchedules = fallbackRows.filter(row => row.kind === 'schedule' && (row.state === 'scheduled' || row.state === 'running')).length
  const effectiveCounts = counts
    ? {
        shells: counts.shells || fallbackShells,
        watchers: counts.watchers,
        schedules: counts.schedules || fallbackSchedules,
      }
    : (fallbackShells || fallbackSchedules)
      ? { shells: fallbackShells, watchers: 0, schedules: fallbackSchedules }
      : null
  // Idle, it only duplicated the rail's Activity button: show it only while something runs.
  if (!compacting && !(effectiveCounts && (effectiveCounts.shells || effectiveCounts.watchers || effectiveCounts.schedules))) return <></>
  return (
    <button type="button" title="Background activity" aria-label="Activity" className="studio-background" onClick={() => open('activity')}>
      <Icon name="activity" /><span role="status" aria-live="polite">
      {compacting ? (
        <>
          <span className="studio-spinner" />
          {compacting}
        </>
      ) : effectiveCounts ? (
        [
          effectiveCounts.shells
            ? effectiveCounts.shells + (effectiveCounts.shells === 1 ? ' shell running' : ' shells running')
            : '',
          effectiveCounts.watchers
            ? effectiveCounts.watchers + (effectiveCounts.watchers === 1 ? ' watcher' : ' watchers')
            : '',
          effectiveCounts.schedules
            ? effectiveCounts.schedules + (effectiveCounts.schedules === 1 ? ' timer' : ' timers')
            : '',
        ]
          .filter(Boolean)
          .join(' · ') || 'Activity'
      ) : (
        'Activity'
      )}</span>
    </button>
  )
}

interface SnapshotSelection {
  id: string
  title: string
  files: string[]
  overview: RpcRecord
}

interface FilePreview {
  path: string
  action: 'restore' | 'remove'
  revision: string
  diff: string
  truncated: boolean
}

/** A file-scoped revision authorizes only the action the person actually previewed. */
export function readFilePreview(result: RpcRecord, id: string, path: string): FilePreview {
  const { action, revision } = result
  if (!path || result.snapshot_id !== id || (action !== 'restore' && action !== 'remove') ||
    typeof revision !== 'string' || !/^[a-f0-9]{64}$/.test(revision) || typeof result.diff !== 'string') {
    throw new Error('This file preview is incomplete. Select the file again before making changes.')
  }
  return { path, action, revision, diff: result.diff, truncated: result.truncated === true }
}

export function SnapshotConfirmation({ file, busy, disabled, error, onCancel, onConfirm }: {
  file: FilePreview; busy: boolean; disabled: boolean; error: string; onCancel(): void; onConfirm(): void
}) {
  const remove = file.action === 'remove'
  return <ActionDialog title={remove ? 'Remove file from workspace?' : 'Restore file from snapshot?'}
    confirmLabel={remove ? 'Remove file' : 'Restore file'} busyLabel={remove ? 'Removing…' : 'Restoring…'}
    busy={busy} disabled={disabled} error={error} destructive onCancel={onCancel} onConfirm={onConfirm}>
    {remove ? <p><code>{file.path}</code> did not exist in this snapshot. Applying the snapshot will remove this file from your workspace.</p>
      : <p>Replace <code>{file.path}</code> with the version in this snapshot?</p>}
    <p className="studio-muted">Xerxes saves a backup before making the change.</p>
  </ActionDialog>
}

function SnapshotsPanel({ snap }: { snap: Snapshot }): ReactElement {
  const request = useRequest(snap)
  const [rows, setRows] = useState<RpcRecord[] | null>(null)
  const [needle, setNeedle] = useState('')
  const [selection, setSelection] = useState<SnapshotSelection | null>(null)
  const [file, setFile] = useState<FilePreview | null>(null)
  const [path, setPath] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [notice, setNotice] = useState('')
  const online = snap.connection === 'online'
  const load = async () => {
    const result = await request.call('snapshot.list')
    if (request.alive.current) setRows(records(result.snapshots))
  }
  useEffect(() => { if (online) void request.run(load) }, [online])
  const back = () => { setConfirm(false); setSelection(null); setPath(''); setFile(null) }
  const chooseFile = (selected: SnapshotSelection, next: string) => {
    setPath(next)
    setFile(null)
    setConfirm(false)
    if (!next) return
    void request.run(async () => {
      const result = await request.call('snapshot.preview', { snapshot_id: selected.id, path: next })
      if (request.alive.current) setFile(readFilePreview(result, selected.id, next))
    })
  }
  const query = needle.trim().toLowerCase()
  const matches = (rows ?? []).filter(row =>
    [row.label, row.id, row.created_at].map(text).join(' ').toLowerCase().includes(query))
  const blocked = request.busy || snap.turnActive || !online
  return <div className="studio-form snapshot-browser">
    {!online && <p role="status">Reconnect to view and restore snapshots.</p>}
    {snap.turnActive && <p className="studio-muted">When this turn ends, you can capture a snapshot or restore a file.</p>}
    {!confirm && <Feedback {...request} />}
    {notice && <p role="status">{notice}</p>}
    {selection ? <>
      <div className="snapshot-actions">
        <button type="button" className="btn" onClick={back}><T3Icon name="arrowLeft" />All snapshots</button>
        <span>{selection.title}</span>
      </div>
      {selection.files.length > 0 && <div className="field">
        <label htmlFor="snapshot-restore-file">Preview changes</label>
        <SelectField id="snapshot-restore-file" listLabel="Files in snapshot" disabled={request.busy || !online}
          value={path} placeholder="All changed files" options={[
            { value: '', label: 'All changed files (' + selection.files.length + ')' },
            ...selection.files.map(value => ({ value, label: value })),
          ]} onChange={next => chooseFile(selection, next)} />
      </div>}
      {!path && selection.files.length > 0 && <p className="studio-muted">Select a file to review its changes before restoring it.</p>}
      {path && !file && request.error && <button type="button" className="btn" disabled={request.busy || !online}
        onClick={() => chooseFile(selection, path)}>Retry preview</button>}
      {(!path || file) && <>
        <DiffPreview diff={file ? file.diff : text(selection.overview.diff)} label="Snapshot restore diff" />
        {(file ?? selection.overview).truncated === true && <p>Large preview truncated.</p>}
      </>}
      {file && path === file.path && <>
        {file.action === 'remove' && <p>This file is absent from the snapshot. Restoring this version would remove the file.</p>}
        <button type="button" className={file.action === 'remove' ? 'btn btn--danger' : 'btn btn--solid'}
          disabled={blocked} onClick={() => setConfirm(true)}>
          {file.action === 'remove' ? 'Remove file…' : 'Restore file…'}
        </button>
        {confirm && <SnapshotConfirmation file={file} busy={request.busy} disabled={blocked} error={request.error}
          onCancel={() => setConfirm(false)} onConfirm={() => {
            if (blocked) return
            void request.run(async () => {
              await request.call('snapshot.restoreFile', { snapshot_id: selection.id, path: file.path, revision: file.revision })
              if (request.alive.current) {
                back()
                setNotice((file.action === 'remove' ? 'Removed ' : 'Restored ') + file.path + '. A backup was saved.')
                await load()
              }
            })
          }} />}
      </>}
    </> : <>
      <div className="snapshot-actions">
        <button type="button" className="btn" disabled={request.busy || !online}
          onClick={() => void request.run(load)}><T3Icon name="refresh" />Refresh</button>
        <button type="button" className="btn btn--solid" disabled={blocked} onClick={() =>
          void request.run(async () => {
            setNotice('')
            await request.call('slash', { command: '/snapshot' })
            await load()
          })}><T3Icon name="plus" />Capture snapshot</button>
      </div>
      {online && rows && !rows.length && !request.busy && !request.error &&
        <WorkspaceMessage icon="layers" title="No saved file states yet.">
          Capture a snapshot before making changes. You can compare versions and restore one file at a time.
        </WorkspaceMessage>}
      <ListFilter label="Filter snapshots" value={needle} onChange={setNeedle} count={matches.length} total={rows?.length ?? 0} />
      {matches.map(row => {
        const id = text(row.id)
        const title = text(row.label) || id
        const timestamp = text(row.created_at)
        return <div className="history-row" key={id}>
          <WorkspaceGlyph icon="layers" />
          <div className="history-row__body">
            <div className="history-row__title">{title}</div>
            <div className="history-row__meta">{Number.isFinite(Date.parse(timestamp)) ? new Date(timestamp).toLocaleString() : timestamp}</div>
          </div>
          <button type="button" className="btn" disabled={request.busy || !online} onClick={() => void request.run(async () => {
            setNotice('')
            const overview = await request.call('snapshot.preview', { snapshot_id: id })
            if (!request.alive.current) return
            const files = Array.isArray(overview.files) ? overview.files.filter((item): item is string => typeof item === 'string') : []
            setFile(null)
            setPath('')
            setSelection({ id, title, overview, files })
          })}>Preview</button>
        </div>
      })}
    </>}
  </div>
}
