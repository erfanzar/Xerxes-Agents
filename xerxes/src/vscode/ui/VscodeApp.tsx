// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore, type ReactElement } from 'react'

import { ActivityDetails, Announcer, Composer, ConnectionBanner, GlobalKeys, Stream, TaskModal } from '../../desktop/renderer/App.js'
import { activeAcpConfigOptionLabel, activeAcpModeLabel, activeAcpSummaryParts, activeAcpThoughtLevelLabel, extraAcpConfigOptions, isExternalAcpBinding, transportBadgeLabel } from '../../desktop/renderer/AcpRuntimePicker.js'
import { ActivityPanel, DesktopNavigation, DesktopSheet, type DesktopPanel } from '../../desktop/renderer/DesktopPanels.js'
import { currentSessionDensity, subscribeSessionDensity } from '../../desktop/renderer/displayPrefs.js'
import { ErrorBoundary } from '../../desktop/renderer/ErrorBoundary.js'
import { FindBar } from '../../desktop/renderer/FindBar.js'
import { Icon, type IconName } from '../../desktop/renderer/Icon.js'
import { CommandPalette, SettingsModal } from '../../desktop/renderer/Overlays.js'
import { SessionSearch } from '../../desktop/renderer/SearchPanel.js'
import { FirstRunSetup } from '../../desktop/renderer/Setup.js'
import { Shortcuts } from '../../desktop/renderer/Shortcuts.js'
import { store, type Snapshot } from '../../desktop/renderer/store.js'
import { swarmMemberCounts } from '../../desktop/renderer/swarmState.js'
import { useThreadInbox } from '../../desktop/renderer/threadInbox.js'
import type { SessionRow } from '../../desktop/renderer/types.js'
import { sidebarOrder } from '../../desktop/renderer/workspaceGroups.js'
import { ChangesTab, PlanTab } from '../../desktop/renderer/Workspaces.js'
import { RuntimeBrandIcon } from '../../desktop/renderer/BrandMark.js'
import { SideQuestionCard } from './SideQuestionCard.js'

type Sheet = Exclude<DesktopPanel, null>
const ACTIVITY_COLUMN_MIN_WIDTH = 1_320

function useWideView(min: number): boolean {
  const [wide, setWide] = useState(() => typeof window !== 'undefined' && window.innerWidth >= min)
  useEffect(() => { const u = () => setWide(window.innerWidth >= min); window.addEventListener('resize', u); return () => window.removeEventListener('resize', u) }, [min])
  return wide
}

export const SHEETS: ReadonlySet<string> = new Set(['artifacts', 'docs', 'activity', 'usage', 'subagents', 'swarm', 'extensions', 'agents', 'schedules', 'outputs', 'snapshots', 'background'])

const VSCODE_MORE_PANEL_ITEMS: ReadonlyArray<{ readonly panel: Sheet; readonly label: string; readonly shortLabel: string; readonly desc: string; readonly icon: IconName }> = [
  { panel: 'subagents', label: 'Subagents', shortLabel: 'Subagents', desc: 'Running & completed subagents', icon: 'agents' },
  { panel: 'swarm', label: 'Immortals Board', shortLabel: 'Immortals', desc: 'Multi-agent swarm board & graph', icon: 'tree' },
  { panel: 'extensions', label: 'Skills & tools', shortLabel: 'Skills', desc: 'Skills, instructions & runtime customize', icon: 'tools' },
  { panel: 'agents', label: 'Agents', shortLabel: 'Agents', desc: 'Specialists & agent presets', icon: 'agent' },
  { panel: 'schedules', label: 'Scheduled jobs', shortLabel: 'Schedules', desc: 'Recurring jobs & timers', icon: 'clock' },
  { panel: 'outputs', label: 'Outputs', shortLabel: 'Outputs', desc: 'Generated task files & exports', icon: 'file' },
  { panel: 'snapshots', label: 'Snapshots', shortLabel: 'Snapshots', desc: 'Saved workspace checkpoints', icon: 'archive' },
  { panel: 'background', label: 'Background', shortLabel: 'Background', desc: 'Background tasks & logs', icon: 'hourglass' },
  { panel: 'usage', label: 'Usage', shortLabel: 'Usage', desc: 'Tokens, costs & quotas', icon: 'spark' },
]

export const nextHistoryCursor = (current: number, rowCount: number, delta: 1 | -1): number =>
  rowCount <= 0 ? 0 : Math.max(0, Math.min(rowCount - 1, Math.max(0, Math.min(rowCount - 1, current)) + delta))

export function VscodeApp(): ReactElement {
  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot)
  useEffect(() => { store.start() }, [])
  return <VscodeChat snap={snap} />
}

function RuntimeUpdate({ snap }: { snap: Snapshot }): ReactElement {
  const working = snap.runtimeUpdate === 'checking' || snap.runtimeUpdate === 'restarting'
  const appOlder = snap.daemonWarning?.startsWith('The app is older') === true
  const blockers = snap.runtimeUpdate === 'waiting' ? snap.runtimeBlockers ?? [] : []
  const text = snap.runtimeUpdateMessage || (appOlder ? 'The running runtime is newer than this extension. Update the extension, then reload the window.' : 'The running runtime is older than this extension. It is replaced when nothing is running.')
  return <div className="xv-runtime" role="status" aria-live="polite">
    <span className="xv-runtime__text">{text}{blockers.length > 0 && <> Waiting for: {blockers.join(', ')}. Restarting now stops that work.</>}</span>
    {!appOlder && <button type="button" disabled={working} onClick={() => void store.restartRuntimeNow()}>{working ? 'Restarting…' : 'Restart now'}</button>}
  </div>
}

export function VscodeChat({ snap, initialSheet = null }: { snap: Snapshot; initialSheet?: Sheet | null }): ReactElement {
  const [sheet, setSheet] = useState<Sheet | null>(initialSheet), [sheetTarget, setSheetTarget] = useState<string | undefined>(undefined)
  const [history, setHistory] = useState(false), [panelsOpen, setPanelsOpen] = useState(false)
  const btwOpen = Boolean(snap.sideQuestionOpen)
  const openSheet = (next: Sheet | null, target?: string) => { setSheet(next); setSheetTarget(next ? target : undefined); if (next) { setHistory(false); setPanelsOpen(false) } }
  const activityColumn = useWideView(ACTIVITY_COLUMN_MIN_WIDTH) && !snap.noWorkspace
  const navigate = (panel: DesktopPanel, path?: string) => {
    if ((panel as string | null) === 'btw') { setHistory(false); setPanelsOpen(false); store.openSideQuestion(); return }
    if (panel === 'activity' && activityColumn) { document.querySelector('.xv-activity')?.scrollTo({ top: 0 }); return }
    void navigateInVscode(window.xerxes, openSheet, panel, path)
  }
  useEffect(() => { setSheet(null); setSheetTarget(undefined); setHistory(false); setPanelsOpen(false) }, [snap.cwd, snap.sessionKey])
  useEffect(() => { if (snap.swarmOpen) openSheet('swarm') }, [snap.swarmOpenRevision])
  useEffect(() => { if (snap.sideQuestionOpen) { setHistory(false); setPanelsOpen(false) } }, [snap.sideQuestionOpen, snap.sideQuestionOpenRevision])
  useEffect(() => window.xerxes.onMenuCommand?.(cmd => {
    if (cmd === 'history') { setPanelsOpen(false); setHistory(o => !o) }
    else if (cmd === 'btw' || cmd === 'panel:btw') { if (store.getSnapshot().sideQuestionOpen) store.closeSideQuestion(); else { setHistory(false); setPanelsOpen(false); store.openSideQuestion() } }
    else if (cmd.startsWith('panel:') && SHEETS.has(cmd.slice(6))) openSheet(cmd.slice(6) as Sheet)
  }), [])

  return (
    <DesktopNavigation.Provider value={navigate}>
      <div className="app atelier xv">
        <FirstRunSetup snap={snap} />
        <Header snap={snap} history={history} setHistory={o => { if (o) setPanelsOpen(false); setHistory(o) }} openSheet={n => openSheet(n)} />
        {!snap.noWorkspace && <WorkspaceNav sheet={sheet} activityColumn={activityColumn} panelsOpen={panelsOpen} setPanelsOpen={o => { if (o) setHistory(false); setPanelsOpen(o) }} openSheet={n => { if (n === null) store.closeSwarmBoard(); openSheet(n) }} openBtw={() => { setHistory(false); setPanelsOpen(false); openSheet(null); store.openSideQuestion() }} />}
        <div className={`xv-stage${snap.noWorkspace ? '' : ' xv-stage--with-nav'}`}>
          <div className="xv-body" hidden={Boolean(sheet)} aria-hidden={Boolean(sheet) || undefined}>
            {snap.noWorkspace ? <NoFolder /> : <ErrorBoundary label="This conversation"><main className="chat xv-chat">
              {snap.connection !== 'online' && snap.blocks.length > 0 && <ConnectionBanner snap={snap} />}
              {snap.connection === 'online' && snap.daemonWarning && <RuntimeUpdate snap={snap} />}
              {snap.tab === 'changes' ? <div className="workspace"><ChangesTab snap={snap} /></div> : snap.tab === 'plan' ? <div className="workspace"><PlanTab snap={snap} /></div> : <Stream snap={snap} />}
              {btwOpen && <SideQuestionCard snap={snap} />}
              <Composer snap={snap} />
            </main></ErrorBoundary>}
            {activityColumn && <ErrorBoundary label="Activity"><aside className="xv-activity desktop-rail" aria-label="Activity"><ActivityDetails snap={snap} /><ActivityPanel snap={snap} /></aside></ErrorBoundary>}
          </div>
          {sheet && <div className="xv-sheet-host"><DesktopSheet panel={sheet} snap={snap} {...(sheetTarget ? { target: sheetTarget, onBack: () => setSheetTarget(undefined) } : {})} onSelectPanel={(n, t) => openSheet(n, t)} close={() => { openSheet(null); store.closeSwarmBoard() }} activityDetails={<ActivityDetails snap={snap} />} /></div>}
        </div>
        <FindBar /><Shortcuts /><Announcer snap={snap} /><SettingsModal snap={snap} />
        {snap.taskModalOpen && <TaskModal snap={snap} />}
        {snap.paletteOpen && <CommandPalette snap={snap} />}
        {snap.searchOpen && <SessionSearch snap={snap} />}
        {(snap.workspaceBusy || snap.workspaceError) && <div className="workspace-notice" role={snap.workspaceError ? 'alert' : 'status'}><span>{snap.workspaceError || 'Opening workspace…'}</span>{snap.workspaceError && <button type="button" aria-label="Dismiss workspace error" onClick={() => store.clearWorkspaceError()}><Icon name="close" size={13} /></button>}</div>}
        <GlobalKeys snap={snap} closeSurface={btwOpen ? () => store.closeSideQuestion() : sheet || history || panelsOpen ? () => { openSheet(null); setHistory(false); setPanelsOpen(false); store.closeSwarmBoard() } : null} />
      </div>
    </DesktopNavigation.Provider>
  )
}

export async function navigateInVscode(bridge: Pick<Window['xerxes'], 'openInEditor' | 'openDiff' | 'pickFiles' | 'showSourceControl'>, openSheet: (sheet: Sheet | null, target?: string) => void, panel: DesktopPanel, path?: string): Promise<void> {
  if (panel === null) openSheet(null)
  else if (panel === 'files' && path) await bridge.openInEditor?.(path)
  else if (panel === 'files') { const paths = await bridge.pickFiles?.() ?? []; if (paths.length) window.dispatchEvent(new CustomEvent('xerxes:add-context', { detail: paths.map(f => '@' + JSON.stringify(f)).join(' ') })) }
  else if (panel === 'review') await (path ? bridge.openDiff?.(path) : bridge.showSourceControl?.())
  else openSheet(panel, path)
}

function Header({ snap, history, setHistory, openSheet }: { snap: Snapshot; history: boolean; setHistory: (open: boolean) => void; openSheet: (panel: Sheet) => void }): ReactElement {
  const titleRef = useRef<HTMLButtonElement>(null)
  const totals = useMemo(() => snap.changes.reduce((s, f) => ({ adds: s.adds + f.adds, dels: s.dels + f.dels }), { adds: 0, dels: 0 }), [snap.changes])
  const title = snap.currentTitle || (snap.connection === 'online' ? 'New task' : snap.connection === 'connecting' ? 'Connecting…' : 'Not connected')
  const swarmCounts = snap.swarm?.active ? swarmMemberCounts(snap.swarm.members) : null
  return <header className={`xv-head${snap.noWorkspace ? ' xv-head--solo' : ''}`}>
    <button type="button" ref={titleRef} className="xv-title" aria-haspopup="dialog" aria-expanded={history} title="Switch task" onClick={() => setHistory(!history)}><span className="xv-title__text">{title}</span><Icon name="caretDown" size={12} /></button>
    <span className="xv-head__flex" />
    {!snap.noWorkspace && isExternalAcpBinding(snap.acpBinding) && (() => {
      const b = snap.acpBinding, summary = activeAcpSummaryParts(b).join(' · ')
      const pillMeta = [activeAcpThoughtLevelLabel(b), b.modes?.length ? activeAcpModeLabel(b) : null, ...extraAcpConfigOptions(b).map(activeAcpConfigOptionLabel)].filter(Boolean).join(' · ')
      return <button type="button" className="xv-pill xv-pill--acp" data-provider={b.provider} aria-haspopup="dialog" title={`${b.name} (${transportBadgeLabel(b.transport)})${summary ? ` · ${summary}` : ''} · click to inspect runtime & customize`} aria-label={`External runtime: ${b.name}${summary ? ` · ${summary}` : ''}`} onClick={() => openSheet('extensions')}><RuntimeBrandIcon provider={b.provider} size={11} /><span className="xv-pill__label">{b.name}{pillMeta ? ` · ${pillMeta}` : ''}</span></button>
    })()}
    {swarmCounts && <button type="button" className="xv-pill xv-pill--swarm" data-working={swarmCounts.working > 0 ? 'true' : undefined} title="Open Immortals Board" aria-label="Open Immortals Board" onClick={() => openSheet('swarm')}><Icon name="tree" size={11} /><span className="xv-pill__label">Immortals{swarmCounts.working > 0 ? ` · ${swarmCounts.working}` : ''}</span></button>}
    {(snap.approval !== null || snap.question !== null) && snap.interactionHidden && <button type="button" className="xv-pill xv-pill--need" title="Show the request waiting for you" onClick={() => store.showInteraction()}><span className="xv-pill__label">Needs input</span></button>}
    {snap.changes.length > 0 && <button type="button" className="xv-pill xv-pill--diff" title="Files this task changed · open Source Control" onClick={() => void window.xerxes.showSourceControl?.()}><span className="add">+{totals.adds}</span> <span className="del">−{totals.dels}</span></button>}
    {snap.tab !== 'activity' && <button type="button" className="xv-icon" title="Back to the conversation" aria-label="Back to the conversation" onClick={() => store.setTab('activity')}><Icon name="chat" size={15} /></button>}
    <span className="xv-dot" data-state={snap.connection} title={snap.connection === 'online' ? 'Runtime connected' : snap.connection === 'connecting' ? 'Connecting to the runtime' : snap.error || 'Runtime offline'} />
    {history && <History snap={snap} close={() => setHistory(false)} returnFocus={() => titleRef.current?.focus()} />}
  </header>
}

function WorkspaceNav({ sheet, activityColumn, panelsOpen, setPanelsOpen, openSheet, openBtw }: { sheet: Sheet | null; activityColumn: boolean; panelsOpen: boolean; setPanelsOpen: (open: boolean) => void; openSheet: (panel: Sheet | null) => void; openBtw: () => void }): ReactElement {
  const navRef = useRef<HTMLDivElement>(null), moreBtnRef = useRef<HTMLButtonElement>(null)
  const isArtifacts = sheet === 'artifacts' || sheet === 'docs', isActivity = sheet === 'activity'
  const activeMore = sheet && !isArtifacts && !isActivity ? VSCODE_MORE_PANEL_ITEMS.find(i => i.panel === sheet) ?? null : null
  const onTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight' && e.key !== 'Home' && e.key !== 'End') return
    const tabs = [...(navRef.current?.querySelectorAll<HTMLButtonElement>('.xv-nav__tab') ?? [])], idx = tabs.findIndex(t => t === document.activeElement)
    if (tabs.length < 2 || idx < 0) return
    e.preventDefault()
    tabs[e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (idx + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length]?.focus()
  }
  return (
    <nav className="xv-nav" ref={navRef} aria-label="Workspace views">
      <div className="xv-nav__tabs" role="tablist" aria-label="Workspace views" onKeyDown={onTabKeyDown}>
        <button type="button" role="tab" aria-selected={sheet === null} className={`xv-nav__tab${sheet === null ? ' is-on' : ''}`} onClick={() => openSheet(null)}><Icon name="chat" size={13} /><span>Chat</span></button>
        <button type="button" role="tab" aria-label="Artifacts" aria-selected={isArtifacts} className={`xv-nav__tab${isArtifacts ? ' is-on' : ''}`} onClick={() => openSheet('artifacts')}><Icon name="stack" size={13} /><span>Artifacts</span></button>
        <button type="button" role="tab" aria-label="Activity" aria-selected={isActivity} className={`xv-nav__tab${isActivity ? ' is-on' : ''}`} onClick={() => { if (activityColumn) { openSheet(null); document.querySelector('.xv-activity')?.scrollTo({ top: 0 }) } else openSheet('activity') }}><Icon name="activity" size={13} /><span>Activity</span></button>
        <button type="button" ref={moreBtnRef} aria-haspopup="menu" aria-expanded={panelsOpen} aria-label="Workspace panels" title="Subagents, Immortals Board, Skills & tools, Usage, and more" className={`xv-nav__tab xv-nav__tab--more${activeMore ? ' is-on' : ''}${panelsOpen ? ' is-open' : ''}`} onClick={() => setPanelsOpen(!panelsOpen)}>{activeMore && <Icon name={activeMore.icon} size={13} />}<span className="xv-nav__more-label">{activeMore ? activeMore.shortLabel : 'More'}</span><Icon name="caretDown" size={11} /></button>
      </div>
      {panelsOpen && <PanelsMenu activePanel={sheet} close={() => setPanelsOpen(false)} returnFocus={() => moreBtnRef.current?.focus()} onPick={p => { setPanelsOpen(false); openSheet(p) }} onPickBtw={() => { setPanelsOpen(false); openBtw() }} />}
    </nav>
  )
}

function PanelsMenu({ activePanel, close, returnFocus, onPick, onPickBtw }: { activePanel: Sheet | null; close: () => void; returnFocus?: () => void; onPick: (panel: Sheet) => void; onPickBtw: () => void }): ReactElement {
  const menuRef = useRef<HTMLDivElement>(null)
  useEffect(() => { const m = menuRef.current; (m?.querySelector<HTMLButtonElement>('[aria-current]') ?? m?.querySelector('button'))?.focus() }, [])
  useEffect(() => {
    const dismiss = (e: MouseEvent) => { if (e.target instanceof Node && !menuRef.current?.contains(e.target) && !(e.target as Element).closest?.('[aria-label="Workspace panels"]')) close() }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); returnFocus?.() } }
    document.addEventListener('mousedown', dismiss); document.addEventListener('keydown', onKey, true)
    return () => { document.removeEventListener('mousedown', dismiss); document.removeEventListener('keydown', onKey, true) }
  }, [close, returnFocus])
  return (
    <div className="xv-panels" ref={menuRef} role="menu" aria-label="Workspace panels" onKeyDown={e => moveMenuFocus(e, e.currentTarget)} onBlur={e => { if (e.relatedTarget instanceof Element && !e.currentTarget.contains(e.relatedTarget) && !e.relatedTarget.matches('[aria-label="Workspace panels"]')) close() }}>
      {VSCODE_MORE_PANEL_ITEMS.map(item => (
        <button key={item.panel} type="button" role="menuitem" aria-current={activePanel === item.panel ? 'page' : undefined} className={`xv-panels__row${activePanel === item.panel ? ' is-on' : ''}`} onClick={() => onPick(item.panel)}>
          <span className="xv-panels__icon" aria-hidden="true"><Icon name={item.icon} size={14} /></span>
          <span className="xv-panels__text"><span className="xv-panels__label">{item.label}</span><span className="xv-panels__desc">{item.desc}</span></span>
        </button>
      ))}
      <div className="xv-panels__sep" role="separator" />
      <button type="button" role="menuitem" className="xv-panels__row" onClick={onPickBtw}>
        <span className="xv-panels__icon" aria-hidden="true"><Icon name="chat" size={14} /></span>
        <span className="xv-panels__text"><span className="xv-panels__label">Side question (/btw)</span><span className="xv-panels__desc">Ask an aside without interrupting the turn</span></span>
      </button>
    </div>
  )
}

function History({ snap, close, returnFocus }: { snap: Snapshot; close: () => void; returnFocus?: () => void }): ReactElement {
  const [needle, setNeedle] = useState(''), [cursor, setCursor] = useState(0), listId = useId()
  const field = useRef<HTMLInputElement>(null), panel = useRef<HTMLDivElement>(null)
  const closeWithFocus = () => { close(); returnFocus?.() }
  useEffect(() => { field.current?.focus() }, [])
  useEffect(() => {
    const dismiss = (e: MouseEvent) => { if (e.target instanceof Node && !panel.current?.contains(e.target) && !(e.target as Element).closest?.('.xv-title')) close() }
    document.addEventListener('mousedown', dismiss); return () => document.removeEventListener('mousedown', dismiss)
  }, [close])
  const { state: inboxState } = useThreadInbox()
  const density = useSyncExternalStore(subscribeSessionDensity, currentSessionDensity, () => 'comfortable' as const)
  const baseRows = useMemo(() => historyRows(snap, needle), [snap.live, snap.sessions, snap.cwd, snap.snippets, snap.currentId, snap.currentTitle, snap.sessionKey, snap.turnActive, snap.turnCount, needle])
  const { rows, activeCount } = useMemo(() => {
    if (inboxState.viewMode !== 'inbox') return { rows: baseRows, activeCount: 0 }
    const active: SessionRow[] = [], settled: SessionRow[] = []
    for (const r of baseRows) (r.status === 'working' || r.status === 'running' || r.id === snap.currentId ? active : settled).push(r)
    return { rows: [...active, ...settled], activeCount: active.length }
  }, [baseRows, inboxState.viewMode, snap.currentId])
  const pick = (row: SessionRow | undefined) => { if (!row) return; close(); if (row.id !== snap.currentId) void store.openSession(row.id, row) }
  const renderRow = (row: SessionRow, index: number): ReactElement => {
    const live = row.status === 'working' || row.status === 'running'
    const meta = density === 'detailed' ? [row.turns > 0 ? `${row.turns} ${row.turns === 1 ? 'turn' : 'turns'}` : 'New', row.id === snap.currentId ? 'Current' : live ? 'Active' : row.age || 'Idle'].filter(Boolean).join(' · ') : ''
    return <button type="button" id={`${listId}-opt-${index}`} key={row.id} role="option" tabIndex={-1} onMouseDown={e => e.preventDefault()} aria-selected={index === cursor} aria-current={row.id === snap.currentId || undefined} className={`xv-history__row${index === cursor ? ' is-on' : ''}${density === 'detailed' ? ' xv-history__row--detailed' : ''}`} onMouseEnter={() => setCursor(index)} onClick={() => pick(row)}>
      <span className="xv-history__main"><span className="xv-history__title">{historyTitle(snap, row)}</span>{meta && <span className="xv-history__meta">{meta}</span>}</span>
      {live ? <span className="xv-history__live">working</span> : <span className="xv-history__age">{row.age}</span>}
    </button>
  }
  return (
    <div className="xv-history" data-density={density} data-layout-mode={inboxState.viewMode} ref={panel} role="dialog" aria-label="Task history" onKeyDown={e => { if (!e.nativeEvent.isComposing && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeWithFocus() } }}>
      <div className="xv-history__search">
        <Icon name="search" size={13} />
        <input ref={field} type="search" role="combobox" aria-expanded={true} aria-controls={listId} aria-autocomplete="list" aria-activedescendant={rows[cursor] ? `${listId}-opt-${cursor}` : undefined} value={needle} placeholder="Search tasks" aria-label="Search tasks" spellCheck={false} onChange={e => { setNeedle(e.target.value); setCursor(0) }} onKeyDown={e => {
          if (e.nativeEvent.isComposing) return
          if (e.key === 'ArrowDown') { e.preventDefault(); setCursor(i => nextHistoryCursor(i, rows.length, 1)) }
          else if (e.key === 'ArrowUp') { e.preventDefault(); setCursor(i => nextHistoryCursor(i, rows.length, -1)) }
          else if (e.key === 'Home') { e.preventDefault(); setCursor(0) }
          else if (e.key === 'End') { e.preventDefault(); setCursor(Math.max(0, rows.length - 1)) }
          else if (e.key === 'Enter') { e.preventDefault(); if (rows.length) pick(rows[cursor]) }
          else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeWithFocus() }
        }} />
      </div>
      <button type="button" className="xv-history__new" onClick={() => { close(); store.newChat() }}><Icon name="plus" size={13} /> New task</button>
      {!rows.length && <p className="xv-history__empty" role="status">{needle ? <>No tasks match. <button type="button" className="btn btn--ghost" onClick={() => { setNeedle(''); setCursor(0); field.current?.focus() }}>Clear search</button></> : 'No earlier tasks in this folder.'}</p>}
      <div id={listId} className="xv-history__list" role="listbox" aria-label="Tasks">
        {inboxState.viewMode === 'inbox' && rows.length > 0 ? <>
          {activeCount > 0 && <div className="xv-history__shelf">Active</div>}
          {rows.slice(0, activeCount).map((r, i) => renderRow(r, i))}
          {activeCount < rows.length && <div className="xv-history__shelf">Settled</div>}
          {rows.slice(activeCount).map((r, i) => renderRow(r, activeCount + i))}
        </> : rows.map((r, i) => renderRow(r, i))}
      </div>
    </div>
  )
}

const historyTitle = (snap: Snapshot, row: SessionRow): string => snap.snippets[row.id] ?? (row.title || 'Untitled task')

export function historyRows(snap: Snapshot, needle: string): SessionRow[] {
  const seen = new Set<string>()
  const current: SessionRow[] = snap.currentId ? [{
    id: snap.currentId, key: snap.sessionKey || snap.currentId, title: snap.currentTitle || 'New task',
    status: snap.turnActive ? 'working' : 'idle', age: '', current: true, kind: 'main',
    turns: snap.turnCount, messages: 0, cwd: snap.cwd, untitled: false,
    activeAt: [...snap.live, ...snap.sessions].find(r => r.id === snap.currentId)?.activeAt ?? Number.POSITIVE_INFINITY,
  }] : []
  const all = [...current, ...snap.live, ...snap.sessions].filter(r => { if (r.kind !== 'main' || seen.has(r.id) || (snap.cwd && r.cwd && r.cwd !== snap.cwd)) return false; seen.add(r.id); return true })
  const q = needle.trim().toLowerCase()
  return sidebarOrder(all).filter(r => !q || historyTitle(snap, r).toLowerCase().includes(q) || r.id.includes(q))
}

function NoFolder(): ReactElement {
  return <div className="xv-empty"><h2>No folder open</h2><p>Open a folder to work on it with Xerxes.</p><button type="button" className="xv-button" onClick={() => store.chooseWorkspace()}>Open Folder</button></div>
}
