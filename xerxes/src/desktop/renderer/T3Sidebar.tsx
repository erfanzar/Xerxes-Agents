// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { isExternalAcpBinding } from './AcpRuntimePicker.js'
import { useShowsAgentChoices } from './agentChoices.js'
import { copyToClipboard } from './CopyButton.js'
import { requestWorkspaceSshForm, type DesktopPageName, type DesktopPanel } from './DesktopPanels.js'
import { elapsedOf } from './duration.js'
import { ElapsedClock } from './ElapsedClock.js'
import { ImportChatModal, OPEN_IMPORT_CHAT_EVENT } from './ImportChatModal.js'
import { LearnedBadge } from './LearnedPanel.js'
import { PickerLayer } from './Overlays.js'
import { useDismissHandlers, useFixedPlacement } from './pickerPrimitives.js'
import { ProjectMonogram } from './ProjectMonogram.js'
import { isMacPlatform } from './runModeView.js'
import { ageOf, store, type Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'
import { RuntimeBrandIcon } from './T3ModelPicker.js'
import {
  formatSnoozeRemaining, isSnoozedActive, normalizeWorkspacePath, partitionInboxThreads,
  recordThreadMetaObservations, snoozePresets, useThreadMetaCache,
  type InboxUndoEntry, type SidebarViewMode, type ThreadInboxState, type ThreadMetaObservation,
} from './threadInbox.js'
import { SIDEBAR_SECTION_ROWS, THIS_MAC, hostOfScope, limitRows, loadCollapsedSections, saveCollapsedSections, workspaceName, type SidebarSection } from './workspaceGroups.js'
import type { AgentBrandProvider } from './XerxesSprites.js'

export function brandProviderOf(raw: unknown): AgentBrandProvider | undefined {
  if (typeof raw !== 'string') return undefined
  const c = raw.trim().toLowerCase()
  if (!c) return undefined
  if (c === 'xerxes' || c === 'native') return 'xerxes'
  if (c === 'antigravity' || c === 'agy' || c.includes('antigravity') || c.startsWith('agy-') || c.startsWith('agy_')) return 'antigravity'
  if (c === 'claude' || c === 'claude-code' || c.includes('claude')) return 'claude-code'
  return c === 'codex' || c.includes('codex') ? 'codex' : 'acp'
}

export interface T3SidebarRow {
  readonly id: string; readonly key: string; readonly title: string; readonly snippet?: string
  readonly status: string; readonly age: string; readonly turnStartedAt?: number; readonly activeAt?: number
  readonly current: boolean; readonly turns: number; readonly cwd: string; readonly branch?: string
  readonly provider?: AgentBrandProvider; readonly host?: string; readonly contextId?: number
  readonly opensWindow?: boolean; readonly offline?: boolean
}
export interface MachineSectionGroup<T> { readonly host: string; readonly isLocal: boolean; readonly sections: readonly SidebarSection<T>[] }
export interface ClampedPopoverRect { readonly left: number; readonly top: number }

export function groupSectionsByMachine<T>(sections: readonly SidebarSection<T>[]): readonly MachineSectionGroup<T>[] {
  const order: string[] = [], byHost = new Map<string, SidebarSection<T>[]>()
  for (const s of sections) {
    const host = s.host || THIS_MAC, list = byHost.get(host)
    if (list) list.push(s)
    else { order.push(host); byHost.set(host, [s]) }
  }
  return order.map(host => ({ host, isLocal: host === THIS_MAC, sections: byHost.get(host)! }))
}

export function clampSidebarPopoverPosition(params: {
  readonly anchor: { readonly left: number; readonly right: number; readonly top: number; readonly bottom: number }
  readonly popup: { readonly width: number; readonly height: number }
  readonly viewport: { readonly width: number; readonly height: number }
  readonly align?: 'left' | 'right'; readonly gap?: number; readonly margin?: number
}): ClampedPopoverRect {
  const gap = params.gap ?? 6, margin = params.margin ?? 8, align = params.align ?? 'right'
  const prefLeft = align === 'right' ? params.anchor.right - params.popup.width : params.anchor.left
  const left = Math.max(margin, Math.min(prefLeft, Math.max(margin, params.viewport.width - params.popup.width - margin)))
  const below = params.anchor.bottom + gap, above = params.anchor.top - params.popup.height - gap
  const maxTop = Math.max(margin, params.viewport.height - params.popup.height - margin)
  return { left, top: below + params.popup.height <= params.viewport.height - margin ? Math.max(margin, below) : above >= margin ? above : Math.max(margin, Math.min(below, maxTop)) }
}

const PORTALED_POPOVER_STYLE = { position: 'fixed', right: 'auto', bottom: 'auto', pointerEvents: 'auto', zIndex: 1 } as const
function applyFixedPopoverPosition(anchorEl: HTMLElement, popupEl: HTMLElement, align: 'left' | 'right' = 'right'): void {
  const pr = popupEl.getBoundingClientRect()
  const pos = clampSidebarPopoverPosition({
    anchor: anchorEl.getBoundingClientRect(),
    popup: { width: pr.width || popupEl.offsetWidth, height: pr.height || popupEl.offsetHeight },
    viewport: { width: window.innerWidth, height: window.innerHeight }, align,
  })
  Object.assign(popupEl.style, { position: 'fixed', right: 'auto', bottom: 'auto', pointerEvents: 'auto', zIndex: '1', left: `${pos.left}px`, top: `${pos.top}px` })
}

const statusDotTone = (s: string): 'working' | 'failed' | 'waiting' | 'idle' =>
  s === 'working' || s === 'running' ? 'working' : s === 'failed' || s === 'error' ? 'failed' : s === 'waiting' ? 'waiting' : 'idle'
const folderStatusDot = (rows: readonly { readonly status: string }[]): 'failed' | 'working' | null =>
  rows.some(r => statusDotTone(r.status) === 'failed') ? 'failed' : rows.some(r => statusDotTone(r.status) === 'working') ? 'working' : null
// Words appear only for states that need the user (waiting, failed); working and offline are a dot plus screen-reader text.
const STATUS_WORD = { working: 'Working', failed: 'Failed', waiting: 'Needs input', offline: 'Offline' } as const
type SlotStatus = keyof typeof STATUS_WORD
const slotStatusOf = (offline: boolean | undefined, tone: 'working' | 'failed' | 'waiting' | 'idle'): SlotStatus | null =>
  tone === 'waiting' && !offline ? 'waiting' : tone === 'working' || tone === 'failed' ? tone : offline ? 'offline' : null
function BranchLabel({ branch }: { readonly branch: string }): ReactElement {
  return <span className="t3-thread__branch-label"><T3Icon name="gitBranch" size={11} className="t3-thread__branch-ico" /><span className="t3-thread__branch">{branch}</span></span>
}
const focusFirstMenuItem = (p: HTMLElement): void => { p.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus({ preventScroll: true }) }
const revealLabel = (): string => {
  if (typeof navigator === 'undefined') return 'Reveal in Finder'
  const ua = `${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`
  return /Win/i.test(ua) ? 'Show in Explorer' : !/Mac/i.test(ua) ? 'Show in Files' : 'Reveal in Finder'
}

type FolderMenuState =
  | { readonly kind: 'local'; readonly key: string; readonly cwd: string; readonly label: string; readonly contextId?: number; readonly x: number; readonly y: number }
  | { readonly kind: 'remote'; readonly key: string; readonly cwd: string; readonly label: string; readonly alias: string; readonly contextId?: number; readonly x: number; readonly y: number }

export function T3Sidebar({
  snap, page, sections, allRows, filter, setFilter, inbox, undo, onUndo, onDismissUndo,
  onSetViewMode, onToggleProjectScope, onClearProjectScope, onTogglePin, onSnooze,
  onToggleShelf, onRemoveWorkspace, onRemoveRemoteHost, canGoBack, canGoForward, onGoBack,
  onGoForward, onOpen, sidebarToggle, runtimeStatus,
}: {
  readonly snap: Pick<Snapshot, 'acpBinding' | 'savedAcpBinding' | 'branch' | 'connection' | 'contextHost' | 'currentId' | 'cwd' | 'noWorkspace' | 'sessionActivity' | 'snippets' | 'storageScope' | 'turnActive' | 'turnSeconds' | 'turnStartedAt' | 'workspaceDirectories' | 'learningCounts'>
  readonly page: DesktopPageName | null; readonly sections: readonly SidebarSection<Snapshot['live'][number]>[]; readonly allRows: readonly T3SidebarRow[]
  readonly filter: string; readonly setFilter: (value: string) => void; readonly inbox: ThreadInboxState; readonly undo: InboxUndoEntry | null
  readonly onUndo: () => void; readonly onDismissUndo: () => void; readonly onSetViewMode: (mode: SidebarViewMode) => void
  readonly onToggleProjectScope: (cwd: string) => void; readonly onClearProjectScope: () => void
  readonly onTogglePin: (id: string, title: string) => void
  readonly onSnooze: (id: string, title: string, wakeAt: number | null) => void; readonly onToggleShelf: (shelf: 'snoozed' | 'settled') => void
  readonly onRemoveWorkspace?: (cwd: string, label: string) => void; readonly onRemoveRemoteHost?: (alias: string) => void
  readonly canGoBack: boolean; readonly canGoForward: boolean; readonly onGoBack: () => void; readonly onGoForward: () => void
  readonly onOpen: (panel: DesktopPanel) => void; readonly sidebarToggle: ReactNode; readonly runtimeStatus: ReactNode
}): ReactElement {
  const online = snap.connection === 'online', needle = filter.trim().toLowerCase()
  const [scopeOpen, setScopeOpen] = useState(false), [addProjectOpen, setAddProjectOpen] = useState(false)
  const agents = useShowsAgentChoices(), [importOpen, setImportOpen] = useState(false), [importRuntime, setImportRuntime] = useState('all')
  const [snoozeMenuId, setSnoozeMenuId] = useState<string | null>(null), [folderMenu, setFolderMenu] = useState<FolderMenuState | null>(null)
  const agentPages = useShowsAgentChoices(), [settledLimit, setSettledLimit] = useState(8), [collapsed, setCollapsed] = useState<ReadonlySet<string>>(loadCollapsedSections)
  const [showAll, setShowAll] = useState<ReadonlySet<string>>(() => new Set())
  const searchRef = useRef<HTMLInputElement>(null), scopeRef = useRef<HTMLDivElement>(null), scopePopRef = useRef<HTMLDivElement>(null)
  const addProjectRef = useRef<HTMLDivElement>(null), addProjectPopRef = useRef<HTMLDivElement>(null)
  const snoozeTriggerRef = useRef<HTMLButtonElement | null>(null), snoozeRef = useRef<HTMLDivElement>(null), folderMenuRef = useRef<HTMLDivElement>(null)

  const clearFilter = (): void => { setFilter(''); searchRef.current?.focus() }
  const activeExt = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null
  const activeProvider: AgentBrandProvider = activeExt ? activeExt.provider : 'xerxes'

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onImp = (e: Event): void => { setScopeOpen(false); setAddProjectOpen(false); setImportRuntime((e as CustomEvent<{ runtime?: string }>).detail?.runtime || 'all'); setImportOpen(true) }
    window.addEventListener(OPEN_IMPORT_CHAT_EVENT, onImp)
    return () => window.removeEventListener(OPEN_IMPORT_CHAT_EVENT, onImp)
  }, [])

  useFixedPlacement(scopeOpen, scopeRef, scopePopRef, (a, p) => applyFixedPopoverPosition(a, p, 'right'))
  useFixedPlacement(addProjectOpen, addProjectRef, addProjectPopRef, (a, p) => applyFixedPopoverPosition(a, p, 'right'), { onPlace: focusFirstMenuItem })
  useFixedPlacement(Boolean(snoozeMenuId), snoozeTriggerRef, snoozeRef, (a, p) => applyFixedPopoverPosition(a, p, 'right'), { onPlace: focusFirstMenuItem }, [snoozeMenuId])
  useDismissHandlers(scopeOpen, [scopeRef, scopePopRef], () => setScopeOpen(false), { target: 'document' })
  useDismissHandlers(addProjectOpen, [addProjectRef, addProjectPopRef], () => setAddProjectOpen(false), { target: 'document', onEscape: () => { setAddProjectOpen(false); addProjectRef.current?.querySelector('button')?.focus() } })
  useDismissHandlers(Boolean(snoozeMenuId), [snoozeRef, snoozeTriggerRef], () => setSnoozeMenuId(null), { target: 'document', onEscape: () => { setSnoozeMenuId(null); snoozeTriggerRef.current?.focus() } })

  useLayoutEffect(() => {
    const el = folderMenuRef.current
    if (!el || !folderMenu) return
    const place = (): void => { const r = el.getBoundingClientRect(); el.style.left = `${Math.max(8, Math.min(folderMenu.x, window.innerWidth - r.width - 8))}px`; el.style.top = `${Math.max(8, Math.min(folderMenu.y, window.innerHeight - r.height - 8))}px` }
    place(); el.querySelector<HTMLElement>('button')?.focus(); window.addEventListener('resize', place)
    return () => window.removeEventListener('resize', place)
  }, [folderMenu])
  useEffect(() => {
    if (!folderMenu) return
    const onKey = (e: KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setFolderMenu(null) } }
    document.addEventListener('keydown', onKey, true); return () => document.removeEventListener('keydown', onKey, true)
  }, [folderMenu])

  const toggleCollapsed = (k: string): void => setCollapsed(p => { const n = new Set(p); if (!n.delete(k)) n.add(k); saveCollapsedSections(n); return n })
  const toggleShowAll = (k: string): void => setShowAll(p => { const n = new Set(p); if (!n.delete(k)) n.add(k); return n })

  const hiddenWs = useMemo(() => new Set(inbox.hiddenWorkspaces.map(normalizeWorkspacePath).filter(Boolean)), [inbox.hiddenWorkspaces])
  const isWsVisible = (cwd: string, remote: boolean): boolean => remote || !cwd || !hiddenWs.has(normalizeWorkspacePath(cwd))
  const visibleSections = useMemo(() => sections.filter(s => isWsVisible(s.cwd, s.kind === 'context' && s.context.remote)), [sections, hiddenWs])
  const currentHost = snap.contextHost ?? hostOfScope(snap.storageScope) ?? THIS_MAC
  const threadMeta = useThreadMetaCache()

  const observations = useMemo((): readonly ThreadMetaObservation[] => {
    const byId = new Map<string, ThreadMetaObservation>()
    const put = (id: string, title: string, status: string, cwd: string | undefined, host: string | undefined, prov: AgentBrandProvider | undefined, auth: boolean, branch: string | undefined, start: number | undefined, act: number | undefined): void => {
      byId.set(id, { id, title, status, ...(cwd ? { cwd } : {}), ...(host ? { host } : {}), ...(prov ? { provider: prov, authoritativeProvider: auth } : {}), ...(branch ? { branch } : {}), ...(start !== undefined ? { turnStartedAt: start } : {}), ...(act !== undefined ? { activeAt: act } : {}) })
    }
    for (const r of allRows) {
      const prov = r.current ? activeProvider : r.provider
      put(r.id, r.snippet ?? r.title, r.status, r.cwd, r.host || (r.contextId === undefined ? currentHost : undefined), prov, r.current || prov !== 'xerxes',
        r.branch || (r.contextId === undefined && r.cwd && r.cwd === snap.cwd ? snap.branch : ''), r.current && snap.turnActive && snap.turnStartedAt != null ? snap.turnStartedAt : r.turnStartedAt, r.activeAt ?? snap.sessionActivity?.[r.id])
    }
    for (const s of sections) {
      if (s.kind === 'context') {
        for (const r of s.rows) if (!byId.has(r.id)) { const p = brandProviderOf(r.provider); put(r.id, r.title, r.status, r.cwd || s.cwd, s.host, p, p !== 'xerxes', r.branch, r.turnStartedAt, r.activeAt) }
      } else {
        for (const r of s.rows) if (!byId.has(r.id)) { const p = r.current ? activeProvider : brandProviderOf(r.provider); put(r.id, snap.snippets[r.id] ?? r.title, r.status, r.cwd || s.cwd, s.host, p, r.current || p !== 'xerxes', r.branch || (r.cwd === snap.cwd ? snap.branch : ''), r.turnStartedAt, r.activeAt ?? snap.sessionActivity?.[r.id]) }
      }
    }
    return [...byId.values()]
  }, [allRows, sections, currentHost, activeProvider, snap.cwd, snap.branch, snap.turnActive, snap.turnStartedAt, snap.sessionActivity, snap.snippets])
  useEffect(() => { if (observations.length) recordThreadMetaObservations(observations) }, [observations])

  const enrichRow = (r: T3SidebarRow): T3SidebarRow => {
    const c = threadMeta[r.id], host = r.host || (r.contextId === undefined ? currentHost : undefined) || c?.host
    const provider: AgentBrandProvider = r.current ? activeProvider : (r.provider ?? brandProviderOf(c?.provider) ?? 'xerxes')
    const branch = r.branch || (r.contextId === undefined && r.cwd && r.cwd === snap.cwd ? snap.branch : '') || c?.branch || ''
    const activeAt = r.activeAt ?? c?.activeAt, working = r.status === 'working' || r.status === 'running'
    const turnStartedAt = working ? (r.current && snap.turnActive && snap.turnStartedAt != null ? snap.turnStartedAt : (r.turnStartedAt ?? c?.turnStartedAt ?? activeAt)) : undefined
    return { ...r, provider, age: r.age || (activeAt !== undefined ? ageOf(activeAt) : ''), ...(host ? { host } : {}), ...(branch ? { branch } : {}), ...(activeAt !== undefined ? { activeAt } : {}), ...(turnStartedAt !== undefined ? { turnStartedAt } : {}) }
  }

  const visibleRows = useMemo(() => {
    const live = allRows.filter(r => r.current || isWsVisible(r.cwd, Boolean(r.host && r.host !== THIS_MAC))).map(enrichRow)
    const present = new Set(live.map(r => r.id)), cachedPins: T3SidebarRow[] = []
    for (const id of inbox.pinnedIds) {
      const c = !present.has(id) ? threadMeta[id] : undefined
      if (!c) continue
      const title = c.title || `#${id.slice(0, 6)}`
      if (needle && !title.toLowerCase().includes(needle) && !id.includes(needle)) continue
      const host = c.host, cwd = c.cwd || '', st = c.status || 'idle', working = st === 'working' || st === 'running'
      const ctx = sections.find((s): s is Extract<typeof s, { kind: 'context' }> => s.kind === 'context' && Boolean(host && s.host === host) && (!cwd || normalizeWorkspacePath(s.cwd) === normalizeWorkspacePath(cwd)))
        ?? sections.find((s): s is Extract<typeof s, { kind: 'context' }> => s.kind === 'context' && Boolean(host && s.host === host))
      cachedPins.push({ id, key: id, title, status: st, age: c.activeAt !== undefined ? ageOf(c.activeAt) : '', current: false, turns: 0, cwd, provider: brandProviderOf(c.provider) ?? 'xerxes', offline: true, ...(working && c.turnStartedAt !== undefined ? { turnStartedAt: c.turnStartedAt } : {}), ...(c.activeAt !== undefined ? { activeAt: c.activeAt } : {}), ...(c.branch ? { branch: c.branch } : {}), ...(host ? { host } : {}), ...(ctx ? { contextId: ctx.context.id } : {}) })
    }
    return cachedPins.length ? [...live, ...cachedPins] : live
  }, [allRows, hiddenWs, inbox.pinnedIds, threadMeta, needle, sections, currentHost, activeProvider, snap.cwd, snap.branch, snap.turnActive, snap.turnStartedAt])

  const hasMultiHost = useMemo(() => {
    const hosts = new Set<string>([...visibleSections.map(s => s.host), ...visibleRows.map(r => r.host)].filter((h): h is string => Boolean(h)))
    return hosts.size > 1 || [...hosts].some(h => h !== THIS_MAC)
  }, [visibleSections, visibleRows])

  const projects = useMemo(() => {
    const map = new Map<string, { cwd: string; name: string; host: string; count: number }>()
    for (const s of visibleSections) { const ex = map.get(s.cwd); if (ex) ex.count += s.rows.length; else map.set(s.cwd, { cwd: s.cwd, name: s.folder || workspaceName(s.cwd) || 'workspace', host: s.host, count: s.rows.length }) }
    for (const d of [snap.cwd, ...(snap.workspaceDirectories ?? [])]) if (d && isWsVisible(d, false) && !map.has(d)) map.set(d, { cwd: d, name: workspaceName(d) || d, host: THIS_MAC, count: 0 })
    for (const r of visibleRows) if (r.cwd && !map.has(r.cwd)) map.set(r.cwd, { cwd: r.cwd, name: workspaceName(r.cwd) || r.cwd, host: r.host || THIS_MAC, count: 1 })
    return [...map.values()]
  }, [visibleSections, visibleRows, snap.cwd, snap.workspaceDirectories, hiddenWs])

  const activeScope = useMemo(() => new Set(inbox.projectScope), [inbox.projectScope])
  const scopedRows = useMemo(() => (activeScope.size === 0 ? visibleRows : visibleRows.filter(r => activeScope.has(r.cwd))), [visibleRows, activeScope])
  const now = Date.now(), partitioned = useMemo(() => partitionInboxThreads(scopedRows, inbox, now), [scopedRows, inbox, now])
  const presets = useMemo(() => snoozePresets(now), [snoozeMenuId]), pinnedSet = useMemo(() => new Set(inbox.pinnedIds), [inbox.pinnedIds])
  const machineGroups = useMemo(() => groupSectionsByMachine(visibleSections.filter(s => activeScope.size === 0 || activeScope.has(s.cwd))), [visibleSections, activeScope])

  const openRow = (r: T3SidebarRow): void => {
    if (r.contextId !== undefined) {
      const s = sections.find((i): i is Extract<typeof i, { kind: 'context' }> => i.kind === 'context' && i.context.id === r.contextId)
      void (s?.rows.some(i => i.id === r.id) ? store.activateContext(r.contextId, r.id) : store.activateContext(r.contextId))
    } else void store.openSession(r.id)
  }
  const openMenu = (r: T3SidebarRow, x: number, y: number): void => { if (r.contextId === undefined) store.openSessionMenu({ id: r.id, key: r.key, title: r.title }, x, y) }

  const renderStatus = (r: T3SidebarRow, tone: 'working' | 'failed' | 'waiting' | 'idle', age: string, dot: boolean, variant: 'inbox' | 'folder' | 'snoozed', wakeAt?: number): ReactNode => {
    const start = tone === 'working' ? (r.current && snap.turnActive && snap.turnStartedAt != null ? snap.turnStartedAt : r.turnStartedAt) : undefined
    const ageEl = tone === 'working' && (start != null || (r.current && snap.turnActive)) ? <ElapsedClock active since={start} baseSeconds={r.current ? snap.turnSeconds : 0} format={elapsedOf} className="sess__age" /> : age ? <span className="sess__age">{age}</span> : null
    const st = slotStatusOf(r.offline, tone)
    if (st === 'waiting' || st === 'failed') return <span className="t3-thread__status" data-status={st}>{dot && <span className="sess__dot" data-status={st} />}<span className="t3-thread__word">{STATUS_WORD[st]}</span>{ageEl}</span>
    if (st === 'working' || st === 'offline') return <span className="t3-thread__status" data-status={st}>{dot && <span className="sess__dot" data-status={st} />}<span className="sr-only">{STATUS_WORD[st]}</span>{ageEl}</span>
    if (variant === 'snoozed' && wakeAt) return <span className="t3-thread__snooze-badge"><T3Icon name="alarmClock" size={11} /><span>{formatSnoozeRemaining(wakeAt, now)}</span></span>
    return age ? <span className="sess__age t3-thread__age">{age}</span> : null
  }

  const renderCard = (r: T3SidebarRow, variant: 'inbox' | 'folder' | 'snoozed' | 'settled'): ReactElement => {
    const title = r.snippet ?? r.title, proj = workspaceName(r.cwd) || 'workspace'
    const host = r.host || (r.contextId === undefined ? currentHost : ''), showHost = Boolean(host && (host !== THIS_MAC || hasMultiHost))
    if (variant === 'settled') return (
      <div key={r.id} className={`t3-thread-wrap t3-thread-wrap--settled${r.current ? ' is-current' : ''}`}>
        <button type="button" className={`sess t3-settled-row${r.current ? ' is-current' : ''}`} onClick={() => openRow(r)} onContextMenu={e => { e.preventDefault(); openMenu(r, e.clientX, e.clientY) }} title={`${proj}${showHost ? ` · ${host}` : ''} · ${title}`}>
          <ProjectMonogram name={proj} seed={r.cwd} size={14} /><span className="sess__t t3-settled-row__title">{title}</span><RuntimeBrandIcon provider={r.provider ?? 'xerxes'} size={12} />{r.age && <span className="sess__age t3-thread__age">{r.age}</span>}
        </button>
        <div className="t3-thread__hover-actions"><button type="button" className="t3-thread__act" title="Pin chat" aria-label={`Pin ${title}`} onClick={e => { e.stopPropagation(); onTogglePin(r.id, title) }}><T3Icon name="pin" size={13} /></button></div>
      </div>
    )
    const tone = statusDotTone(r.status), pinned = pinnedSet.has(r.id), snoozed = isSnoozedActive(inbox.snoozed, r.id, now), wakeAt = inbox.snoozed[r.id], snoozeOpen = snoozeMenuId === r.id
    const branch = r.branch || (r.contextId === undefined && r.cwd && r.cwd === snap.cwd ? snap.branch : ''), prov: AgentBrandProvider = r.provider ?? (r.current ? activeProvider : 'xerxes')
    const age = r.current && !r.age && tone !== 'working' ? 'now' : r.age, nested = variant === 'folder', rich = nested && r.current && Boolean(branch)
    const slot = slotStatusOf(r.offline, tone)
    return (
      <div key={r.id} className={`t3-thread-wrap${nested ? ' t3-thread-wrap--nested' : ''}${r.current ? ' is-current' : ''}${r.offline ? ' is-offline' : ''}${snoozeOpen ? ' has-menu' : ''}`}
        data-thread-id={r.id} data-thread-status={r.offline && tone === 'idle' ? 'offline' : tone} data-thread-provider={prov}>
        <button type="button" className={`sess t3-thread${nested ? ' t3-thread--nested' : ''}${rich ? ' t3-thread--nested-rich' : ''}${r.current ? ' is-current' : ''}`}
          aria-haspopup={r.contextId === undefined ? 'menu' : undefined} title={r.opensWindow ? 'Open this session while the current task continues' : `${proj}${showHost ? ` · ${host}` : ''} · ${title}`}
          onClick={() => openRow(r)} onContextMenu={e => { e.preventDefault(); openMenu(r, e.clientX, e.clientY) }}
          onKeyDown={e => { if (e.key === 'ContextMenu' || (e.key === 'F10' && e.shiftKey)) { e.preventDefault(); const b = e.currentTarget.getBoundingClientRect(); openMenu(r, b.left, b.bottom) } }}>
          {nested ? (
            <div className="t3-thread__nested-body">
              <div className="t3-thread__nested-top">
                <span className="t3-thread__slot" aria-hidden="true">{slot && <span className="sess__dot t3-thread__nested-dot" data-status={slot} />}</span>
                <span className="sess__t t3-thread__title">{title}</span>
                <span className="t3-thread__right">{renderStatus(r, tone, age, false, variant, wakeAt)}{!rich && prov !== 'xerxes' && <span className="t3-thread__provider t3-thread__provider--inline" aria-hidden="true"><RuntimeBrandIcon provider={prov} size={12} /></span>}</span>
              </div>
              {rich && <div className="t3-thread__sub t3-thread__sub--nested"><BranchLabel branch={branch} />{prov !== 'xerxes' && <span className="t3-thread__provider" aria-hidden="true"><RuntimeBrandIcon provider={prov} size={13} /></span>}</div>}
            </div>
          ) : (
            <div className="t3-thread__card">
              <div className="t3-thread__meta"><ProjectMonogram name={proj} seed={r.cwd} size={14} /><span className="t3-thread__project">{proj}</span>{showHost && <span className="t3-thread__host">· {host}</span>}<span className="t3-thread__spacer" /><span className="t3-thread__right">{renderStatus(r, tone, age, true, variant, wakeAt)}</span></div>
              <div className="t3-thread__title-row"><span className="sess__t t3-thread__title">{title}</span></div>
              <div className="t3-thread__sub">{branch ? <BranchLabel branch={branch} /> : <span className="t3-thread__branch" />}{prov !== 'xerxes' && <span className="t3-thread__provider" aria-hidden="true"><RuntimeBrandIcon provider={prov} size={13} /></span>}</div>
            </div>
          )}
        </button>
        <div className="t3-thread__hover-actions" aria-label="Chat quick actions">
          {variant === 'snoozed' ? <button type="button" className="t3-thread__act" title="Wake chat now" aria-label={`Wake ${title}`} onClick={e => { e.stopPropagation(); onSnooze(r.id, title, null) }}><T3Icon name="undo" size={13} /></button> : <>
            <button type="button" className={`t3-thread__act${pinned ? ' is-active' : ''}`} title={pinned ? 'Unpin chat' : 'Pin chat'} aria-label={pinned ? `Unpin ${title}` : `Pin ${title}`} onClick={e => { e.stopPropagation(); onTogglePin(r.id, title) }}><T3Icon name={pinned ? 'pinOff' : 'pin'} size={13} /></button>
            <button type="button" className={`t3-thread__act${snoozed || snoozeOpen ? ' is-active' : ''}`} title="Snooze chat" aria-label={`Snooze ${title}`} aria-haspopup="menu" aria-expanded={snoozeOpen} onClick={e => { e.stopPropagation(); snoozeTriggerRef.current = e.currentTarget; setSnoozeMenuId(c => (c === r.id ? null : r.id)) }}><T3Icon name="alarmClock" size={13} /></button>
          </>}
        </div>
        {snoozeOpen && (
          <PickerLayer><div ref={snoozeRef} className="t3-snooze-menu" role="menu" onKeyDown={e => moveMenuFocus(e, e.currentTarget)} aria-label={`Snooze ${title}`} style={PORTALED_POPOVER_STYLE}>
            <div className="t3-snooze-menu__head">Snooze until</div>
            {presets.map(p => <button key={p.id} type="button" role="menuitem" className="t3-snooze-menu__item" onClick={e => { e.stopPropagation(); setSnoozeMenuId(null); onSnooze(r.id, title, p.wakeAt) }}><span>{p.label}</span><span className="t3-snooze-menu__meta">{p.detail}</span></button>)}
          </div></PickerLayer>
        )}
      </div>
    )
  }

  const shownSettled = partitioned.settled.slice(0, settledLimit), hiddenSettled = Math.max(0, partitioned.settled.length - shownSettled.length)
  const footerNav: ReadonlyArray<{ readonly id: DesktopPageName; readonly label: string; readonly title: string; readonly icon: 'sparkles' | 'bot' | 'workflow' | 'alarmClock'; readonly needsOnline?: boolean; readonly extra?: ReactNode }> = [
    { id: 'xerxes', label: 'Superagent', title: 'Superagent', icon: 'sparkles' },
    { id: 'agents', label: 'Agents', title: 'Agents', icon: 'bot' },
    { id: 'extensions', label: 'Skills', title: 'Skills & tools', icon: 'workflow', needsOnline: true, extra: <LearnedBadge snap={snap} /> },
    { id: 'schedules', label: 'Schedules', title: 'Scheduled jobs', icon: 'alarmClock', needsOnline: true },
  ]
  // Superagent and Agents manage other agents, so they come with the agent controls in Settings.
  const shownNav = footerNav.filter(i => agentPages || (i.id !== 'xerxes' && i.id !== 'agents') || page === i.id)
  const activeIds = new Set(partitioned.active.map(row => row.id))

  return (
    <aside id="session-sidebar" className="side t3-side" data-app-sidebar="true" data-sidebar-view={inbox.viewMode} aria-label="Sessions">
      <div className="side__head t3-side__head">
        {sidebarToggle}
        <button type="button" className="t3-wordmark" title="Return to active chat" onClick={() => onOpen(null)}><span className="t3-wordmark__brand">Xerxes</span><span className="t3-wordmark__sub">Agents</span></button>
        <div className="t3-side__history" role="group" aria-label="Navigation history">
          <button type="button" className="t3-icon-btn" disabled={!canGoBack} title="Back" aria-label="Go back" onClick={onGoBack}><T3Icon name="arrowLeft" size={14} /></button>
          <button type="button" className="t3-icon-btn" disabled={!canGoForward} title="Forward" aria-label="Go forward" onClick={onGoForward}><T3Icon name="arrowRight" size={14} /></button>
        </div>
      </div>

      <div className="t3-side__new-row">
        <button type="button" className="t3-side__new" disabled={!online} title={snap.cwd ? `New chat in ${workspaceName(snap.cwd)} (${isMacPlatform() ? '⌘N' : 'Ctrl+N'})` : `New chat (${isMacPlatform() ? '⌘N' : 'Ctrl+N'})`} aria-label="New chat" aria-keyshortcuts={isMacPlatform() ? 'Meta+N' : 'Control+N'} onClick={() => { if (!snap.turnActive) onOpen(null); store.newChat() }}>
          <T3Icon name="squarePen" size={14} /><span className="t3-side__new-label">New chat</span><kbd className="t3-side__new-kbd" aria-hidden="true">{isMacPlatform() ? '⌘N' : 'Ctrl+N'}</kbd>
        </button>
      </div>

      <div className="t3-side__toolbar">
        <label className="t3-side__search">
          <T3Icon name="search" size={14} className="t3-side__search-icon" />
          <input ref={searchRef} className="t3-side__search-input" value={filter} onChange={e => setFilter(e.target.value)} placeholder="Search" disabled={!online} aria-label="Filter chats" spellCheck={false}
            onKeyDown={e => { if (e.nativeEvent.isComposing) return; if (e.key === 'Escape' && filter) { e.preventDefault(); e.stopPropagation(); setFilter('') } else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); store.openSessionSearch(filter.trim()) } }} />
          {filter && <button type="button" className="t3-side__search-clear" aria-label="Clear filter" onClick={clearFilter}><T3Icon name="close" size={12} /></button>}
        </label>

        <div className="t3-side__scope-anchor" ref={scopeRef}>
          <button type="button" className={`t3-icon-btn t3-side__toolbtn${scopeOpen || activeScope.size > 0 || inbox.viewMode === 'inbox' ? ' is-active' : ''}`}
            title={`Sidebar view (${inbox.viewMode === 'folders' ? 'Projects' : 'Inbox'})${activeScope.size > 0 ? ` · ${activeScope.size} filtered` : ''}`}
            aria-label="Sidebar view and project filter" aria-haspopup="dialog" aria-expanded={scopeOpen} onClick={() => { setAddProjectOpen(false); setScopeOpen(v => !v) }}>
            <T3Icon name="filterLines" size={14} />{activeScope.size > 0 && <span className="t3-side__scope-dot" aria-hidden="true" />}
          </button>
          {scopeOpen && (
            <PickerLayer><div ref={scopePopRef} className="t3-scope-pop" role="dialog" aria-label="Sidebar view and project filter" style={PORTALED_POPOVER_STYLE}>
              <div className="t3-scope-pop__sec">
                <div className="t3-scope-pop__label">View</div>
                <div className="t3-scope-pop__seg" role="radiogroup" aria-label="Sidebar layout">
                  <button type="button" role="radio" aria-checked={inbox.viewMode === 'folders'} className={inbox.viewMode === 'folders' ? 'is-on' : ''} onClick={() => onSetViewMode('folders')}><T3Icon name="folders" size={13} /><span>Projects</span></button>
                  <button type="button" role="radio" aria-checked={inbox.viewMode === 'inbox'} className={inbox.viewMode === 'inbox' ? 'is-on' : ''} onClick={() => onSetViewMode('inbox')}><T3Icon name="inbox" size={13} /><span>Inbox</span></button>
                </div>
              </div>
              {projects.length > 0 && (
                <div className="t3-scope-pop__sec">
                  <div className="t3-scope-pop__head"><span className="t3-scope-pop__label">Projects</span>{activeScope.size > 0 && <button type="button" className="t3-scope-pop__clear" onClick={onClearProjectScope}>Reset</button>}</div>
                  <div className="t3-scope-pop__list">
                    <button type="button" className={`t3-scope-pop__row${activeScope.size === 0 ? ' is-selected' : ''}`} onClick={onClearProjectScope}><span>All projects</span><span className="t3-scope-pop__count">{allRows.length}</span></button>
                    {projects.map(p => <button key={`${p.host}:${p.cwd}`} type="button" className={`t3-scope-pop__row${activeScope.has(p.cwd) ? ' is-selected' : ''}`} onClick={() => onToggleProjectScope(p.cwd)}><ProjectMonogram name={p.name} seed={p.cwd} size={14} /><span className="t3-scope-pop__name">{p.name}{p.host !== THIS_MAC ? ` · ${p.host}` : ''}</span><span className="t3-scope-pop__count">{p.count}</span></button>)}
                  </div>
                </div>
              )}
            </div></PickerLayer>
          )}
        </div>

        <div className="t3-side__scope-anchor" ref={addProjectRef}>
          <button type="button" className={`t3-icon-btn t3-side__toolbtn${addProjectOpen ? ' is-active' : ''}`} title="Add project (Local or SSH)…" aria-label="Add project" aria-haspopup="menu" aria-expanded={addProjectOpen} onClick={() => { setScopeOpen(false); setAddProjectOpen(v => !v) }}><T3Icon name="folderPlus" size={14} /></button>
          {addProjectOpen && (
            <PickerLayer><div ref={addProjectPopRef} className="t3-add-pop" role="menu" onKeyDown={e => moveMenuFocus(e, e.currentTarget)} aria-label="Add project source" style={PORTALED_POPOVER_STYLE}>
              <div className="t3-scope-pop__label">Add project</div>
              <button type="button" role="menuitem" className="t3-add-pop__option" onClick={() => { setAddProjectOpen(false); store.chooseWorkspace() }}><span className="t3-add-pop__icon" aria-hidden="true"><T3Icon name="monitor" size={14} /></span><span className="t3-add-pop__text"><strong>Local folder</strong><small>Open a project on This Mac</small></span></button>
              <button type="button" role="menuitem" className="t3-add-pop__option" onClick={() => { setAddProjectOpen(false); requestWorkspaceSshForm(); onOpen('workspace') }}><span className="t3-add-pop__icon" aria-hidden="true"><T3Icon name="server" size={14} /></span><span className="t3-add-pop__text"><strong>Connect via SSH</strong><small>Open a project on a remote host</small></span></button>
            </div></PickerLayer>
          )}
        </div>

        {agents && <button type="button" className={`t3-icon-btn t3-side__toolbtn${importOpen ? ' is-active' : ''}`} disabled={!online} title="Import chat from Antigravity, Claude Code, Codex, or ACP…" aria-label="Import chat from runtime" onClick={() => { setScopeOpen(false); setAddProjectOpen(false); setImportRuntime('all'); setImportOpen(true) }}><T3Icon name="download" size={14} /></button>}
      </div>

      <ImportChatModal open={importOpen} initialRuntime={importRuntime} {...(snap.cwd ? { currentCwd: snap.cwd } : {})} onClose={() => setImportOpen(false)} onImported={() => onOpen(null)} />

      <nav className="side__list t3-side__list" aria-label="Chats">
        {online && needle.length >= 2 && <button type="button" className="t3-side__search-messages" onClick={() => store.openSessionSearch(filter.trim())}><T3Icon name="search" size={14} /><span>Search all messages</span><kbd>{isMacPlatform() ? '⌘' : 'Ctrl+'}Enter</kbd></button>}
        {needle && !scopedRows.length && <div className="side__empty t3-side__empty" role="status">No chat matches “{filter.trim()}”. <button type="button" className="linkish" onClick={clearFilter}>Clear filter</button></div>}
        {partitioned.pinned.length > 0 && <section className="t3-side__section" aria-label="Pinned chats"><div className="t3-side__sec-head"><T3Icon name="pin" size={11} /><span>Pinned</span><span className="t3-side__sec-count">{partitioned.pinned.length}</span></div><div className="t3-side__cards">{partitioned.pinned.map(r => renderCard(r, 'inbox'))}</div></section>}

        {inbox.viewMode === 'inbox' ? <>
          {partitioned.active.length > 0 && <section className="t3-side__section" aria-label="Active chats">{partitioned.pinned.length > 0 && <div className="t3-side__sec-head"><span>Active</span><span className="t3-side__sec-count">{partitioned.active.length}</span></div>}<div className="t3-side__cards">{partitioned.active.map(r => renderCard(r, 'inbox'))}</div></section>}
          {!needle && !partitioned.pinned.length && !partitioned.active.length && (
            <div className="side__empty t3-side__empty">
              {activeScope.size > 0 ? <>No active chats in selected projects. <button type="button" className="linkish" onClick={onClearProjectScope}>Show all</button></>
                : partitioned.settled.length || partitioned.snoozed.length ? 'All caught up. Every chat is snoozed or done.'
                  : snap.noWorkspace ? (snap.storageScope?.startsWith('ssh:') ? 'Remote chats appear after connecting' : 'Choose a project folder to begin')
                    : online ? 'No chats yet. Start a new chat above.' : 'Connecting…'}
            </div>
          )}
        </> : (
          <div className="t3-side__machines" data-machine-grouped="true">
            {machineGroups.map(machine => {
              const mKey = `machine:${machine.host}`, mFold = !needle && collapsed.has(mKey)
              const rendered = machine.sections.map(section => {
                const folderRows: T3SidebarRow[] = section.kind === 'context'
                  ? section.rows.filter(r => (!needle || r.title.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle)) && activeIds.has(r.id)).map(r => {
                      const prov = brandProviderOf(r.provider), offline = section.context.availability === 'offline' || section.context.availability === 'no-runtime'
                      return enrichRow({ id: r.id, key: r.id, title: r.title, status: r.status, age: r.activeAt !== undefined ? ageOf(r.activeAt) : '', current: false, turns: 0, cwd: r.cwd || section.cwd, host: section.host, contextId: section.context.id, ...(r.turnStartedAt !== undefined ? { turnStartedAt: r.turnStartedAt } : {}), ...(r.activeAt !== undefined ? { activeAt: r.activeAt } : {}), ...(prov ? { provider: prov } : {}), ...(r.branch ? { branch: r.branch } : {}), ...(offline ? { offline: true } : {}) })
                    })
                  : section.rows.filter(r => activeIds.has(r.id)).map(r => {
                      const prov = r.current ? activeProvider : brandProviderOf(r.provider), act = r.activeAt ?? snap.sessionActivity?.[r.id], br = r.branch || (r.cwd === snap.cwd ? snap.branch : '')
                      return enrichRow({ id: r.id, key: r.key, title: r.title, status: r.status, age: r.age || (act !== undefined ? ageOf(act) : ''), current: r.current, turns: r.turns, cwd: r.cwd || section.cwd, host: section.host, opensWindow: snap.turnActive && r.id !== snap.currentId, ...(snap.snippets[r.id] !== undefined ? { snippet: snap.snippets[r.id] } : {}), ...(r.turnStartedAt !== undefined ? { turnStartedAt: r.turnStartedAt } : {}), ...(act !== undefined ? { activeAt: act } : {}), ...(br ? { branch: br } : {}), ...(prov ? { provider: prov } : {}) })
                    })
                return { section, folderRows }
              }).filter(e => !needle || e.folderRows.length > 0)
              if (needle && !rendered.length) return null
              const allMRows = rendered.flatMap(e => e.folderRows), mDot = mFold ? folderStatusDot(allMRows) : null
              return (
                <section key={mKey} className={`t3-machine${machine.isLocal ? ' t3-machine--local' : ' t3-machine--remote'}`} data-machine-group={machine.host} data-collapsed={mFold || undefined}>
                  <div className="t3-machine__head">
                    <button type="button" className="t3-machine__cap" aria-expanded={!mFold} aria-haspopup={!machine.isLocal ? 'menu' : undefined}
                      title={`${machine.host} · ${rendered.length} ${rendered.length === 1 ? 'project' : 'projects'}${!machine.isLocal ? ' (right-click for options)' : ''}`}
                      onClick={() => toggleCollapsed(mKey)}
                      onContextMenu={e => { if (machine.isLocal) return; e.preventDefault(); const f = rendered[0]?.section; setFolderMenu({ kind: 'remote', key: mKey, cwd: f?.cwd ?? '', label: machine.host, alias: (f?.kind === 'context' ? f.context.alias : undefined) || machine.host, ...(f?.kind === 'context' ? { contextId: f.context.id } : {}), x: e.clientX, y: e.clientY }) }}>
                      <T3Icon name={machine.isLocal ? 'monitor' : 'server'} size={12} className="t3-machine__ico" />
                      <span className="t3-machine__name">{machine.host}</span>
                      {mDot && <span className="t3-folder__dot" data-tone={mDot} aria-hidden="true" />}
                      {mFold && allMRows.length > 0 && <span className="t3-machine__count">{allMRows.length}</span>}
                      <T3Icon name="chevronDown" size={11} className={`t3-folder__chev${mFold ? ' is-collapsed' : ''}`} />
                    </button>
                    {machine.isLocal && <button type="button" className="t3-machine__action" title="Add project folder on This Mac…" aria-label="Add project on This Mac" onClick={() => store.chooseWorkspace()}><T3Icon name="plus" size={12} /></button>}
                  </div>
                  {!mFold && (
                    <div className="t3-machine__projects">
                      {rendered.map(({ section, folderRows }) => {
                        const folded = !needle && collapsed.has(section.key), all = Boolean(needle) || showAll.has(section.key)
                        const { shown, hidden } = limitRows(folderRows, SIDEBAR_SECTION_ROWS, all, snap.currentId), dot = folded ? folderStatusDot(folderRows) : null
                        const openFm = (x: number, y: number): void => setFolderMenu(section.kind === 'context' && section.context.remote
                          ? { kind: 'remote', key: section.key, cwd: section.cwd, label: section.folder, alias: section.context.alias || section.host, contextId: section.context.id, x, y }
                          : { kind: 'local', key: section.key, cwd: section.cwd, label: section.folder, ...(section.kind === 'context' ? { contextId: section.context.id } : {}), x, y })
                        return (
                          <div key={section.key} className={`t3-folder${section.kind !== 'context' && section.cwd === snap.cwd ? ' is-home' : ''}${folderMenu?.key === section.key ? ' has-menu' : ''}`} data-project-folder={section.cwd} data-collapsed={folded || undefined}>
                            <div className="t3-folder__head">
                              <button type="button" className="t3-folder__cap" aria-expanded={folderRows.length ? !folded : undefined}
                                title={!folderRows.length ? `Open ${section.label} (${section.cwd}) · right-click for workspace actions` : `${section.cwd} · right-click for workspace actions`}
                                onClick={() => {
                                  if (section.kind === 'context' && folderRows.length === 0) { void store.activateContext(section.context.id); return }
                                  if (!folderRows.length) {
                                    if (section.cwd === snap.cwd) onOpen(null)
                                    else void store.enterWorkspace(section.cwd)
                                    return
                                  }
                                  toggleCollapsed(section.key)
                                }}
                                onContextMenu={e => { e.preventDefault(); openFm(e.clientX, e.clientY) }}
                                onKeyDown={e => { if (e.key === 'ContextMenu' || (e.key === 'F10' && e.shiftKey)) { e.preventDefault(); const b = e.currentTarget.getBoundingClientRect(); openFm(b.left, b.bottom) } }}>
                                <ProjectMonogram name={section.folder} seed={section.cwd} size={16} /><span className="t3-folder__name">{section.folder}</span>
                                {dot && <span className="t3-folder__dot" data-tone={dot} aria-hidden="true" />}
                                {folderRows.length > 0 && <span className="t3-folder__count">{folderRows.length}</span>}
                                {folderRows.length > 0 && <T3Icon name="chevronDown" size={12} className={`t3-folder__chev${folded ? ' is-collapsed' : ''}`} />}
                              </button>
                              {section.kind === 'context'
                                ? <button type="button" className="t3-folder__new" title={`Open ${section.label}`} aria-label={`Open ${section.label}`} onClick={() => void store.activateContext(section.context.id)}><T3Icon name="arrowRight" size={12} /></button>
                                : <button type="button" className="t3-folder__new" disabled={!online} title={`New chat in ${section.folder}`} aria-label={`New chat in ${section.folder}`} onClick={() => { if (!snap.turnActive) onOpen(null); store.newChatIn(section.cwd) }}><T3Icon name="squarePen" size={12} /></button>}
                            </div>
                            {!folded && shown.length > 0 && (
                              <div className="t3-folder__rows">
                                {shown.map(r => renderCard(r, 'folder'))}
                                {!needle && (hidden > 0 || (all && folderRows.length > SIDEBAR_SECTION_ROWS)) && <button type="button" className="t3-folder__more" onClick={() => toggleShowAll(section.key)}>{hidden > 0 ? `Show ${hidden} more` : 'Show less'}</button>}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}
                </section>
              )
            })}
            {!needle && !machineGroups.length && <div className="side__empty t3-side__empty">{snap.noWorkspace ? (snap.storageScope?.startsWith('ssh:') ? 'Remote chats appear after connecting' : 'Choose a project folder to begin') : online ? 'No projects yet. Use Add folder above to add one.' : 'Connecting…'}</div>}
          </div>
        )}

        {(partitioned.snoozed.length > 0 || partitioned.settled.length > 0) && (
          <div className="t3-side__shelves">
            {([
              ['snoozed', 'Snoozed', 'Snoozed chats', Boolean(needle) || inbox.snoozedOpen, partitioned.snoozed.length, () => <div className="t3-shelf__body">{partitioned.snoozed.map(r => renderCard(r, 'snoozed'))}</div>],
              ['settled', 'Done', 'Done chats', Boolean(needle) || inbox.settledOpen, partitioned.settled.length, () => <div className="t3-shelf__body t3-shelf__body--settled">{shownSettled.map(r => renderCard(r, 'settled'))}{hiddenSettled > 0 && <button type="button" className="t3-folder__more" onClick={() => setSettledLimit(l => l + 12)}>Show {Math.min(hiddenSettled, 12)} more</button>}</div>],
            ] as const).map(([key, lbl, aria, open, count, body]) => count > 0 ? (
              <section key={key} className="t3-shelf" aria-label={aria}>
                {needle ? <div className="t3-side__sec-head">{lbl}<span className="t3-side__sec-count">{count}</span></div> : <button type="button" className="t3-shelf__toggle" aria-expanded={open} onClick={() => onToggleShelf(key)}>
                  <span>{lbl}</span><span className="t3-shelf__right"><span className="t3-shelf__count">{count}</span><T3Icon name={open ? 'chevronDown' : 'chevronRight'} size={12} /></span>
                </button>}
                {open && body()}
              </section>
            ) : null)}
          </div>
        )}
      </nav>

      {folderMenu && (
        <PickerLayer>
          <div className="backdrop backdrop--clear" onClick={() => setFolderMenu(null)} onContextMenu={e => { e.preventDefault(); setFolderMenu(null) }} />
          <div ref={folderMenuRef} className="menu t3-folder-menu" role="menu" aria-label={`Workspace actions for ${folderMenu.label}`} style={{ left: folderMenu.x, top: folderMenu.y }} onKeyDown={e => moveMenuFocus(e, e.currentTarget)}>
            {folderMenu.contextId !== undefined && <button type="button" role="menuitem" className="menu__item" onClick={() => { const id = folderMenu.contextId!; setFolderMenu(null); void store.activateContext(id) }}><T3Icon name="arrowRight" size={13} /><span>Open workspace</span></button>}
            {folderMenu.kind === 'local' && folderMenu.contextId === undefined && <button type="button" role="menuitem" className="menu__item" disabled={!online} onClick={() => { const t = folderMenu.cwd; setFolderMenu(null); if (!snap.turnActive) onOpen(null); store.newChatIn(t) }}><T3Icon name="squarePen" size={13} /><span>New chat</span></button>}
            {folderMenu.kind === 'local' && typeof window !== 'undefined' && typeof window.xerxes?.fileAction === 'function' && <button type="button" role="menuitem" className="menu__item" onClick={() => { const t = folderMenu.cwd; setFolderMenu(null); void window.xerxes.fileAction?.('reveal', '.', t) }}><T3Icon name="folderOpen" size={13} /><span>{revealLabel()}</span></button>}
            {(folderMenu.kind === 'local' || folderMenu.cwd) && <button type="button" role="menuitem" className="menu__item" onClick={() => { const t = folderMenu.cwd; setFolderMenu(null); void copyToClipboard(t) }}><T3Icon name="copy" size={13} /><span>Copy path</span></button>}
            {(folderMenu.kind === 'remote' || folderMenu.contextId === undefined) && <>
              <div className="menu__sep" />
              <button type="button" role="menuitem" className="menu__item menu__item--danger"
                title={folderMenu.kind === 'remote' ? 'Remove saved SSH host from sidebar without modifying the remote machine' : 'Remove from sidebar without deleting any files on disk'}
                onClick={() => { const m = folderMenu; setFolderMenu(null); if (m.kind === 'remote') { if (onRemoveRemoteHost) onRemoveRemoteHost(m.alias); else void store.removeRemoteHost(m.alias) } else { if (onRemoveWorkspace) onRemoveWorkspace(m.cwd, m.label); else void store.removeWorkspace(m.cwd) } }}>
                <T3Icon name="trash" size={13} /><span>{folderMenu.kind === 'remote' ? 'Remove SSH host' : 'Remove workspace'}</span>
              </button>
            </>}
          </div>
        </PickerLayer>
      )}

      {undo && (
        <div className="t3-undo-notice" role="status" aria-live="polite">
          <span className="t3-undo-notice__text">{undo.verb === 'Settled' ? 'Done:' : undo.verb} “{undo.title}”</span>
          <button type="button" className="t3-undo-notice__btn" onClick={onUndo}><T3Icon name="undo" size={12} /><span>Undo</span></button>
          <button type="button" className="t3-undo-notice__close" aria-label="Dismiss undo notice" onClick={onDismissUndo}><T3Icon name="close" size={12} /></button>
        </div>
      )}

      <footer className="studio-side-bottom t3-side__foot">
        <div className="t3-side__foot-grid" role="group" aria-label="Workspace destinations">
          {shownNav.map(i => (
            <button key={i.id} type="button" className={`t3-foot-link${page === i.id ? ' is-selected' : ''}`} aria-pressed={page === i.id} disabled={i.needsOnline && !online} title={i.title} aria-label={i.label} onClick={() => onOpen(page === i.id ? null : i.id)}>
              <T3Icon name={i.icon} size={14} /><span>{i.label}</span>{i.extra}
            </button>
          ))}
        </div>
        <div className="t3-side__foot-status">
          {runtimeStatus}
          <span className="t3-side__foot-utils" role="group" aria-label="App">
            <button type="button" className="t3-foot-link t3-foot-link--icon" disabled={!online} title="Usage & provider plans" aria-label="Usage" onClick={() => onOpen('usage')}><T3Icon name="barChart" size={14} /></button>
            <button type="button" className="t3-foot-link t3-foot-link--icon vibes-foot__settings" title="Settings (⌘,)" aria-label="Settings" onClick={() => store.openSettings()}><T3Icon name="settingsGear" size={14} /></button>
          </span>
        </div>
      </footer>
    </aside>
  )
}
