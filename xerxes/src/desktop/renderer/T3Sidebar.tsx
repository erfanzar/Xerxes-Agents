// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Desktop Sidebar with Machine + Project Folder Grouping:
 * - 52px top chrome: sidebar toggle + `Xerxes Agents` wordmark + adjacent Back/Forward arrows.
 * - Borderless inline `Search` + 3 right-aligned icons (Filter/View, Add Project, New Thread).
 * - Projects mode (default): Machine groups (`This Mac`, SSH hosts) → Project Folders
 *   (monogram, name, collapsed status dot + count swapping on hover to New Thread, rotating
 *   trailing chevron) → clean vertical-guide nested thread rows (rich active row with branch
 *   & runtime emblem; single-line calm inactive rows with hover Pin/Snooze/Settle).
 * - Inbox mode (optional via filter menu): flat chronological 3-line cards.
 * - Pinned threads at top, collapsible `Snoozed` & `Settled  N >` bottom shelves,
 *   Undo banner (`⌘Z`), and labeled workspace navigation footer.
 */

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { isMacPlatform } from './runModeView.js'
import { ageOf, store, type Snapshot } from './store.js'
import { PickerLayer } from './Overlays.js'
import { ProjectMonogram } from './ProjectMonogram.js'
import { T3Icon } from './T3Icons.js'
import { ImportChatModal, OPEN_IMPORT_CHAT_EVENT } from './ImportChatModal.js'
import { copyToClipboard } from './CopyButton.js'
import { LearnedBadge } from './LearnedPanel.js'
import { ElapsedClock } from './ElapsedClock.js'
import { elapsedOf } from './duration.js'
import { isExternalAcpBinding } from './AcpRuntimePicker.js'
import { RuntimeBrandIcon } from './T3ModelPicker.js'
import type { AgentBrandProvider } from './XerxesSprites.js'
import {
  formatSnoozeRemaining,
  isSnoozedActive,
  normalizeWorkspacePath,
  partitionInboxThreads,
  recordThreadMetaObservations,
  snoozePresets,
  useThreadMetaCache,
  type InboxUndoEntry,
  type SidebarViewMode,
  type ThreadInboxState,
  type ThreadMetaObservation,
} from './threadInbox.js'
import {
  SIDEBAR_SECTION_ROWS,
  THIS_MAC,
  hostOfScope,
  limitRows,
  loadCollapsedSections,
  saveCollapsedSections,
  workspaceName,
  type SidebarSection,
} from './workspaceGroups.js'
import { requestWorkspaceSshForm, type DesktopPageName, type DesktopPanel } from './DesktopPanels.js'

/** Map wire/cached provider or ACP agent IDs onto Desktop's brand icon set. */
export function brandProviderOf(raw: unknown): AgentBrandProvider | undefined {
  if (typeof raw !== 'string') return undefined
  const clean = raw.trim().toLowerCase()
  if (!clean) return undefined
  if (clean === 'xerxes' || clean === 'native') return 'xerxes'
  if (
    clean === 'antigravity'
    || clean === 'agy'
    || clean.includes('antigravity')
    || clean.startsWith('agy-')
    || clean.startsWith('agy_')
  ) {
    return 'antigravity'
  }
  if (clean === 'claude' || clean === 'claude-code' || clean.includes('claude')) return 'claude-code'
  if (clean === 'codex' || clean.includes('codex')) return 'codex'
  return 'acp'
}

export interface T3SidebarRow {
  readonly id: string
  readonly key: string
  readonly title: string
  readonly snippet?: string
  readonly status: string
  readonly age: string
  readonly turnStartedAt?: number
  readonly activeAt?: number
  readonly current: boolean
  readonly turns: number
  readonly cwd: string
  readonly branch?: string
  readonly provider?: AgentBrandProvider
  readonly host?: string
  readonly contextId?: number
  readonly opensWindow?: boolean
  readonly offline?: boolean
}

export interface MachineSectionGroup<T> {
  readonly host: string
  readonly isLocal: boolean
  readonly sections: readonly SidebarSection<T>[]
}

/**
 * Groups `SidebarSection`s by machine (`This Mac` first, then remote SSH hosts),
 * preserving `sidebarSections()`'s stable host and folder ordering.
 */
export function groupSectionsByMachine<T>(
  sections: readonly SidebarSection<T>[],
): readonly MachineSectionGroup<T>[] {
  const order: string[] = []
  const byHost = new Map<string, SidebarSection<T>[]>()
  for (const section of sections) {
    const host = section.host || THIS_MAC
    const list = byHost.get(host)
    if (list) list.push(section)
    else {
      order.push(host)
      byHost.set(host, [section])
    }
  }
  return order.map(host => ({
    host,
    isLocal: host === THIS_MAC,
    sections: byHost.get(host)!,
  }))
}

export interface ClampedPopoverRect {
  readonly left: number
  readonly top: number
}

/**
 * Compute viewport-clamped `position: fixed` coordinates for a sidebar popover
 * portaled through `PickerLayer`, flipping upward when below-anchor space is
 * insufficient so narrow sidebars and bottom thread rows never clip.
 */
export function clampSidebarPopoverPosition(params: {
  readonly anchor: { readonly left: number; readonly right: number; readonly top: number; readonly bottom: number }
  readonly popup: { readonly width: number; readonly height: number }
  readonly viewport: { readonly width: number; readonly height: number }
  readonly align?: 'left' | 'right'
  readonly gap?: number
  readonly margin?: number
}): ClampedPopoverRect {
  const gap = params.gap ?? 6
  const margin = params.margin ?? 8
  const align = params.align ?? 'right'
  const preferredLeft = align === 'right' ? params.anchor.right - params.popup.width : params.anchor.left
  const maxLeft = Math.max(margin, params.viewport.width - params.popup.width - margin)
  const left = Math.max(margin, Math.min(preferredLeft, maxLeft))
  const belowTop = params.anchor.bottom + gap
  const fitsBelow = belowTop + params.popup.height <= params.viewport.height - margin
  const aboveTop = params.anchor.top - params.popup.height - gap
  const maxTop = Math.max(margin, params.viewport.height - params.popup.height - margin)
  const top = fitsBelow
    ? Math.max(margin, belowTop)
    : aboveTop >= margin
      ? aboveTop
      : Math.max(margin, Math.min(belowTop, maxTop))
  return { left, top }
}

function applyFixedPopoverPosition(
  anchorEl: HTMLElement,
  popupEl: HTMLElement,
  align: 'left' | 'right' = 'right',
): void {
  const anchorRect = anchorEl.getBoundingClientRect()
  const popupRect = popupEl.getBoundingClientRect()
  const pos = clampSidebarPopoverPosition({
    anchor: anchorRect,
    popup: { width: popupRect.width || popupEl.offsetWidth, height: popupRect.height || popupEl.offsetHeight },
    viewport: { width: window.innerWidth, height: window.innerHeight },
    align,
  })
  popupEl.style.position = 'fixed'
  popupEl.style.right = 'auto'
  popupEl.style.bottom = 'auto'
  popupEl.style.pointerEvents = 'auto'
  popupEl.style.zIndex = '1'
  popupEl.style.left = `${pos.left}px`
  popupEl.style.top = `${pos.top}px`
}

const PORTALED_POPOVER_STYLE = {
  position: 'fixed',
  right: 'auto',
  bottom: 'auto',
  pointerEvents: 'auto',
  zIndex: 1,
} as const

function statusDotTone(status: string): 'working' | 'failed' | 'waiting' | 'idle' {
  if (status === 'working' || status === 'running') return 'working'
  if (status === 'failed' || status === 'error') return 'failed'
  if (status === 'waiting') return 'waiting'
  return 'idle'
}

/** Highest-priority status among hidden rows in a collapsed folder or machine. */
function folderStatusDot(rows: readonly { readonly status: string }[]): 'failed' | 'working' | null {
  let hasWorking = false
  for (const row of rows) {
    const tone = statusDotTone(row.status)
    if (tone === 'failed') return 'failed'
    if (tone === 'working') hasWorking = true
  }
  return hasWorking ? 'working' : null
}

export function T3Sidebar({
  snap,
  page,
  sections,
  allRows,
  filter,
  setFilter,
  inbox,
  undo,
  onUndo,
  onDismissUndo,
  onSetViewMode,
  onToggleProjectScope,
  onClearProjectScope,
  onTogglePin,
  onSettle,
  onSnooze,
  onToggleShelf,
  onRemoveWorkspace,
  onRemoveRemoteHost,
  canGoBack,
  canGoForward,
  onGoBack,
  onGoForward,
  onOpen,
  sidebarToggle,
  runtimeStatus,
}: {
  readonly snap: Snapshot
  readonly page: DesktopPageName | null
  readonly sections: readonly SidebarSection<Snapshot['live'][number]>[]
  readonly allRows: readonly T3SidebarRow[]
  readonly filter: string
  readonly setFilter: (value: string) => void
  readonly inbox: ThreadInboxState
  readonly undo: InboxUndoEntry | null
  readonly onUndo: () => void
  readonly onDismissUndo: () => void
  readonly onSetViewMode: (mode: SidebarViewMode) => void
  readonly onToggleProjectScope: (cwd: string) => void
  readonly onClearProjectScope: () => void
  readonly onTogglePin: (id: string, title: string) => void
  readonly onSettle: (id: string, title: string, settled: boolean) => void
  readonly onSnooze: (id: string, title: string, wakeAt: number | null) => void
  readonly onToggleShelf: (shelf: 'snoozed' | 'settled') => void
  readonly onRemoveWorkspace?: (cwd: string, label: string) => void
  readonly onRemoveRemoteHost?: (alias: string) => void
  readonly canGoBack: boolean
  readonly canGoForward: boolean
  readonly onGoBack: () => void
  readonly onGoForward: () => void
  readonly onOpen: (panel: DesktopPanel) => void
  readonly sidebarToggle: ReactNode
  readonly runtimeStatus: ReactNode
}): ReactElement {
  const online = snap.connection === 'online'
  const needle = filter.trim().toLowerCase()
  const [scopeOpen, setScopeOpen] = useState(false)
  const [addProjectOpen, setAddProjectOpen] = useState(false)
  const [importOpen, setImportOpen] = useState(false)
  const [importRuntime, setImportRuntime] = useState<string>('all')
  const [snoozeMenuId, setSnoozeMenuId] = useState<string | null>(null)
  type FolderMenuState =
    | { readonly kind: 'local'; readonly key: string; readonly cwd: string; readonly label: string; readonly contextId?: number; readonly x: number; readonly y: number }
    | { readonly kind: 'remote'; readonly key: string; readonly cwd: string; readonly label: string; readonly alias: string; readonly contextId?: number; readonly x: number; readonly y: number }
  const [folderMenu, setFolderMenu] = useState<FolderMenuState | null>(null)
  const [settledLimit, setSettledLimit] = useState(8)
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(loadCollapsedSections)
  const [showAll, setShowAll] = useState<ReadonlySet<string>>(() => new Set())
  const searchRef = useRef<HTMLInputElement>(null)
  const clearFilter = (): void => {
    setFilter('')
    searchRef.current?.focus()
  }
  const scopeRef = useRef<HTMLDivElement>(null)
  const scopePopRef = useRef<HTMLDivElement>(null)
  const addProjectRef = useRef<HTMLDivElement>(null)
  const addProjectPopRef = useRef<HTMLDivElement>(null)
  const snoozeTriggerRef = useRef<HTMLButtonElement | null>(null)
  const snoozeRef = useRef<HTMLDivElement>(null)
  const folderMenuRef = useRef<HTMLDivElement>(null)

  const activeExternalBinding = isExternalAcpBinding(snap.acpBinding)
    ? snap.acpBinding
    : snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native'
      ? snap.savedAcpBinding
      : null
  const activeProvider: AgentBrandProvider = activeExternalBinding
    ? activeExternalBinding.provider
    : 'xerxes'

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onOpenImport = (event: Event): void => {
      const detail = (event as CustomEvent<{ runtime?: string }>).detail
      setScopeOpen(false)
      setAddProjectOpen(false)
      setImportRuntime(detail?.runtime || 'all')
      setImportOpen(true)
    }
    window.addEventListener(OPEN_IMPORT_CHAT_EVENT, onOpenImport)
    return () => window.removeEventListener(OPEN_IMPORT_CHAT_EVENT, onOpenImport)
  }, [])

  useLayoutEffect(() => {
    if (!scopeOpen || typeof window === 'undefined') return
    const anchor = scopeRef.current
    const popup = scopePopRef.current
    if (!anchor || !popup) return
    const place = (): void => applyFixedPopoverPosition(anchor, popup, 'right')
    place()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(popup)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [scopeOpen])

  useLayoutEffect(() => {
    if (!addProjectOpen || typeof window === 'undefined') return
    const anchor = addProjectRef.current
    const popup = addProjectPopRef.current
    if (!anchor || !popup) return
    const place = (): void => applyFixedPopoverPosition(anchor, popup, 'right')
    place()
    popup.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus({ preventScroll: true })
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(popup)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [addProjectOpen])

  useLayoutEffect(() => {
    if (!snoozeMenuId || typeof window === 'undefined') return
    const anchor = snoozeTriggerRef.current
    const popup = snoozeRef.current
    if (!anchor || !popup) return
    const place = (): void => applyFixedPopoverPosition(anchor, popup, 'right')
    place()
    popup.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus({ preventScroll: true })
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(popup)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [snoozeMenuId])

  useEffect(() => {
    if (!scopeOpen) return
    const onDown = (event: MouseEvent): void => {
      if (event.target instanceof Node && !scopeRef.current?.contains(event.target) && !scopePopRef.current?.contains(event.target)) setScopeOpen(false)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setScopeOpen(false) }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [scopeOpen])

  useEffect(() => {
    if (!addProjectOpen) return
    const onDown = (event: MouseEvent): void => {
      if (event.target instanceof Node && !addProjectRef.current?.contains(event.target) && !addProjectPopRef.current?.contains(event.target)) setAddProjectOpen(false)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setAddProjectOpen(false); addProjectRef.current?.querySelector('button')?.focus() }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [addProjectOpen])

  useEffect(() => {
    if (!snoozeMenuId) return
    const onDown = (event: MouseEvent): void => {
      if (event.target instanceof Node && !snoozeRef.current?.contains(event.target) && !snoozeTriggerRef.current?.contains(event.target)) setSnoozeMenuId(null)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setSnoozeMenuId(null); snoozeTriggerRef.current?.focus() }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [snoozeMenuId])

  useLayoutEffect(() => {
    const element = folderMenuRef.current
    if (!element || !folderMenu) return
    const place = (): void => {
      const rect = element.getBoundingClientRect()
      element.style.left = `${Math.max(8, Math.min(folderMenu.x, window.innerWidth - rect.width - 8))}px`
      element.style.top = `${Math.max(8, Math.min(folderMenu.y, window.innerHeight - rect.height - 8))}px`
    }
    place()
    element.querySelector<HTMLElement>('button')?.focus()
    window.addEventListener('resize', place)
    return () => window.removeEventListener('resize', place)
  }, [folderMenu])

  useEffect(() => {
    if (!folderMenu) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        setFolderMenu(null)
      }
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [folderMenu])

  const removeLocalWorkspace = (cwd: string, label: string): void => {
    setFolderMenu(null)
    if (onRemoveWorkspace) onRemoveWorkspace(cwd, label)
    else void store.removeWorkspace(cwd)
  }

  const removeRemoteWorkspace = (alias: string): void => {
    setFolderMenu(null)
    if (onRemoveRemoteHost) onRemoveRemoteHost(alias)
    else void store.removeRemoteHost(alias)
  }

  const toggleCollapsed = (key: string): void => setCollapsed(previous => {
    const next = new Set(previous)
    if (!next.delete(key)) next.add(key)
    saveCollapsedSections(next)
    return next
  })

  const toggleShowAll = (key: string): void => setShowAll(previous => {
    const next = new Set(previous)
    if (!next.delete(key)) next.add(key)
    return next
  })

  const hiddenWorkspaceSet = useMemo(
    () => new Set(inbox.hiddenWorkspaces.map(normalizeWorkspacePath).filter(Boolean)),
    [inbox.hiddenWorkspaces],
  )
  const isWorkspaceVisible = (cwd: string, isRemote: boolean): boolean => {
    if (isRemote || !cwd) return true
    return !hiddenWorkspaceSet.has(normalizeWorkspacePath(cwd))
  }

  const visibleSections = useMemo(
    () => sections.filter(section => isWorkspaceVisible(section.cwd, section.kind === 'context' && section.context.remote)),
    [sections, hiddenWorkspaceSet],
  )
  const currentHost = snap.contextHost ?? hostOfScope(snap.storageScope) ?? THIS_MAC
  const threadMeta = useThreadMetaCache()

  const observations = useMemo((): readonly ThreadMetaObservation[] => {
    const byId = new Map<string, ThreadMetaObservation>()
    for (const row of allRows) {
      const host = row.host || (row.contextId === undefined ? currentHost : undefined)
      const provider = row.current ? activeProvider : row.provider
      const branch = row.branch || (row.contextId === undefined && row.cwd && row.cwd === snap.cwd ? snap.branch : '')
      const turnStartedAt = row.current && snap.turnActive && snap.turnStartedAt != null
        ? snap.turnStartedAt
        : row.turnStartedAt
      const activeAt = row.activeAt ?? snap.sessionActivity?.[row.id]
      byId.set(row.id, {
        id: row.id,
        title: row.snippet ?? row.title,
        ...(row.cwd ? { cwd: row.cwd } : {}),
        ...(host ? { host } : {}),
        ...(provider ? { provider, authoritativeProvider: row.current || provider !== 'xerxes' } : {}),
        ...(branch ? { branch } : {}),
        status: row.status,
        ...(turnStartedAt !== undefined ? { turnStartedAt } : {}),
        ...(activeAt !== undefined ? { activeAt } : {}),
      })
    }
    for (const section of sections) {
      if (section.kind === 'context') {
        for (const row of section.rows) {
          if (byId.has(row.id)) continue
          const provider = brandProviderOf(row.provider)
          byId.set(row.id, {
            id: row.id,
            title: row.title,
            cwd: row.cwd || section.cwd,
            host: section.host,
            ...(provider ? { provider, authoritativeProvider: provider !== 'xerxes' } : {}),
            ...(row.branch ? { branch: row.branch } : {}),
            status: row.status,
            ...(row.turnStartedAt !== undefined ? { turnStartedAt: row.turnStartedAt } : {}),
            ...(row.activeAt !== undefined ? { activeAt: row.activeAt } : {}),
          })
        }
      } else {
        for (const row of section.rows) {
          if (byId.has(row.id)) continue
          const provider = row.current ? activeProvider : brandProviderOf(row.provider)
          const activeAt = row.activeAt ?? snap.sessionActivity?.[row.id]
          const branch = row.branch || (row.cwd === snap.cwd ? snap.branch : '')
          byId.set(row.id, {
            id: row.id,
            title: snap.snippets[row.id] ?? row.title,
            cwd: row.cwd || section.cwd,
            host: section.host,
            ...(provider ? { provider, authoritativeProvider: row.current || provider !== 'xerxes' } : {}),
            ...(branch ? { branch } : {}),
            status: row.status,
            ...(row.turnStartedAt !== undefined ? { turnStartedAt: row.turnStartedAt } : {}),
            ...(activeAt !== undefined ? { activeAt } : {}),
          })
        }
      }
    }
    return [...byId.values()]
  }, [allRows, sections, currentHost, activeProvider, snap.cwd, snap.branch, snap.turnActive, snap.turnStartedAt, snap.sessionActivity, snap.snippets])

  useEffect(() => {
    if (observations.length > 0) {
      recordThreadMetaObservations(observations)
    }
  }, [observations])

  const enrichRow = (row: T3SidebarRow): T3SidebarRow => {
    const cached = threadMeta[row.id]
    const host = row.host || (row.contextId === undefined ? currentHost : undefined) || cached?.host
    const provider: AgentBrandProvider = row.current
      ? activeProvider
      : (row.provider ?? brandProviderOf(cached?.provider) ?? 'xerxes')
    const branch = row.branch
      || (row.contextId === undefined && row.cwd && row.cwd === snap.cwd ? snap.branch : '')
      || cached?.branch
      || ''
    const working = row.status === 'working' || row.status === 'running'
    const activeAt = row.activeAt ?? cached?.activeAt
    const turnStartedAt = working
      ? (row.current && snap.turnActive && snap.turnStartedAt != null
          ? snap.turnStartedAt
          : (row.turnStartedAt ?? cached?.turnStartedAt ?? activeAt))
      : undefined
    const age = row.age || (activeAt !== undefined ? ageOf(activeAt) : '')
    return {
      ...row,
      ...(host ? { host } : {}),
      provider,
      ...(branch ? { branch } : {}),
      ...(activeAt !== undefined ? { activeAt } : {}),
      ...(turnStartedAt !== undefined ? { turnStartedAt } : {}),
      age,
    }
  }

  const visibleRows = useMemo(() => {
    const live = allRows
      .filter(row => row.current || isWorkspaceVisible(row.cwd, Boolean(row.host && row.host !== THIS_MAC)))
      .map(enrichRow)
    const present = new Set(live.map(row => row.id))
    const cachedPins: T3SidebarRow[] = []
    for (const pinnedId of inbox.pinnedIds) {
      if (present.has(pinnedId)) continue
      const cached = threadMeta[pinnedId]
      if (!cached) continue
      const title = cached.title || `#${pinnedId.slice(0, 6)}`
      if (needle && !title.toLowerCase().includes(needle) && !pinnedId.includes(needle)) continue
      const host = cached.host
      const cwd = cached.cwd || ''
      const matchedContext = sections.find(
        (section): section is Extract<typeof section, { kind: 'context' }> =>
          section.kind === 'context'
          && Boolean(host && section.host === host)
          && (!cwd || normalizeWorkspacePath(section.cwd) === normalizeWorkspacePath(cwd)),
      ) ?? sections.find(
        (section): section is Extract<typeof section, { kind: 'context' }> =>
          section.kind === 'context' && Boolean(host && section.host === host),
      )
      const provider = brandProviderOf(cached.provider) ?? 'xerxes'
      const status = cached.status || 'idle'
      const working = status === 'working' || status === 'running'
      cachedPins.push({
        id: pinnedId,
        key: pinnedId,
        title,
        status,
        age: cached.activeAt !== undefined ? ageOf(cached.activeAt) : '',
        ...(working && cached.turnStartedAt !== undefined ? { turnStartedAt: cached.turnStartedAt } : {}),
        ...(cached.activeAt !== undefined ? { activeAt: cached.activeAt } : {}),
        current: false,
        turns: 0,
        cwd,
        ...(cached.branch ? { branch: cached.branch } : {}),
        provider,
        ...(host ? { host } : {}),
        ...(matchedContext ? { contextId: matchedContext.context.id } : {}),
        offline: true,
      })
    }
    return cachedPins.length > 0 ? [...live, ...cachedPins] : live
  }, [allRows, hiddenWorkspaceSet, inbox.pinnedIds, threadMeta, needle, sections, currentHost, activeProvider, snap.cwd, snap.branch, snap.turnActive, snap.turnStartedAt])

  const hasMultipleHosts = useMemo(() => {
    const hosts = new Set<string>()
    for (const section of visibleSections) {
      if (section.host) hosts.add(section.host)
    }
    for (const row of visibleRows) {
      if (row.host) hosts.add(row.host)
    }
    if (hosts.size > 1) return true
    for (const host of hosts) {
      if (host !== THIS_MAC) return true
    }
    return false
  }, [visibleSections, visibleRows])

  const projects = useMemo(() => {
    const map = new Map<string, { cwd: string; name: string; host: string; count: number }>()
    for (const section of visibleSections) {
      const existing = map.get(section.cwd)
      if (existing) existing.count += section.rows.length
      else map.set(section.cwd, { cwd: section.cwd, name: section.folder || workspaceName(section.cwd) || 'workspace', host: section.host, count: section.rows.length })
    }
    if (snap.cwd && isWorkspaceVisible(snap.cwd, false) && !map.has(snap.cwd)) {
      map.set(snap.cwd, { cwd: snap.cwd, name: workspaceName(snap.cwd) || 'workspace', host: THIS_MAC, count: 0 })
    }
    for (const dir of snap.workspaceDirectories ?? []) {
      if (dir && isWorkspaceVisible(dir, false) && !map.has(dir)) {
        map.set(dir, { cwd: dir, name: workspaceName(dir) || dir, host: THIS_MAC, count: 0 })
      }
    }
    for (const row of visibleRows) {
      const cwd = row.cwd || ''
      if (!cwd || map.has(cwd)) continue
      map.set(cwd, { cwd, name: workspaceName(cwd) || cwd, host: row.host || THIS_MAC, count: 1 })
    }
    return [...map.values()]
  }, [visibleSections, visibleRows, snap.cwd, snap.workspaceDirectories, hiddenWorkspaceSet])

  const activeScopeSet = useMemo(() => new Set(inbox.projectScope), [inbox.projectScope])
  const scopedRows = useMemo(
    () => (activeScopeSet.size === 0 ? visibleRows : visibleRows.filter(row => activeScopeSet.has(row.cwd))),
    [visibleRows, activeScopeSet],
  )

  const now = Date.now()
  const partitioned = useMemo(() => partitionInboxThreads(scopedRows, inbox, now), [scopedRows, inbox, now])
  const presets = useMemo(() => snoozePresets(now), [snoozeMenuId])
  const pinnedIdSet = useMemo(() => new Set(inbox.pinnedIds), [inbox.pinnedIds])
  const settledIdSet = useMemo(() => new Set(inbox.settledIds), [inbox.settledIds])

  const scopedSections = useMemo(
    () => visibleSections.filter(section => activeScopeSet.size === 0 || activeScopeSet.has(section.cwd)),
    [visibleSections, activeScopeSet],
  )
  const machineGroups = useMemo(() => groupSectionsByMachine(scopedSections), [scopedSections])

  const openRow = (row: T3SidebarRow): void => {
    if (row.contextId !== undefined) {
      const section = sections.find(
        (item): item is Extract<typeof item, { kind: 'context' }> =>
          item.kind === 'context' && item.context.id === row.contextId,
      )
      const hasLiveSession = Boolean(section?.rows.some(item => item.id === row.id))
      void (hasLiveSession ? store.activateContext(row.contextId, row.id) : store.activateContext(row.contextId))
      return
    }
    void store.openSession(row.id)
  }

  const openMenu = (row: T3SidebarRow, x: number, y: number): void => {
    if (row.contextId !== undefined) return
    store.openSessionMenu({ id: row.id, key: row.key, title: row.title }, x, y)
  }

  const renderThreadCard = (
    row: T3SidebarRow,
    variant: 'inbox' | 'folder' | 'snoozed' | 'settled',
  ): ReactElement => {
    const title = row.snippet ?? row.title
    const projectLabel = workspaceName(row.cwd) || 'workspace'
    const tone = statusDotTone(row.status)
    const pinned = pinnedIdSet.has(row.id)
    const snoozed = isSnoozedActive(inbox.snoozed, row.id, now)
    const wakeAt = inbox.snoozed[row.id]
    const snoozeOpen = snoozeMenuId === row.id
    const rowBranch = row.branch || (row.contextId === undefined && row.cwd && row.cwd === snap.cwd ? snap.branch : '')
    const rowProvider: AgentBrandProvider = row.provider ?? (row.current ? activeProvider : 'xerxes')
    const rowHost = row.host || (row.contextId === undefined ? currentHost : '')
    const showHost = Boolean(rowHost && (rowHost !== THIS_MAC || hasMultipleHosts))
    const displayAge = row.current && !row.age && tone !== 'working' ? 'now' : row.age
    const effectiveTurnStartedAt = tone === 'working'
      ? (row.current && snap.turnActive && snap.turnStartedAt != null ? snap.turnStartedAt : row.turnStartedAt)
      : undefined
    const liveWorkingAge = tone === 'working' && (effectiveTurnStartedAt != null || (row.current && snap.turnActive))

    if (variant === 'settled') {
      return (
        <div key={row.id} className={`t3-thread-wrap t3-thread-wrap--settled${row.current ? ' is-current' : ''}`}>
          <button
            type="button"
            className={`sess t3-settled-row${row.current ? ' is-current' : ''}`}
            onClick={() => openRow(row)}
            onContextMenu={event => { event.preventDefault(); openMenu(row, event.clientX, event.clientY) }}
            title={`${projectLabel} · ${title}`}
          >
            <ProjectMonogram name={projectLabel} seed={row.cwd} size={14} />
            <span className="sess__t t3-settled-row__title">{title}</span>
            {row.age && <span className="sess__age t3-thread__age">{row.age}</span>}
          </button>
          <div className="t3-thread__hover-actions">
            <button
              type="button"
              className="t3-thread__act"
              title="Restore thread"
              aria-label={`Restore ${title}`}
              onClick={event => { event.stopPropagation(); onSettle(row.id, title, false) }}
            >
              <T3Icon name="undo" size={13} />
            </button>
          </div>
        </div>
      )
    }

    const isNested = variant === 'folder'
    const showNestedSubline = isNested && row.current && Boolean(rowBranch)

    return (
      <div
        key={row.id}
        className={`t3-thread-wrap${isNested ? ' t3-thread-wrap--nested' : ''}${row.current ? ' is-current' : ''}${row.offline ? ' is-offline' : ''}${snoozeOpen ? ' has-menu' : ''}`}
        data-thread-id={row.id}
        data-thread-status={row.offline && tone === 'idle' ? 'offline' : tone}
        data-thread-provider={rowProvider}
      >
        <button
          type="button"
          className={`sess t3-thread${isNested ? ' t3-thread--nested' : ''}${showNestedSubline ? ' t3-thread--nested-rich' : ''}${row.current ? ' is-current' : ''}`}
          aria-haspopup={row.contextId === undefined ? 'menu' : undefined}
          title={row.opensWindow ? 'Open this session while the current task continues' : `${projectLabel}${showHost ? ` · ${rowHost}` : ''} · ${title}`}
          onClick={() => openRow(row)}
          onKeyDown={event => {
            if (event.key === 'ContextMenu' || (event.key === 'F10' && event.shiftKey)) {
              event.preventDefault()
              const rect = event.currentTarget.getBoundingClientRect()
              openMenu(row, rect.left, rect.bottom)
            }
          }}
          onContextMenu={event => {
            event.preventDefault()
            openMenu(row, event.clientX, event.clientY)
          }}
        >
          {isNested ? (
            <div className="t3-thread__nested-body">
              <div className="t3-thread__nested-top">
                {tone === 'working' && <span className="sess__dot t3-thread__nested-dot" data-status="working" />}
                {tone === 'failed' && <span className="sess__dot t3-thread__nested-dot" data-status="failed" />}
                <span className="sess__t t3-thread__title">{title}</span>
                <span className="t3-thread__right">
                  {tone === 'working' ? (
                    <span className="t3-thread__status" data-status="working">
                      <span>acting</span>
                      {liveWorkingAge
                        ? <ElapsedClock active since={effectiveTurnStartedAt} baseSeconds={row.current ? snap.turnSeconds : 0} format={elapsedOf} className="sess__age" />
                        : displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : tone === 'failed' ? (
                    <span className="t3-thread__status" data-status="failed">
                      <span>failed</span>
                      {displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : row.offline ? (
                    <span className="t3-thread__status" data-status="offline">
                      <span>offline</span>
                      {displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : displayAge ? (
                    <span className="sess__age t3-thread__age">{displayAge}</span>
                  ) : null}
                  {/* One-line rows mark only a runtime that differs from the built-in one:
                      the same emblem on every row says nothing and costs the title room. */}
                  {!showNestedSubline && rowProvider !== 'xerxes' && (
                    <span className="t3-thread__provider t3-thread__provider--inline" aria-hidden="true">
                      <RuntimeBrandIcon provider={rowProvider} size={12} />
                    </span>
                  )}
                </span>
              </div>
              {showNestedSubline && (
                <div className="t3-thread__sub">
                  <span className="t3-thread__branch">{rowBranch || ''}</span>
                  <span className="t3-thread__provider" aria-hidden="true">
                    <RuntimeBrandIcon provider={rowProvider} size={13} />
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="t3-thread__card">
              <div className="t3-thread__meta">
                <ProjectMonogram name={projectLabel} seed={row.cwd} size={14} />
                <span className="t3-thread__project">{projectLabel}</span>
                {showHost && <span className="t3-thread__host">· {rowHost}</span>}
                <span className="t3-thread__spacer" />
                <span className="t3-thread__right">
                  {tone === 'working' ? (
                    <span className="t3-thread__status" data-status="working">
                      <span className="sess__dot" data-status="working" />
                      <span>acting</span>
                      {liveWorkingAge
                        ? <ElapsedClock active since={effectiveTurnStartedAt} baseSeconds={row.current ? snap.turnSeconds : 0} format={elapsedOf} className="sess__age" />
                        : displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : tone === 'failed' ? (
                    <span className="t3-thread__status" data-status="failed">
                      <span className="sess__dot" data-status="failed" />
                      <span>failed</span>
                      {displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : variant === 'snoozed' && wakeAt ? (
                    <span className="t3-thread__snooze-badge">
                      <T3Icon name="alarmClock" size={11} />
                      <span>{formatSnoozeRemaining(wakeAt, now)}</span>
                    </span>
                  ) : row.offline ? (
                    <span className="t3-thread__status" data-status="offline">
                      <span className="sess__dot" data-status="offline" />
                      <span>offline</span>
                      {displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  ) : (
                    <span className="t3-thread__status" data-status="idle">
                      <span className="sess__dot" data-status="idle" />
                      <span>idle</span>
                      {displayAge && <span className="sess__age">{displayAge}</span>}
                    </span>
                  )}
                </span>
              </div>
              <div className="t3-thread__title-row">
                <span className="sess__t t3-thread__title">{title}</span>
              </div>
              <div className="t3-thread__sub">
                <span className="t3-thread__branch">{rowBranch || ''}</span>
                <span className="t3-thread__provider" aria-hidden="true">
                  <RuntimeBrandIcon provider={rowProvider} size={13} />
                </span>
              </div>
            </div>
          )}
        </button>

        <div className="t3-thread__hover-actions" aria-label="Thread quick actions">
          {variant === 'snoozed' ? (
            <button
              type="button"
              className="t3-thread__act"
              title="Wake thread now"
              aria-label={`Wake ${title}`}
              onClick={event => { event.stopPropagation(); onSnooze(row.id, title, null) }}
            >
              <T3Icon name="undo" size={13} />
            </button>
          ) : (
            <>
              <button
                type="button"
                className={`t3-thread__act${pinned ? ' is-active' : ''}`}
                title={pinned ? 'Unpin thread' : 'Pin thread'}
                aria-label={pinned ? `Unpin ${title}` : `Pin ${title}`}
                onClick={event => { event.stopPropagation(); onTogglePin(row.id, title) }}
              >
                <T3Icon name={pinned ? 'pinOff' : 'pin'} size={13} />
              </button>
              <button
                type="button"
                className={`t3-thread__act${snoozed || snoozeOpen ? ' is-active' : ''}`}
                title="Snooze thread"
                aria-label={`Snooze ${title}`}
                aria-haspopup="menu"
                aria-expanded={snoozeOpen}
                onClick={event => {
                  event.stopPropagation()
                  snoozeTriggerRef.current = event.currentTarget
                  setSnoozeMenuId(current => (current === row.id ? null : row.id))
                }}
              >
                <T3Icon name="alarmClock" size={13} />
              </button>
              <button
                type="button"
                className="t3-thread__act t3-thread__act--settle"
                title="Settle thread"
                aria-label={`Settle ${title}`}
                onClick={event => { event.stopPropagation(); onSettle(row.id, title, true) }}
              >
                <T3Icon name="check" size={13} />
              </button>
            </>
          )}
        </div>

        {snoozeOpen && (
          <PickerLayer>
            <div ref={snoozeRef} className="t3-snooze-menu" role="menu" onKeyDown={event => moveMenuFocus(event, event.currentTarget)} aria-label={`Snooze ${title}`} style={PORTALED_POPOVER_STYLE}>
              <div className="t3-snooze-menu__head">Snooze until</div>
              {presets.map(preset => (
                <button
                  key={preset.id}
                  type="button"
                  role="menuitem"
                  className="t3-snooze-menu__item"
                  onClick={event => {
                    event.stopPropagation()
                    setSnoozeMenuId(null)
                    onSnooze(row.id, title, preset.wakeAt)
                  }}
                >
                  <span>{preset.label}</span>
                  <span className="t3-snooze-menu__meta">{preset.detail}</span>
                </button>
              ))}
            </div>
          </PickerLayer>
        )}
      </div>
    )
  }

  const shownSettled = partitioned.settled.slice(0, settledLimit)
  const hiddenSettled = Math.max(0, partitioned.settled.length - shownSettled.length)

  return (
    <aside id="session-sidebar" className="side t3-side" data-app-sidebar="true" data-sidebar-view={inbox.viewMode} aria-label="Sessions">
      {/* 52px T3 Sidebar Top Chrome: Toggle + Xerxes Agents + adjacent Back/Forward */}
      <div className="side__head t3-side__head">
        {sidebarToggle}
        <button
          type="button"
          className="t3-wordmark"
          title="Return to active thread"
          onClick={() => onOpen(null)}
        >
          <span className="t3-wordmark__brand">Xerxes</span>
          <span className="t3-wordmark__sub">Agents</span>
        </button>
        <div className="t3-side__history" role="group" aria-label="Navigation history">
          <button
            type="button"
            className="t3-icon-btn"
            disabled={!canGoBack}
            title="Back"
            aria-label="Go back"
            onClick={onGoBack}
          >
            <T3Icon name="arrowLeft" size={14} />
          </button>
          <button
            type="button"
            className="t3-icon-btn"
            disabled={!canGoForward}
            title="Forward"
            aria-label="Go forward"
            onClick={onGoForward}
          >
            <T3Icon name="arrowRight" size={14} />
          </button>
        </div>
      </div>

      {/* Borderless Search + Filter/View + Add Project + New Thread */}
      <div className="t3-side__toolbar">
        <label className="t3-side__search">
          <T3Icon name="search" size={14} className="t3-side__search-icon" />
          <input
            ref={searchRef}
            className="t3-side__search-input"
            value={filter}
            onChange={event => setFilter(event.target.value)}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing) return
              if (event.key === 'Escape' && filter) {
                event.preventDefault()
                event.stopPropagation()
                setFilter('')
              } else if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault()
                store.openSessionSearch(filter.trim())
              }
            }}
            placeholder="Search"
            disabled={!online}
            aria-label="Filter threads"
            spellCheck={false}
          />
          {filter && (
            <button
              type="button"
              className="t3-side__search-clear"
              aria-label="Clear filter"
              onClick={clearFilter}
            >
              <T3Icon name="close" size={12} />
            </button>
          )}
        </label>

        <div className="t3-side__scope-anchor" ref={scopeRef}>
          <button
            type="button"
            className={`t3-icon-btn t3-side__toolbtn${scopeOpen || activeScopeSet.size > 0 || inbox.viewMode === 'inbox' ? ' is-active' : ''}`}
            title={`Sidebar view (${inbox.viewMode === 'folders' ? 'Projects' : 'Inbox'})${activeScopeSet.size > 0 ? ` · ${activeScopeSet.size} filtered` : ''}`}
            aria-label="Sidebar view and project filter"
            aria-haspopup="dialog"
            aria-expanded={scopeOpen}
            onClick={() => {
              setAddProjectOpen(false)
              setScopeOpen(value => !value)
            }}
          >
            <T3Icon name="filterLines" size={14} />
            {activeScopeSet.size > 0 && <span className="t3-side__scope-dot" aria-hidden="true" />}
          </button>

          {scopeOpen && (
            <PickerLayer>
              <div ref={scopePopRef} className="t3-scope-pop" role="dialog" aria-label="Sidebar view and project filter" style={PORTALED_POPOVER_STYLE}>
                <div className="t3-scope-pop__sec">
                  <div className="t3-scope-pop__label">View</div>
                  <div className="t3-scope-pop__seg" role="radiogroup" aria-label="Sidebar layout">
                    <button
                      type="button"
                      role="radio"
                      aria-checked={inbox.viewMode === 'folders'}
                      className={inbox.viewMode === 'folders' ? 'is-on' : ''}
                      onClick={() => onSetViewMode('folders')}
                    >
                      <T3Icon name="folders" size={13} />
                      <span>Projects</span>
                    </button>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={inbox.viewMode === 'inbox'}
                      className={inbox.viewMode === 'inbox' ? 'is-on' : ''}
                      onClick={() => onSetViewMode('inbox')}
                    >
                      <T3Icon name="inbox" size={13} />
                      <span>Inbox</span>
                    </button>
                  </div>
                </div>

                {projects.length > 0 && (
                  <div className="t3-scope-pop__sec">
                    <div className="t3-scope-pop__head">
                      <span className="t3-scope-pop__label">Projects</span>
                      {activeScopeSet.size > 0 && (
                        <button type="button" className="t3-scope-pop__clear" onClick={onClearProjectScope}>
                          Reset
                        </button>
                      )}
                    </div>
                    <div className="t3-scope-pop__list">
                      <button
                        type="button"
                        className={`t3-scope-pop__row${activeScopeSet.size === 0 ? ' is-selected' : ''}`}
                        onClick={onClearProjectScope}
                      >
                        <span>All projects</span>
                        <span className="t3-scope-pop__count">{allRows.length}</span>
                      </button>
                      {projects.map(project => {
                        const picked = activeScopeSet.has(project.cwd)
                        return (
                          <button
                            key={`${project.host}:${project.cwd}`}
                            type="button"
                            className={`t3-scope-pop__row${picked ? ' is-selected' : ''}`}
                            onClick={() => onToggleProjectScope(project.cwd)}
                          >
                            <ProjectMonogram name={project.name} seed={project.cwd} size={14} />
                            <span className="t3-scope-pop__name">
                              {project.name}
                              {project.host !== THIS_MAC ? ` · ${project.host}` : ''}
                            </span>
                            <span className="t3-scope-pop__count">{project.count}</span>
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )}
              </div>
            </PickerLayer>
          )}
        </div>

        <div className="t3-side__scope-anchor" ref={addProjectRef}>
          <button
            type="button"
            className={`t3-icon-btn t3-side__toolbtn${addProjectOpen ? ' is-active' : ''}`}
            title="Add project (Local or SSH)…"
            aria-label="Add project"
            aria-haspopup="menu"
            aria-expanded={addProjectOpen}
            onClick={() => {
              setScopeOpen(false)
              setAddProjectOpen(value => !value)
            }}
          >
            <T3Icon name="folderPlus" size={14} />
          </button>

          {addProjectOpen && (
            <PickerLayer>
              <div ref={addProjectPopRef} className="t3-add-pop" role="menu" onKeyDown={event => moveMenuFocus(event, event.currentTarget)} aria-label="Add project source" style={PORTALED_POPOVER_STYLE}>
                <div className="t3-scope-pop__label">Add project</div>
                <button
                  type="button"
                  role="menuitem"
                  className="t3-add-pop__option"
                  onClick={() => {
                    setAddProjectOpen(false)
                    store.chooseWorkspace()
                  }}
                >
                  <span className="t3-add-pop__icon" aria-hidden="true">
                    <T3Icon name="monitor" size={14} />
                  </span>
                  <span className="t3-add-pop__text">
                    <strong>Local folder</strong>
                    <small>Open a project on This Mac</small>
                  </span>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="t3-add-pop__option"
                  onClick={() => {
                    setAddProjectOpen(false)
                    requestWorkspaceSshForm()
                    onOpen('workspace')
                  }}
                >
                  <span className="t3-add-pop__icon" aria-hidden="true">
                    <T3Icon name="server" size={14} />
                  </span>
                  <span className="t3-add-pop__text">
                    <strong>Connect via SSH</strong>
                    <small>Open a project on a remote host</small>
                  </span>
                </button>
              </div>
            </PickerLayer>
          )}
        </div>

        <button
          type="button"
          className={`t3-icon-btn t3-side__toolbtn${importOpen ? ' is-active' : ''}`}
          disabled={!online}
          title="Import chat from Antigravity, Claude Code, Codex, or ACP…"
          aria-label="Import chat from runtime"
          onClick={() => {
            setScopeOpen(false)
            setAddProjectOpen(false)
            setImportRuntime('all')
            setImportOpen(true)
          }}
        >
          <T3Icon name="download" size={14} />
        </button>

        <button
          type="button"
          className="t3-icon-btn t3-side__toolbtn t3-side__new"
          disabled={!online}
          title={snap.cwd ? `New thread in ${workspaceName(snap.cwd)} (⌘N)` : 'New thread (⌘N)'}
          aria-label="New thread"
          onClick={() => {
            if (!snap.turnActive) onOpen(null)
            store.newChat()
          }}
        >
          <T3Icon name="squarePen" size={14} />
        </button>
      </div>

      <ImportChatModal
        open={importOpen}
        initialRuntime={importRuntime}
        {...(snap.cwd ? { currentCwd: snap.cwd } : {})}
        onClose={() => setImportOpen(false)}
        onImported={() => onOpen(null)}
      />

      {/* Main Scrollable Thread Area */}
      <nav className="side__list t3-side__list" aria-label="Threads">
        {online && needle.length >= 2 && (
          <button type="button" className="t3-side__search-messages" onClick={() => store.openSessionSearch(filter.trim())}>
            <T3Icon name="search" size={14} />
            <span>Search all messages</span>
            <kbd>{isMacPlatform() ? '⌘' : 'Ctrl+'}Enter</kbd>
          </button>
        )}
        {needle && scopedRows.length === 0 && (
          <div className="side__empty t3-side__empty" role="status">
            No thread matches “{filter.trim()}”. <button type="button" className="linkish" onClick={clearFilter}>Clear filter</button>
          </div>
        )}
        {/* Pinned threads always float at top in both Projects and Inbox views */}
        {partitioned.pinned.length > 0 && (
          <section className="t3-side__section" aria-label="Pinned threads">
            <div className="t3-side__sec-head">
              <T3Icon name="pin" size={11} />
              <span>Pinned</span>
              <span className="t3-side__sec-count">{partitioned.pinned.length}</span>
            </div>
            <div className="t3-side__cards">
              {partitioned.pinned.map(row => renderThreadCard(row, 'inbox'))}
            </div>
          </section>
        )}

        {inbox.viewMode === 'inbox' ? (
          <>
            {partitioned.active.length > 0 && (
              <section className="t3-side__section" aria-label="Active threads">
                {partitioned.pinned.length > 0 && (
                  <div className="t3-side__sec-head">
                    <span>Active</span>
                    <span className="t3-side__sec-count">{partitioned.active.length}</span>
                  </div>
                )}
                <div className="t3-side__cards">
                  {partitioned.active.map(row => renderThreadCard(row, 'inbox'))}
                </div>
              </section>
            )}

            {!needle && partitioned.pinned.length === 0 && partitioned.active.length === 0 && (
              <div className="side__empty t3-side__empty">
                {activeScopeSet.size > 0 ? (
                  <>No active threads in selected projects. <button type="button" className="linkish" onClick={onClearProjectScope}>Show all</button></>
                ) : partitioned.settled.length > 0 || partitioned.snoozed.length > 0 ? (
                  'All caught up. Every thread is snoozed or settled.'
                ) : snap.noWorkspace ? (
                  snap.storageScope?.startsWith('ssh:') ? 'Remote threads appear after connecting' : 'Choose a project folder to begin'
                ) : online ? (
                  'No threads yet. Start a new thread above.'
                ) : (
                  'Connecting to the workspace runtime…'
                )}
              </div>
            )}
          </>
        ) : (
          /* Default: Machine → Project Folder → Nested Threads */
          <div className="t3-side__machines" data-machine-grouped="true">
            {machineGroups.map(machine => {
              const machineKey = `machine:${machine.host}`
              const machineFolded = !needle && collapsed.has(machineKey)

              // Materialize visible active rows for each project under this machine
              const renderedProjects = machine.sections
                .map(section => {
                  const folderRows: T3SidebarRow[] = section.kind === 'context'
                    ? section.rows
                        .filter(row => {
                          if (needle && !row.title.toLowerCase().includes(needle) && !row.id.toLowerCase().includes(needle)) return false
                          const running = row.status === 'working' || row.status === 'running'
                          if (pinnedIdSet.has(row.id)) return false
                          if (!running && settledIdSet.has(row.id)) return false
                          if (!running && isSnoozedActive(inbox.snoozed, row.id, now)) return false
                          return true
                        })
                        .map(row => {
                          const parsedProvider = brandProviderOf(row.provider)
                          const offline = section.context.availability === 'offline' || section.context.availability === 'no-runtime'
                          return enrichRow({
                            id: row.id,
                            key: row.id,
                            title: row.title,
                            status: row.status,
                            age: row.activeAt !== undefined ? ageOf(row.activeAt) : '',
                            ...(row.turnStartedAt !== undefined ? { turnStartedAt: row.turnStartedAt } : {}),
                            ...(row.activeAt !== undefined ? { activeAt: row.activeAt } : {}),
                            ...(parsedProvider ? { provider: parsedProvider } : {}),
                            ...(row.branch ? { branch: row.branch } : {}),
                            ...(offline ? { offline: true } : {}),
                            current: false,
                            turns: 0,
                            cwd: row.cwd || section.cwd,
                            host: section.host,
                            contextId: section.context.id,
                          })
                        })
                    : section.rows
                        .filter(row => {
                          const running = row.status === 'working' || row.status === 'running'
                          if (pinnedIdSet.has(row.id)) return false
                          if (!running && settledIdSet.has(row.id)) return false
                          if (!running && isSnoozedActive(inbox.snoozed, row.id, now)) return false
                          return true
                        })
                        .map(row => {
                          const parsedProvider = row.current ? activeProvider : brandProviderOf(row.provider)
                          const activeAt = row.activeAt ?? snap.sessionActivity?.[row.id]
                          const branch = row.branch || (row.cwd === snap.cwd ? snap.branch : '')
                          return enrichRow({
                            id: row.id,
                            key: row.key,
                            title: row.title,
                            ...(snap.snippets[row.id] !== undefined ? { snippet: snap.snippets[row.id] } : {}),
                            status: row.status,
                            age: row.age || (activeAt !== undefined ? ageOf(activeAt) : ''),
                            ...(row.turnStartedAt !== undefined ? { turnStartedAt: row.turnStartedAt } : {}),
                            ...(activeAt !== undefined ? { activeAt } : {}),
                            current: row.current,
                            turns: row.turns,
                            cwd: row.cwd || section.cwd,
                            ...(branch ? { branch } : {}),
                            ...(parsedProvider ? { provider: parsedProvider } : {}),
                            host: section.host,
                            opensWindow: snap.turnActive && row.id !== snap.currentId,
                          })
                        })
                  return { section, folderRows }
                })
                .filter(entry => !needle || entry.folderRows.length > 0)

              if (needle && renderedProjects.length === 0) return null

              const allMachineRows = renderedProjects.flatMap(entry => entry.folderRows)
              const machineDot = machineFolded ? folderStatusDot(allMachineRows) : null

              return (
                <section
                  key={machineKey}
                  className={`t3-machine${machine.isLocal ? ' t3-machine--local' : ' t3-machine--remote'}`}
                  data-machine-group={machine.host}
                  data-collapsed={machineFolded || undefined}
                >
                  <div className="t3-machine__head">
                    <button
                      type="button"
                      className="t3-machine__cap"
                      aria-expanded={!machineFolded}
                      aria-haspopup={!machine.isLocal ? 'menu' : undefined}
                      title={`${machine.host} · ${renderedProjects.length} ${renderedProjects.length === 1 ? 'project' : 'projects'}${!machine.isLocal ? ' (right-click for options)' : ''}`}
                      onClick={() => toggleCollapsed(machineKey)}
                      onContextMenu={event => {
                        if (machine.isLocal) return
                        event.preventDefault()
                        const first = renderedProjects[0]?.section
                        const alias = (first?.kind === 'context' ? first.context.alias : undefined) || machine.host
                        setFolderMenu({
                          kind: 'remote',
                          key: machineKey,
                          cwd: first?.cwd ?? '',
                          label: machine.host,
                          alias,
                          ...(first?.kind === 'context' ? { contextId: first.context.id } : {}),
                          x: event.clientX,
                          y: event.clientY,
                        })
                      }}
                    >
                      <T3Icon name={machine.isLocal ? 'monitor' : 'server'} size={12} className="t3-machine__ico" />
                      <span className="t3-machine__name">{machine.host}</span>
                      {machineDot && <span className="t3-folder__dot" data-tone={machineDot} aria-hidden="true" />}
                      {machineFolded && allMachineRows.length > 0 && (
                        <span className="t3-machine__count">{allMachineRows.length}</span>
                      )}
                      <T3Icon
                        name="chevronDown"
                        size={11}
                        className={`t3-folder__chev${machineFolded ? ' is-collapsed' : ''}`}
                      />
                    </button>
                    {machine.isLocal && (
                      <button
                        type="button"
                        className="t3-machine__action"
                        title="Add project folder on This Mac…"
                        aria-label="Add project on This Mac"
                        onClick={() => store.chooseWorkspace()}
                      >
                        <T3Icon name="plus" size={12} />
                      </button>
                    )}
                  </div>

                  {!machineFolded && (
                    <div className="t3-machine__projects">
                      {renderedProjects.map(({ section, folderRows }) => {
                        const folded = !needle && collapsed.has(section.key)
                        const all = Boolean(needle) || showAll.has(section.key)
                        const { shown, hidden } = limitRows(folderRows, SIDEBAR_SECTION_ROWS, all, snap.currentId)
                        const dot = folded ? folderStatusDot(folderRows) : null

                        const openFolderContextMenu = (x: number, y: number): void => {
                          if (section.kind === 'context' && section.context.remote) {
                            setFolderMenu({
                              kind: 'remote',
                              key: section.key,
                              cwd: section.cwd,
                              label: section.folder,
                              alias: section.context.alias || section.host,
                              contextId: section.context.id,
                              x,
                              y,
                            })
                          } else {
                            setFolderMenu({
                              kind: 'local',
                              key: section.key,
                              cwd: section.cwd,
                              label: section.folder,
                              ...(section.kind === 'context' ? { contextId: section.context.id } : {}),
                              x,
                              y,
                            })
                          }
                        }

                        return (
                          <div
                            key={section.key}
                            className={`t3-folder${section.kind !== 'context' && section.cwd === snap.cwd ? ' is-home' : ''}${folderMenu?.key === section.key ? ' has-menu' : ''}`}
                            data-project-folder={section.cwd}
                            data-collapsed={folded || undefined}
                          >
                            <div className="t3-folder__head">
                              <button
                                type="button"
                                className="t3-folder__cap"
                                aria-expanded={section.kind === 'context' && folderRows.length === 0 ? undefined : !folded}
                                title={
                                  section.kind === 'context' && folderRows.length === 0
                                    ? `Open ${section.label} (${section.cwd}) · right-click for workspace actions`
                                    : `${section.cwd} · right-click for workspace actions`
                                }
                                onClick={() => {
                                  if (section.kind === 'context' && folderRows.length === 0) {
                                    void store.activateContext(section.context.id)
                                    return
                                  }
                                  toggleCollapsed(section.key)
                                }}
                                onContextMenu={event => {
                                  event.preventDefault()
                                  openFolderContextMenu(event.clientX, event.clientY)
                                }}
                                onKeyDown={event => {
                                  if (event.key === 'ContextMenu' || (event.key === 'F10' && event.shiftKey)) {
                                    event.preventDefault()
                                    const rect = event.currentTarget.getBoundingClientRect()
                                    openFolderContextMenu(rect.left, rect.bottom)
                                  }
                                }}
                              >
                                <ProjectMonogram name={section.folder} seed={section.cwd} size={16} />
                                <span className="t3-folder__name">{section.folder}</span>
                                {dot && <span className="t3-folder__dot" data-tone={dot} aria-hidden="true" />}
                                {folderRows.length > 0 && (
                                  <span className="t3-folder__count">{folderRows.length}</span>
                                )}
                                {(section.kind !== 'context' || folderRows.length > 0) && (
                                  <T3Icon
                                    name="chevronDown"
                                    size={12}
                                    className={`t3-folder__chev${folded ? ' is-collapsed' : ''}`}
                                  />
                                )}
                              </button>
                              {section.kind === 'context' ? (
                                <button
                                  type="button"
                                  className="t3-folder__new"
                                  title={`Open ${section.label}`}
                                  aria-label={`Open ${section.label}`}
                                  onClick={() => void store.activateContext(section.context.id)}
                                >
                                  <T3Icon name="arrowRight" size={12} />
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="t3-folder__new"
                                  disabled={!online}
                                  title={`New thread in ${section.folder}`}
                                  aria-label={`New thread in ${section.folder}`}
                                  onClick={() => {
                                    if (!snap.turnActive) onOpen(null)
                                    store.newChatIn(section.cwd)
                                  }}
                                >
                                  <T3Icon name="squarePen" size={12} />
                                </button>
                              )}
                            </div>

                            {!folded && shown.length > 0 && (
                              <div className="t3-folder__rows">
                                {shown.map(row => renderThreadCard(row, 'folder'))}
                                {!needle && (hidden > 0 || (all && folderRows.length > SIDEBAR_SECTION_ROWS)) && (
                                  <button type="button" className="t3-folder__more" onClick={() => toggleShowAll(section.key)}>
                                    {hidden > 0 ? `Show ${hidden} more` : 'Show less'}
                                  </button>
                                )}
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

            {!needle && machineGroups.length === 0 && (
              <div className="side__empty t3-side__empty">
                {snap.noWorkspace
                  ? (snap.storageScope?.startsWith('ssh:') ? 'Remote threads appear after connecting' : 'Choose a project folder to begin')
                  : online
                    ? 'No projects yet. Use Add folder above to add one.'
                    : 'Connecting to the workspace runtime…'}
              </div>
            )}
          </div>
        )}

        {/* Bottom Collapsible Shelves (Snoozed + T3-style `Settled  13 >`) */}
        {(partitioned.snoozed.length > 0 || partitioned.settled.length > 0) && (
          <div className="t3-side__shelves">
            {partitioned.snoozed.length > 0 && (
              <section className="t3-shelf" aria-label="Snoozed threads">
                <button
                  type="button"
                  className="t3-shelf__toggle"
                  aria-expanded={inbox.snoozedOpen}
                  onClick={() => onToggleShelf('snoozed')}
                >
                  <span>Snoozed</span>
                  <span className="t3-shelf__right">
                    <span className="t3-shelf__count">{partitioned.snoozed.length}</span>
                    <T3Icon name={inbox.snoozedOpen ? 'chevronDown' : 'chevronRight'} size={12} />
                  </span>
                </button>
                {inbox.snoozedOpen && (
                  <div className="t3-shelf__body">
                    {partitioned.snoozed.map(row => renderThreadCard(row, 'snoozed'))}
                  </div>
                )}
              </section>
            )}

            {partitioned.settled.length > 0 && (
              <section className="t3-shelf" aria-label="Settled threads">
                <button
                  type="button"
                  className="t3-shelf__toggle"
                  aria-expanded={inbox.settledOpen}
                  onClick={() => onToggleShelf('settled')}
                >
                  <span>Settled</span>
                  <span className="t3-shelf__right">
                    <span className="t3-shelf__count">{partitioned.settled.length}</span>
                    <T3Icon name={inbox.settledOpen ? 'chevronDown' : 'chevronRight'} size={12} />
                  </span>
                </button>
                {inbox.settledOpen && (
                  <div className="t3-shelf__body t3-shelf__body--settled">
                    {shownSettled.map(row => renderThreadCard(row, 'settled'))}
                    {hiddenSettled > 0 && (
                      <button
                        type="button"
                        className="t3-folder__more"
                        onClick={() => setSettledLimit(limit => limit + 12)}
                      >
                        Show {Math.min(hiddenSettled, 12)} more
                      </button>
                    )}
                  </div>
                )}
              </section>
            )}
          </div>
        )}
      </nav>

      {folderMenu && (
        <PickerLayer>
          <div
            className="backdrop backdrop--clear"
            onClick={() => setFolderMenu(null)}
            onContextMenu={event => { event.preventDefault(); setFolderMenu(null) }}
          />
          <div
            ref={folderMenuRef}
            className="menu t3-folder-menu"
            role="menu"
            aria-label={`Workspace actions for ${folderMenu.label}`}
            style={{ left: folderMenu.x, top: folderMenu.y }}
            onKeyDown={event => {
              if (event.key === 'ArrowDown' || event.key === 'ArrowUp' || event.key === 'Home' || event.key === 'End') {
                event.preventDefault()
                const buttons = Array.from(folderMenuRef.current?.querySelectorAll<HTMLButtonElement>('button:not(:disabled)') ?? [])
                const current = buttons.indexOf(document.activeElement as HTMLButtonElement)
                const next = event.key === 'Home'
                  ? 0
                  : event.key === 'End'
                    ? buttons.length - 1
                    : (current + (event.key === 'ArrowDown' ? 1 : buttons.length - 1)) % buttons.length
                buttons[next]?.focus()
              }
            }}
          >
            {folderMenu.kind === 'local' ? (
              <>
                {folderMenu.contextId !== undefined ? (
                  <button
                    type="button"
                    role="menuitem"
                    className="menu__item"
                    onClick={() => {
                      const id = folderMenu.contextId!
                      setFolderMenu(null)
                      void store.activateContext(id)
                    }}
                  >
                    <T3Icon name="arrowRight" size={13} />
                    <span>Open workspace</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    role="menuitem"
                    className="menu__item"
                    disabled={!online}
                    onClick={() => {
                      const target = folderMenu.cwd
                      setFolderMenu(null)
                      if (!snap.turnActive) onOpen(null)
                      store.newChatIn(target)
                    }}
                  >
                    <T3Icon name="squarePen" size={13} />
                    <span>New thread</span>
                  </button>
                )}
                {typeof window !== 'undefined' && typeof window.xerxes?.fileAction === 'function' && (
                  <button
                    type="button"
                    role="menuitem"
                    className="menu__item"
                    onClick={() => {
                      const target = folderMenu.cwd
                      setFolderMenu(null)
                      void window.xerxes.fileAction?.('reveal', '.', target)
                    }}
                  >
                    <T3Icon name="folderOpen" size={13} />
                    <span>{typeof navigator !== 'undefined' && /Win/i.test(`${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`) ? 'Show in Explorer' : typeof navigator !== 'undefined' && !/Mac/i.test(`${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`) ? 'Show in Files' : 'Reveal in Finder'}</span>
                  </button>
                )}
                <button
                  type="button"
                  role="menuitem"
                  className="menu__item"
                  onClick={() => {
                    const target = folderMenu.cwd
                    setFolderMenu(null)
                    void copyToClipboard(target)
                  }}
                >
                  <T3Icon name="copy" size={13} />
                  <span>Copy path</span>
                </button>
                {folderMenu.contextId === undefined && (
                  <>
                    <div className="menu__sep" />
                    <button
                      type="button"
                      role="menuitem"
                      className="menu__item menu__item--danger"
                      title="Remove from sidebar without deleting any files on disk"
                      onClick={() => removeLocalWorkspace(folderMenu.cwd, folderMenu.label)}
                    >
                      <T3Icon name="trash" size={13} />
                      <span>Remove workspace</span>
                    </button>
                  </>
                )}
              </>
            ) : (
              <>
                {folderMenu.contextId !== undefined && (
                  <button
                    type="button"
                    role="menuitem"
                    className="menu__item"
                    onClick={() => {
                      const id = folderMenu.contextId!
                      setFolderMenu(null)
                      void store.activateContext(id)
                    }}
                  >
                    <T3Icon name="arrowRight" size={13} />
                    <span>Open workspace</span>
                  </button>
                )}
                {folderMenu.cwd && (
                  <button
                    type="button"
                    role="menuitem"
                    className="menu__item"
                    onClick={() => {
                      const target = folderMenu.cwd
                      setFolderMenu(null)
                      void copyToClipboard(target)
                    }}
                  >
                    <T3Icon name="copy" size={13} />
                    <span>Copy path</span>
                  </button>
                )}
                <div className="menu__sep" />
                <button
                  type="button"
                  role="menuitem"
                  className="menu__item menu__item--danger"
                  title="Remove saved SSH host from sidebar without modifying the remote machine"
                  onClick={() => removeRemoteWorkspace(folderMenu.alias)}
                >
                  <T3Icon name="trash" size={13} />
                  <span>Remove SSH host</span>
                </button>
              </>
            )}
          </div>
        </PickerLayer>
      )}

      {/* Undo Notice Banner for settle / snooze / pin / workspace removal */}
      {undo && (
        <div className="t3-undo-notice" role="status" aria-live="polite">
          <span className="t3-undo-notice__text">{undo.verb} “{undo.title}”</span>
          <button type="button" className="t3-undo-notice__btn" onClick={onUndo}>
            <T3Icon name="undo" size={12} />
            <span>Undo</span>
          </button>
          <button type="button" className="t3-undo-notice__close" aria-label="Dismiss undo notice" onClick={onDismissUndo}>
            <T3Icon name="close" size={12} />
          </button>
        </div>
      )}

      {/* Sidebar footer: a 2-column grid of pages, then runtime status with the app controls. */}
      <footer className="studio-side-bottom t3-side__foot">
        <div className="t3-side__foot-grid" role="group" aria-label="Workspace destinations">
          <button
            type="button"
            className={`t3-foot-link${page === 'xerxes' ? ' is-selected' : ''}`}
            aria-pressed={page === 'xerxes'}
            title="XERXES Supervisor"
            aria-label="Supervisor"
            onClick={() => onOpen(page === 'xerxes' ? null : 'xerxes')}
          >
            <T3Icon name="sparkles" size={14} />
            <span>Supervisor</span>
          </button>
          <button
            type="button"
            className={`t3-foot-link${page === 'agents' ? ' is-selected' : ''}`}
            aria-pressed={page === 'agents'}
            title="Agents"
            aria-label="Agents"
            onClick={() => onOpen(page === 'agents' ? null : 'agents')}
          >
            <T3Icon name="bot" size={14} />
            <span>Agents</span>
          </button>
          <button
            type="button"
            className={`t3-foot-link${page === 'extensions' ? ' is-selected' : ''}`}
            aria-pressed={page === 'extensions'}
            disabled={!online}
            title="Skills & tools"
            aria-label="Skills"
            onClick={() => onOpen(page === 'extensions' ? null : 'extensions')}
          >
            <T3Icon name="workflow" size={14} />
            <span>Skills</span>
            <LearnedBadge snap={snap} />
          </button>
          <button
            type="button"
            className={`t3-foot-link${page === 'schedules' ? ' is-selected' : ''}`}
            aria-pressed={page === 'schedules'}
            disabled={!online}
            title="Scheduled jobs"
            aria-label="Schedules"
            onClick={() => onOpen(page === 'schedules' ? null : 'schedules')}
          >
            <T3Icon name="alarmClock" size={14} />
            <span>Schedules</span>
          </button>
        </div>
        {/* The grid above is only pages. Usage opens a side view and Settings a dialog, so they
            sit with the runtime status as app controls rather than posing as two more pages. */}
        <div className="t3-side__foot-status">
          {runtimeStatus}
          <span className="t3-side__foot-utils" role="group" aria-label="App">
            <button
              type="button"
              className="t3-foot-link t3-foot-link--icon"
              disabled={!online}
              title="Usage & provider plans"
              aria-label="Usage"
              onClick={() => onOpen('usage')}
            >
              <T3Icon name="barChart" size={14} />
            </button>
            <button
              type="button"
              className="t3-foot-link t3-foot-link--icon vibes-foot__settings"
              title="Settings (⌘,)"
              aria-label="Settings"
              onClick={() => store.openSettings()}
            >
              <T3Icon name="settingsGear" size={14} />
            </button>
          </span>
        </div>
      </footer>
    </aside>
  )
}
