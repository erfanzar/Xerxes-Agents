// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ContextSession, WorkspaceContext } from '../main/contextNavigation.js'

export interface GroupableRow { readonly id: string; readonly cwd?: string }
export interface WorkspaceGroup<T> { readonly name: string; readonly cwd: string; readonly rows: T[] }

export function workspaceName(cwd: string | undefined): string {
  const clean = (cwd ?? '').trim().replace(/\/+$/, '')
  return clean ? clean.split('/').pop() || clean : ''
}

export function groupByWorkspace<T extends GroupableRow>(rows: readonly T[], currentCwd = '', remembered: readonly string[] = []): Array<WorkspaceGroup<T>> {
  const order: string[] = [], groups = new Map<string, { cwd: string; rows: T[] }>()
  for (const row of rows) {
    const key = row.cwd ?? ''
    const bucket = groups.get(key)
    if (bucket) bucket.rows.push(row)
    else { order.push(key); groups.set(key, { cwd: key, rows: [row] }) }
  }
  for (const cwd of remembered) if (!groups.has(cwd)) { order.push(cwd); groups.set(cwd, { cwd, rows: [] }) }
  const listed = order.map(k => { const g = groups.get(k)!; return { name: workspaceName(g.cwd) || 'Other', cwd: g.cwd, rows: g.rows } })
  const home = currentCwd ? listed.find(g => g.cwd === currentCwd) : undefined
  return home ? [home, ...listed.filter(g => g !== home)] : listed
}

export const THIS_MAC = 'This Mac'
export const hostOfScope = (scope: string | undefined): string =>
  scope?.startsWith('ssh:') ? scope.slice(4).replace(/:+$/, '') || 'SSH' : THIS_MAC

interface SectionBase { readonly key: string; readonly host: string; readonly folder: string; readonly label: string; readonly cwd: string }
export type SidebarSection<T> =
  | SectionBase & { readonly kind: 'here'; readonly rows: T[] }
  | SectionBase & { readonly kind: 'context'; readonly context: WorkspaceContext; readonly rows: ContextSession[] }

const sectionKey = (host: string, cwd: string): string => `${host}\u0000${cwd.replace(/\/+$/, '') || '/'}`

export interface RecentWorkspace { readonly cwd: string; readonly host: string; readonly contextId?: number }

/** Keep identically named folders on different machines distinct. Only send paths to the current host. */
export function recentWorkspaces(
  cwd: string, host: string, directories: readonly string[], sessions: readonly GroupableRow[],
  contexts: readonly WorkspaceContext[], hidden: readonly string[],
): RecentWorkspace[] {
  const clean = (path: string) => path.replace(/\/+$/, '') || '/'
  const hiddenLocal = new Set(hidden.map(clean)), entries = new Map<string, RecentWorkspace>()
  const add = (path: string | undefined, machine: string, contextId?: number) => {
    if (!path) return
    const folder = clean(path), key = sectionKey(machine, folder)
    if (machine === host && cwd && folder === clean(cwd)) return
    if (machine === THIS_MAC && hiddenLocal.has(folder)) return
    if (!entries.has(key)) entries.set(key, { cwd: folder, host: machine, ...(contextId !== undefined ? { contextId } : {}) })
  }
  for (const dir of [...directories].reverse()) add(dir, host)
  for (const row of sessions) add(row.cwd, host)
  for (const ctx of contexts) {
    const machine = ctx.remote ? ctx.alias || ctx.label : THIS_MAC
    add(ctx.workspacePath || ctx.workspace, machine, ctx.id)
  }
  return [...entries.values()]
}

/** The folder a project sits in, with the home folder as "~". */
export function parentFolder(cwd: string): string {
  const path = cwd.replaceAll('\\', '/').replace(/\/+$/, ''), parent = path.slice(0, path.lastIndexOf('/')) || '/'
  return parent.replace(/^(?:[A-Za-z]:)?\/(?:Users|home)\/[^/]+(?=\/|$)/, '~')
}

/** Rows by computer, in the order the computers first appear. */
export function workspacesByHost(rows: readonly RecentWorkspace[], host: string): Array<{ readonly host: string; readonly rows: RecentWorkspace[] }> {
  const groups = new Map<string, RecentWorkspace[]>([[host, []]])
  for (const row of rows) { const group = groups.get(row.host); if (group) group.push(row); else groups.set(row.host, [row]) }
  return [...groups].map(([name, list]) => ({ host: name, rows: list }))
}

const byName = (a: string, b: string): number => a.localeCompare(b, 'en', { sensitivity: 'base' }) || (a < b ? -1 : a > b ? 1 : 0)

export function sidebarSections<T extends GroupableRow>(groups: readonly WorkspaceGroup<T>[], contexts: readonly WorkspaceContext[], host: string): Array<SidebarSection<T>> {
  const sections: Array<SidebarSection<T>> = [], shown = new Set<string>(), keys = new Set<string>()
  const pushContext = (ctxHost: string, cwd: string, folder: string, label: string, context: WorkspaceContext, rows: ContextSession[]): void => {
    const key = sectionKey(ctxHost, cwd)
    if (rows.length === 0 && keys.has(key)) return
    keys.add(key)
    sections.push({ kind: 'context', key, host: ctxHost, folder, label, cwd, context, rows })
  }
  for (const g of groups) {
    const key = sectionKey(host, g.cwd)
    keys.add(key)
    for (const r of g.rows) shown.add(r.id)
    sections.push({ kind: 'here', key, host, folder: g.name, label: `${host} · ${g.name}`, cwd: g.cwd, rows: g.rows })
  }
  for (const ctx of contexts) {
    const rows = (Array.isArray(ctx.sessions) ? ctx.sessions : []).filter(r => !shown.has(r.id))
    if (ctx.remote) {
      const ctxHost = ctx.alias || ctx.label, cwd = ctx.workspacePath ?? ctx.workspace
      pushContext(ctxHost, cwd, workspaceName(cwd) || 'SSH', ctx.label, ctx, rows)
    } else if (ctx.saved && ctx.workspace) {
      pushContext(THIS_MAC, ctx.workspace, workspaceName(ctx.workspace) || THIS_MAC, ctx.label, ctx, rows)
    } else {
      for (const g of groupByWorkspace(rows, '', ctx.workspace ? [ctx.workspace] : [])) {
        pushContext(THIS_MAC, g.cwd, g.name, `${THIS_MAC} · ${g.name}`, ctx, g.rows)
      }
    }
  }
  const rank = (s: SidebarSection<T>): number => (s.host === THIS_MAC ? 0 : 1)
  return sections.sort((a, b) => rank(a) - rank(b) || byName(a.host, b.host) || byName(a.folder, b.folder) || byName(a.cwd, b.cwd))
}

export const SIDEBAR_SECTION_ROWS = 5

export function limitRows<T extends GroupableRow>(rows: readonly T[], limit: number, all: boolean, keepId?: string | null): { shown: T[]; hidden: number } {
  if (all || rows.length <= limit) return { shown: [...rows], hidden: 0 }
  const shown = rows.slice(0, limit)
  const kept = keepId ? rows.slice(limit).find(r => r.id === keepId) : undefined
  if (kept) shown.push(kept)
  return { shown, hidden: rows.length - shown.length }
}

export const COLLAPSED_SECTIONS_KEY = 'xerxes.desktop.sidebar.collapsed.v1'
interface KeyStore { getItem(key: string): string | null; setItem(key: string, value: string): void }
const defaultStore = (): KeyStore | undefined => { try { return (globalThis as { localStorage?: KeyStore }).localStorage } catch { return undefined } }

export function loadCollapsedSections(storage: KeyStore | undefined = defaultStore()): Set<string> {
  try {
    const value: unknown = JSON.parse(storage?.getItem(COLLAPSED_SECTIONS_KEY) || '[]')
    return Array.isArray(value) ? new Set(value.filter((k): k is string => typeof k === 'string' && k.length <= 4096).slice(0, 500)) : new Set()
  } catch { return new Set() }
}

export function saveCollapsedSections(keys: ReadonlySet<string>, storage: KeyStore | undefined = defaultStore()): void {
  try { storage?.setItem(COLLAPSED_SECTIONS_KEY, JSON.stringify([...keys].slice(-500))) } catch { /* ignore */ }
}

export function sidebarOrder<T extends GroupableRow & { readonly activeAt?: number }>(rows: readonly T[], activity: Readonly<Record<string, number>> = {}): T[] {
  const time = (r: T): number => activity[r.id] ?? r.activeAt ?? Number.POSITIVE_INFINITY
  return rows.map((row, index) => ({ row, index, at: time(row) })).sort((a, b) => (b.at - a.at) || (a.index - b.index)).map(e => e.row)
}
