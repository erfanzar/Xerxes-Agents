// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type RailPanel = 'subagents' | 'swarm' | 'btw' | 'docs' | 'files' | 'outputs' | 'review' | 'terminal' | 'background' | 'browser' | 'activity' | 'usage'
export interface RailTab { readonly panel: RailPanel; readonly item?: string; readonly title?: string }
export type RailFit = 'wide' | 'compact' | 'narrow'
export const MAX_RAIL_TABS = 10

export const railFitOf = (width: number): RailFit => (width < 360 ? 'narrow' : width < 460 ? 'compact' : 'wide')
export const tabKey = (tab: Pick<RailTab, 'panel' | 'item'>): string => (tab.item ? `${tab.panel}:${tab.item}` : tab.panel)
export const panelOfKey = (key: string): RailPanel => key.split(':')[0] as RailPanel

export function openTab(tabs: readonly RailTab[], tab: RailTab, active?: string): readonly RailTab[] {
  const key = tabKey(tab)
  if (tabs.some(t => tabKey(t) === key)) return tabs
  const next = [...tabs, tab]
  if (next.length <= MAX_RAIL_TABS) return next
  const drop = next.findIndex(t => tabKey(t) !== active && tabKey(t) !== key)
  return drop < 0 ? next : next.filter((_, i) => i !== drop)
}

export function closeTab(tabs: readonly RailTab[], key: string, active: string): { readonly tabs: readonly RailTab[]; readonly active: string | null } {
  const index = tabs.findIndex(t => tabKey(t) === key)
  if (index < 0) return { tabs, active }
  const next = tabs.filter((_, i) => i !== index)
  if (next.length === 0) return { tabs: next, active: null }
  return { tabs: next, active: key !== active ? active : tabKey(next[Math.min(index, next.length - 1)]!) }
}

export function retitleTab(tabs: readonly RailTab[], key: string, title: string): readonly RailTab[] {
  const clean = title.trim()
  return clean ? tabs.map(t => (tabKey(t) === key && t.title !== clean ? { ...t, title: clean } : t)) : tabs
}
