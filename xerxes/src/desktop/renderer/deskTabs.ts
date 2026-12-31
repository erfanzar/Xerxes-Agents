// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface DeskTabRow { readonly id: string; readonly status: string; readonly current: boolean }

const rankOf = (status: string): number => status === 'waiting' ? 0 : status === 'done' || status === 'failed' ? 1 : status === 'working' || status === 'running' ? 2 : 3

/** Threads for the top bar: requests first, then finished work nobody has opened, then running work, then the most recent. The open thread always has a place. */
export function deskTabs<T extends DeskTabRow>(rows: readonly T[], limit: number): readonly T[] {
  if (limit <= 0) return []
  const seen = new Set<string>()
  const ranked = rows.filter(row => row.id && !seen.has(row.id) && seen.add(row.id))
    .map((row, index) => ({ row, index })).sort((a, b) => rankOf(a.row.status) - rankOf(b.row.status) || a.index - b.index).map(entry => entry.row)
  const shown = ranked.slice(0, limit), current = ranked.find(row => row.current)
  return current && !shown.includes(current) ? [...shown.slice(0, limit - 1), current] : shown
}

export const deskTabLimit = (windowWidth: number): number =>
  windowWidth < 640 ? 0 : windowWidth < 900 ? 2 : windowWidth < 1200 ? 3 : windowWidth < 1680 ? 3 : 5

/** Destinations sit in the bar on wide windows and collapse into one menu below that. */
export const deskDestinationsInline = (windowWidth: number): boolean => windowWidth >= 1280

/** Without a dragged width the conversation takes just under half of the window. */
const CONVERSATION_SHARE = 0.485
const CONVERSATION_DEFAULT_MIN = 448
export const CONVERSATION_MIN = 360
export const SHEET_MIN = 600

/** Splits the window between the conversation and the work sheet. `full` means only one of them fits. */
export function deskSplit(windowWidth: number, sidebarWidth: number, preferred?: number): { readonly conversation: number; readonly sheet: number; readonly max: number; readonly full: boolean } {
  const space = windowWidth - sidebarWidth, max = Math.max(CONVERSATION_MIN, space - SHEET_MIN)
  const conversation = Math.max(CONVERSATION_MIN, Math.min(max, preferred ?? Math.max(CONVERSATION_DEFAULT_MIN, Math.round(space * CONVERSATION_SHARE))))
  return { conversation, sheet: Math.max(SHEET_MIN, space - conversation), max, full: space < CONVERSATION_MIN + SHEET_MIN }
}
