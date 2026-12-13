// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface Completion { value: string; label: string; meta?: string }
export interface CompletionColumns { metaWidth: number; nameWidth: number }

export const COMPLETION_MENU_MAX_ROWS = 8
export const COMPLETION_MENU_RESERVED_ROWS = 19

export const isCompletionMenuVisible = (terminalRows: number): boolean => Math.floor(terminalRows) > COMPLETION_MENU_RESERVED_ROWS
export const completionMenuRows = (items: number, terminalRows: number): number =>
  Math.max(0, Math.min(COMPLETION_MENU_MAX_ROWS, Math.floor(items), Math.floor(terminalRows) - COMPLETION_MENU_RESERVED_ROWS))

const NAME_MIN = 8, NAME_MAX = 28, META_MIN = 14, ROW_CHROME = 8
const SKILL_BOILERPLATE = /^use this skill (?:whenever|when|to|for)\s+/i
const GROUP_ORDER = ['activity', 'session', 'config', 'info', 'skills', 'tools', 'memory', 'snapshots', 'voice', 'messaging', 'feedback', 'exit'] as const

export function completionColumns(items: readonly { display: string }[], totalWidth: number): CompletionColumns {
  const widest = items.reduce((max, i) => Math.max(max, i.display.length), 0)
  const nameWidth = Math.min(NAME_MAX, Math.max(NAME_MIN, widest))
  const metaWidth = Math.floor(totalWidth) - ROW_CHROME - nameWidth
  return metaWidth < META_MIN
    ? { metaWidth: 0, nameWidth: Math.max(NAME_MIN, Math.floor(totalWidth) - ROW_CHROME) }
    : { metaWidth, nameWidth }
}

export function completionMeta(meta: string | undefined, max: number): string {
  if (!meta || max <= 0) return ''
  const flat = meta.replace(/\s+/g, ' ').trim().replace(SKILL_BOILERPLATE, '')
  const first = /^(.+?[.!?])(?:\s|$)/.exec(flat)?.[1] ?? flat
  return first.length > max ? `${first.slice(0, Math.max(1, max - 1)).trimEnd()}…` : first
}

const groupRank = (g: string | undefined): number => {
  const i = GROUP_ORDER.indexOf((g ?? '').toLowerCase() as (typeof GROUP_ORDER)[number])
  return i < 0 ? GROUP_ORDER.length : i
}
const bare = (s: string) => s.trim().replace(/^\/+/, '').toLowerCase()

export function rankCompletionItems<T extends { display: string; group?: string; meta?: string; text?: string }>(items: readonly T[], prefix: string): T[] {
  const want = bare(prefix)
  const tier = (item: T): number => {
    if (!want) return 1
    const name = bare(item.display)
    if (name === want) return 0
    if (name.startsWith(want)) return 1
    if (name.includes(want)) return 2
    return (item.meta ?? '').toLowerCase().includes(want) ? 3 : 4
  }
  return items
    .map((item, index) => ({ index, item }))
    .sort((a, b) =>
      (tier(a.item) - tier(b.item))
      || (groupRank(a.item.group) - groupRank(b.item.group))
      || (want ? a.item.display.length - b.item.display.length : 0)
      || a.item.display.localeCompare(b.item.display)
      || (a.index - b.index),
    )
    .map(e => e.item)
}

export function shouldRequestCompletion(draft: string): boolean {
  if (!draft.trim()) return false
  if (draft.startsWith('/') && !draft.includes(' ')) return true
  const last = draft.split(/\s+/).at(-1) ?? ''
  return /^@?([./~]|[^\s]*\/)/.test(last) && last.length > 0
}

export const activeToken = (draft: string): string =>
  draft.startsWith('/') && !draft.includes(' ') ? draft : (draft.split(/\s+/).at(-1) ?? '')

export function applyCompletion(draft: string, value: string): string {
  if (draft.startsWith('/') && !draft.includes(' ')) return value
  const idx = draft.search(/\S+$/)
  return idx < 0 ? draft + value : draft.slice(0, idx) + value
}

export const cycleIndex = (current: number, len: number, delta: number): number =>
  len <= 0 ? 0 : (((current + delta) % len) + len) % len
