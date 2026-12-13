// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ActivityItem, TodoItem } from '../types.js'

export interface CompactProgressState { activity: readonly ActivityItem[]; outcome: string; todos: readonly TodoItem[]; turnTrail: readonly string[] }
export interface CompactProgressOptions { activityVisible: boolean; toolsVisible: boolean }
export interface CompactProgressRow { kind: 'activity' | 'outcome' | 'todo' | 'trail'; text: string; tone: 'error' | 'info' | 'success' | 'warn' }

export const compactProgressRows = (
  { activity, outcome, todos, turnTrail }: CompactProgressState,
  { activityVisible, toolsVisible }: CompactProgressOptions,
): CompactProgressRow[] => {
  const rows: CompactProgressRow[] = []
  if (todos.length) {
    const completed = todos.filter(t => t.status === 'completed' || t.status === 'cancelled').length
    const cur = todos.find(t => t.status === 'in_progress') ?? todos.find(t => t.status === 'pending')
    rows.push({ kind: 'todo', text: `Tasks ${completed}/${todos.length}${cur?.content.trim() ? ` · ${cur.content.trim()}` : ''}`, tone: completed === todos.length ? 'success' : 'info' })
  }
  if (toolsVisible) for (const text of turnTrail.filter(Boolean).slice(-2)) rows.push({ kind: 'trail', text, tone: 'info' })
  for (const item of activity.filter(i => activityVisible || i.tone !== 'info').slice(-2)) rows.push({ kind: 'activity', text: item.text, tone: item.tone })
  if (outcome.trim()) rows.push({ kind: 'outcome', text: outcome.trim(), tone: /denied|error|failed/i.test(outcome) ? 'warn' : 'success' })
  return rows
}
