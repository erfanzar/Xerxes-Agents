// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { stateSkin } from '../domain/nocturne.js'
import type { Theme } from '../theme.js'
import type { SubagentProgress, SubagentStatus } from '../types.js'
import { AGENT_GROUP_STATE, agentGroup } from './agentGroups.js'
import { subagentFailed } from './agentRetry.js'
import { fmtTokens } from './subagentElapsed.js'
import { compactPreview } from './text.js'

export const SUBAGENT_CARD_TITLE_MAX = 24
const TERMINAL_STATUSES = new Set<SubagentStatus>(['completed', 'error', 'failed', 'interrupted', 'timeout'])

export interface SubagentCardModel { headline: string; summary: string; activity: string; result: string; budget: string }

export function subagentCardSummary(item: SubagentProgress): string {
  const source = (item.title?.trim() || item.goal?.trim() || item.agentType?.trim() || item.model?.trim() || '').split('#', 1)[0] ?? ''
  const normalized = source.replace(/^\/?root\//i, '').replace(/[-_]+/g, ' ').trim().replace(/\b[a-z]/g, l => l.toUpperCase())
  return compactPreview(normalized || 'Agent task', Math.max(8, SUBAGENT_CARD_TITLE_MAX))
}

export const subagentDisplayName = (item: SubagentProgress): string => item.name?.trim() || item.agentType?.trim() || ''

export const subagentCardAccent = (status: SubagentStatus, t: Theme): string =>
  subagentFailed(status) ? t.ds.failed : stateSkin(AGENT_GROUP_STATE[agentGroup(status)], t.ds).dot

export const subagentToolCount = (item: SubagentProgress): number =>
  Math.max(item.toolCount, item.toolCalls?.length ?? 0, item.tools.length, item.outputTail?.length ?? 0)

export function subagentCardModel(item: SubagentProgress): SubagentCardModel {
  const displayName = subagentDisplayName(item), summary = subagentCardSummary(item)
  const headline = displayName || summary, showSummary = Boolean(displayName) && summary.toLowerCase() !== displayName.toLowerCase()
  const tokens = (item.inputTokens ?? 0) + (item.outputTokens ?? 0), tools = subagentToolCount(item)
  let activity = '', result = ''
  if (TERMINAL_STATUSES.has(item.status)) {
    const settled = item.summary?.trim(), note = item.notes.at(-1)?.trim()
    result = settled ? `Result: ${compactPreview(settled, 140)}` : note ? compactPreview(note, 140) : ''
  } else {
    const latest = item.notes.at(-1)?.trim() || item.tools.at(-1)?.trim() || item.thinking.at(-1)?.trim()
      || item.outputTail?.at(-1)?.preview.trim() || item.summary?.trim() || (item.status === 'queued' ? 'Waiting to start' : 'Working')
    activity = compactPreview(latest, 120)
  }
  return {
    activity,
    budget: tokens > 0 || tools > 0 ? `${fmtTokens(tokens)} tok · ${tools} tool${tools === 1 ? '' : 's'}` : '',
    headline, result, summary: showSummary ? summary : '',
  }
}

export function subagentCardRowCount(item: SubagentProgress): number {
  const m = subagentCardModel(item)
  return 1 + (m.activity ? 1 : 0) + (m.result ? 1 : 0) + (m.budget ? 1 : 0)
}

export const subagentCardRows = (items: readonly SubagentProgress[] | undefined): number =>
  items?.reduce((rows, item) => rows + subagentCardRowCount(item), 0) ?? 0
