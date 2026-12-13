// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { DetailsMode, Msg, SectionVisibility } from '../types.js'
import { sectionMode } from './details.js'

export type BlockGroup = 'diff' | 'intro' | 'model' | 'note' | 'slash' | 'trail' | 'user'
export interface DetailsCtx { commandOverride?: boolean; detailsMode: DetailsMode; sections?: SectionVisibility }

const SELF_SPACED: ReadonlySet<BlockGroup> = new Set(['diff', 'intro', 'slash', 'user'])
const PAINTS_TRAILING_GAP: ReadonlySet<BlockGroup> = new Set(['model', 'user'])

export const messageGroup = (msg: Pick<Msg, 'kind' | 'role'>): BlockGroup => {
  if (msg.kind === 'intro' || msg.kind === 'panel') return 'intro'
  if (msg.kind === 'slash' || msg.kind === 'diff' || msg.kind === 'trail') return msg.kind
  if (msg.role === 'user') return 'user'
  return msg.role === 'assistant' ? 'model' : 'note'
}

export const hasLeadGap = (prev: Pick<Msg, 'kind' | 'role'> | undefined, cur: Pick<Msg, 'kind' | 'role'>): boolean => {
  const group = messageGroup(cur)
  if (!prev || SELF_SPACED.has(group)) return false
  const prevGroup = messageGroup(prev)
  return prevGroup !== group && !PAINTS_TRAILING_GAP.has(prevGroup)
}

export const blockRenders = (msg: Pick<Msg, 'kind' | 'subagents' | 'thinking' | 'todos' | 'tools'>, ctx: DetailsCtx): boolean => {
  if (msg.kind !== 'trail' || msg.todos?.length) return true
  if (!(msg.tools?.length || msg.thinking?.trim())) return false
  return !(
    sectionMode('thinking', ctx.detailsMode, ctx.sections, ctx.commandOverride) === 'hidden' &&
    sectionMode('tools', ctx.detailsMode, ctx.sections, ctx.commandOverride) === 'hidden'
  )
}

export const prevRenderedMsg = (msgAt: (i: number) => Msg | undefined, index: number, ctx: DetailsCtx): Msg | undefined => {
  for (let i = index - 1; i >= 0; i--) {
    const candidate = msgAt(i)
    if (candidate && blockRenders(candidate, ctx)) return candidate
  }
  return undefined
}
