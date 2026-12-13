// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { Msg, TodoItem } from '../types.js'

export interface TrailDetailVisibility { subagents: boolean; thinking: boolean; tools: boolean }

export const countPendingTodos = (todos: readonly TodoItem[]) =>
  todos.filter(t => t.status === 'in_progress' || t.status === 'pending').length

export const isTodoDone = (todos: readonly TodoItem[]) =>
  todos.length > 0 && todos.every(t => t.status === 'completed' || t.status === 'cancelled')

export const isToolShelfMessage = (msg: Msg | undefined) =>
  Boolean(msg?.kind === 'trail' && !msg.text && !msg.thinking?.trim() && msg.tools?.length)

export const canHoldToolShelf = (msg: Msg | undefined) =>
  Boolean(msg?.kind === 'trail' && !msg.text && (msg.thinking?.trim() || msg.tools?.length))

export const messageHasVisibleDetails = (msg: Msg | undefined, v: TrailDetailVisibility) =>
  Boolean(msg && ((v.thinking && msg.thinking?.trim()) || (v.tools && msg.tools?.length)))

export const trailHasVisibleContent = (msg: Msg | undefined, v: TrailDetailVisibility) =>
  Boolean(msg?.kind === 'trail' && messageHasVisibleDetails(msg, v))

export const trailHasRenderableContent = (msg: Msg | undefined) =>
  trailHasVisibleContent(msg, { subagents: false, thinking: true, tools: true })

export const mergeToolShelfInto = (target: Msg, source: Msg): Msg =>
  ({ ...target, tools: [...(target.tools ?? []), ...(source.tools ?? [])] })

export const unarchivedToolLines = (segments: readonly Msg[], liveTools: readonly string[]) => {
  const counts = new Map<string, number>()
  for (const line of segments.flatMap(s => s.tools ?? [])) counts.set(line, (counts.get(line) ?? 0) + 1)
  return liveTools.filter(line => {
    const rem = counts.get(line) ?? 0
    if (rem <= 0) return true
    counts.set(line, rem - 1)
    return false
  })
}

export const appendToolShelfMessage = (prev: readonly Msg[], msg: Msg): Msg[] => {
  const tail = prev.at(-1)
  return isToolShelfMessage(msg) && canHoldToolShelf(tail)
    ? [...prev.slice(0, -1), mergeToolShelfInto(tail!, msg)]
    : [...prev, msg]
}
