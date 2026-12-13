// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'

import type { TurnState } from './turnStore.js'

const tail = (value: string | undefined, max = 120): string =>
  !value ? '' : value.length > max ? value.slice(-max) : value

export const isLiveTailActive = (state: TurnState): boolean =>
  Boolean(
    state.streaming || state.streamPendingTools.length || state.streamSegments.length ||
    state.reasoning.trim() || state.reasoningActive || state.tools.length ||
    state.subagents.length || state.todos.length
  )

export function liveTailScrollKey(state: TurnState): string {
  const last = state.streamSegments.at(-1)
  return [
    state.streaming.length, tail(state.streaming),
    state.streamPendingTools.length, tail(state.streamPendingTools.at(-1)),
    state.streamSegments.length, last?.role ?? '', last?.kind ?? '', last?.text.length ?? 0, tail(last?.text),
    state.reasoning.length, state.reasoningActive ? 1 : 0, state.reasoningStreaming ? 1 : 0,
    state.tools.map(t => `${t.id}:${t.name}:${tail(t.context)}:${t.startedAt ?? 0}`).join('|'),
    state.subagents.map(a => [a.id, a.status, a.toolCount, a.taskCount, tail(a.tools.at(-1)), tail(a.notes.at(-1)), tail(a.summary), a.durationSeconds ?? ''].join(':')).join('|'),
    state.todos.map(t => `${t.id}:${t.status}:${tail(t.content)}`).join('|'),
    state.turnTrail.length, tail(state.turnTrail.at(-1))
  ].join('\x1f')
}

export const shouldAutoScrollLiveTail = (liveTailActive: boolean, scroll: ScrollBoxHandle | null): boolean =>
  liveTailActive && Boolean(scroll?.isSticky())
