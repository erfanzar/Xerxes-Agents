// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { TERMUX_TUI_MODE } from '../config/env.js'
import type { Msg } from '../types.js'
import { transcriptBodyWidth } from './inputMetrics.js'
import { panelLineCount } from './panelLayout.js'
import { stringWidth } from './terminalRuntime.opentui.js'
import { collapsedRunHeight, groupToolRun } from './toolRun.js'

const MAX_ESTIMATE_LINES = 800

const hashText = (text: string) => {
  let h = 5381
  for (let i = 0; i < text.length; i++) h = ((h << 5) + h) ^ text.charCodeAt(i)
  return (h >>> 0).toString(36)
}

export const messageHeightKey = (msg: Msg) => {
  const todoSig = msg.todos?.map(t => `${t.status}:${t.content}`).join('\u0001') ?? ''
  const panelSig = msg.panelData?.sections
    .map(s => `${s.title ?? ''}:${s.text?.length ?? 0}:${s.items?.length ?? 0}:${s.rows?.length ?? 0}:${s.meters?.length ?? 0}:${s.heading?.label ?? ''}`)
    .join('\u0001') ?? ''
  const introSig = msg.kind === 'intro' ? (msg.info?.version ?? '') : ''
  return `${msg.role}:${msg.kind ?? ''}:${hashText([msg.text, msg.thinking ?? '', msg.tools?.join('\n') ?? '', todoSig, panelSig, introSig].join('\0'))}`
}

export const wrappedLines = (text: string, width: number, maxLines: number = MAX_ESTIMATE_LINES) => {
  const w = Math.max(1, width), budget = Math.min(text.length, maxLines * w * 2 + maxLines)
  let n = 0, start = 0
  for (let i = 0; i <= budget; i++) {
    if (i === text.length || i === budget || text.charCodeAt(i) === 10) {
      const rows = Math.max(1, Math.ceil(stringWidth(text.slice(start, i)) / w))
      n += rows >= maxLines - n ? maxLines - n : rows
      start = i + 1
      if (n >= maxLines) return maxLines
    }
  }
  return n
}

const collapsedTrailHeight = (tools: readonly string[], expanded?: (index: number) => boolean): number =>
  groupToolRun(tools).reduce((rows, g, i) => rows + (g.kind === 'run' && expanded?.(i) ? 1 + g.lines.length : collapsedRunHeight(g)), 0)

export const estimatedMsgHeight = (
  msg: Msg,
  cols: number,
  {
    compact, details, leadGap = false, railEnd = false, thinkingExpanded = false,
    thinkingVisible = details, toolsVisible = details, toolRunExpanded, userPrompt = '',
  }: {
    compact: boolean; details: boolean; leadGap?: boolean; railEnd?: boolean; subagentsVisible?: boolean
    thinkingExpanded?: boolean; thinkingVisible?: boolean; toolsVisible?: boolean
    toolRunExpanded?: (index: number) => boolean; userPrompt?: string
  },
) => {
  if (msg.kind === 'outcome') return 1
  if (msg.kind === 'compaction') return 3
  if (msg.kind === 'intro') return msg.info?.version ? 9 : 5
  if (msg.kind === 'panel') return msg.panelData ? panelLineCount(msg.panelData, cols) : 3
  if (msg.kind === 'trail' && msg.todos?.length) return msg.todoCollapsedByDefault ? 2 : Math.max(2, msg.todos.length + 2)

  const bodyWidth = transcriptBodyWidth(cols, msg.role, userPrompt, TERMUX_TUI_MODE), text = msg.text
  const hasAssistantFrame = msg.role === 'assistant' && msg.kind !== 'trail' && /\S/.test(text)
  let h = wrappedLines(text || ' ', bodyWidth) + (hasAssistantFrame ? 3 : 0), hasVisibleDetails = false
  if (!compact && msg.role === 'assistant') {
    h += Math.min(6, ((text.length > 16_000 ? text.slice(0, 16_000) : text).match(/\n\s*\n/g) ?? []).length)
  }
  if (details) {
    const hasTools = toolsVisible && Boolean(msg.tools?.length), hasThinking = thinkingVisible && /\S/.test(msg.thinking ?? '')
    hasVisibleDetails = hasTools || hasThinking
    if (hasVisibleDetails) {
      h += (hasTools ? collapsedTrailHeight(msg.tools ?? [], toolRunExpanded) : 0)
        + (hasThinking ? 1 + (thinkingExpanded ? wrappedLines(msg.thinking ?? '', bodyWidth) : 0) : 0)
      if (msg.role === 'assistant' && /\S/.test(msg.text)) h += 2
    }
  }
  if (msg.role === 'user') h += 3
  else if (msg.kind === 'slash') h++
  if (leadGap && (!hasAssistantFrame || hasVisibleDetails)) h++
  if (railEnd) h++
  return Math.max(1, h)
}
