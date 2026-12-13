// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Stateless Nocturne presentation shapes (`GroupCaption` and `LeaderRow`).
import { GLYPH, leaderRun } from '../domain/nocturne.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'
import { Box, Span, Text } from './primitives.js'

/** Caption — `LABEL · n` followed by a hairline rule and optional source label. */
export function GroupCaption({ count, label, source, t, tone, width }: {
  count?: number | string; label: string; source?: string; t: Theme; tone?: string; width: number
}) {
  const hue = tone ?? t.ds.caption
  const upper = label.toUpperCase()
  const head = count === undefined ? upper : `${upper} ${GLYPH.separator} ${count}`
  const tail = source ? ` ${source}` : ''
  const rule = Math.max(0, Math.floor(width) - stringWidth(head) - stringWidth(tail) - 2)
  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        <Span color={hue}>{upper}</Span>
        {count === undefined ? null : (
          <><Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span><Span color={hue}>{String(count)}</Span></>
        )}
        {rule > 0 ? <Span color={t.ds.divider}>{` ${'─'.repeat(rule)}`}</Span> : null}
        {tail ? <Span color={t.ds.separator}>{tail}</Span> : null}
      </Text>
    </Box>
  )
}

export interface LeaderRowProps {
  glyph?: string; glyphColor?: string
  label?: string; labelColor?: string
  target?: string; targetColor?: string
  notes?: readonly { color?: string; text: string }[]
  right?: string; rightColor?: string
  quiet?: boolean; t: Theme; width: number
}

/** Leader row — glyph, verb, target, dotted leader, right-aligned quantity. */
export function LeaderRow({
  glyph = GLYPH.tool, glyphColor, label, labelColor, notes, quiet, right, rightColor, t, target, targetColor, width
}: LeaderRowProps) {
  const noteList = notes ?? []
  const leftText = (glyph ? `${glyph} ` : '') + (label ? `${label} ` : '') + (target ?? '') + noteList.map(n => `  ${n.text}`).join('')
  const leftWidth = stringWidth(leftText)
  const rightWidth = right ? stringWidth(right) : 0
  const dots = right ? leaderRun(width, leftWidth, rightWidth) : ''
  const leftSpans = (
    <>
      {glyph ? <Span color={glyphColor ?? t.color.accent}>{`${glyph} `}</Span> : null}
      {label ? <Span color={labelColor ?? t.color.toolName}>{`${label} `}</Span> : null}
      {target ? <Span color={targetColor ?? t.ds.title}>{target}</Span> : null}
      {noteList.map((note, i) => <Span color={note.color ?? t.ds.meta} key={i}>{`  ${note.text}`}</Span>)}
    </>
  )
  if (right && leftWidth + rightWidth + 1 > width) {
    return (
      <Box flexDirection="row" flexShrink={0} gap={1} height={1} justifyContent="space-between" overflow="hidden" width="100%">
        <Box flexShrink={1} minWidth={0} overflow="hidden"><Text wrap="truncate-end">{leftSpans}</Text></Box>
        <Box flexShrink={0}><Text color={rightColor ?? t.ds.numeric}>{right}</Text></Box>
      </Box>
    )
  }
  return (
    <Box flexShrink={0} height={1} width="100%">
      <Text wrap="truncate-end">
        {leftSpans}
        {dots ? <Span color={quiet ? t.ds.leaderQuiet : t.ds.leader}>{dots}</Span> : null}
        {right ? <Span color={rightColor ?? t.ds.numeric}>{` ${right}`}</Span> : null}
      </Text>
    </Box>
  )
}
