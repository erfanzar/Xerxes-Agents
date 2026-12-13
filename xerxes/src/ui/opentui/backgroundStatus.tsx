// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { patchOverlayState } from '../app/overlayStore.js'
import type { Theme } from '../theme.js'
import { Box, Span, Text } from './primitives.js'
import { recentOutcomes, useActivity } from './useActivity.js'

export function BackgroundStatus({ sessionId, t, leadingSeparator = true, gapBefore = 0 }: { sessionId: string | null; t: Theme; leadingSeparator?: boolean; gapBefore?: number }) {
  const { rows, error, now } = useActivity(sessionId)
  const count = (kind: string, ...states: string[]) => rows.filter(r => r.kind === kind && states.includes(r.state)).length
  const [shells, watchers, running, scheduled] = [count('shell', 'running'), count('watcher', 'watching'), count('schedule', 'running', 'cancelling'), count('schedule', 'scheduled')]
  const recent = recentOutcomes(rows, now)
  const failed = recent.filter(r => ['failed', 'interrupted'].includes(r.kind === 'schedule' ? r.lastState ?? '' : r.state)).length
  const finished = recent.length - failed
  const labels = [shells ? `${shells} shell${shells === 1 ? '' : 's'} running` : '', watchers ? `${watchers} watcher${watchers === 1 ? '' : 's'} active` : '', running ? `${running} scheduled run${running === 1 ? '' : 's'} active` : '', scheduled ? `${scheduled} scheduled` : ''].filter(Boolean)
  const segments = [...(error ? [{ text: 'background status unavailable', color: t.color.muted }] : []), ...(failed ? [{ text: `! ${failed} failed`, color: t.color.warn }] : []), ...labels.map(text => ({ text, color: t.color.brandGold })), ...(finished ? [{ text: `✓ ${finished} finished`, color: t.color.ok }] : [])]
  if (!segments.length) return null
  return <Box height={1} minWidth={0} flexShrink={1} marginLeft={gapBefore} onClick={() => patchOverlayState({ activity: true })}><Text wrap="truncate-end">{leadingSeparator ? ' · ' : ''}{segments.map(({ text, color }, i) => <Span key={text} color={color}>{text}{i < segments.length - 1 ? ' · ' : ''}</Span>)}</Text></Box>
}
