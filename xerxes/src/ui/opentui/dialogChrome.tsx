// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useTerminalDimensions } from '@opentui/react'
import type { ReactNode } from 'react'
import type { Theme } from '../theme.js'
import { Box, Text } from './primitives.js'

export {
  DrawerTabBar, FullScreenCanvasShell, InlineDrawerShell, InlineSearchRow, KeyboardFooter, StyledMarkdownDoc,
  solidCanvasBg, truncateEnd, type DrawerTab, type KeyboardHint
} from './pickerChrome.js'

/** One borderless visual hierarchy for operational inline drawers; small terminals spend rows on content. */
export function DialogHeader({ t, title, subtitle, essential = false }: { t: Theme; title: ReactNode; subtitle?: ReactNode; essential?: boolean }) {
  const { height } = useTerminalDimensions()
  return (
    <Box flexDirection="column" flexShrink={0} {...(height >= 22 ? { marginBottom: height >= 28 ? 1 : 0 } : {})}>
      <Text bold color={t.ds.strong} wrap="truncate-end">{title}</Text>
      {subtitle && (height >= 22 || essential) ? <Text color={t.ds.meta} wrap="truncate-end">{subtitle}</Text> : null}
    </Box>
  )
}

export function DialogFooter({ t: _t, children }: { t: Theme; children: ReactNode }) {
  const { height } = useTerminalDimensions()
  return <Box flexDirection="column" flexShrink={0} marginTop={height >= 22 ? 1 : 0}>{children}</Box>
}

export function DialogEmpty({ t, title, description, action, onAction, essential = false, symbol }: {
  t: Theme; title: string; description: string; action?: string; onAction?: () => void; essential?: boolean; symbol?: string
}) {
  const { height, width } = useTerminalDimensions(), roomy = height >= 26 && width >= 70
  return (
    <Box alignItems="flex-start" flexDirection="column" flexGrow={1} gap={0} justifyContent="center" minHeight={0} overflow="hidden" paddingX={1}>
      {roomy && symbol ? <Text color={t.ds.meta}>{symbol}</Text> : null}
      <Text bold color={t.color.text} wrap="wrap">{title}</Text>
      {roomy || essential || !action ? <Text color={t.ds.meta} wrap={roomy ? 'wrap' : 'truncate-end'}>{description}</Text> : null}
      {action ? <Box onMouseDown={onAction}><Text bold color={t.color.accent} wrap="wrap">{`> ${action}`}</Text></Box> : null}
    </Box>
  )
}

export function DialogSection({ t, children }: { t: Theme; children: ReactNode }) {
  const { height } = useTerminalDimensions()
  return <Box flexShrink={0} marginTop={height >= 24 ? 1 : 0}><Text bold color={t.color.accent}>{children}</Text></Box>
}

export function SettingRow({ t, label, children, selected = false }: { t: Theme; label: string; children: ReactNode; selected?: boolean }) {
  const { width, height } = useTerminalDimensions(), prefix = selected ? '> ' : '  ', valColor = selected ? t.color.accent : t.color.text
  if (height < 26) return <Box flexShrink={0}><Text bold={selected} color={valColor} wrap="wrap">{prefix}{label}: {children}</Text></Box>
  const wide = width >= 85
  return (
    <Box flexDirection={wide ? 'row' : 'column'} flexShrink={0} paddingX={0}>
      <Box flexShrink={0} width={wide ? 27 : '100%'}><Text bold={selected} color={selected ? t.color.accent : t.ds.secondary} wrap="wrap">{prefix}{label}</Text></Box>
      <Box flexGrow={1} minWidth={0}><Text bold={selected} color={valColor} wrap="wrap">{children}</Text></Box>
    </Box>
  )
}
