// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
// Shared borderless inline drawer chrome for pickers and dialogs (Conversations,
// Model, Reasoning, Copy, Remote workspaces, …). Renders in-flow directly
// beneath the composer's bottom hairline on a transparent canvas — zero outer
// box borders, zero floating scrims, zero solid selection bars.
import { createTextAttributes } from '@opentui/core'
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import { NOCTURNE_DARK, NOCTURNE_LIGHT, type Theme } from '../theme.js'
import { ESC_CLOSE_HINT, fitHints } from '../lib/keyHints.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { TopIdentityBar } from './appChrome.js'
import { Box, Text } from './primitives.js'
import { getSyntaxStyle } from './syntax.js'

const BOLD = createTextAttributes({ bold: true })

/**
 * Resolve a guaranteed-opaque Nocturne screen background for full-screen
 * borderless canvas views — even when the host TUI appearance is
 * `'transparent'` — so underlying transcript rows never bleed through.
 */
export function solidCanvasBg(t: Theme): string {
  if (t.ds.screen && t.ds.screen !== 'transparent') return t.ds.screen
  const sample = t.color.overlayBg
  const match = /^#?([0-9a-f]{6})$/i.exec(sample.trim())
  if (match) {
    const val = Number.parseInt(match[1]!, 16)
    const luma = (0.2126 * ((val >> 16) & 0xff) + 0.7152 * ((val >> 8) & 0xff) + 0.0722 * (val & 0xff)) / 255
    if (luma >= 0.6) return NOCTURNE_LIGHT.screen
  }
  return NOCTURNE_DARK.screen
}

const clusters = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

/** A search cursor must stay next to the last typed character, even in a narrow drawer. */
export function searchTail(value: string, cells: number): string {
  if (cells <= 0) return ''
  if (stringWidth(value) <= cells) return value
  const parts = clusters.segment(value)
  let start = value.length
  let remaining = cells - 1
  while (start > 0 && remaining > 0) {
    const part = parts.containing(start - 1)
    if (!part) break
    remaining -= stringWidth(part.segment)
    if (remaining < 0) break
    start = part.index
  }
  return '…' + value.slice(start)
}

/**
 * Truncate single-line text cleanly at the end with `…` (avoiding OpenTUI's
 * built-in middle-ellipsis truncation on overflowing lines).
 */
export function truncateEnd(value: string, maxCols: number): string {
  const clean = value.replace(/\s+/g, ' ').trim()
  if (maxCols <= 0) return ''
  if (stringWidth(clean) <= maxCols) return clean
  if (maxCols === 1) return '…'
  let out = ''
  let cols = 0
  for (const { segment: ch } of clusters.segment(clean)) {
    const w = stringWidth(ch)
    if (cols + w > maxCols - 1) break
    out += ch
    cols += w
  }
  return `${out.trimEnd()}…`
}

export interface KeyboardHint {
  readonly key: string
  readonly label: string
}

export interface DrawerTab {
  readonly id: string
  readonly label: string
}

/**
 * `agy`-style tab bar with thin accent underline under the active tab:
 *   Active   Saved   (tab to cycle)
 *   ──────
 */
export function DrawerTabBar({
  activeId,
  hint = '(tab to cycle)',
  onSelect,
  padX = 1,
  t,
  tabs
}: {
  activeId: string
  hint?: string
  onSelect?: (id: string) => void
  padX?: number
  t: Theme
  tabs: readonly DrawerTab[]
}) {
  return (
    <box flexDirection="column" flexShrink={0} paddingLeft={padX} paddingRight={padX} width="100%">
      <box flexDirection="row" flexShrink={0} gap={3}>
        {tabs.map(tab => {
          const active = tab.id === activeId
          return (
            <box
              flexDirection="column"
              flexShrink={0}
              key={tab.id}
              onMouseDown={onSelect ? () => onSelect(tab.id) : undefined}
            >
              <text fg={active ? t.color.accent : t.ds.meta} flexShrink={0}>
                {active ? <b>{tab.label}</b> : tab.label}
              </text>
              <text fg={active ? t.color.accent : t.ds.separator} flexShrink={0}>
                {active ? '─'.repeat(Math.max(1, stringWidth(tab.label))) : ' '}
              </text>
            </box>
          )
        })}
        {hint ? (
          <box flexDirection="column" flexShrink={1} minWidth={0} overflow="hidden">
            <text fg={t.ds.meta} flexShrink={0} truncate width="100%" wrapMode="none">
              {hint}
            </text>
          </box>
        ) : null}
      </box>
    </box>
  )
}

/**
 * Placeholder-safe `agy`-style search row: renders dim placeholder text with
 * zero block cursor stomping on char 0 when empty, and bright/accent query text
 * with a clean bar cursor AFTER the text while typing.
 */
export function InlineSearchRow({
  hint,
  padX = 0,
  placeholder,
  prefix = 'Search: ',
  t,
  value,
  width
}: {
  hint?: string
  padX?: number
  placeholder: string
  prefix?: string
  t: Theme
  value: string
  width?: number
}) {
  const cells = width === undefined ? Infinity : Math.max(0, width - 2 * padX)
  const showHint = hint && cells >= stringWidth(placeholder) + stringWidth(hint) + 2
  const label = cells >= stringWidth(prefix) + 8 ? prefix : ''
  const visible = searchTail(value, cells - stringWidth(label) - 1)
  return (
    <box flexShrink={0} paddingLeft={padX} paddingRight={padX} width="100%">
      <text flexShrink={0} truncate width="100%" wrapMode="none">
        {value ? (
          <>
            {label ? <span fg={t.ds.meta}>{label}</span> : null}
            <span attributes={BOLD} fg={t.color.accent}>{`${visible}▎`}</span>
          </>
        ) : (
          <>
            <span fg={t.ds.meta}>{placeholder}</span>
            {showHint ? <span fg={t.ds.caption}>{`  ${hint}`}</span> : null}
          </>
        )}
      </text>
    </box>
  )
}

/**
 * `agy`-style keyboard footer:
 *   Keyboard: ↑/↓ Navigate  ←/→ Page  enter Select  esc Go back
 * Always pins the last hint (typically `esc Go back` / `esc Close`) so narrow
 * viewports drop optional middle bindings before ever clipping Esc.
 */
export function KeyboardFooter({
  hints,
  padX = 1,
  t,
  width
}: {
  hints: readonly KeyboardHint[]
  padX?: number
  t: Theme
  width: number
}) {
  if (!hints.length) {
    return null
  }

  const budget = Math.max(0, width - padX * 2)
  const pairWidth = (hint: KeyboardHint) => {
    if (hint.key && hint.label) return stringWidth(hint.key) + 1 + stringWidth(hint.label)
    return stringWidth(hint.key || hint.label)
  }

  const last = hints.at(-1)!
  const pinned = last.key && pairWidth(last) > budget ? { ...last, label: '' } : last
  const prefix = budget >= pairWidth(pinned) + 10 ? 'Keyboard: ' : ''
  const middle = hints.slice(0, -1)
  const chosen: KeyboardHint[] = []
  let used = stringWidth(prefix) + pairWidth(pinned)

  for (const hint of middle) {
    const cost = 2 + pairWidth(hint)
    if (used + cost <= budget) {
      chosen.push(hint)
      used += cost
    }
  }
  chosen.push(pinned)

  return (
    <box flexShrink={0} paddingLeft={padX} paddingRight={padX} width="100%">
      <text flexShrink={0} truncate width="100%" wrapMode="none">
        {prefix ? (
          <span attributes={BOLD} fg={t.ds.strong}>
            {prefix}
          </span>
        ) : null}
        {chosen.map((hint, index) => (
          <span key={`${hint.key}:${hint.label}:${index}`}>
            {index > 0 ? '  ' : ''}
            {hint.key ? (
              <span attributes={BOLD} fg={t.ds.strong}>
                {hint.key}
              </span>
            ) : null}
            {hint.key && hint.label ? ' ' : ''}
            {hint.label ? <span fg={t.ds.meta}>{hint.label}</span> : null}
          </span>
        ))}
      </text>
    </box>
  )
}

/**
 * Full-screen 100% × 100% solid opaque borderless canvas for rich 2-pane
 * inspector, settings, editor, and management views (Slot 2).
 */
export function FullScreenCanvasShell({
  children,
  footer,
  keyboardHints,
  subtitle,
  t,
  title,
  titleMeta
}: {
  children: ReactNode
  footer?: ReactNode
  keyboardHints?: readonly KeyboardHint[]
  subtitle?: ReactNode
  t: Theme
  title?: ReactNode
  titleMeta?: string
}) {
  const terminal = useTerminalDimensions()
  const uiState = useStore($uiState)
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(10, Math.floor(terminal.height))
  const padX = fullWidth >= 60 ? 2 : 1
  const innerWidth = Math.max(12, fullWidth - padX * 2)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))

  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      overflow="hidden"
      position="absolute"
      top={0}
      width="100%"
      zIndex={150}
    >
      {fullHeight >= 20 ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box
        flexDirection="column"
        flexGrow={1}
        minHeight={0}
        paddingBottom={fullHeight >= 26 ? 1 : 0}
        paddingLeft={padX}
        paddingRight={padX}
        paddingTop={fullHeight >= 26 ? 1 : 0}
        width="100%"
      >
        {title !== undefined ? (
          <Box flexDirection="column" flexShrink={0} marginBottom={fullHeight >= 26 ? 1 : 0} width="100%">
            <Box
              {...(fullHeight >= 22 ? { borderColor: t.ds.hairline, borderSides: ['bottom' as const] } : {})}
              flexDirection="row"
              flexShrink={0}
              justifyContent="space-between"
              width="100%"
            >
              <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                <Text bold color={t.ds.strong} wrap="truncate-end">{title}</Text>
              </Box>
              {titleMeta && fullWidth >= 70 ? (
                <Box flexShrink={0} paddingLeft={1}>
                  <Text color={t.ds.meta} wrap="truncate-end">{titleMeta}</Text>
                </Box>
              ) : null}
            </Box>
            {subtitle && fullHeight >= 22 ? (
              <Text color={t.ds.secondary} wrap="truncate-end">{subtitle}</Text>
            ) : null}
          </Box>
        ) : null}
        <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" width="100%">
          {children}
        </Box>
        {footer || keyboardHints ? (
          <Box
            {...(fullHeight >= 22 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
            flexDirection="column"
            flexShrink={0}
            marginTop={fullHeight >= 24 ? 1 : 0}
            width="100%"
          >
            {footer ?? (keyboardHints ? <KeyboardFooter hints={keyboardHints} padX={0} t={t} width={innerWidth} /> : null)}
          </Box>
        ) : null}
      </Box>
    </box>
  )
}

/**
 * Borderless transparent in-flow container for inline bottom drawers.
 */
export function InlineDrawerShell({
  children,
  maxHeight,
  paddingX = 1
}: {
  children: ReactNode
  maxHeight?: number
  paddingX?: number
  t?: Theme
}) {
  return (
    <box
      flexDirection="column"
      flexShrink={0}
      {...(maxHeight !== undefined ? { maxHeight } : {})}
      paddingLeft={paddingX}
      paddingRight={paddingX}
      width="100%"
    >
      {children}
    </box>
  )
}

export function ModalShell({
  children,
  escapeHint = ESC_CLOSE_HINT,
  footer,
  footerHints,
  headerRight,
  height,
  keyboardHints,
  panelHeight,
  t,
  tabs,
  title,
  titleDetail,
  width
}: {
  children: ReactNode
  escapeHint?: string
  footer?: ReactNode
  footerHints?: { pinned: string[]; optional: string[] }
  headerRight?: ReactNode
  height: number
  keyboardHints?: readonly KeyboardHint[]
  panelHeight: number
  panelWidth?: number
  t: Theme
  tabs?: ReactNode
  title: string
  titleDetail?: ReactNode
  width: number
}) {
  const maxHeight = Math.max(4, Math.min(height, panelHeight))
  const compact = height < 20 || maxHeight < 8
  const footerWidth = Math.max(12, width - 2)

  return (
    <box
      flexDirection="column"
      flexShrink={0}
      maxHeight={maxHeight}
      paddingBottom={0}
      paddingLeft={1}
      paddingRight={1}
      paddingTop={compact ? 0 : 1}
      width="100%"
    >
      {tabs ?? null}
      <box flexDirection="row" flexShrink={0} paddingLeft={1} paddingRight={1}>
        <box flexDirection="row" flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <text fg={t.ds.strong} flexShrink={0} truncate width="100%" wrapMode="none">
            <b>{title}</b>
            {titleDetail ? <span fg={t.ds.secondary}>{'  ›  '}{titleDetail}</span> : null}
          </text>
        </box>
        <box flexShrink={0}>
          {headerRight !== undefined ? headerRight : footerHints || keyboardHints ? null : (
            <text fg={t.ds.meta} flexShrink={0}>
              {escapeHint}
            </text>
          )}
        </box>
      </box>
      <box flexDirection="column" flexShrink={1} minHeight={0} overflow="hidden">
        {children}
      </box>
      {keyboardHints ? (
        <box flexShrink={0} marginTop={compact ? 0 : 1}>
          <KeyboardFooter hints={keyboardHints} t={t} width={footerWidth} />
        </box>
      ) : footer || footerHints ? (
        <box flexShrink={0} marginTop={compact ? 0 : 1} paddingLeft={1} paddingRight={1}>
          {footerHints ? (
            <text fg={t.ds.meta} truncate wrapMode="none">
              {fitHints(footerHints.pinned, footerHints.optional, Math.max(10, footerWidth - 2))}
            </text>
          ) : (
            footer
          )}
        </box>
      ) : null}
    </box>
  )
}

export function InfoRow({ children, color, pad = true }: { children: ReactNode; color: string; pad?: boolean }) {
  return (
    <box flexShrink={0} paddingLeft={pad ? 1 : 0} paddingRight={pad ? 1 : 0}>
      <text fg={color} flexShrink={0} truncate width="100%" wrapMode="none">
        {children}
      </text>
    </box>
  )
}

const DOC_TABLE_OPTIONS = {
  borderStyle: 'rounded' as const,
  borders: true,
  cellPaddingX: 1,
  cellPaddingY: 0,
  columnFitter: 'balanced' as const,
  outerBorder: true,
  widthMode: 'content' as const,
  wrapMode: 'word' as const
}

function formatMarkdownDocContent(content: string): string {
  let fence: { char: '`' | '~'; len: number } | null = null
  return content
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map(line => {
      const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/)
      if (fenceMatch) {
        const marker = fenceMatch[1]!
        if (!fence) {
          fence = { char: marker[0] as '`' | '~', len: marker.length }
        } else if (marker[0] === fence.char && marker.length >= fence.len) {
          fence = null
        }
        return line
      }
      if (fence) return line
      if (/^\s*(?:[-*_]\s*){3,}$/.test(line)) return line
      return line.replace(/^(\s*)[-*+]\s+(?!\[[ xX]\])/, '$1• ')
    })
    .join('\n')
}

/**
 * Native OpenTUI Markdown renderer for inspector/viewer canvases
 * (F6 Agents RESULT, Session/Goal Artifacts, Capabilities skill docs,
 * Immortals Board post viewer). Renders real box-drawn Markdown tables,
 * syntax-highlighted fenced code blocks, headings, inline code, links,
 * emphasis, blockquotes, and crisp round `•` bullets.
 */
export function StyledMarkdownDoc({
  content,
  marginTop = 1,
  t
}: {
  content: string
  marginTop?: number
  t: Theme
}) {
  if (!content || !content.trim()) return null
  const displayContent = formatMarkdownDocContent(content)
  return (
    <Box flexDirection="column" flexShrink={0} marginTop={marginTop} width="100%">
      <markdown
        conceal
        content={displayContent}
        flexShrink={0}
        selectable
        syntaxStyle={getSyntaxStyle(t)}
        tableOptions={{ ...DOC_TABLE_OPTIONS, borderColor: t.ds.divider }}
        width="100%"
      />
    </Box>
  )
}
