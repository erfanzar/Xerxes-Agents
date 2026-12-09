// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Compact workspace and session chrome above the transcript.
// Model, mode, and permission metadata stay with the composer.
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { $swarmStore, getSwarmSliceForSession } from '../app/swarmStore.js'
import { $uiReviewCount, $uiSessionId } from '../app/uiStore.js'
import type { SessionTab } from '../app/interfaces.js'
import { DERAFSH_KAVIANI_GLYPH } from '../banner.js'
import { shortCwd } from '../domain/paths.js'
import type { LiveSessionStatus } from '../gatewayTypes.js'
import { GLYPH } from '../domain/nocturne.js'
import { openOverlayIfUnblocked } from '../app/overlayStore.js'
import { ctxBarColor, ctxMeterBar } from '../domain/statusFormat.js'
import { summarizeSwarmCounts } from '../lib/swarmFormat.js'
import { fmtK } from '../lib/text.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { branchLabel, type RepoPulse } from '../lib/repoPulse.js'
import type { Theme } from '../theme.js'

import { Box, Span, Text } from './primitives.js'
import { SessionFollowups } from './sessionFollowups.js'

const TAB_STATUS_GLYPH: Record<LiveSessionStatus, string> = {
  // ○ reads as "nothing pending" — the ring is the v2 idle shape. The other
  // states keep their informative glyphs.
  idle: '○',
  starting: '…',
  waiting: '?',
  working: '◆'
}

const truncate = (value: string, max: number) =>
  value.length > max ? `${value.slice(0, Math.max(1, max - 1))}…` : value

/**
 * Longest tab label, and the basis of the strip's fit budget. One constant so
 * the two cannot drift: they used to disagree (12 vs 18), which made the strip
 * claim to fit and then clip silently.
 */
const TAB_LABEL_MAX = 14

export const displayModeLabel = (mode?: string): string => {
  const value = (mode || 'code').trim()

  return value ? value[0]!.toUpperCase() + value.slice(1) : 'Code'
}

/**
 * The session header — "where am I", answered in one row.
 *
 * Left names the thing and its handle; right names its state and how much of
 * the context window it has spent. The context read-out lives here rather
 * than beside the composer because it answers "what is happening", and the
 * composer row answers "what will ⏎ do" — two different questions that were
 * previously sharing one line and colliding on narrow terminals.
 */
export function SessionHeader({
  alertsOnly = false,
  busy,
  compactChrome = false,
  disconnected,
  contextMax,
  contextUsed,
  goal,
  goalPhase,
  mode,
  sessionId,
  sessionTitle,
  t
}: {
  /** Render only active alerts/banners (zero rows when quiet). */
  alertsOnly?: boolean
  /** Whether a turn is in flight; drives the state dot and its verb. */
  busy?: boolean
  /** Collapse the redundant primary row on short terminals (<= 28 rows). */
  compactChrome?: boolean
  disconnected?: boolean
  contextMax?: number
  contextUsed?: number
  /** Current goal objective, when one is set. */
  goal?: string
  /** Goal phase: active, paused, blocked, complete. */
  goalPhase?: string
  mode?: string
  sessionId?: null | string
  sessionTitle?: null | string
  t: Theme
}) {
  const { height, width } = useTerminalDimensions()
  const reviewCount = useStore($uiReviewCount)
  const uiSid = useStore($uiSessionId)
  const swarmStore = useStore($swarmStore)
  const title = sessionTitle?.trim()
  const id = sessionId?.trim()
  const swarmStatus = getSwarmSliceForSession(swarmStore, id || uiSid).status
  const swarmCounts = swarmStatus?.active ? summarizeSwarmCounts(swarmStatus) : null
  // A short handle, not the whole id: enough to tell two chats apart at a
  // glance, small enough that it never competes with the title.
  const shortId = id ? id.slice(-4) : ''
  const max = contextMax ?? 0
  const used = contextUsed ?? 0
  const pressure = max > 0 ? Math.min(100, (used / max) * 100) : undefined
  const showPrimaryRow = !compactChrome && !alertsOnly
  // Progressive shedding on narrow tall panes so the right-hand telemetry
  // cluster never crushes the session title down to a few glyphs.
  const showShortId = Boolean(shortId) && width >= 64
  const showCtxBar = width >= 58
  const showStateWord = width >= 48
  const showCtxMax = width >= 52

  if (alertsOnly) {
    const hasStaticAlerts = reviewCount > 0 || Boolean(goal)
    return (
      <>
        {hasStaticAlerts ? (
          <Box
            flexDirection="column"
            flexShrink={0}
            marginTop={height >= 24 ? 1 : 0}
            overflow="hidden"
            paddingX={1}
            paddingY={0}
            width="100%"
          >
            {reviewCount > 0 ? (
              <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ learning: true })}>
                <Text wrap="truncate-end">
                  <Span color={t.color.warn}>{`${GLYPH.state} ${reviewCount} to review`}</Span>
                  <Span color={t.ds.separator}>{' · '}</Span>
                  <Span color={t.ds.meta}>{'/xerxes'}</Span>
                </Text>
              </Box>
            ) : null}
            {goal ? (
              <Box flexDirection="row" flexShrink={0} overflow="hidden" width="100%">
                <Box onClick={() => openOverlayIfUnblocked({ goal: true })}>
                  <Text wrap="truncate-end">
                    <Span color={t.ds.caption}>{'goal '}</Span>
                    <Span color={t.ds.meta}>{goal}</Span>
                    {goalPhase && goalPhase !== 'active' ? (
                      <Span color={t.color.muted}>{` (${goalPhase})`}</Span>
                    ) : null}
                  </Text>
                </Box>
              </Box>
            ) : null}
          </Box>
        ) : null}
        <SessionFollowups t={t} sessionId={sessionId} />
      </>
    )
  }

  return (
    <Box
      flexDirection="column"
      flexShrink={0}
      overflow="hidden"
      paddingX={2}
      paddingY={0}
      borderSides={showPrimaryRow && height >= 30 ? ['bottom'] : undefined}
      borderColor={t.ds.hairline}
      width="100%"
    >
      {showPrimaryRow ? (
        <Box flexDirection="row" flexShrink={0} gap={2} justifyContent="space-between" overflow="hidden" width="100%">
          <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={t.color.brandGold}>{`${GLYPH.brand} `}</Span>
              {/* The mode is stated once — in the composer's chip. Repeating it
                  here made the header read like a second status bar. An untitled
                  session still falls back to it as a name. */}
              <Span color={t.ds.title}>{title || displayModeLabel(mode)}</Span>
              {showShortId ? (
                <>
                  <Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span>
                  <Span color={t.ds.meta}>{`session ${shortId}`}</Span>
                </>
              ) : null}
            </Text>
          </Box>
          <Box flexDirection="row" flexShrink={0} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={disconnected ? t.color.warn : busy ? t.ds.working : t.ds.done}>
                {showStateWord ? `${GLYPH.state} ` : GLYPH.state}
              </Span>
              {showStateWord ? (
                <Span color={t.ds.meta}>{disconnected ? 'disconnected' : busy ? 'working' : 'idle'}</Span>
              ) : null}
              <Span color={t.ds.rule}>{` ${GLYPH.sectionBreak} `}</Span>
              {max > 0 ? (
                <>
                  {/* One answer to "how much context is left", in one place: the
                      bar for the glance, the numbers for the decision. It used
                      to be rendered beside the composer as well, on the row that
                      answers what ⏎ will do — two places, two truncation rules,
                      and a collision at 80 columns. */}
                  {showCtxBar ? <Span color={ctxBarColor(pressure, t)}>{`${ctxMeterBar(pressure)} `}</Span> : null}
                  <Span color={ctxBarColor(pressure, t)}>{fmtK(used)}</Span>
                  {showCtxMax ? <Span color={t.ds.meta}>{` / ${fmtK(max)} ctx`}</Span> : null}
                </>
              ) : (
                <Span color={t.ds.meta}>{showCtxMax ? 'ctx unknown' : 'ctx ?'}</Span>
              )}
            </Text>
          </Box>
        </Box>
      ) : null}
      {reviewCount > 0 ? <Box flexShrink={0} onClick={() => {
        openOverlayIfUnblocked({ learning: true })
      }}>
        <Text color={t.color.warn} wrap="truncate-end">{`${reviewCount} to review · /xerxes`}</Text>
      </Box> : null}
      {swarmStatus?.active && swarmCounts ? (
        <Box
          flexShrink={0}
          onClick={() => {
            openOverlayIfUnblocked({ swarm: true })
          }}
        >
          <Text color={t.color.accent} wrap="truncate-end">
            {`✦ Immortals${swarmStatus.title.trim() ? ` · ${truncate(swarmStatus.title.trim(), 24)}` : ''} · ${swarmCounts.working} working · ${swarmCounts.waiting} waiting · #${swarmStatus.head} · /immortals`}
          </Text>
        </Box>
      ) : null}
      <SessionFollowups t={t} sessionId={sessionId} />
      {goal ? (
        <Box flexDirection="row" flexShrink={0} marginTop={compactChrome ? 0 : 1} overflow="hidden" width="100%">
          <Box onClick={() => openOverlayIfUnblocked({ goal: true })}>
            <Text wrap="truncate-end">
              <Span color={t.ds.caption}>{'goal '}</Span>
              <Span color={t.ds.meta}>{goal}</Span>
              {goalPhase && goalPhase !== 'active' ? (
                <Span color={t.color.muted}>{` (${goalPhase})`}</Span>
              ) : null}
            </Text>
          </Box>
        </Box>
      ) : null}
    </Box>
  )
}

/**
 * Cumulative session telemetry, one quiet line under the header — the same
 * counters the desktop stats bar shows (turns, steps, LLM/tool time, TTFT,
 * throughput, cache, tokens). Hidden for a fresh session: a bar of zeros is
 * noise, and the caller passes '' then.
 */
export function SessionTelemetryRow({ line, t }: { line: string; t: Theme }) {
  if (!line) return null

  return (
    <Box
      flexDirection="row"
      flexShrink={0}
      justifyContent="flex-end"
      overflow="hidden"
      paddingX={2}
      width="100%"
    >
      <Text color={t.ds.meta} wrap="truncate-end">
        {line}
      </Text>
    </Box>
  )
}

const NEW_TAB_LABEL = ' +'
// Mockup 04's gesture, advertised where the tabs live: Left walks one tab
// left, and Left from the leftmost tab backgrounds the session into the
// agent view. Right stays the picker's re-enter key, so it is not promised
// here.
const HINTS_LABEL = '← switch · ←← agent view'

/**
 * Row of live-session tabs on mockup 02's darker band. Hidden for a single
 * session — one tab is just the header restated. When the strip cannot fit
 * the terminal it collapses to a `‹ n/total ›` position indicator instead of
 * truncated titles.
 */
export function SessionTabStrip({
  activeId,
  onNewTab,
  onSelect,
  tabs,
  t,
  width
}: {
  activeId: null | string
  /** Click target for the faint "+" affordance; absent renders it inert. */
  onNewTab?: () => void
  /** Click target for switching to a tab; absent renders tabs inert. */
  onSelect?: (id: string) => void
  tabs: SessionTab[]
  t: Theme
  width: number
}) {
  if (tabs.length < 2) {
    return null
  }

  const activeIndex = tabs.findIndex(tab => tab.id === activeId)
  // Each tab costs `space + glyph + space + label + space` plus `gap={1}`,
  // derived from the label cap so the strip never claims to fit and then clips.
  const perTab = TAB_LABEL_MAX + 6
  const baseCost = tabs.length * perTab + 4
  // Mockup 02: a faint "+" affordance closes the strip and, when the width
  // allows it, a faint right-aligned key hint. Both are disposable — the "+"
  // spends its budget first, and the hints drop before any tab label does.
  const NEW_TAB_CELL = 2
  const fits = baseCost + NEW_TAB_CELL <= width
  const showHints = fits && baseCost + NEW_TAB_CELL + 1 + HINTS_LABEL.length <= width

  if (!fits) {
    const current = activeIndex >= 0 ? activeIndex + 1 : 1
    return (
      <Box
        borderColor={t.ds.hairline}
        borderSides={['bottom']}
        flexDirection="row"
        flexShrink={0}
        paddingX={2}
        width="100%"
      >
        <Text color={t.color.muted}>{`‹ ${current}/${tabs.length} ›`}</Text>
      </Box>
    )
  }

  return (
    <Box
      flexDirection="row"
      flexShrink={0}
      gap={1}
      height={2}
      overflow="hidden"
      paddingX={2}
      width="100%"
    >
      {tabs.map((tab, index) => {
        const active = tab.id === activeId
        // An unnamed session shows its position instead. A tab needs a stable
        // handle more than it needs a name, and a row of identical
        // placeholders is no handle at all.
        const label = tab.title.trim() ? truncate(tab.title, TAB_LABEL_MAX) : String(index + 1)

        if (active) {
          const content = `● ${label}`
          const cellWidth = stringWidth(content) + 2

          return (
            <Box
              flexDirection="column"
              flexShrink={0}
              key={tab.id}
              onClick={onSelect ? () => onSelect(tab.id) : undefined}
              width={cellWidth}
            >
              <Text wrap="truncate-end">
                <Span bold color={t.color.accent}>{` ${content} `}</Span>
              </Text>
              <Text color={t.color.accent}>{'─'.repeat(cellWidth)}</Text>
            </Box>
          )
        }

        const glyph = TAB_STATUS_GLYPH[tab.status] ?? '·'
        const content = `${glyph} ${label}`
        const cellWidth = stringWidth(content) + 2

        return (
          <Box
            flexDirection="column"
            flexShrink={0}
            key={tab.id}
            onClick={onSelect ? () => onSelect(tab.id) : undefined}
            width={cellWidth}
          >
            <Text wrap="truncate-end">
              <Span color={t.color.muted}>{` ${content} `}</Span>
            </Text>
            {/* Keeps every tab column two rows tall, so the strip reads as
                one band instead of labels floating over loose rows. */}
            <Text>{' '.repeat(cellWidth)}</Text>
          </Box>
        )
      })}
      <Box flexDirection="column" flexShrink={0} onClick={onNewTab}>
        <Text color={t.ds.caption}>{NEW_TAB_LABEL}</Text>
        <Text>{' '}</Text>
      </Box>
      {showHints ? (
        <Box flexGrow={1} flexShrink={1} justifyContent="flex-end" minWidth={0} overflow="hidden">
          <Text color={t.ds.caption} wrap="truncate-end">
            {HINTS_LABEL}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

/**
 * The statusbar — identical on every screen, which is what makes it readable
 * as a fixed place rather than as more content.
 *
 * Left answers "which machine am I on": workspace, branch, and whether the
 * tree owes you anything. Right answers "what can I do": the view keys and
 * the version. `│` separates the two regions and is quieter than the `·`
 * that separates facts inside one region — it divides regions of the same
 * bar, not facts.
 */
/**
 * A configured model id as the header/status bar shows it: strips provider
 * slash prefixes (`claude-code/claude-code/opus` → `opus`) while preserving
 * explicit ACP runtime labels (`Claude Code: claude-code/opus` → `Claude Code: opus`).
 */
export function configuredModelLabel(model: string): string {
  const trimmed = model.trim()
  if (!trimmed) {
    return ''
  }
  const colonIdx = trimmed.indexOf(': ')
  if (colonIdx > 0) {
    const runtime = trimmed.slice(0, colonIdx).trim()
    const rawRest = trimmed.slice(colonIdx + 2).trim()
    const shortRest = rawRest.slice(rawRest.lastIndexOf('/') + 1).trim() || rawRest
    if (!shortRest || shortRest.toLowerCase() === runtime.toLowerCase()) {
      return runtime
    }
    return `${runtime}: ${shortRest}`
  }
  return trimmed.slice(trimmed.lastIndexOf('/') + 1) || trimmed
}

/**
 * Shorten long workspace paths (`~/Documents/Projects/Xerxes-Agents` → `~/…/Xerxes-Agents`)
 * so narrow 80-column terminals keep both the repo name and active model readable.
 */
export function shortenWorkspacePath(label: string, maxLength: number): string {
  const trimmed = label.trim()
  if (!trimmed || trimmed.length <= maxLength) {
    return trimmed
  }

  // Preserve any inline branch suffix like `~/Projects/app (main)`
  const suffixMatch = /(\s+\([^)]+\))$/.exec(trimmed)
  const suffix = suffixMatch ? suffixMatch[1]! : ''
  const pathPart = suffix ? trimmed.slice(0, -suffix.length) : trimmed
  const budget = Math.max(8, maxLength - suffix.length)

  if (pathPart.length <= budget) {
    return `${pathPart}${suffix}`
  }

  const normalized = pathPart.replace(/\\/g, '/')
  const homePrefixed = normalized.startsWith('~/')
  const rootPrefixed = normalized.startsWith('/')
  const segments = normalized.split('/').filter(Boolean)

  if (segments.length >= 2) {
    const lead = homePrefixed ? '~/' : rootPrefixed ? '/' : ''
    const last = segments[segments.length - 1]!
    const shortOne = `${lead}…/${last}`
    if (shortOne.length <= budget) {
      return `${shortOne}${suffix}`
    }
    if (last.length <= budget) {
      return `${last}${suffix}`
    }
  }

  return truncate(trimmed, maxLength)
}

export interface WorkspaceFooterPlan {
  /** Show the clickable `F6 agents … F10 goals` labels. */
  panelLabels: boolean
  /** Compact hint text (`F6–F10`, or the caller's short label), or ''. */
  hints: string
  showModel: boolean
  showBranch: boolean
  showTree: boolean
}

const FULL_PANEL_LABELS_WIDTH = stringWidth('F6 agents  F7 changes  F8 terminal  F9 tools  F10 goals')

/**
 * Decide what the workspace row can afford, dropping in priority order:
 * full F-key labels → compact hints → dirty count → model → branch. The brand
 * and cwd are the row's reason to exist, so they are the LAST to be cut. The
 * row used to keep `F6–F10 │ model` at full size (flexShrink 0) and squeeze
 * the brand and cwd to `✦ ...` at 40 columns.
 */
export function planWorkspaceFooter(input: {
  width: number
  left: { brandAndCwd: number; branch: number; tree: number }
  canShowPanelLabels: boolean
  rightLabel?: string
  model: number
  /** The model segment is a warning (no model configured): never dropped. */
  modelPinned?: boolean
}): WorkspaceFooterPlan {
  // paddingX={2} on both sides, gap={2} between halves (only when the right
  // half renders), gap={1} inside right.
  const compact = input.rightLabel
    ? (input.width < 88 && input.rightLabel.length > 18 ? 'F6–F10' : input.rightLabel)
    : ''
  const plan: WorkspaceFooterPlan = {
    panelLabels: input.canShowPanelLabels,
    hints: input.canShowPanelLabels ? '' : compact,
    showModel: input.model > 0,
    showBranch: input.left.branch > 0,
    showTree: input.left.tree > 0
  }
  const used = () => {
    const left = input.left.brandAndCwd + (plan.showBranch ? input.left.branch : 0) + (plan.showTree ? input.left.tree : 0)
    const hintWidth = plan.panelLabels ? FULL_PANEL_LABELS_WIDTH : stringWidth(plan.hints)
    const right = hintWidth + (plan.showModel ? input.model + (hintWidth ? 1 : 0) : 0)
    return left + right + (right > 0 && left > 0 ? 2 : 0)
  }
  const budget = input.width - 4
  if (used() > budget && plan.panelLabels) { plan.panelLabels = false; plan.hints = compact.length > 18 ? 'F6–F10' : compact }
  if (used() > budget && plan.hints && plan.hints !== 'F6–F10') plan.hints = 'F6–F10'
  if (used() > budget && plan.hints) plan.hints = ''
  if (used() > budget && plan.showTree) plan.showTree = false
  if (used() > budget && plan.showModel && !input.modelPinned) plan.showModel = false
  if (used() > budget && plan.showBranch) plan.showBranch = false
  return plan
}

/**
 * Ultra-quiet single top identity line: `✦ Xerxes ~/Documents/Projects/Xerxes-Agents`.
 * Zero borders, zero right-hand noise — matches the clean open-canvas target feel.
 */
export function TopIdentityBar({
  cwdLabel,
  t
}: {
  cwdLabel: string
  t: Theme
}) {
  const { width } = useTerminalDimensions()
  const remoteLabel = process.env.XERXES_REMOTE_LABEL
  const prefixCost = stringWidth(`${DERAFSH_KAVIANI_GLYPH} Xerxes `) + (remoteLabel ? stringWidth(`SSH ${remoteLabel} · `) : 0) + 2
  const pathBudget = Math.max(10, width - prefixCost)
  const homeCollapsed = cwdLabel ? shortCwd(cwdLabel, 512) : ''
  const displayCwd = homeCollapsed ? shortenWorkspacePath(homeCollapsed, pathBudget) : ''

  return (
    <Box flexDirection="row" flexShrink={0} overflow="hidden" paddingX={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold color={t.color.accent}>{`${DERAFSH_KAVIANI_GLYPH} `}</Span>
        <Span bold color={t.ds.title}>Xerxes</Span>
        {remoteLabel ? <Span color={t.color.accent}>{` · SSH ${remoteLabel}`}</Span> : null}
        {displayCwd ? <Span color={t.ds.meta}>{` ${displayCwd}`}</Span> : null}
      </Text>
    </Box>
  )
}

export interface ComposerModeDisplay {
  label: string
  tone: 'accent' | 'secondary' | 'warn'
}

/** Quiet single-word mode tag for the right side of the bottom bar (`auto`, `plan`, `code`, `bypass`). */
export function composerModeDisplay(mode?: string, permissionMode?: string): ComposerModeDisplay {
  const m = (mode || 'code').trim().toLowerCase()
  const p = (permissionMode || '').trim().toLowerCase()
  if (m === 'plan' || p === 'plan') {
    return { label: 'plan', tone: 'accent' }
  }
  if (m !== 'code') {
    return { label: m, tone: 'accent' }
  }
  if (p === 'accept-all' || p === 'yolo') {
    return { label: 'bypass', tone: 'warn' }
  }
  if (p === 'auto') {
    return { label: 'auto', tone: 'warn' }
  }
  return { label: 'code', tone: 'accent' }
}

export interface ComposerStatusPlan {
  leftText: string
  showMode: boolean
  showModel: boolean
  showReasoning: boolean
  showSubagents: boolean
  showTasks: boolean
  showCtx: boolean
}

/**
 * Plan the single whisper-quiet bottom status row:
 * - Left: `esc to cancel` (or queued variant) when busy, clean/empty when idle.
 * - Right: `<mode> · <model> · <reasoning> · <N subagent(s)> · <N task(s) · /activity> · <pct% ctx>`,
 *   shedding gracefully on narrow widths so nothing clips mid-word or leaves a
 *   dangling `·`.
 */
export function planComposerStatusBar(input: {
  width: number
  mode: ComposerModeDisplay
  model: string
  reasoning: string
  subagentLabel: string
  taskLabel?: string
  ctxLabel: string
  busy: boolean
  busyLeftFull: string
  busyLeftShort: string
}): ComposerStatusPlan {
  const budget = Math.max(10, Math.floor(input.width))
  let leftText = input.busy ? input.busyLeftFull : ''
  let showMode = Boolean(input.mode.label)
  let showModel = Boolean(input.model)
  let showReasoning = Boolean(input.reasoning)
  let showSubagents = Boolean(input.subagentLabel)
  let showTasks = Boolean(input.taskLabel)
  let showCtx = Boolean(input.ctxLabel)

  const measure = () => {
    const rightParts = [
      showMode ? input.mode.label : '',
      showModel ? input.model : '',
      showReasoning ? input.reasoning : '',
      showSubagents ? input.subagentLabel : '',
      showTasks ? (input.taskLabel ?? '') : '',
      showCtx ? input.ctxLabel : ''
    ].filter(Boolean)
    const leftWidth = stringWidth(leftText)
    const rightWidth = rightParts.length ? stringWidth(rightParts.join(' · ')) : 0
    return leftWidth + (leftWidth > 0 && rightWidth > 0 ? 2 : 0) + rightWidth
  }

  if (measure() > budget && showCtx) showCtx = false
  if (measure() > budget && showSubagents) showSubagents = false
  if (measure() > budget && showTasks) showTasks = false
  if (measure() > budget && showReasoning) showReasoning = false
  if (input.busy) {
    if (measure() > budget && leftText !== input.busyLeftShort) leftText = input.busyLeftShort
    if (measure() > budget && showMode) showMode = false
    if (measure() > budget && showModel) showModel = false
  } else {
    if (measure() > budget && showMode) showMode = false
  }

  return {
    leftText,
    showMode,
    showModel,
    showReasoning,
    showSubagents,
    showTasks,
    showCtx
  }
}

export function WorkspaceFooter({
  onPanel,
  cwdLabel,
  providerModel,
  pulse,
  rightLabel,
  statusTone,
  t
}: {
  cwdLabel: string
  onPanel?: (panel: 'agents' | 'diff' | 'terminals' | 'tools' | 'goal') => void
  /** Provider health input; undefined hides the segment (info not loaded yet). */
  providerModel?: string
  /** Working-tree state. Omitted before the first `git` answer lands. */
  pulse?: RepoPulse
  rightLabel?: string
  /** Compact status indicator shown when SessionHeader collapses on short screens. */
  statusTone?: 'busy' | 'disconnected' | 'idle'
  t: Theme
}) {
  const { width } = useTerminalDimensions()
  const showProvider = providerModel !== undefined
  const modelConfigured = Boolean(providerModel?.trim())
  const rawBranch = pulse ? branchLabel(pulse) : ''
  const branch = rawBranch && width <= 88 ? truncate(rawBranch, 10) : rawBranch
  // Working-tree changes are neutral information; amber is reserved for prompts.
  const tree = pulse?.dirty ? (width <= 84 ? `● ${pulse.dirty}` : `● ${pulse.dirty} dirty`) : branch ? (width <= 84 ? '✓' : '✓ clean') : ''
  const treeColor = t.ds.secondary
  const pathMax = width <= 84 ? 22 : width < 110 ? 32 : 56
  const displayCwd = cwdLabel ? shortenWorkspacePath(cwdLabel, pathMax) : ''
  const statusColor =
    statusTone === 'disconnected' ? t.color.warn : statusTone === 'busy' ? t.ds.working : t.ds.done
  const remoteLabel = process.env.XERXES_REMOTE_LABEL
  // Below 56 columns the warning drops its words but keeps the recovery command.
  const noModelText = width < 56 ? `${GLYPH.state} /provider` : `${GLYPH.state} no model · /provider`
  const modelText = !showProvider ? '' : modelConfigured ? `${GLYPH.sectionBreak} ${configuredModelLabel(providerModel ?? '')}` : `${GLYPH.sectionBreak} ${noModelText}`
  const plan = planWorkspaceFooter({
    width,
    left: {
      // Measure exactly what renders: the status glyph only appears with a statusTone.
      brandAndCwd: displayCwd ? stringWidth(`${GLYPH.brand} XERXES ${statusTone ? `${GLYPH.state} ` : ''}${remoteLabel ? `SSH ${remoteLabel} · ` : ''}${displayCwd}`) : 0,
      branch: displayCwd && branch ? stringWidth(` ${GLYPH.sectionBreak} ${branch}`) : 0,
      tree: displayCwd && tree ? stringWidth(` ${tree}`) : 0
    },
    canShowPanelLabels: Boolean(onPanel) && width >= 120,
    model: stringWidth(modelText),
    modelPinned: showProvider && !modelConfigured,
    ...(rightLabel === undefined ? {} : { rightLabel })
  })
  const compactHints = plan.hints
  // An unconfigured model is a warning, not decoration: the planner pins it.
  const renderModel = showProvider && plan.showModel

  if (!cwdLabel && !rightLabel && !showProvider) {
    return null
  }

  return (
    <Box
      flexDirection="row"
      flexShrink={0}
      // Same gutter rule as the status row: `space-between` alone let the cwd
      // butt straight into the hotkey hints ("sandbox (main)F6 agents"), and
      // an un-truncated right label wrapped onto a second row.
      gap={2}
      justifyContent="space-between"
      overflow="hidden"
      paddingX={2}
      width="100%"
    >
      {/* Left segment carries flexShrink={1} and smart path shortening so at
          80 columns the workspace stays recognizable without starving the
          active model name and key hints on the right. */}
      <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
        {displayCwd ? (
          <Text color={t.ds.secondary} wrap="truncate-end">
            <Span bold color={t.color.brandGold}>{`${GLYPH.brand} XERXES `}</Span>
            {statusTone ? <Span color={statusColor}>{`${GLYPH.state} `}</Span> : null}
            {remoteLabel ? <Span color={t.color.accent}>{`SSH ${remoteLabel} · `}</Span> : null}
            {displayCwd}
            {branch && plan.showBranch ? (
              <>
                <Span color={t.ds.rule}>{` ${GLYPH.sectionBreak} `}</Span>
                <Span color={t.ds.caption}>{branch}</Span>
              </>
            ) : null}
            {tree && plan.showTree ? <Span color={treeColor}>{` ${tree}`}</Span> : null}
          </Text>
        ) : null}
      </Box>
      {compactHints || plan.panelLabels || renderModel ? (
        <Box flexDirection="row" flexShrink={0} gap={1} justifyContent="flex-end" minWidth={0} overflow="hidden">
          {onPanel && plan.panelLabels ? (
            <Box gap={2} flexShrink={0}>
              {([['agents', 'F6 agents'], ['diff', 'F7 changes'], ['terminals', 'F8 terminal'], ['tools', 'F9 tools'], ['goal', 'F10 goals']] as const).map(([panel, label]) => (
                <Box key={panel} onClick={() => onPanel(panel)}><Text color={t.ds.caption}>{label}</Text></Box>
              ))}
            </Box>
          ) : compactHints ? (
            <Box flexShrink={1} minWidth={0} overflow="hidden">
              <Text color={t.ds.caption} wrap="truncate-end">{compactHints}</Text>
            </Box>
          ) : null}
          {renderModel ? (
            <Box flexShrink={0} maxWidth={width < 56 && modelConfigured ? Math.max(12, Math.floor(width / 2)) : undefined} overflow="hidden">
              {modelConfigured ? (
                // The configured model by name. Configuration only: not evidence
                // of credentials or connectivity. "model selected" said nothing
                // and clipped to "mod...ected" at common widths.
                <Text wrap="truncate-end">
                  <Span color={t.ds.rule}>{`${GLYPH.sectionBreak} `}</Span>
                  <Span color={t.ds.caption}>{configuredModelLabel(providerModel ?? '')}</Span>
                </Text>
              ) : (
                <Text wrap="truncate-end">
                  <Span color={t.ds.rule}>{`${GLYPH.sectionBreak} `}</Span>
                  <Span color={t.color.warn}>{noModelText}</Span>
                </Text>
              )}
            </Box>
          ) : null}
        </Box>
      ) : null}
    </Box>
  )
}
