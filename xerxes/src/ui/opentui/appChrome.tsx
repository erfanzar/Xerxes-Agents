// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { memo } from 'react'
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

const TAB_STATUS_GLYPH: Record<LiveSessionStatus, string> = { idle: '○', starting: '…', waiting: '?', working: '◆' }
const TAB_LABEL_MAX = 14
const HINTS_LABEL = '← switch · ←← agent view'
const FULL_PANEL_LABELS_WIDTH = stringWidth('F6 agents  F7 changes  F8 terminal  F9 tools  F10 goals')
const PANEL_BUTTONS = [['agents', 'F6 agents'], ['diff', 'F7 changes'], ['terminals', 'F8 terminal'], ['tools', 'F9 tools'], ['goal', 'F10 goals']] as const

const truncate = (value: string, max: number) => (value.length > max ? `${value.slice(0, Math.max(1, max - 1))}…` : value)

export const displayModeLabel = (mode?: string): string => {
  const value = (mode || 'code').trim()
  return value ? value[0]!.toUpperCase() + value.slice(1) : 'Code'
}

const GoalBannerRow = ({ goal, goalPhase, marginTop, t }: { goal: string; goalPhase?: string; marginTop?: number; t: Theme }) => (
  <Box flexDirection="row" flexShrink={0} {...(marginTop === undefined ? {} : { marginTop })} overflow="hidden" width="100%">
    <Box onClick={() => openOverlayIfUnblocked({ goal: true })}>
      <Text wrap="truncate-end">
        <Span color={t.ds.caption}>{'goal '}</Span>
        <Span color={t.ds.meta}>{goal}</Span>
        {goalPhase && goalPhase !== 'active' ? <Span color={t.color.muted}>{` (${goalPhase})`}</Span> : null}
      </Text>
    </Box>
  </Box>
)

export interface SessionHeaderProps {
  alertsOnly?: boolean; busy?: boolean; compactChrome?: boolean; disconnected?: boolean
  contextMax?: number; contextUsed?: number; goal?: string; goalPhase?: string
  mode?: string; sessionId?: null | string; sessionTitle?: null | string; t: Theme
}

export function SessionHeader({
  alertsOnly = false, busy, compactChrome = false, disconnected, contextMax, contextUsed, goal, goalPhase, mode, sessionId, sessionTitle, t
}: SessionHeaderProps) {
  const { height, width } = useTerminalDimensions()
  const reviewCount = useStore($uiReviewCount)
  const uiSid = useStore($uiSessionId)
  const swarmStore = useStore($swarmStore)
  const title = sessionTitle?.trim()
  const id = sessionId?.trim()
  const swarmStatus = getSwarmSliceForSession(swarmStore, id || uiSid).status
  const swarmCounts = swarmStatus?.active ? summarizeSwarmCounts(swarmStatus) : null
  const shortId = id ? id.slice(-4) : ''
  const max = contextMax ?? 0
  const used = contextUsed ?? 0
  const pressure = max > 0 ? Math.min(100, (used / max) * 100) : undefined
  const showPrimaryRow = !compactChrome && !alertsOnly
  const goalProps = goalPhase === undefined ? {} : { goalPhase }

  if (alertsOnly) {
    return (
      <>
        {reviewCount > 0 || Boolean(goal) ? (
          <Box flexDirection="column" flexShrink={0} marginTop={height >= 24 ? 1 : 0} overflow="hidden" paddingX={1} paddingY={0} width="100%">
            {reviewCount > 0 ? (
              <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ learning: true })}>
                <Text wrap="truncate-end">
                  <Span color={t.color.warn}>{`${GLYPH.state} ${reviewCount} to review`}</Span>
                  <Span color={t.ds.separator}>{' · '}</Span>
                  <Span color={t.ds.meta}>{'/xerxes'}</Span>
                </Text>
              </Box>
            ) : null}
            {goal ? <GoalBannerRow goal={goal} {...goalProps} t={t} /> : null}
          </Box>
        ) : null}
        <SessionFollowups t={t} sessionId={sessionId} />
      </>
    )
  }

  return (
    <Box flexDirection="column" flexShrink={0} overflow="hidden" paddingX={2} paddingY={0}
      borderSides={showPrimaryRow && height >= 30 ? ['bottom'] : undefined} borderColor={t.ds.hairline} width="100%">
      {showPrimaryRow ? (
        <Box flexDirection="row" flexShrink={0} gap={2} justifyContent="space-between" overflow="hidden" width="100%">
          <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={t.color.brandGold}>{`${GLYPH.brand} `}</Span>
              <Span color={t.ds.title}>{title || displayModeLabel(mode)}</Span>
              {Boolean(shortId) && width >= 64 ? (
                <><Span color={t.ds.separator}>{` ${GLYPH.separator} `}</Span><Span color={t.ds.meta}>{`session ${shortId}`}</Span></>
              ) : null}
            </Text>
          </Box>
          <Box flexDirection="row" flexShrink={0} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={disconnected ? t.color.warn : busy ? t.ds.working : t.ds.done}>{width >= 48 ? `${GLYPH.state} ` : GLYPH.state}</Span>
              {width >= 48 ? <Span color={t.ds.meta}>{disconnected ? 'disconnected' : busy ? 'working' : 'idle'}</Span> : null}
              <Span color={t.ds.rule}>{` ${GLYPH.sectionBreak} `}</Span>
              {max > 0 ? (
                <>
                  {width >= 58 ? <Span color={ctxBarColor(pressure, t)}>{`${ctxMeterBar(pressure)} `}</Span> : null}
                  <Span color={ctxBarColor(pressure, t)}>{fmtK(used)}</Span>
                  {width >= 52 ? <Span color={t.ds.meta}>{` / ${fmtK(max)} ctx`}</Span> : null}
                </>
              ) : <Span color={t.ds.meta}>{width >= 52 ? 'ctx unknown' : 'ctx ?'}</Span>}
            </Text>
          </Box>
        </Box>
      ) : null}
      {reviewCount > 0 ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ learning: true })}>
          <Text color={t.color.warn} wrap="truncate-end">{`${reviewCount} to review · /xerxes`}</Text>
        </Box>
      ) : null}
      {swarmStatus?.active && swarmCounts ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ swarm: true })}>
          <Text color={t.color.accent} wrap="truncate-end">
            {`✦ Immortals${swarmStatus.title.trim() ? ` · ${truncate(swarmStatus.title.trim(), 24)}` : ''} · ${swarmCounts.working} working · ${swarmCounts.waiting} waiting · #${swarmStatus.head} · /immortals`}
          </Text>
        </Box>
      ) : null}
      <SessionFollowups t={t} sessionId={sessionId} />
      {goal ? <GoalBannerRow goal={goal} {...goalProps} marginTop={compactChrome ? 0 : 1} t={t} /> : null}
    </Box>
  )
}

export const SessionTelemetryRow = memo(function SessionTelemetryRow({ line, t }: { line: string; t: Theme }) {
  if (!line) return null
  return (
    <Box flexDirection="row" flexShrink={0} justifyContent="flex-end" overflow="hidden" paddingX={2} width="100%">
      <Text color={t.ds.meta} wrap="truncate-end">{line}</Text>
    </Box>
  )
})

export const SessionTabStrip = memo(function SessionTabStrip({
  activeId, onNewTab, onSelect, tabs, t, width
}: { activeId: null | string; onNewTab?: () => void; onSelect?: (id: string) => void; tabs: SessionTab[]; t: Theme; width: number }) {
  if (tabs.length < 2) return null
  const activeIndex = tabs.findIndex(tab => tab.id === activeId)
  const baseCost = tabs.length * (TAB_LABEL_MAX + 6) + 4
  const fits = baseCost + 2 <= width
  const showHints = fits && baseCost + 3 + HINTS_LABEL.length <= width

  if (!fits) {
    return (
      <Box borderColor={t.ds.hairline} borderSides={['bottom']} flexDirection="row" flexShrink={0} paddingX={2} width="100%">
        <Text color={t.color.muted}>{`‹ ${activeIndex >= 0 ? activeIndex + 1 : 1}/${tabs.length} ›`}</Text>
      </Box>
    )
  }

  return (
    <Box flexDirection="row" flexShrink={0} gap={1} height={2} overflow="hidden" paddingX={2} width="100%">
      {tabs.map((tab, index) => {
        const active = tab.id === activeId
        const label = tab.title.trim() ? truncate(tab.title, TAB_LABEL_MAX) : String(index + 1)
        const content = `${active ? '●' : (TAB_STATUS_GLYPH[tab.status] ?? '·')} ${label}`
        const cellWidth = stringWidth(content) + 2
        return (
          <Box flexDirection="column" flexShrink={0} key={tab.id} onClick={onSelect ? () => onSelect(tab.id) : undefined} width={cellWidth}>
            <Text wrap="truncate-end"><Span bold={active} color={active ? t.color.accent : t.color.muted}>{` ${content} `}</Span></Text>
            {active ? <Text color={t.color.accent}>{'─'.repeat(cellWidth)}</Text> : <Text>{' '.repeat(cellWidth)}</Text>}
          </Box>
        )
      })}
      <Box flexDirection="column" flexShrink={0} onClick={onNewTab}><Text color={t.ds.caption}>{' +'}</Text><Text>{' '}</Text></Box>
      {showHints ? (
        <Box flexGrow={1} flexShrink={1} justifyContent="flex-end" minWidth={0} overflow="hidden">
          <Text color={t.ds.caption} wrap="truncate-end">{HINTS_LABEL}</Text>
        </Box>
      ) : null}
    </Box>
  )
})

export function configuredModelLabel(model: string): string {
  const trimmed = model.trim()
  if (!trimmed) return ''
  const colonIdx = trimmed.indexOf(': ')
  if (colonIdx > 0) {
    const runtime = trimmed.slice(0, colonIdx).trim()
    const rawRest = trimmed.slice(colonIdx + 2).trim()
    const shortRest = rawRest.slice(rawRest.lastIndexOf('/') + 1).trim() || rawRest
    return !shortRest || shortRest.toLowerCase() === runtime.toLowerCase() ? runtime : `${runtime}: ${shortRest}`
  }
  return trimmed.slice(trimmed.lastIndexOf('/') + 1) || trimmed
}

export function shortenWorkspacePath(label: string, maxLength: number): string {
  const trimmed = label.trim()
  if (!trimmed || trimmed.length <= maxLength) return trimmed
  const suffix = /(\s+\([^)]+\))$/.exec(trimmed)?.[1] ?? ''
  const pathPart = suffix ? trimmed.slice(0, -suffix.length) : trimmed
  const budget = Math.max(8, maxLength - suffix.length)
  if (pathPart.length <= budget) return `${pathPart}${suffix}`
  const normalized = pathPart.replace(/\\/g, '/')
  const segments = normalized.split('/').filter(Boolean)
  if (segments.length >= 2) {
    const lead = normalized.startsWith('~/') ? '~/' : normalized.startsWith('/') ? '/' : ''
    const last = segments[segments.length - 1]!
    const shortOne = `${lead}…/${last}`
    if (shortOne.length <= budget) return `${shortOne}${suffix}`
    if (last.length <= budget) return `${last}${suffix}`
  }
  return truncate(trimmed, maxLength)
}

export interface WorkspaceFooterPlan { panelLabels: boolean; hints: string; showModel: boolean; showBranch: boolean; showTree: boolean }

export function planWorkspaceFooter(input: {
  width: number; left: { brandAndCwd: number; branch: number; tree: number }
  canShowPanelLabels: boolean; rightLabel?: string; model: number; modelPinned?: boolean
}): WorkspaceFooterPlan {
  const compact = input.rightLabel ? (input.width < 88 && input.rightLabel.length > 18 ? 'F6–F10' : input.rightLabel) : ''
  const plan: WorkspaceFooterPlan = {
    panelLabels: input.canShowPanelLabels, hints: input.canShowPanelLabels ? '' : compact,
    showModel: input.model > 0, showBranch: input.left.branch > 0, showTree: input.left.tree > 0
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

export const TopIdentityBar = memo(function TopIdentityBar({ cwdLabel, t }: { cwdLabel: string; t: Theme }) {
  const { width } = useTerminalDimensions()
  const remoteLabel = process.env.XERXES_REMOTE_LABEL
  const prefixCost = stringWidth(`${DERAFSH_KAVIANI_GLYPH} Xerxes `) + (remoteLabel ? stringWidth(`SSH ${remoteLabel} · `) : 0) + 2
  const homeCollapsed = cwdLabel ? shortCwd(cwdLabel, 512) : ''
  const displayCwd = homeCollapsed ? shortenWorkspacePath(homeCollapsed, Math.max(10, width - prefixCost)) : ''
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
})

export interface ComposerModeDisplay { label: string; tone: 'accent' | 'secondary' | 'warn' }

export function composerModeDisplay(mode?: string, permissionMode?: string): ComposerModeDisplay {
  const m = (mode || 'code').trim().toLowerCase()
  const p = (permissionMode || '').trim().toLowerCase()
  if (m === 'plan' || p === 'plan') return { label: 'plan', tone: 'accent' }
  if (m !== 'code') return { label: m, tone: 'accent' }
  if (p === 'accept-all' || p === 'yolo') return { label: 'bypass', tone: 'warn' }
  if (p === 'auto') return { label: 'auto', tone: 'warn' }
  return { label: 'code', tone: 'accent' }
}

export interface ComposerStatusPlan {
  leftText: string; showMode: boolean; showModel: boolean; showReasoning: boolean
  showSubagents: boolean; showTasks: boolean; showCtx: boolean
}

export function planComposerStatusBar(input: {
  width: number; mode: ComposerModeDisplay; model: string; reasoning: string
  subagentLabel: string; taskLabel?: string; ctxLabel: string; busy: boolean; busyLeftFull: string; busyLeftShort: string
}): ComposerStatusPlan {
  const budget = Math.max(10, Math.floor(input.width))
  const plan: ComposerStatusPlan = {
    leftText: input.busy ? input.busyLeftFull : '',
    showMode: Boolean(input.mode.label), showModel: Boolean(input.model), showReasoning: Boolean(input.reasoning),
    showSubagents: Boolean(input.subagentLabel), showTasks: Boolean(input.taskLabel), showCtx: Boolean(input.ctxLabel)
  }
  const measure = () => {
    const rightParts = [
      plan.showMode ? input.mode.label : '', plan.showModel ? input.model : '', plan.showReasoning ? input.reasoning : '',
      plan.showSubagents ? input.subagentLabel : '', plan.showTasks ? (input.taskLabel ?? '') : '', plan.showCtx ? input.ctxLabel : ''
    ].filter(Boolean)
    const lw = stringWidth(plan.leftText)
    const rw = rightParts.length ? stringWidth(rightParts.join(' · ')) : 0
    return lw + (lw > 0 && rw > 0 ? 2 : 0) + rw
  }
  if (measure() > budget && plan.showCtx) plan.showCtx = false
  if (measure() > budget && plan.showSubagents) plan.showSubagents = false
  if (measure() > budget && plan.showTasks) plan.showTasks = false
  if (measure() > budget && plan.showReasoning) plan.showReasoning = false
  if (input.busy) {
    if (measure() > budget && plan.leftText !== input.busyLeftShort) plan.leftText = input.busyLeftShort
    if (measure() > budget && plan.showMode) plan.showMode = false
    if (measure() > budget && plan.showModel) plan.showModel = false
  } else if (measure() > budget && plan.showMode) plan.showMode = false
  return plan
}

export function WorkspaceFooter({
  onPanel, cwdLabel, providerModel, pulse, rightLabel, statusTone, t
}: {
  cwdLabel: string; onPanel?: (panel: 'agents' | 'diff' | 'terminals' | 'tools' | 'goal') => void
  providerModel?: string; pulse?: RepoPulse; rightLabel?: string; statusTone?: 'busy' | 'disconnected' | 'idle'; t: Theme
}) {
  const { width } = useTerminalDimensions()
  const showProvider = providerModel !== undefined
  if (!cwdLabel && !rightLabel && !showProvider) return null

  const modelConfigured = Boolean(providerModel?.trim())
  const rawBranch = pulse ? branchLabel(pulse) : ''
  const branch = rawBranch && width <= 88 ? truncate(rawBranch, 10) : rawBranch
  const tree = pulse?.dirty ? (width <= 84 ? `● ${pulse.dirty}` : `● ${pulse.dirty} dirty`) : branch ? (width <= 84 ? '✓' : '✓ clean') : ''
  const displayCwd = cwdLabel ? shortenWorkspacePath(cwdLabel, width <= 84 ? 22 : width < 110 ? 32 : 56) : ''
  const statusColor = statusTone === 'disconnected' ? t.color.warn : statusTone === 'busy' ? t.ds.working : t.ds.done
  const remoteLabel = process.env.XERXES_REMOTE_LABEL
  const modelDisplay = modelConfigured ? configuredModelLabel(providerModel ?? '') : (width < 56 ? `${GLYPH.state} /provider` : `${GLYPH.state} no model · /provider`)
  const plan = planWorkspaceFooter({
    width,
    left: {
      brandAndCwd: displayCwd ? stringWidth(`${GLYPH.brand} XERXES ${statusTone ? `${GLYPH.state} ` : ''}${remoteLabel ? `SSH ${remoteLabel} · ` : ''}${displayCwd}`) : 0,
      branch: displayCwd && branch ? stringWidth(` ${GLYPH.sectionBreak} ${branch}`) : 0,
      tree: displayCwd && tree ? stringWidth(` ${tree}`) : 0
    },
    canShowPanelLabels: Boolean(onPanel) && width >= 120,
    model: showProvider ? stringWidth(`${GLYPH.sectionBreak} ${modelDisplay}`) : 0,
    modelPinned: showProvider && !modelConfigured,
    ...(rightLabel === undefined ? {} : { rightLabel })
  })
  const renderModel = showProvider && plan.showModel

  return (
    <Box flexDirection="row" flexShrink={0} gap={2} justifyContent="space-between" overflow="hidden" paddingX={2} width="100%">
      <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
        {displayCwd ? (
          <Text color={t.ds.secondary} wrap="truncate-end">
            <Span bold color={t.color.brandGold}>{`${GLYPH.brand} XERXES `}</Span>
            {statusTone ? <Span color={statusColor}>{`${GLYPH.state} `}</Span> : null}
            {remoteLabel ? <Span color={t.color.accent}>{`SSH ${remoteLabel} · `}</Span> : null}
            {displayCwd}
            {branch && plan.showBranch ? <><Span color={t.ds.rule}>{` ${GLYPH.sectionBreak} `}</Span><Span color={t.ds.caption}>{branch}</Span></> : null}
            {tree && plan.showTree ? <Span color={t.ds.secondary}>{` ${tree}`}</Span> : null}
          </Text>
        ) : null}
      </Box>
      {plan.hints || plan.panelLabels || renderModel ? (
        <Box flexDirection="row" flexShrink={0} gap={1} justifyContent="flex-end" minWidth={0} overflow="hidden">
          {onPanel && plan.panelLabels ? (
            <Box gap={2} flexShrink={0}>
              {PANEL_BUTTONS.map(([panel, label]) => (
                <Box key={panel} onClick={() => onPanel(panel)}><Text color={t.ds.caption}>{label}</Text></Box>
              ))}
            </Box>
          ) : plan.hints ? (
            <Box flexShrink={1} minWidth={0} overflow="hidden"><Text color={t.ds.caption} wrap="truncate-end">{plan.hints}</Text></Box>
          ) : null}
          {renderModel ? (
            <Box flexShrink={0} maxWidth={width < 56 && modelConfigured ? Math.max(12, Math.floor(width / 2)) : undefined} overflow="hidden">
              <Text wrap="truncate-end">
                <Span color={t.ds.rule}>{`${GLYPH.sectionBreak} `}</Span>
                <Span color={modelConfigured ? t.ds.caption : t.color.warn}>{modelDisplay}</Span>
              </Text>
            </Box>
          ) : null}
        </Box>
      ) : null}
    </Box>
  )
}
