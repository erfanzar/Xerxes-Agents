// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Native OpenTUI view consuming the controller's AppLayoutProps contract:
// scrollbox transcript (native sticky-scroll), a native <textarea>
// composer, approval/confirm/clarify prompts, and compact application chrome.
import { BackgroundStatus } from './backgroundStatus.js'
import { ActivityOverlay } from './activityOverlay.js'
import { ArtifactOverlay } from './artifactOverlay.js'
import { selectDockBackgroundTasks } from '../lib/backgroundDock.js'
import { useActivity, type ActivityRow } from './useActivity.js'
import {
  MacOSScrollAccel,
  type KeyBinding,
  type KeyEvent,
  type ScrollBoxRenderable,
  type TextareaRenderable
} from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'

import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import type { AppLayoutActions, AppLayoutProps, Notice, SessionTab } from '../app/interfaces.js'
import { $attachments } from '../app/attachmentsStore.js'
import { focusComposer, registerComposerFocusTarget } from '../app/composerFocus.js'
import { setInputSelection } from '../app/inputSelectionStore.js'
import { isLiveTailActive, liveTailScrollKey, shouldAutoScrollLiveTail } from '../app/liveTailScroll.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { $isBlocked, $overlayState, openOverlayIfUnblocked, overlayBlocksBackgroundHotkeys, patchOverlayState } from '../app/overlayStore.js'
import { $swarmStore, getSwarmSliceForSession } from '../app/swarmStore.js'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { toggleAllToolRuns } from '../app/toolRunStore.js'
import { $turnLive, getTurnPulse, useTurnSelector } from '../app/turnStore.js'
import { $spawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import {
  approvalChoiceForOptionKind,
  approvalConsequenceForOptionKind,
  formatApprovalDiffPreview
} from '../domain/approval.js'
import { GLYPH, wrapWithContinuation } from '../domain/nocturne.js'
import { agentGroup } from '../lib/agentGroups.js'
import type { RepoPulse } from '../lib/repoPulse.js'
import { busyInputLabels } from '../domain/busyInputLabels.js'
import { sectionMode } from '../domain/details.js'
import { completionToApplyOnSubmit } from '../domain/slash.js'
import { activeToken, isCompletionMenuVisible } from '../lib/completion.js'
import { shortCwd } from '../domain/paths.js'
import { shouldShowStartupWelcome, contentColumnWidth } from '../domain/startupLayout.js'
import {
  isProviderPrompt,
  providerPromptCancelAnswer,
  providerPromptChoices,
  providerPromptIsSecret,
  providerPromptTitle
} from '../domain/providerPrompt.js'
import { ctxBarColor, sessionTelemetryLine, telemetryDuration, usageCounts } from '../domain/statusFormat.js'
import { formatAttachmentBytes, formatAttachmentSummary } from '../lib/imageAttachment.js'
import { describeLiveness } from '../lib/liveness.js'
import { unarchivedToolLines } from '../lib/liveProgress.js'
import { compactProgressRows, type CompactProgressRow } from '../lib/progressRows.js'
import { summarizeSwarmCounts } from '../lib/swarmFormat.js'
import { formatToolCall, toolTrailParts } from '../lib/text.js'
import { openExternalUrl } from '../lib/openExternalUrl.js'
import { stringWidth, useTerminalFocus } from '../lib/terminalRuntime.opentui.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import type { Theme } from '../theme.js'
import type { ApprovalOption, ClarifyAnswerValue, ClarifyQuestion } from '../types.js'

import { AgentPanelHotkey, AgentPanelOverlay } from './agentPanel.js'
import { GoalOverlay } from './goalOverlay.js'
import { ContextOverlay } from './contextOverlay.js'
import { UsageOverlay } from './usageOverlay.js'
import { MonitorOverlay } from './monitorOverlay.js'
import { CapabilitiesOverlay } from './capabilitiesOverlay.js'
import { ScheduleOverlay } from './scheduleOverlay.js'
import { LspSettingsOverlay } from './lspSettingsOverlay.js'
import { McpSettingsOverlay } from './mcpSettingsOverlay.js'
import { MachinePicker } from './machinePicker.js'
import { CustomAgentEditor } from './customAgentEditor.js'
import { AgentSettingsOverlay } from './agentSettingsOverlay.js'
import { SnapshotOverlay } from './snapshotOverlay.js'
import { WorkspaceOverlay } from './workspaceOverlay.js'
import { RunOverlay } from './runOverlay.js'
import { PresetEditor } from './presetEditor.js'
import { ForgeOverlay } from './forgeOverlay.js'
import {
  composerModeDisplay,
  configuredModelLabel,
  planComposerStatusBar,
  SessionHeader,
  SessionTabStrip,
  SessionTelemetryRow,
  TopIdentityBar
} from './appChrome.js'
import { CompletionMenu } from './completionMenu.js'
import { CopyPicker } from './copyPicker.js'
import { DiffPanelHotkey, DiffPanelOverlay, KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { StyledMarkdownDoc } from './pickerChrome.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { TerminalPanelHotkey, TerminalPanelOverlay } from './terminalPanel.js'
import { AssistantFrame, MessageLine, StreamingMarkdown } from './messageLine.js'
import { ModelPicker } from './modelPicker.js'
import { rebasePasteResult } from './pasteRebase.js'
import { ReasoningPicker } from './reasoningPicker.js'
import { Box, Span, Text } from './primitives.js'
import { SessionPicker } from './sessionPicker.js'
import { BrailleSpinner, ShimmerText, useShimmerTick } from './shimmerText.js'
import { SideQuestionOverlay } from './sideQuestionOverlay.js'
import { SuperagentOverlay } from './superagentOverlay.js'
import { SwarmOverlay } from './swarmOverlay.js'
import { LearningOverlay } from './learningOverlay.js'

const TEXTAREA_KEY_BINDINGS: KeyBinding[] = [
  { name: 'return', action: 'submit' },
  { name: 'return', shift: true, action: 'newline' },
  { name: 'kpenter', action: 'submit' },
  { name: 'kpenter', shift: true, action: 'newline' },
  { name: 'linefeed', action: 'submit' }
]

const decodePaste = (bytes: Uint8Array): string => new TextDecoder().decode(bytes)

// ── Live streaming turn ─────────────────────────────────────────────────

export function StreamingAssistant({ cols }: { cols: number }) {
  const t = useStore($uiTheme)
  const busy = useStore($uiState).busy
  // Live rows get the same column budget as settled history so dotted
  // leaders and fold math do not restyle the moment the turn lands.
  //
  // This took `useTerminalDimensions().width` instead, which is NOT the same
  // number: settled rows measure against `composer.cols`, the session width
  // with the agent sidebar already subtracted. So the moment agents spawned
  // and the rail mounted, every live row sized its dotted leader for a column
  // ~40 cells wider than the box it was painted into, overflowed, and got a
  // `...` truncation marker stamped through the middle of the run.
  const streaming = useTurnSelector(s => s.streaming)
  const segments = useTurnSelector(s => s.streamSegments)
  const tools = useTurnSelector(s => s.tools)
  const pendingTools = useTurnSelector(s => s.streamPendingTools)
  const reasoningStreaming = useTurnSelector(s => s.reasoningStreaming)
  const providerWaiting = useTurnSelector(s => s.providerWaiting)
  const unsettledTools = unarchivedToolLines(segments, pendingTools)

  const anything = streaming || segments.length || tools.length || unsettledTools.length

  // While the turn has produced nothing renderable yet, the floating pill at
  // the transcript end (LiveProgressPill) is the single liveness surface.
  if (!anything) {
    return null
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      {segments.map((segment, index) => {
        const hasThinking = Boolean(segment.thinking?.trim())
        const hasText = Boolean(segment.text?.trim())
        const hasTools = Boolean(segment.tools?.length)
        const thinkingActive =
          busy &&
          index === segments.length - 1 &&
          hasThinking &&
          !hasText &&
          !hasTools &&
          !streaming &&
          tools.length === 0 &&
          unsettledTools.length === 0 &&
          (reasoningStreaming || providerWaiting)

        return (
          <MessageLine
            cols={cols}
            key={`segment:${index}`}
            msg={segment}
            msgKey={`live-segment:${index}`}
            t={t}
            thinkingActive={thinkingActive}
          />
        )
      })}

      {unsettledTools.length ? (
        <MessageLine cols={cols} msg={{ kind: 'trail', role: 'system', text: '', tools: unsettledTools }} t={t} />
      ) : null}

      {/* In-flight tool calls use the unified Braille spinner + blue light beam
          shimmer; spawned agents live cleanly in ComposerLiveDock / F6 rather than
          duplicating inline inside the transcript. */}
      {tools.length > 0 ? <InFlightLiveTools t={t} tools={tools} /> : null}

      {streaming ? (
        // Same wrapper as a settled AssistantMessage; StreamingMarkdown keeps
        // the growing buffer out of a full re-parse per delta. The gap is
        // conditional for the same reason the settled block's is: it
        // separates the prose from tool rows above it, but must not open the
        // band with a stray blank row when the prose is all there is.
        <AssistantFrame leadGap={Boolean(segments.length || unsettledTools.length || tools.length)} t={t}>
          <StreamingMarkdown text={streaming} t={t} />
        </AssistantFrame>
      ) : null}
    </Box>
  )
}

function InFlightLiveTools({
  t,
  tools
}: {
  t: Theme
  tools: readonly { context?: string; id: string; name: string }[]
}) {
  const tick = useShimmerTick(tools.length > 0)
  return (
    <>
      {tools.map(tool => {
        const line = formatToolCall(tool.name, tool.context)
        const { args, name } = toolTrailParts(line)
        const label = args ? `${name}  ${args}` : name

        return (
          <Box flexDirection="column" flexShrink={0} key={tool.id} paddingLeft={3}>
            <Text wrap="truncate-end">
              <BrailleSpinner active t={t} tick={tick} />
              <ShimmerText active t={t} text={label} tick={tick} />
            </Text>
          </Box>
        )
      })}
    </>
  )
}

/**
 * True when `StreamingAssistant` is currently rendering an active streaming
 * `ThinkingBlock` (`:: Thinking… · ~N tok (...)`). Shared with
 * `LiveProgressPill` so the transcript never stacks two `Thinking…` lines.
 */
export function hasActiveStreamingThinkingRow(state: {
  busy: boolean
  providerWaiting: boolean
  reasoningStreaming: boolean
  streamPendingTools: readonly string[]
  streamSegments: readonly { text?: string; thinking?: string; tools?: readonly string[] }[]
  streaming: string
  thinkingVisible: boolean
  tools: readonly unknown[]
}): boolean {
  if (!state.busy || !state.thinkingVisible) {
    return false
  }
  if (!state.reasoningStreaming && !state.providerWaiting) {
    return false
  }
  if (state.streaming || state.tools.length > 0 || state.streamSegments.length === 0) {
    return false
  }
  const unsettledTools = unarchivedToolLines(state.streamSegments as never, state.streamPendingTools as string[])
  if (unsettledTools.length > 0) {
    return false
  }
  const last = state.streamSegments.at(-1)
  if (!last) {
    return false
  }
  return Boolean(last.thinking?.trim()) && !last.text?.trim() && !(last.tools?.length)
}

/**
 * Whisper-quiet inline live status line above the composer:
 * unified 8-frame Braille spinner + calm grey text illuminated by a smooth
 * ping-pong Nocturne blue light beam (`⣿ Thinking…`, `⣿ Generating…`,
 * `⣿ Working…`, `⣿ Waiting…`, `⣿ Compacting context…`, `⣿ Retrying connection…`).
 */
export function LiveProgressPill({ cols, tick }: { cols?: number; tick?: number } = {}) {
  const t = useStore($uiTheme)
  const ui = useStore($uiState)
  const live = useStore($turnLive)
  const compacting = useTurnSelector(state => state.compacting)
  const providerWaiting = useTurnSelector(state => state.providerWaiting)
  const reasoningStreaming = useTurnSelector(state => state.reasoningStreaming)
  const networkRetrying = useTurnSelector(state => state.networkRetrying)
  const streaming = useTurnSelector(state => state.streaming)
  const streamSegments = useTurnSelector(state => state.streamSegments)
  const streamPendingTools = useTurnSelector(state => state.streamPendingTools)
  const tools = useTurnSelector(state => state.tools)
  const toolCount = tools.length
  const { height: terminalHeight, width: terminalWidth } = useTerminalDimensions()
  const thinkingVisible =
    sectionMode('thinking', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  const thinkingInline = hasActiveStreamingThinkingRow({
    busy: ui.busy,
    providerWaiting,
    reasoningStreaming,
    streamPendingTools,
    streamSegments,
    streaming,
    thinkingVisible,
    tools
  })
  const suppressedByInlineThinking = !networkRetrying && !compacting && toolCount === 0 && thinkingInline
  const active = (live || compacting) && !suppressedByInlineThinking
  const liveTick = useShimmerTick(active && tick === undefined)
  const effectiveTick = tick ?? liveTick

  if (!active) {
    return null
  }

  const pulse = getTurnPulse()
  const now = Date.now()
  const liveness = describeLiveness({
    lastDeltaAt: pulse.lastDeltaAt,
    now,
    startedAt: pulse.startedAt,
    toolCount
  })
  const rawPhase = networkRetrying
    ? 'Retrying connection…'
    : compacting
      ? 'Compacting context…'
      : toolCount > 0
        ? 'Working…'
        : reasoningStreaming || providerWaiting
          ? 'Thinking…'
          : liveness.phase === 'stalled'
            ? 'Waiting…'
            : 'Generating…'
  const phaseBudget = Math.max(10, (cols ?? terminalWidth) - 4)
  const phase = truncateEnd(rawPhase, phaseBudget)

  return (
    <Box
      flexDirection="row"
      flexShrink={0}
      marginBottom={terminalHeight >= 24 ? 1 : 0}
      marginTop={terminalHeight >= 24 ? 1 : 0}
      paddingX={1}
    >
      <Text wrap="truncate-end">
        <BrailleSpinner active t={t} tick={effectiveTick} />
        <ShimmerText active t={t} text={phase} tick={effectiveTick} />
      </Text>
    </Box>
  )
}

function progressToneColor(tone: CompactProgressRow['tone'], t: Theme): string {
  if (tone === 'error') {
    return t.color.error
  }
  if (tone === 'warn') {
    return t.color.warn
  }
  if (tone === 'success') {
    return t.color.ok
  }

  return t.color.muted
}

function CompactLiveProgress({ show }: { show: boolean }) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const activity = useTurnSelector(state => state.activity)
  const outcome = useTurnSelector(state => state.outcome)
  const todos = useTurnSelector(state => state.todos)
  const turnTrail = useTurnSelector(state => state.turnTrail)
  const activityVisible =
    sectionMode('activity', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  const toolsVisible = sectionMode('tools', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  // LiveProgressPill owns the active verb and compacting indicator while a turn
  // runs, so detailed rows stay only for warnings/errors and transient outcomes.
  const live = useStore($turnLive)
  const rows = useMemo(
    () => compactProgressRows({ activity, outcome, todos, turnTrail }, { activityVisible, toolsVisible }),
    [activity, activityVisible, outcome, todos, toolsVisible, turnTrail]
  )
  const visibleRows = useMemo(
    () =>
      (live
        ? rows.filter(row => row.kind === 'outcome' || (row.kind === 'activity' && row.tone !== 'info'))
        : rows.filter(row => row.kind !== 'todo')),
    [live, rows]
  )

  if (!show || !visibleRows.length) {
    return null
  }

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={1} paddingLeft={3}>
      {visibleRows.map((row, index) => {
        const color = progressToneColor(row.tone, t)
        const glyph = row.kind === 'outcome' ? '✓' : row.kind === 'activity' ? '·' : '→'

        return (
          <Box key={`${row.kind}:${index}:${row.text}`}>
            <Text color={color} wrap="truncate-end">
              <Span color={color}>{glyph} </Span>
              {row.text}
            </Text>
          </Box>
        )
      })}
    </Box>
  )
}

/** End-truncate a single-line string by terminal cell width without OpenTUI mid-string `...` cuts. */
function truncateEnd(value: string, maxCols: number): string {
  const budget = Math.max(4, Math.floor(maxCols))
  if (stringWidth(value) <= budget) {
    return value
  }
  let used = 0
  let out = ''
  for (const ch of value) {
    const w = stringWidth(ch)
    if (used + w > budget - 1) {
      break
    }
    out += ch
    used += w
  }
  return `${out.trimEnd()}…`
}

/** Current task context lives outside transcript scrolling, directly above input. */
export function ComposerTaskSummary({ tick }: { tick?: number } = {}) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const live = useStore($turnLive)
  const { height, width } = useTerminalDimensions()
  const compact = height < 24
  const rawTodos = useTurnSelector(state => state.todos)
  const todos = rawTodos.filter(todo => todo.content.trim())
  const goal = ui.info?.goal?.trim()
  const unfinished = todos.filter(todo => todo.status !== 'completed' && todo.status !== 'cancelled')
  const hasInProgressTodo = unfinished.some(todo => todo.status === 'in_progress')
  const todoSpinning = live && hasInProgressTodo
  const goalActive = Boolean(goal && (!ui.info?.goal_phase || ui.info.goal_phase === 'active')) || live
  const headerShimmer = Boolean(goal && goalActive && !todoSpinning)
  const shouldShimmer = headerShimmer || todoSpinning
  const liveTick = useShimmerTick(shouldShimmer && tick === undefined)
  const effectiveTick = tick ?? liveTick
  if (!goal && !todos.length) return null
  const cols = Math.max(20, Math.floor(width))
  const label = todos.length ? `Tasks ${todos.filter(todo => todo.status === 'completed').length}/${todos.length}` : 'Goal'
  const hint = cols >= 64 ? 'F10 · View plan' : ''
  const goalPhase = ui.info?.goal_phase && ui.info.goal_phase !== 'active' ? ` · ${ui.info.goal_phase}` : ''
  const headerPrefixCols = stringWidth(`${GLYPH.state} ${label}  `)
  const hintReserve = hint ? stringWidth(hint) + 3 : 0
  const goalBudget = Math.max(10, cols - 2 - headerPrefixCols - hintReserve)
  const goalLine = goal ? truncateEnd(`${goal}${goalPhase}`, goalBudget) : ''
  const todoBudget = Math.max(14, cols - 8)
  const headerText = goalLine ? `${label}  ${goalLine}` : label
  // Show the full todo checklist (completed, in-progress, and pending) like
  // Antigravity CLI, only windowing when a list exceeds ~35% of terminal rows.
  const maxVisibleTodos = compact
    ? Math.min(todos.length, 4)
    : Math.min(todos.length, Math.max(8, Math.floor(height * 0.35)))
  const activeIdx = todos.findIndex(todo => todo.status === 'in_progress')
  const startIdx = todos.length <= maxVisibleTodos
    ? 0
    : activeIdx >= 0
      ? Math.max(0, Math.min(todos.length - maxVisibleTodos, activeIdx - Math.floor(maxVisibleTodos / 2)))
      : Math.max(0, todos.length - maxVisibleTodos)
  const visibleTodos = todos.slice(startIdx, startIdx + maxVisibleTodos)
  const hiddenAbove = startIdx
  const hiddenBelow = Math.max(0, todos.length - (startIdx + visibleTodos.length))
  return (
    <Box
      backgroundColor={t.color.statusBg}
      flexDirection="column"
      flexShrink={0}
      marginBottom={compact ? 0 : 1}
      marginTop={!live && !compact ? 1 : 0}
      onClick={() => openOverlayIfUnblocked({ goal: true })}
      paddingX={1}
      width="100%"
    >
      <Box flexDirection="row" flexShrink={0} gap={2} justifyContent="space-between" width="100%">
        <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{`${GLYPH.state} `}</Span>
            {headerShimmer ? (
              <ShimmerText active t={t} text={headerText} tick={effectiveTick} />
            ) : (
              <>
                <Span bold color={t.ds.title}>{label}</Span>
                {goalLine ? <Span color={t.ds.secondary}>{`  ${goalLine}`}</Span> : null}
              </>
            )}
          </Text>
        </Box>
        {hint ? (
          <Box flexShrink={0}>
            <Text color={t.ds.caption}>{hint}</Text>
          </Box>
        ) : null}
      </Box>
      {hiddenAbove > 0 ? (
        <Text color={t.ds.meta} wrap="truncate-end">{`  └ … +${hiddenAbove} completed earlier`}</Text>
      ) : null}
      {visibleTodos.map((todo, idx) => {
        const todoText = truncateEnd(todo.content, todoBudget)
        const branch = idx === 0 && hiddenAbove === 0 ? '  └ ' : '    '
        if (todo.status === 'completed') {
          return (
            <Text key={todo.id} wrap="truncate-end">
              <Span color={t.ds.rule}>{branch}</Span>
              <Span color={t.color.statusGood}>{'✓ '}</Span>
              <Span color={t.ds.meta}>{todoText}</Span>
            </Text>
          )
        }
        if (todo.status === 'cancelled') {
          return (
            <Text key={todo.id} wrap="truncate-end">
              <Span color={t.ds.rule}>{branch}</Span>
              <Span color={t.ds.meta}>{`× ${todoText}`}</Span>
            </Text>
          )
        }
        if (todo.status === 'in_progress') {
          if (live) {
            return (
              <Text key={todo.id} wrap="truncate-end">
                <Span color={t.ds.rule}>{branch}</Span>
                <BrailleSpinner active t={t} tick={effectiveTick} />
                <ShimmerText active t={t} text={todoText} tick={effectiveTick} />
              </Text>
            )
          }
          return (
            <Text key={todo.id} wrap="truncate-end">
              <Span color={t.ds.rule}>{branch}</Span>
              <Span color={t.color.accent}>{'○ '}</Span>
              <Span color={t.ds.title}>{todoText}</Span>
            </Text>
          )
        }
        return (
          <Text key={todo.id} wrap="truncate-end">
            <Span color={t.ds.rule}>{branch}</Span>
            <Span color={t.ds.meta}>{'○ '}</Span>
            <Span color={t.ds.prose}>{todoText}</Span>
          </Text>
        )
      })}
      {hiddenBelow > 0 ? (
        <Text color={t.ds.meta} wrap="truncate-end">{`    … +${hiddenBelow} more`}</Text>
      ) : null}
    </Box>
  )
}

// ── Prompt overlays (approval / confirm / clarify) ─────────────────────────

const APPROVAL_OPTS = ['once', 'session', 'always', 'deny'] as const
const APPROVAL_LABELS = {
  once: 'Allow once',
  session: 'Allow for this session',
  always: 'Always allow this command',
  deny: 'Deny'
}
const APPROVAL_COMPACT_LABELS = {
  once: 'Allow once',
  session: 'Allow session',
  always: 'Always allow',
  deny: 'Deny'
}
const APPROVAL_CONSEQUENCE = {
  once: 'asks again next time',
  session: 'until this session ends',
  always: 'writes a rule to your policy',
  deny: 'esc denies'
}

export type ApprovalKeyChoice = 'deny' | 'once' | 'session'

/**
 * Direct letter bindings for the approval card: y approves once, a approves
 * for this session — deliberately the same session-scoped option the list
 * offers, never the permanent "always" — and n denies. Esc denies separately
 * in the key handler; numbers keep their quick-select role.
 */
export const APPROVAL_KEY_CHOICES: Readonly<Record<string, ApprovalKeyChoice>> = {
  a: 'session',
  n: 'deny',
  y: 'once'
}

export const approvalKeyChoice = (key: string): null | ApprovalKeyChoice =>
  APPROVAL_KEY_CHOICES[key.toLowerCase()] ?? null

export const isPlanExitCommand = (command: string | undefined): boolean =>
  /^ExitPlanMode(Tool)?(\(|$)/.test((command ?? '').trim())

const PLAN_APPROVAL_LABELS = {
  once: 'Approve plan & start building',
  deny: 'Keep planning'
} as const
const PLAN_APPROVAL_COMPACT_LABELS = {
  once: 'Approve plan',
  deny: 'Keep planning'
} as const
const PLAN_APPROVAL_CONSEQUENCE = {
  once: 'exits plan mode',
  deny: 'esc stays in plan mode'
} as const

interface PlanArtifactDoc {
  readonly id: string
  readonly title: string
  readonly content: string
}

const pickLatestPlanArtifactId = (rows: readonly unknown[]): string | null => {
  const parsed: Array<{ id: string; title: string; updatedAt: string }> = []
  for (const row of rows) {
    if (!row || typeof row !== 'object') continue
    const rec = row as Record<string, unknown>
    const id = typeof rec.id === 'string' ? rec.id.trim() : ''
    if (!id) continue
    parsed.push({
      id,
      title: typeof rec.title === 'string' ? rec.title : '',
      updatedAt: typeof rec.updated_at === 'string' ? rec.updated_at : ''
    })
  }
  if (parsed.length === 0) return null
  const planRows = parsed.filter(row => /\bplan\b/i.test(row.title) || /\bplan\b/i.test(row.id))
  const pool = planRows.length > 0 ? planRows : parsed
  pool.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
  return pool[0]?.id ?? null
}

function InlinePromptPanel({ children }: { accent?: string; children: ReactNode }) {
  return (
    <Box flexDirection="column" flexShrink={0} paddingX={1} paddingY={0} width="100%">
      {children}
    </Box>
  )
}

/** `agy`-style footer: bold `Keyboard:` + `<bold key> <dim action>` pairs. */
/** Strictly caps Slot 1 inline bottom drawers so they never crush the screen above the composer. */
const inlineDrawerHeightLimit = (terminalRows: number): number =>
  Math.min(18, Math.max(8, Math.floor(terminalRows * 0.44)))

function InlineKeyboardFooter({
  items,
  t
}: {
  items: ReadonlyArray<readonly [key: string, action: string]>
  t: Theme
}) {
  return (
    <Box flexShrink={0} marginTop={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold color={t.ds.strong}>Keyboard: </Span>
        {items.map(([key, action], index) => (
          <Span key={`${key}:${action}`}>
            {index > 0 ? '  ' : ''}
            <Span bold color={t.ds.title}>{key}</Span>
            <Span color={t.ds.meta}>{` ${action}`}</Span>
          </Span>
        ))}
      </Text>
    </Box>
  )
}

function PromptPanelGap() {
  return <Box flexShrink={0} height={1} />
}

function NoticeBanner({ cols, notice, t }: { cols?: number; notice: Notice | null; t: Theme }) {
  const { width, height } = useTerminalDimensions()
  // Wrap against the owning reading column rather than full terminal width so
  // notices inside a narrow welcome/sidebar pane do not double-wrap.
  const columnWidth = cols ?? width
  const lines = useMemo(() => (notice?.text ?? '').split('\n').flatMap(line => wrapWithContinuation(line, Math.max(10, columnWidth - 5))), [notice?.text, columnWidth])
  const open = () => {
    if (!notice?.text || overlayBlocksBackgroundHotkeys($overlayState.get())) return
    patchOverlayState({ pager: { title: 'Notice', lines, offset: 0 } })
  }
  useKeyboard(event => {
    if (event.name !== 'n' || !(event.meta || event.option) || event.ctrl || event.super || !notice?.text || overlayBlocksBackgroundHotkeys($overlayState.get())) return
    event.preventDefault()
    event.stopPropagation()
    open()
  })
  if (!notice?.text) {
    return null
  }

  const color =
    notice.level === 'error'
      ? t.color.error
      : notice.level === 'warn'
        ? t.color.warn
        : notice.level === 'success'
          ? t.color.statusGood
          : t.color.accent
  const textColor =
    notice.level === 'error' ? t.color.error : notice.level === 'warn' ? t.color.warn : t.ds.secondary
  const visibleLines = lines.slice(0, Math.max(1, Math.min(3, Math.floor(height / 6))))
  const hasOverflow = lines.length > visibleLines.length
    || visibleLines.some(line => stringWidth(line) + 2 > columnWidth)
  const hint = notice.key === 'reflection'
    ? 'Alt+N full · next message dismisses'
    : hasOverflow || lines.length > 1 || notice.level === 'error'
      ? 'Alt+N full'
      : ''
  const inlineHint =
    Boolean(hint) && visibleLines.length === 1 && stringWidth(visibleLines[0] ?? '') + stringWidth(hint) + 4 <= columnWidth

  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={height >= 24 ? 1 : 0} onClick={open} width="100%">
      {visibleLines.map((line, index) => (
        <Text key={index} wrap="wrap">
          {index === 0 ? <Span color={color}>{`${GLYPH.state} `}</Span> : '  '}
          <Span color={textColor}>{line}</Span>
          {inlineHint && index === 0 ? <Span color={t.ds.caption}>{`  ${hint}`}</Span> : null}
        </Text>
      ))}
      {hint && !inlineHint ? <Text color={t.ds.caption} wrap="truncate-end">{`  ${hint}`}</Text> : null}
    </Box>
  )
}

const consumeKey = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

function ProviderPromptOverlay({ actions }: Pick<AppLayoutProps, 'actions'>) {
  const overlay = useStore($overlayState)
  const t = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const clarify = isProviderPrompt(overlay.clarify) ? overlay.clarify : null
  const [customValue, setCustomValue] = useState(false)
  const [maskedValue, setMaskedValue] = useState('')
  const [selected, setSelected] = useState(0)
  const inputRef = useRef<TextareaRenderable | null>(null)

  const choices = clarify ? providerPromptChoices(clarify) : []
  const cancelAnswer = clarify ? providerPromptCancelAnswer(clarify) : ''
  const allowFreeform = clarify?.allowFreeform !== false
  const typing = Boolean(clarify && (customValue || choices.length === 0))
  const masked = Boolean(clarify && typing && providerPromptIsSecret(clarify))
  const drawerLimit = inlineDrawerHeightLimit(height)
  const rowCount = Math.max(1, Math.min(8, Math.max(1, drawerLimit - 5), choices.length + (allowFreeform ? 1 : 0)))
  const totalRows = choices.length + (allowFreeform ? 1 : 0)
  const offset = Math.max(0, Math.min(selected - Math.floor(rowCount / 2), totalRows - rowCount))
  const panelWidth = Math.max(24, width - 2)

  useEffect(() => {
    setCustomValue(false)
    setMaskedValue('')
    setSelected(0)
    inputRef.current?.clear()
  }, [clarify?.requestId])

  useKeyboard(event => {
    if (!clarify) {
      return
    }

    const submitCancel = () => actions.answerClarify(cancelAnswer)

    if (typing) {
      if (event.name === 'escape') {
        if (customValue && choices.length) {
          setCustomValue(false)
        } else {
          submitCancel()
        }
        consumeKey(event)

        return
      }

      if (!masked) {
        return
      }

      if (isAcceptKey(event) || event.name === 'linefeed') {
        actions.answerClarify(maskedValue)
      } else if (event.name === 'backspace' || event.name === 'delete') {
        setMaskedValue(value => value.slice(0, -1))
      } else if (!event.ctrl && !event.meta && !event.super && event.sequence >= ' ' && event.sequence.length === 1) {
        setMaskedValue(value => value + event.sequence)
      } else {
        return
      }

      consumeKey(event)

      return
    }

    const quick = Number.parseInt(event.sequence ?? '', 10)

    if (event.name === 'escape') {
      submitCancel()
    } else if (event.name === 'up') {
      setSelected(current => Math.max(0, current - 1))
    } else if (event.name === 'down') {
      setSelected(current => Math.min(totalRows - 1, current + 1))
    } else if (quick >= 1 && quick <= Math.min(9, choices.length)) {
      actions.answerClarify(choices[quick - 1]!)
    } else if (isAcceptKey(event)) {
      const choice = choices[selected]

      if (choice) {
        actions.answerClarify(choice)
      } else if (allowFreeform) {
        setCustomValue(true)
      }
    } else {
      return
    }

    consumeKey(event)
  })

  usePaste(event => {
    if (!clarify || !masked) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    setMaskedValue(value => value + decodePaste(event.bytes))
  })

  if (!clarify) {
    return null
  }

  const title = providerPromptTitle(clarify.questionId)
  const question =
    clarify.questionId === 'action' ? 'Switch profiles or manage provider connections.' : clarify.question
  const rows = [...choices, ...(allowFreeform ? ['Type a custom value…'] : [])]

  return (
    <Box flexDirection="column" flexShrink={0} paddingX={1} width="100%">
      <Text bold color={t.ds.strong} wrap="truncate-end">
        {title}
      </Text>
      <Text color={t.ds.meta} wrap="wrap">
        {question}
      </Text>

      {typing ? (
        <>
          <Box flexDirection="row" flexShrink={0} marginTop={1} minHeight={1} width="100%">
            <Text color={t.color.accent}>{`${t.brand.prompt} `}</Text>
            {masked ? (
              <Text color={maskedValue.length > 0 ? t.color.text : t.color.muted}>
                {maskedValue.length > 0 ? '•'.repeat(Math.min(maskedValue.length, Math.max(0, panelWidth - 6))) : 'API key'}
              </Text>
            ) : (
              <textarea
                cursorColor={t.color.accent}
                cursorStyle={{ blinking: true, style: 'line' }}
                focused
                focusedBackgroundColor={t.color.statusBg}
                focusedTextColor={t.color.text}
                keyBindings={TEXTAREA_KEY_BINDINGS}
                maxHeight={4}
                minHeight={1}
                onSubmit={() => {
                  actions.answerClarify(inputRef.current?.plainText.trim() ?? '')
                  inputRef.current?.clear()
                }}
                placeholder={clarify.placeholder || 'Type a value…'}
                placeholderColor={t.color.muted}
                ref={inputRef}
                style={{ flexGrow: 1, flexShrink: 0 }}
                wrapMode="word"
              />
            )}
          </Box>
          <InlineKeyboardFooter
            items={[
              ['enter', 'Continue'],
              ['esc', customValue && choices.length ? 'Go back' : 'Close']
            ]}
            t={t}
          />
        </>
      ) : (
        <>
          <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
            {rows.slice(offset, offset + rowCount).map((choice, index) => {
              const absoluteIndex = offset + index
              const active = absoluteIndex === selected

              return (
                <Box flexShrink={0} height={1} key={`${absoluteIndex}:${choice}`} width="100%">
                  <Text bold={active} color={active ? t.color.accent : absoluteIndex < choices.length ? t.ds.secondary : t.ds.meta} wrap="truncate-end">
                    <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                    {absoluteIndex < choices.length && absoluteIndex < 9 ? `${absoluteIndex + 1}. ` : ''}
                    {choice}
                  </Text>
                </Box>
              )
            })}
          </Box>
          <InlineKeyboardFooter
            items={[
              ['↑/↓', 'Navigate'],
              ['enter', 'Select'],
              ['esc', 'Close']
            ]}
            t={t}
          />
        </>
      )}
    </Box>
  )
}

// Exported for the approval-key test harness; AppLayout is its only runtime consumer.
export function PromptZone({ actions }: Pick<AppLayoutProps, 'actions'>) {
  const overlay = useStore($overlayState)
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const gateway = useOptionalGateway()
  // The prompt zone renders across the full terminal width.
  const { width: terminalColumns, height: terminalRows } = useTerminalDimensions()
  const composerColumns = terminalColumns
  const approvalScroll = useRef<ScrollBoxRenderable | null>(null)
  const [sel, setSel] = useState(0)
  const [customClarify, setCustomClarify] = useState(false)
  const [stepIndex, setStepIndex] = useState(0)
  const [collectedAnswers, setCollectedAnswers] = useState<Record<string, ClarifyAnswerValue>>({})
  const [selectedMulti, setSelectedMulti] = useState<string[]>([])
  const [maskedValue, setMaskedValue] = useState('')
  const [planDoc, setPlanDoc] = useState<PlanArtifactDoc | null>(null)
  const [planLoading, setPlanLoading] = useState(false)
  const clarifyRef = useRef<TextareaRenderable | null>(null)

  const approval = overlay.approval
  const isPlanExit = Boolean(approval && isPlanExitCommand(approval.command))
  const confirm = overlay.confirm
  const clarify = overlay.clarify
  const secret = overlay.secret
  const sudo = overlay.sudo
  const providerClarify = isProviderPrompt(clarify)
  const clarifyQuestions: ClarifyQuestion[] = useMemo(() => {
    if (!clarify || providerClarify) {
      return []
    }
    if (clarify.questions && clarify.questions.length > 0) {
      return clarify.questions
    }
    return [
      {
        ...(clarify.allowFreeform !== undefined ? { allowFreeform: clarify.allowFreeform } : {}),
        choices: clarify.choices,
        id: clarify.questionId || 'q',
        ...(clarify.multiSelect !== undefined ? { multiSelect: clarify.multiSelect } : {}),
        ...(clarify.placeholder !== undefined ? { placeholder: clarify.placeholder } : {}),
        question: clarify.question
      }
    ]
  }, [clarify, providerClarify])
  const activeClarifyQuestion = clarifyQuestions[Math.min(stepIndex, Math.max(0, clarifyQuestions.length - 1))]
  const clarifyChoices = activeClarifyQuestion?.choices ?? []
  const clarifyAllowFreeform = activeClarifyQuestion?.allowFreeform !== false && clarify?.mode !== 'url'
  const clarifyMultiSelect = Boolean(activeClarifyQuestion?.multiSelect && clarifyChoices.length > 0)
  const clarifyCancelAnswer = clarifyChoices.find(choice => choice.trim().toLowerCase() === 'cancel') ?? ''
  const typingClarify = Boolean(
    clarify && !providerClarify && activeClarifyQuestion && (customClarify || (clarifyChoices.length === 0 && clarifyAllowFreeform))
  )

  const dynamicApprovalOptions = approval?.options && approval.options.length > 0 ? approval.options : null
  const opts = approval
    ? isPlanExit
      ? (['once', 'deny'] as const)
      : approval.allowPermanent === false
        ? APPROVAL_OPTS.filter(o => o !== 'always')
        : APPROVAL_OPTS
    : []

  useEffect(() => {
    if (!isPlanExit || !approval?.requestId) {
      setPlanDoc(null)
      setPlanLoading(false)
      return
    }
    if (!gateway) {
      setPlanDoc(null)
      setPlanLoading(false)
      return
    }
    let alive = true
    setPlanDoc(null)
    setPlanLoading(true)
    const sid = ui.sid ?? ui.info?.session_id
    const baseParams = sid ? { session_id: sid } : {}
    void gateway
      .rpc<{ ok?: boolean; artifacts?: unknown[] }>('artifacts.list', baseParams, { reportError: false })
      .then(async listRes => {
        if (!alive) return
        const targetId = listRes?.ok && Array.isArray(listRes.artifacts) ? pickLatestPlanArtifactId(listRes.artifacts) : null
        if (!targetId) return
        const readRes = await gateway.rpc<{ ok?: boolean; artifact?: Record<string, unknown> }>(
          'artifacts.read',
          { ...baseParams, id: targetId },
          { reportError: false }
        )
        if (!alive || !readRes?.ok || !readRes.artifact || typeof readRes.artifact !== 'object') return
        const content = typeof readRes.artifact.content === 'string' ? readRes.artifact.content : ''
        if (!content.trim()) return
        const title = typeof readRes.artifact.title === 'string' && readRes.artifact.title.trim() ? readRes.artifact.title.trim() : 'Plan'
        setPlanDoc({ id: targetId, title, content })
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setPlanLoading(false)
      })
    return () => {
      alive = false
    }
  }, [approval?.requestId, gateway, isPlanExit, ui.info?.session_id, ui.sid])

  const chooseDynamicApprovalOption = useCallback(
    (opt: ApprovalOption) => {
      actions.answerApproval(approvalChoiceForOptionKind(opt.kind), opt.option_id)
    },
    [actions]
  )

  const toggleMultiChoice = useCallback((choice: string) => {
    setSelectedMulti(prev => (prev.includes(choice) ? prev.filter(item => item !== choice) : [...prev, choice]))
  }, [])

  const commitClarifyAnswer = useCallback(
    (value: ClarifyAnswerValue) => {
      if (!activeClarifyQuestion) {
        return
      }
      const nextAnswers: Record<string, ClarifyAnswerValue> = {
        ...collectedAnswers,
        [activeClarifyQuestion.id]: value
      }
      if (stepIndex + 1 < clarifyQuestions.length) {
        setCollectedAnswers(nextAnswers)
        setStepIndex(stepIndex + 1)
        setSel(0)
        setSelectedMulti([])
        setCustomClarify(false)
        return
      }
      if (clarifyQuestions.length > 1) {
        actions.answerClarify(nextAnswers)
        return
      }
      actions.answerClarify(value)
    },
    [actions, activeClarifyQuestion, clarifyQuestions.length, collectedAnswers, stepIndex]
  )

  useKeyboard(event => {
    const name = event.name

    if (secret || sudo) {
      if (name === 'escape') {
        secret ? actions.answerSecret('') : actions.answerSudo('')
      } else if (name === 'return' || name === 'kpenter' || name === 'linefeed') {
        secret ? actions.answerSecret(maskedValue) : actions.answerSudo(maskedValue)
      } else if (name === 'backspace' || name === 'delete') {
        setMaskedValue(value => value.slice(0, -1))
      } else if (!event.ctrl && !event.meta && !event.super && event.sequence >= ' ' && event.sequence.length === 1) {
        setMaskedValue(value => value + event.sequence)
      } else {
        return
      }

      event.preventDefault()
      event.stopPropagation()

      return
    }

    if (approval) {
      // If the user popped the full-screen artifact viewer open to read the plan,
      // let ArtifactOverlay own all keys until they press Esc to return here.
      if (overlay.artifacts) {
        return
      }
      if ((isPageUpKey(event) || isPageDownKey(event)) && !event.shift) {
        approvalScroll.current?.scrollBy(isPageUpKey(event) ? -3 : 3)
        event.preventDefault()
        event.stopPropagation()
        return
      }
      if (isPlanExit && (event.sequence ?? '').toLowerCase() === 'o' && !event.ctrl && !event.meta && !event.super) {
        patchOverlayState({ artifacts: planDoc?.id || true })
        event.preventDefault()
        event.stopPropagation()
        return
      }

      if (dynamicApprovalOptions) {
        const rejectOption =
          dynamicApprovalOptions.find(opt => opt.kind === 'reject_once') ??
          dynamicApprovalOptions.find(opt => opt.kind === 'reject_always')
        const allowOnceOption =
          dynamicApprovalOptions.find(opt => opt.kind === 'allow_once') ??
          dynamicApprovalOptions.find(opt => opt.kind !== 'reject_once' && opt.kind !== 'reject_always')
        const allowAlwaysOption = dynamicApprovalOptions.find(opt => opt.kind === 'allow_always')
        const letter = approvalKeyChoice(event.sequence ?? '')

        if (name === 'escape') {
          rejectOption ? chooseDynamicApprovalOption(rejectOption) : actions.answerApproval('deny')
        } else if (letter === 'deny') {
          rejectOption ? chooseDynamicApprovalOption(rejectOption) : actions.answerApproval('deny')
        } else if (letter === 'once' && allowOnceOption) {
          chooseDynamicApprovalOption(allowOnceOption)
        } else if (letter === 'session' && allowAlwaysOption) {
          chooseDynamicApprovalOption(allowAlwaysOption)
        } else {
          const n = Number.parseInt(event.sequence ?? '', 10)

          if (n >= 1 && n <= dynamicApprovalOptions.length) {
            chooseDynamicApprovalOption(dynamicApprovalOptions[n - 1]!)
          } else if (name === 'up') {
            setSel(s => Math.max(0, s - 1))
          } else if (name === 'down') {
            setSel(s => Math.min(dynamicApprovalOptions.length - 1, s + 1))
          } else if (isAcceptKey(event)) {
            chooseDynamicApprovalOption(dynamicApprovalOptions[sel] ?? dynamicApprovalOptions[0]!)
          } else {
            return
          }
        }

        event.preventDefault()
        event.stopPropagation()

        return
      }

      const letter = approvalKeyChoice(event.sequence ?? '')

      if (name === 'escape') {
        actions.answerApproval('deny')
      } else if (letter && (!isPlanExit || letter !== 'session')) {
        actions.answerApproval(letter)
      } else {
        const n = Number.parseInt(event.sequence ?? '', 10)

        if (n >= 1 && n <= opts.length) {
          actions.answerApproval(opts[n - 1]!)
        } else if (name === 'up') {
          setSel(s => Math.max(0, s - 1))
        } else if (name === 'down') {
          setSel(s => Math.min(opts.length - 1, s + 1))
        } else if (isAcceptKey(event)) {
          actions.answerApproval(opts[sel]!)
        } else {
          return
        }
      }

      event.preventDefault()
      event.stopPropagation()

      return
    }

    if (confirm) {
      const lower = (event.sequence ?? '').toLowerCase()

      if (name === 'escape' || lower === 'n') {
        patchOverlayState({ confirm: null })
        event.preventDefault()
        event.stopPropagation()
      } else if (lower === 'y' || isAcceptKey(event)) {
        patchOverlayState({ confirm: null })
        confirm.onConfirm()
        event.preventDefault()
        event.stopPropagation()
      }

      return
    }

    if (clarify && !providerClarify) {
      if (typingClarify) {
        if (name === 'escape') {
          if (clarifyChoices.length) {
            setCustomClarify(false)
          } else if (stepIndex > 0) {
            setStepIndex(s => Math.max(0, s - 1))
            setSel(0)
            setSelectedMulti([])
          } else {
            actions.answerClarify('')
          }
          event.preventDefault()
          event.stopPropagation()
        }

        return
      }

      if (clarify.mode === 'url' && clarify.url && (event.sequence ?? '').toLowerCase() === 'o') {
        openExternalUrl(clarify.url)
        event.preventDefault()
        event.stopPropagation()
        return
      }

      const maxIdx = clarifyAllowFreeform ? clarifyChoices.length : Math.max(0, clarifyChoices.length - 1)
      const n = Number.parseInt(event.sequence ?? '', 10)

      if (name === 'escape') {
        if (stepIndex > 0) {
          const prevIdx = Math.max(0, stepIndex - 1)
          const prevQuestion = clarifyQuestions[prevIdx]
          const prevAnswer = prevQuestion ? collectedAnswers[prevQuestion.id] : undefined
          setStepIndex(prevIdx)
          setSel(0)
          setSelectedMulti(Array.isArray(prevAnswer) ? prevAnswer : [])
        } else {
          actions.answerClarify(clarifyCancelAnswer)
        }
      } else if (clarifyMultiSelect) {
        if (name === 'space' || event.sequence === ' ') {
          const highlighted = clarifyChoices[sel]
          if (highlighted !== undefined) {
            toggleMultiChoice(highlighted)
          }
        } else if (n >= 1 && n <= clarifyChoices.length) {
          toggleMultiChoice(clarifyChoices[n - 1]!)
        } else if (name === 'up') {
          setSel(s => Math.max(0, s - 1))
        } else if (name === 'down') {
          setSel(s => Math.min(maxIdx, s + 1))
        } else if (isAcceptKey(event)) {
          if (clarifyAllowFreeform && sel === clarifyChoices.length) {
            setCustomClarify(true)
          } else {
            const ordered = clarifyChoices.filter(choice => selectedMulti.includes(choice))
            const chosen = ordered.length > 0 ? ordered : clarifyChoices[sel] ? [clarifyChoices[sel]!] : []
            if (chosen.length > 0) {
              commitClarifyAnswer(chosen)
            }
          }
        } else {
          return
        }
      } else if (n >= 1 && n <= clarifyChoices.length) {
        commitClarifyAnswer(clarifyChoices[n - 1]!)
      } else if (name === 'up') {
        setSel(s => Math.max(0, s - 1))
      } else if (name === 'down') {
        setSel(s => Math.min(maxIdx, s + 1))
      } else if (isAcceptKey(event)) {
        const choice = clarifyChoices[sel]

        if (choice !== undefined) {
          commitClarifyAnswer(choice)
        } else if (clarifyAllowFreeform) {
          setCustomClarify(true)
        }
      } else {
        return
      }

      event.preventDefault()
      event.stopPropagation()
    }
  })

  usePaste(event => {
    if (!secret && !sudo) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    setMaskedValue(value => value + decodePaste(event.bytes))
  })

  useEffect(() => {
    setSel(0)
    setCustomClarify(false)
    setStepIndex(0)
    setCollectedAnswers({})
    setSelectedMulti([])
    setMaskedValue('')
  }, [approval, confirm, clarify, secret, sudo])

  if (approval) {
    const compact = terminalRows < 32 || composerColumns < 76
    const approvalDiffs = approval.diffs?.length ? approval.diffs : approval.diff ? [approval.diff] : []
    const diffPreview = approvalDiffs.length > 0 ? formatApprovalDiffPreview(approvalDiffs, compact ? 6 : 12) : []
    const effectiveCwd = approval.cwd || ui.info?.cwd
    const commandLines = wrapWithContinuation(approval.command, Math.max(1, contentColumnWidth(composerColumns) - 8))
    const descriptionLines = approval.description || effectiveCwd
      ? Math.max(1, Math.ceil(stringWidth(`${approval.description ?? ''}${approval.description && effectiveCwd ? ' · ' : ''}${effectiveCwd ?? ''}`) / Math.max(12, contentColumnWidth(composerColumns) - 8)))
      : 0
    const previewLines =
      commandLines.length +
      descriptionLines +
      (approval.locations?.length ? Math.min(6, approval.locations.length) : 0) +
      (diffPreview.length > 0 ? diffPreview.length + 1 : 0)
    const drawerLimit = inlineDrawerHeightLimit(terminalRows)
    const choiceCount = dynamicApprovalOptions ? dynamicApprovalOptions.length : opts.length
    const footerGap = terminalRows >= 24 ? 1 : 0
    const chromeRows = 2 + choiceCount + (compact ? 1 : 0) + footerGap
    const maxPreviewRows = Math.max(1, drawerLimit - chromeRows)
    const previewHeight = Math.max(1, Math.min(previewLines, maxPreviewRows))
    const footerWidth = Math.max(16, composerColumns - 2)

    if (isPlanExit) {
      const planDrawerLimit = Math.min(28, Math.max(10, Math.floor(terminalRows * 0.58)))
      const planLineEstimate = planDoc
        ? Math.max(4, planDoc.content.split('\n').length + 2)
        : 2
      const planMaxRows = Math.max(3, planDrawerLimit - chromeRows)
      const planPreviewHeight = Math.max(2, Math.min(planLineEstimate, planMaxRows))

      return (
        <InlinePromptPanel accent={t.ds.hairline}>
          <Box flexShrink={0} justifyContent="space-between" width="100%">
            <Text bold color={t.ds.title} wrap="truncate-end">
              Plan ready{planDoc?.title ? ` — ${planDoc.title}` : ''}
            </Text>
            {!compact ? <Text color={t.ds.meta}>o full screen · ⌃b/⌃f scroll</Text> : null}
          </Box>
          <scrollbox ref={approvalScroll} style={{ height: planPreviewHeight, flexShrink: 0, width: '100%' }}>
            <Box flexDirection="column" flexShrink={0} paddingLeft={1} paddingRight={1} width="100%">
              {planDoc ? (
                <StyledMarkdownDoc content={planDoc.content.trimStart()} marginTop={0} t={t} />
              ) : planLoading ? (
                <Text color={t.ds.meta}>Loading plan artifact…</Text>
              ) : (
                <Text color={t.ds.secondary} wrap="wrap">
                  No saved plan artifact found in this session. Press o to open /artifacts, or approve below to exit plan mode.
                </Text>
              )}
            </Box>
          </scrollbox>
          {dynamicApprovalOptions ? (
            <>
              {dynamicApprovalOptions.map((option, index) => {
                const consequence = option.warning || approvalConsequenceForOptionKind(option.kind)
                const active = sel === index
                return (
                  <Box
                    flexShrink={0}
                    justifyContent="space-between"
                    key={option.option_id}
                    onClick={() => chooseDynamicApprovalOption(option)}
                  >
                    <Text bold={active} color={active ? t.color.accent : t.ds.secondary} wrap="truncate-end">
                      <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                      {`${index + 1}. ${option.name}`}
                    </Text>
                    {!compact && consequence ? <Text color={t.ds.meta} wrap="truncate-end">{consequence}</Text> : null}
                  </Box>
                )
              })}
            </>
          ) : (
            <>
              {opts.map((option, index) => {
                const active = sel === index
                const label = option === 'once' || option === 'deny'
                  ? (compact ? PLAN_APPROVAL_COMPACT_LABELS[option] : PLAN_APPROVAL_LABELS[option])
                  : (compact ? APPROVAL_COMPACT_LABELS[option] : APPROVAL_LABELS[option])
                const consequence = option === 'once' || option === 'deny'
                  ? PLAN_APPROVAL_CONSEQUENCE[option]
                  : APPROVAL_CONSEQUENCE[option]
                return (
                  <Box
                    flexShrink={0}
                    justifyContent="space-between"
                    key={option}
                    onClick={() => actions.answerApproval(option)}
                  >
                    <Text bold={active} color={active ? t.color.accent : t.ds.secondary} wrap="truncate-end">
                      <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                      {`${index + 1}. ${label}`}
                    </Text>
                    {!compact ? <Text color={t.ds.meta} wrap="truncate-end">{consequence}</Text> : null}
                  </Box>
                )
              })}
            </>
          )}
          <Box flexShrink={0} marginTop={footerGap} width="100%">
            <KeyboardHintFooter
              optional={[
                { key: 'o', action: 'full plan' },
                { key: '⌃b/⌃f', action: 'scroll' },
                { key: 'y/n', action: 'quick' },
                { key: '↑↓', action: 'choose' },
                { key: 'Enter', action: 'confirm' }
              ]}
              pinned={[{ key: 'Esc', action: 'keep planning' }]}
              t={t}
              width={footerWidth}
            />
          </Box>
        </InlinePromptPanel>
      )
    }

    return (
      <InlinePromptPanel accent={t.ds.hairline}>
        <Text bold color={t.ds.title}>Approve action</Text>
        <scrollbox ref={approvalScroll} style={{ height: previewHeight, flexShrink: 0 }}>
          <Box flexDirection="column" flexShrink={0}>
            {commandLines.map((line, index) => (
              <Text color={t.ds.strong} key={index}>
                {'  '}{line}
              </Text>
            ))}
            {approval.description ? (
              <Text color={t.ds.secondary} wrap="wrap">
                {'  '}{approval.description}
                {effectiveCwd ? ` · ${effectiveCwd}` : ''}
              </Text>
            ) : effectiveCwd ? (
              <Text color={t.ds.meta} wrap="wrap">{'  '}{effectiveCwd}</Text>
            ) : null}
            {approval.locations && approval.locations.length > 0 ? (
              <>
                {approval.locations.slice(0, 6).map((loc, idx) => (
                  <Text color={t.ds.meta} key={idx} wrap="truncate-end">
                    {'  '}{loc.path}{loc.line !== undefined ? `:${loc.line}` : ''}
                  </Text>
                ))}
              </>
            ) : null}
            {diffPreview.length > 0 ? (
              <>
                <Text color={t.ds.caption}>
                  {'  '}{approvalDiffs.length > 1 ? `DIFF PREVIEW (${approvalDiffs.length} files)` : 'DIFF PREVIEW'}
                </Text>
                {diffPreview.map((line, idx) => (
                  <Text
                    color={
                      line.kind === 'add'
                        ? t.color.statusGood
                        : line.kind === 'del'
                          ? t.color.error
                          : line.kind === 'header'
                            ? t.ds.strong
                            : t.ds.meta
                    }
                    key={idx}
                    wrap="truncate-end"
                  >
                    {'  '}{line.text}
                  </Text>
                ))}
              </>
            ) : null}
          </Box>
        </scrollbox>
        {dynamicApprovalOptions ? (
          <>
            {dynamicApprovalOptions.map((option, index) => {
              const consequence = option.warning || approvalConsequenceForOptionKind(option.kind)
              const active = sel === index
              return (
                <Box
                  flexShrink={0}
                  justifyContent="space-between"
                  key={option.option_id}
                  onClick={() => chooseDynamicApprovalOption(option)}
                >
                  <Text bold={active} color={active ? t.color.accent : t.ds.secondary} wrap="truncate-end">
                    <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                    {`${index + 1}. ${option.name}`}
                  </Text>
                  {!compact && consequence ? <Text color={t.ds.meta} wrap="truncate-end">{consequence}</Text> : null}
                </Box>
              )
            })}
            {compact && approvalConsequenceForOptionKind(dynamicApprovalOptions[sel]?.kind ?? '') ? (
              <Text color={t.ds.meta} wrap="wrap">
                {approvalConsequenceForOptionKind(dynamicApprovalOptions[sel]?.kind ?? '')}
              </Text>
            ) : null}
            <Box flexShrink={0} marginTop={footerGap} width="100%">
              <KeyboardHintFooter
                optional={[
                  { key: `1-${dynamicApprovalOptions.length}`, action: 'quick' },
                  { key: '⌃b/⌃f', action: 'page' },
                  { key: '↑↓', action: 'choose' },
                  { key: 'Enter', action: 'confirm' }
                ]}
                pinned={[{ key: 'Esc', action: 'deny' }]}
                t={t}
                width={footerWidth}
              />
            </Box>
          </>
        ) : (
          <>
            {opts.map((option, index) => {
              const active = sel === index
              return (
                <Box
                  flexShrink={0}
                  justifyContent="space-between"
                  key={option}
                  onClick={() => actions.answerApproval(option)}
                >
                  <Text bold={active} color={active ? t.color.accent : t.ds.secondary} wrap="truncate-end">
                    <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                    {`${index + 1}. ` + (compact ? APPROVAL_COMPACT_LABELS[option] : APPROVAL_LABELS[option])}
                  </Text>
                  {!compact ? <Text color={t.ds.meta} wrap="truncate-end">{APPROVAL_CONSEQUENCE[option]}</Text> : null}
                </Box>
              )
            })}
            <Box flexShrink={0} marginTop={footerGap} width="100%">
              <KeyboardHintFooter
                optional={[
                  { key: 'y/a/n', action: 'quick' },
                  { key: '⌃b/⌃f', action: 'page' },
                  { key: '↑↓', action: 'choose' },
                  { key: 'Enter', action: 'confirm' }
                ]}
                pinned={[{ key: 'Esc', action: 'deny' }]}
                t={t}
                width={footerWidth}
              />
            </Box>
          </>
        )}
      </InlinePromptPanel>
    )
  }

  if (confirm) {
    const accent = confirm.danger ? t.color.error : t.color.warn

    return (
      <InlinePromptPanel accent={accent}>
        <Text bold color={accent}>
          {confirm.title}
        </Text>
        {confirm.detail ? (
          <>
            <PromptPanelGap />
            <Text color={t.color.text} wrap="wrap">
              {confirm.detail}
            </Text>
          </>
        ) : null}
        <PromptPanelGap />
        <KeyboardHintFooter
          optional={[{ key: 'y/enter', action: 'confirm' }]}
          pinned={[{ key: 'n/esc', action: 'cancel' }]}
          t={t}
          width={Math.max(16, composerColumns - 2)}
        />
      </InlinePromptPanel>
    )
  }

  if (clarify && !providerClarify && activeClarifyQuestion) {
    const visibleChoices = clarifyAllowFreeform ? [...clarifyChoices, 'Other (type your answer)'] : clarifyChoices
    return (
      <InlinePromptPanel accent={t.ds.hairline}>
        {clarifyQuestions.length > 1 ? (
          <Text color={t.color.accent}>
            {`Question ${stepIndex + 1} of ${clarifyQuestions.length}`}
          </Text>
        ) : null}
        <Text bold color={t.ds.title} wrap="wrap">
          {activeClarifyQuestion.question}
        </Text>
        {clarify.mode === 'url' && clarify.url ? (
          <Text color={t.color.accent} wrap="wrap">
            {`  URL: ${clarify.url}`}
          </Text>
        ) : null}
        {typingClarify ? (
          <>
            <Box backgroundColor={t.color.statusBg} paddingX={1} paddingY={0}>
              <Text color={t.color.accent}>{`${t.brand.prompt} `}</Text>
              <textarea
                cursorColor={t.color.accent}
                cursorStyle={{ blinking: true, style: 'line' }}
                focused
                focusedTextColor={t.color.text}
                keyBindings={TEXTAREA_KEY_BINDINGS}
                maxHeight={6}
                minHeight={1}
                onSubmit={() => {
                  const answer = clarifyRef.current?.plainText.trim() ?? ''

                  if (answer) {
                    if (clarifyMultiSelect) {
                      const combined = [...clarifyChoices.filter(choice => selectedMulti.includes(choice)), answer]
                      commitClarifyAnswer([...new Set(combined)])
                    } else {
                      commitClarifyAnswer(answer)
                    }
                    clarifyRef.current?.clear()
                  }
                }}
                placeholder={activeClarifyQuestion.placeholder || 'Type your answer…'}
                placeholderColor={t.color.muted}
                ref={clarifyRef}
                style={{ flexGrow: 1, flexShrink: 0 }}
                wrapMode="word"
              />
            </Box>
            <Box flexShrink={0} marginTop={terminalRows >= 24 ? 1 : 0} width="100%">
              <KeyboardHintFooter
                optional={[
                  { key: 'enter', action: 'send' },
                  { key: 'shift+enter', action: 'newline' }
                ]}
                pinned={[{ key: 'esc', action: clarifyChoices.length || stepIndex > 0 ? 'back' : 'cancel' }]}
                t={t}
                width={Math.max(16, composerColumns - 2)}
              />
            </Box>
          </>
        ) : (
          <>
            {visibleChoices.map((choice, i) => {
              const isOther = clarifyAllowFreeform && i === clarifyChoices.length
              const checked = !isOther && selectedMulti.includes(choice)
              const active = sel === i
              const checkbox = clarifyMultiSelect && !isOther ? (checked ? '[x] ' : '[ ] ') : ''
              return (
                <Box
                  key={i}
                  onClick={() => {
                    if (isOther) {
                      setCustomClarify(true)
                    } else if (clarifyMultiSelect) {
                      toggleMultiChoice(choice)
                    } else {
                      commitClarifyAnswer(choice)
                    }
                  }}
                >
                  <Text bold={active} color={active ? t.color.accent : t.ds.secondary} wrap="wrap">
                    <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>
                    {`${i + 1}. ${checkbox}${choice}`}
                  </Text>
                </Box>
              )
            })}
            <Box flexShrink={0} marginTop={terminalRows >= 24 ? 1 : 0} width="100%">
              <KeyboardHintFooter
                optional={
                  clarifyMultiSelect
                    ? [
                        { key: '↑/↓', action: 'move' },
                        { key: `space/1-${clarifyChoices.length}`, action: 'toggle' },
                        { key: 'enter', action: 'confirm' }
                      ]
                    : [
                        ...(clarify.mode === 'url' && clarify.url ? [{ key: 'o', action: 'open link' }] : []),
                        { key: '↑/↓', action: 'select' },
                        { key: `1-${clarifyChoices.length}`, action: 'quick' },
                        { key: 'enter', action: 'confirm' }
                      ]
                }
                pinned={[{ key: 'esc', action: stepIndex > 0 ? 'back' : 'cancel' }]}
                t={t}
                width={Math.max(16, composerColumns - 2)}
              />
            </Box>
          </>
        )}
      </InlinePromptPanel>
    )
  }

  if (secret || sudo) {
    return (
      <InlinePromptPanel accent={t.color.warn}>
        <Text bold color={t.color.warn}>
          {secret?.prompt ?? 'sudo password required'}
        </Text>
        {secret ? <Text color={t.color.muted}>for {secret.envVar}</Text> : null}
        <Text color={maskedValue.length > 0 ? t.color.text : t.color.muted}>
          <Span color={t.color.accent}>{`${t.brand.prompt} `}</Span>
          {maskedValue.length > 0 ? '•'.repeat(Math.min(maskedValue.length, 48)) : secret ? 'Type secret…' : 'Type password…'}
        </Text>
        <Box flexShrink={0} marginTop={terminalRows >= 24 ? 1 : 0} width="100%">
          <KeyboardHintFooter
            optional={[{ key: 'enter', action: 'submit' }]}
            pinned={[{ key: 'esc/ctrl+c', action: 'cancel' }]}
            t={t}
            width={Math.max(16, composerColumns - 2)}
          />
        </Box>
      </InlinePromptPanel>
    )
  }

  return null
}

// ── Composer ───────────────────────────────────────────────────────────────

/** Queued follow-ups remain attached to the composer. */
function QueuePanel({ composer }: Pick<AppLayoutProps, 'composer'>) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()

  if (!composer.queuedDisplay.length) {
    return null
  }

  // Below 24 rows the queue would eat the transcript (at 40x18 it left zero
  // rows of conversation). Collapse to one line; the editing row still shows
  // in full so ↑ edit stays legible. The Enter/Esc meaning is stated ONCE, by
  // the composer footer (busyInputLabels) — this panel used to print its own
  // contradicting "Enter send now · Esc cancel" directly above it.
  if (height < 24) {
    const editing = composer.queueEditIdx === null ? undefined : composer.queuedDisplay[composer.queueEditIdx]

    return (
      <Box backgroundColor={t.color.completionBg} flexShrink={0} paddingX={2}>
        <Text color={editing === undefined ? t.color.muted : t.color.accent} wrap="truncate-end">
          {editing === undefined
            ? `→ ${composer.queuedDisplay.length} queued · ${composer.queuedDisplay[composer.queuedDisplay.length - 1] ?? ''}`
            : `✎ ${editing}`}
        </Text>
      </Box>
    )
  }

  return (
    <Box backgroundColor={t.color.completionBg} flexDirection="column" flexShrink={0} paddingX={2}>
      {composer.queuedDisplay.map((message, index) => (
        <Text color={index === composer.queueEditIdx ? t.color.accent : t.color.text} key={index} wrap="truncate-end">
          {index === composer.queueEditIdx ? '✎ ' : '→ '}
          {message}
        </Text>
      ))}
    </Box>
  )
}

/** Pending /image attachments indicator: clean AGY-style line above the textarea. */
export function AttachmentsPanel() {
  const attachments = useStore($attachments)
  const t = useStore($uiTheme)
  const [expanded, setExpanded] = useState(false)

  if (!attachments.length) {
    return null
  }

  return (
    <Box flexDirection="column" flexShrink={0} paddingX={1}>
      <Box flexShrink={0} onClick={() => setExpanded(open => !open)}>
        <Text color={t.color.muted} wrap="truncate-end">
          <Span color={t.color.accent}>{expanded ? '▾ ' : '▸ '}</Span>
          <Span color={t.ds.secondary}>{formatAttachmentSummary(attachments)}</Span>
          <Span color={t.ds.caption}>{'  (/image clear to drop)'}</Span>
        </Text>
      </Box>
      {expanded
        ? attachments.map((item, idx) => (
            <Text color={t.ds.caption} key={`${item.path}:${idx}`} wrap="truncate-end">
              {`  ${item.name} · ${formatAttachmentBytes(item.size)} · ${item.mediaType}`}
            </Text>
          ))
        : null}
    </Box>
  )
}

/**
 * Clean a subagent activity note for the single-line `ComposerLiveDock`:
 * extracts concise command/path/query text from JSON tool payloads and strips
 * raw `{...}` JSON objects so the dock never dumps raw JSON blobs.
 */
export function summarizeLiveDockDetail(raw: string): string {
  const collapsed = raw.replace(/\s+/g, ' ').trim()
  if (!collapsed) {
    return ''
  }

  const braceIdx = collapsed.indexOf('{')
  if (braceIdx < 0) {
    return collapsed
  }

  const prefix = collapsed.slice(0, braceIdx).replace(/[\s:\-–—]+$/, '').trim()
  const jsonTail = collapsed.slice(braceIdx).trim()

  try {
    const parsed: unknown = JSON.parse(jsonTail)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const obj = parsed as Record<string, unknown>
      let summary = ''
      if (Array.isArray(obj.command)) {
        summary = obj.command.map(part => String(part)).join(' ').trim()
      } else if (typeof obj.command === 'string') {
        summary = obj.command.trim()
      } else if (typeof obj.cmd === 'string') {
        summary = obj.cmd.trim()
      } else if (typeof obj.path === 'string') {
        summary = obj.path.trim()
      } else if (typeof obj.file_path === 'string') {
        summary = obj.file_path.trim()
      } else if (typeof obj.file === 'string') {
        summary = obj.file.trim()
      } else if (typeof obj.pattern === 'string') {
        summary = obj.pattern.trim()
      } else if (typeof obj.query === 'string') {
        summary = obj.query.trim()
      } else if (typeof obj.summary === 'string') {
        summary = obj.summary.trim()
      } else if (typeof obj.message === 'string') {
        summary = obj.message.trim()
      }
      if (summary) {
        return prefix ? `${prefix} ${summary}` : summary
      }
    }
  } catch {
    // Truncated or non-JSON brace payload — drop the raw tail below.
  }

  return prefix
}

function cleanSwarmDockPostPreview(raw: string): string {
  return raw
    .replace(/^\s*\|?\s*[-:]+\s*(?:\|\s*[-:]+\s*)+\|?\s*$/gm, ' ')
    .replace(/^\s*#{1,6}\s+/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/```[^\n]*/g, ' ')
    .replace(/`+/g, '')
    .replace(/\*\*|__/g, '')
    .replace(/\s+#{1,6}\s+/g, ' ')
    .replace(/\s*\|\s*/g, ' · ')
    .replace(/\s+/g, ' ')
    .trim()
}

function parseTimestampMs(raw?: number | string): number | null {
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
    return raw < 1e12 ? raw * 1000 : raw
  }
  if (typeof raw === 'string' && raw.trim()) {
    const parsed = Date.parse(raw)
    if (Number.isFinite(parsed) && parsed > 0) {
      return parsed
    }
  }
  return null
}

function activeSwarmWorkersForDock(
  swarmStatus: ReturnType<typeof getSwarmSliceForSession>['status'],
  activeSubagents: ReadonlyArray<{ id?: string; name?: string; title?: string }>
) {
  if (!swarmStatus?.active || !swarmStatus.members.length) {
    return []
  }
  const seen = new Set<string>()
  for (const agent of activeSubagents) {
    if (agent.id) seen.add(agent.id.trim().toLowerCase())
    if (agent.name) seen.add(agent.name.trim().toLowerCase())
    if (agent.title) seen.add(agent.title.trim().toLowerCase())
  }
  return swarmStatus.members.filter(member => {
    if (member.role === 'coordinator' || member.killed || member.state !== 'working') {
      return false
    }
    const nameKey = member.name.trim().toLowerCase()
    const convKey = member.conversation_id?.trim().toLowerCase()
    if (nameKey && seen.has(nameKey)) return false
    if (convKey && seen.has(convKey)) return false
    return true
  })
}

/**
 * Compact Live Swarm + Subagent + Background Task Dock inside the composer band
 * (below input, above bottom edge-to-edge hairline). Returns null (0 rows) when idle.
 */
function ComposerLiveDock({
  activityNow,
  activityRows
}: {
  activityNow: number
  activityRows: readonly ActivityRow[]
}) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const swarmStore = useStore($swarmStore)
  const subagents = useTurnSelector(state => state.subagents)
  const sid = ui.sid ?? ui.info?.session_id
  const swarmSlice = getSwarmSliceForSession(swarmStore, sid)
  const swarmStatus = swarmSlice.status
  const swarmCounts = swarmStatus?.active ? summarizeSwarmCounts(swarmStatus) : null
  const hasSwarm = Boolean(swarmStatus?.active && swarmCounts)
  const swarmWorking = Boolean(swarmCounts && swarmCounts.working > 0)

  // Only keep actively running/input subagents prominently displayed in the dock.
  const activeAgents = useMemo(() => {
    if (!subagents.length) return []
    const active = subagents.filter(agent => {
      const group = agentGroup(agent.status)
      return group === 'input' || group === 'working'
    })
    return [...active].sort((a, b) => (agentGroup(a.status) === 'input' ? 0 : 1) - (agentGroup(b.status) === 'input' ? 0 : 1))
  }, [subagents])

  const workingSwarmWorkers = useMemo(
    () => activeSwarmWorkersForDock(swarmStatus, activeAgents),
    [activeAgents, swarmStatus]
  )

  const maxTaskRows = height < 20 ? 1 : height < 28 ? 2 : 3
  const backgroundTasks = useMemo(
    () => selectDockBackgroundTasks(activityRows, activityNow, maxTaskRows),
    [activityNow, activityRows, maxTaskRows]
  )

  const swarmHead = Math.max(swarmStatus?.head ?? 0, swarmSlice.head)
  const swarmDismissKey = hasSwarm && swarmStatus ? `${sid ?? ''}:${swarmHead}:${swarmCounts?.working ?? 0}:${swarmCounts?.waiting ?? 0}` : ''
  const [dismissedSwarmKey, setDismissedSwarmKey] = useState<string | null>(null)
  const swarmDismissed = !swarmWorking && Boolean(swarmDismissKey) && dismissedSwarmKey === swarmDismissKey

  useKeyboard(event => {
    if (
      event.name !== 'x' ||
      !(event.meta || event.option) ||
      event.ctrl ||
      event.super ||
      overlayBlocksBackgroundHotkeys($overlayState.get())
    ) {
      return
    }
    if (!hasSwarm || swarmWorking || !swarmDismissKey) {
      return
    }
    event.preventDefault()
    event.stopPropagation()
    setDismissedSwarmKey(swarmDismissKey)
  })

  const showSwarmRow = hasSwarm && !swarmDismissed
  const hasWorkingAgent = workingSwarmWorkers.length > 0 || activeAgents.some(agent => agentGroup(agent.status) === 'working')
  const dockTick = useShimmerTick((showSwarmRow && swarmWorking) || hasWorkingAgent)
  if (!showSwarmRow && !workingSwarmWorkers.length && !activeAgents.length && !backgroundTasks.visible.length) {
    return null
  }

  const now = Date.now()
  const dockCols = Math.max(24, Math.floor(width) - 2)
  const maxAgents = height < 20 ? (showSwarmRow ? 0 : 1) : height < 28 ? 2 : 4

  type DockAgentRow = {
    readonly detail: string
    readonly dotColor: string
    readonly elapsed: string
    readonly heading: string
    readonly key: string
    readonly onClick: () => void
    readonly working: boolean
  }

  const combinedRows: DockAgentRow[] = [
    ...workingSwarmWorkers.map(member => {
      const activitySnap = swarmSlice.activities[member.name]
      const rawActivity =
        activitySnap?.summary?.trim() ||
        member.current_activity?.trim() ||
        'Working'
      const detail = summarizeLiveDockDetail(rawActivity) || 'Working'
      const ts =
        parseTimestampMs(activitySnap?.updated_at) ??
        parseTimestampMs(member.parked_since) ??
        parseTimestampMs(member.last_post_time)
      const elapsed = ts !== null && now >= ts ? telemetryDuration(now - ts) : ''
      return {
        detail,
        dotColor: t.color.warn,
        elapsed,
        heading: `Agent(worker: ${member.name})`,
        key: `swarm-worker:${member.name}`,
        onClick: () => openOverlayIfUnblocked({ swarm: true }),
        working: true
      }
    }),
    ...activeAgents.map(agent => {
      const group = agentGroup(agent.status)
      const working = group === 'working'
      const dotColor = group === 'failed' ? t.color.error : working || group === 'input' ? t.color.warn : t.color.ok
      const role = agent.agentType?.trim()
      const displayName = agent.title || agent.name
      const heading = role ? `Agent(${role}: ${displayName})` : `Agent(${displayName})`
      const rawNote = agent.notes.at(-1)
      const cleanedNote = rawNote ? summarizeLiveDockDetail(rawNote) : ''
      const detail = cleanedNote || summarizeLiveDockDetail(agent.goal || '') || (agent.status || '').trim()
      const elapsed = agent.startedAt ? telemetryDuration(Math.max(0, now - agent.startedAt)) : ''
      return {
        detail,
        dotColor,
        elapsed,
        heading,
        key: agent.id,
        onClick: () => openOverlayIfUnblocked({ agents: true, agentsInspectId: agent.id }),
        working
      }
    })
  ]

  const visibleRows = combinedRows.slice(0, maxAgents)
  const hiddenAgents = Math.max(0, combinedRows.length - visibleRows.length)

  const latestPost = swarmSlice.messages.at(-1)
  const latestPostText = latestPost ? cleanSwarmDockPostPreview(latestPost.text) : ''
  const latestPostPreview = latestPost && latestPostText ? `${latestPost.agent}: ${latestPostText}` : ''
  const swarmTitleText = `Swarm(${swarmStatus?.title.trim() || 'Immortals'})`
  const swarmTail = swarmWorking
    ? ` · ${swarmHead} posts · alt+s board`
    : ` · ${swarmHead} posts · alt+s board · alt+x dismiss`
  const swarmSummaryBudget = Math.max(12, dockCols - stringWidth(`${GLYPH.state} ${swarmTitleText}  ${swarmTail}`))
  const rawSwarmSummary = swarmWorking
    ? latestPostPreview ||
      swarmStatus?.overview?.summary?.trim() ||
      (swarmCounts ? `${swarmCounts.working} working · ${swarmCounts.waiting} waiting` : '')
    : 'Done'
  const swarmSummary = rawSwarmSummary ? truncateEnd(rawSwarmSummary, swarmSummaryBudget) : ''

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={height >= 24 ? 1 : 0} paddingX={1} width="100%">
      {showSwarmRow && swarmStatus && swarmCounts ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ swarm: true })} width="100%">
          <Text wrap="truncate-end">
            <Span color={swarmWorking ? t.color.warn : t.color.ok}>{`${GLYPH.state} `}</Span>
            <Span bold color={t.ds.title}>{swarmTitleText}</Span>
            {swarmSummary ? (
              swarmWorking ? (
                <ShimmerText active t={t} text={`  ${swarmSummary}`} tick={dockTick} />
              ) : (
                <Span color={t.ds.meta}>{`  ${swarmSummary}`}</Span>
              )
            ) : null}
            <Span color={t.ds.caption}>{swarmTail}</Span>
          </Text>
        </Box>
      ) : null}
      {visibleRows.map(row => (
        <Box flexShrink={0} key={row.key} onClick={row.onClick} width="100%">
          <Text wrap="truncate-end">
            <Span color={row.dotColor}>{`${GLYPH.state} `}</Span>
            <Span bold={row.working} color={t.ds.title}>{row.heading}</Span>
            {row.detail ? (
              row.working ? (
                <ShimmerText active t={t} text={`  ${row.detail}`} tick={dockTick} />
              ) : (
                <Span color={t.ds.meta}>{`  ${row.detail}`}</Span>
              )
            ) : null}
            {row.elapsed ? <Span color={t.ds.caption}>{` · ${row.elapsed}`}</Span> : null}
          </Text>
        </Box>
      ))}
      {hiddenAgents > 0 ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ agents: true })}>
          <Text color={t.ds.caption} wrap="truncate-end">{`↓ ${hiddenAgents} more`}</Text>
        </Box>
      ) : null}
      {backgroundTasks.visible.map(task => {
        const toneColor = task.tone === 'failed' ? t.color.error : task.tone === 'done' ? t.color.ok : t.color.warn
        const clockPrefix = task.clock ? `${task.clock} ` : ''
        const stateSuffix = ` ${task.stateLabel}`
        const commandBudget = Math.max(
          10,
          dockCols - stringWidth(`${GLYPH.state} ${clockPrefix}${stateSuffix}`)
        )
        const commandText = truncateEnd(task.command, commandBudget)
        return (
          <Box flexShrink={0} key={`bg-task:${task.id}`} onClick={() => openOverlayIfUnblocked({ activity: true })} width="100%">
            <Text wrap="truncate-end">
              <Span color={toneColor}>{`${GLYPH.state} `}</Span>
              {clockPrefix ? <Span color={t.ds.meta}>{clockPrefix}</Span> : null}
              <Span color={t.color.accent}>{commandText}</Span>
              <Span color={toneColor}>{stateSuffix}</Span>
            </Text>
          </Box>
        )
      })}
      {backgroundTasks.hiddenCount > 0 ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ activity: true })}>
          <Text color={t.ds.caption} wrap="truncate-end">{`↓ ${backgroundTasks.hiddenCount} more task(s) · /activity`}</Text>
        </Box>
      ) : null}
    </Box>
  )
}

export function Composer({
  composer,
  inlineDrawer
}: Pick<AppLayoutProps, 'composer'> & { inlineDrawer?: ReactNode }) {
  const ui = useStore($uiState)
  const isBlocked = useStore($isBlocked)
  const t = useStore($uiTheme)
  const swarmStore = useStore($swarmStore)
  const subagents = useTurnSelector(state => state.subagents)
  const ref = useRef<TextareaRenderable | null>(null)

  // Share the live textarea with the global double-space refocus gesture.
  useEffect(() => {
    registerComposerFocusTarget(ref.current)
    return () => registerComposerFocusTarget(null)
  }, [])

  const { height: terminalRows } = useTerminalDimensions()
  const rawModel = ui.info?.model?.trim() ?? ''
  const modelLabel = rawModel ? configuredModelLabel(rawModel) : 'choose model (/provider)'
  const effort = ui.info?.reasoning_effort?.trim() ?? ''
  const { max: ctxMax, used: ctxUsed } = usageCounts(ui.usage)
  const ctxPercent = ctxMax > 0 ? Math.min(100, Math.round((ctxUsed / ctxMax) * 100)) : null
  const ctxLabel = ctxPercent !== null && ctxPercent > 0 ? `${ctxPercent}% ctx` : ''
  const activeSubagents = subagents.filter(a => {
    const g = agentGroup(a.status)
    return g === 'working' || g === 'input'
  })
  const composerSwarmStatus = getSwarmSliceForSession(swarmStore, ui.sid ?? ui.info?.session_id).status
  const activeSwarmWorkerCount = activeSwarmWorkersForDock(composerSwarmStatus, activeSubagents).length
  const activity = useActivity(ui.sid ?? ui.info?.session_id ?? null)
  const activeTaskCount = useMemo(
    () => selectDockBackgroundTasks(activity.rows, activity.now, 0).activeCount,
    [activity.now, activity.rows]
  )
  const taskLabel = activeTaskCount > 0 ? `${activeTaskCount} task(s) · /activity` : ''
  const activeSubagentCount = activeSubagents.length + activeSwarmWorkerCount
  const subagentLabel = activeSubagentCount > 0 ? `${activeSubagentCount} subagent(s)` : ''
  const modeDisplay = composerModeDisplay(ui.info?.mode, ui.info?.permission_mode)
  const modeColor =
    modeDisplay.tone === 'warn' ? t.color.warn : modeDisplay.tone === 'accent' ? t.color.accent : t.ds.secondary

  const syncInputSelection = useCallback(() => {
    const textarea = ref.current

    if (!textarea || isBlocked) {
      setInputSelection(null)

      return
    }

    const cursor = textarea.cursorOffset

    setInputSelection({
      clear: () => {},
      collapseToEnd: () => {
        if (ref.current) {
          ref.current.cursorOffset = ref.current.plainText.length
        }
      },
      end: cursor,
      start: cursor,
      value: textarea.plainText
    })
  }, [isBlocked])

  useEffect(() => {
    const textarea = ref.current

    if (textarea && textarea.plainText !== composer.input) {
      textarea.setText(composer.input)
      textarea.cursorOffset = composer.input.length
    }

    syncInputSelection()
  }, [composer.input, syncInputSelection])

  useEffect(() => () => setInputSelection(null), [])

  const applyDraft = useCallback(
    (value: string, cursor = value.length) => {
      const textarea = ref.current

      if (textarea && textarea.plainText !== value) {
        textarea.setText(value)
      }

      if (textarea) {
        textarea.cursorOffset = Math.max(0, Math.min(cursor, value.length))
      }

      composer.updateInput(value)
      syncInputSelection()
    },
    [composer, syncInputSelection]
  )

  const applyPasteResult = useCallback(
    (result: null | { cursor: number; value: string }, captured: { cursor: number; value: string }) => {
      const textarea = ref.current

      if (!result || !textarea) {
        return
      }

      const rebased = rebasePasteResult(captured, result, {
        cursor: textarea.cursorOffset,
        value: textarea.plainText
      })

      applyDraft(rebased.value, rebased.cursor)
    },
    [applyDraft]
  )

  const onSubmit = () => {
    const value = ref.current?.plainText ?? ''
    // A completion the user cannot see must never replace their draft: at
    // <= 19 rows the menu is not painted, so Enter submits what was typed.
    const row = isCompletionMenuVisible(terminalRows) ? composer.completions[composer.compIdx] : undefined
    const completion = completionToApplyOnSubmit(value, row?.text, composer.compReplace)

    if (completion !== null) {
      applyDraft(completion)

      return
    }

    composer.submit(value)
    ref.current?.clear()
    composer.updateInput('')
    syncInputSelection()
  }

  const onContentChange = () => {
    composer.updateInput(ref.current?.plainText ?? '')
    syncInputSelection()
  }

  usePaste((event) => {
    const textarea = ref.current

    if (isBlocked || !textarea) {
      return
    }

    event.preventDefault()
    event.stopPropagation()

    const value = textarea.plainText
    const cursor = textarea.cursorOffset

    void Promise.resolve(
      composer.handleTextPaste({ bracketed: true, cursor, hotkey: false, text: decodePaste(event.bytes), value })
    ).then((result) => applyPasteResult(result, { cursor, value }))
  })

  // Ctrl+V smart paste: terminals only deliver Cmd+V / bracketed paste when
  // the clipboard carries TEXT — an image-only clipboard produces no event at
  // all, so a chord the TUI can actually receive is the only way to paste
  // images. The hotkey path pastes clipboard text normally and attaches a
  // clipboard image (with visible feedback) when there is no usable text.
  useKeyboard((event) => {
    if (event.name !== 'v' || !event.ctrl || event.meta || event.super || event.shift) {
      return
    }

    const textarea = ref.current

    if (isBlocked || !textarea) {
      return
    }

    event.preventDefault()

    const value = textarea.plainText
    const cursor = textarea.cursorOffset

    void Promise.resolve(composer.handleTextPaste({ bracketed: false, cursor, hotkey: true, text: '', value })).then(
      (result) => applyPasteResult(result, { cursor, value })
    )
  })

  // Say what Enter will actually do. The mode is configurable and defaults to
  // steer, so a hardcoded "queue" label misreported the common case.
  const busyLabels = busyInputLabels(ui.busyInputMode, composer.queuedDisplay.length, composer.queueEditIdx !== null)
  const completionsOpen = !ui.busy && composer.completions.length > 0 && isCompletionMenuVisible(terminalRows)
  const statusBudget = Math.max(10, composer.cols - 2)
  const busyLeftShort = composer.queueEditIdx !== null ? 'esc to cancel edit' : 'esc to cancel'
  const busyLeftFull = composer.queuedDisplay.length > 0 && composer.queueEditIdx === null
    ? 'esc to cancel · ↑ edit'
    : busyLeftShort
  const statusPlan = planComposerStatusBar({
    width: statusBudget,
    mode: modeDisplay,
    model: modelLabel,
    reasoning: effort,
    subagentLabel,
    taskLabel,
    ctxLabel,
    busy: ui.busy,
    busyLeftFull,
    busyLeftShort
  })

  const rightSegments: Array<{ key: string; text: string; color: string; onMouseDown?: () => void }> = []
  if (statusPlan.showMode) {
    rightSegments.push({
      key: 'mode',
      text: modeDisplay.label,
      color: modeColor,
      onMouseDown: () => openOverlayIfUnblocked({ agentSettings: true })
    })
  }
  if (statusPlan.showModel) {
    rightSegments.push({
      key: 'model',
      text: modelLabel,
      color: rawModel ? t.ds.meta : t.color.warn,
      onMouseDown: () => openOverlayIfUnblocked({ modelPicker: true })
    })
  }
  if (statusPlan.showReasoning && effort) {
    rightSegments.push({
      key: 'reasoning',
      text: effort,
      color: t.ds.meta,
      onMouseDown: () => openOverlayIfUnblocked({ reasoningPicker: true })
    })
  }
  if (statusPlan.showSubagents && subagentLabel) {
    rightSegments.push({
      key: 'subagents',
      text: subagentLabel,
      color: t.ds.meta,
      onMouseDown: () => openOverlayIfUnblocked({ agents: true })
    })
  }
  if (statusPlan.showTasks && taskLabel) {
    rightSegments.push({
      key: 'tasks',
      text: taskLabel,
      color: t.ds.meta,
      onMouseDown: () => openOverlayIfUnblocked({ activity: true })
    })
  }
  if (statusPlan.showCtx && ctxLabel) {
    rightSegments.push({
      key: 'ctx',
      text: ctxLabel,
      color: ctxPercent !== null && ctxPercent >= 50 ? ctxBarColor(ctxPercent, t) : t.ds.caption,
      onMouseDown: () => openOverlayIfUnblocked({ contextInspector: true })
    })
  }

  return (
    <Box backgroundColor={t.color.statusBg} flexDirection="column" flexShrink={0} width="100%">
      {inlineDrawer ? null : <LiveProgressPill cols={composer.cols} />}
      {inlineDrawer ? null : <ComposerTaskSummary />}
      {/* Edge-to-edge crisp top and bottom horizontal hairlines framing the input + live dock. */}
      <Box flexDirection="column" flexShrink={0} width="100%">
        <box height={1} width="100%" flexShrink={0} border={['top']} borderColor={t.ds.hairline} />
        <QueuePanel composer={composer} />
        <AttachmentsPanel />
        <Box
          alignItems="flex-start"
          backgroundColor={t.color.statusBg}
          flexDirection="row"
          flexShrink={0}
          gap={1}
          minHeight={1}
          paddingX={1}
        >
          <Text color={t.color.accent}>{t.brand.prompt}</Text>
          <Box flexGrow={1} flexShrink={1} minWidth={1}>
            <textarea
              cursorColor={t.color.accent}
              cursorStyle={{ blinking: true, style: 'line' }}
              focused={!isBlocked}
              focusedBackgroundColor={t.color.statusBg}
              focusedTextColor={t.color.text}
              keyBindings={TEXTAREA_KEY_BINDINGS}
              maxHeight={10}
              minHeight={1}
              onContentChange={onContentChange}
              onCursorChange={syncInputSelection}
              onSubmit={onSubmit}
              placeholder={ui.busy ? busyLabels.placeholder : 'Ask anything, or / for commands'}
              placeholderColor={t.color.muted}
              ref={ref}
              style={{ flexGrow: 1, flexShrink: 0 }}
              textColor={t.color.text}
              wrapMode="word"
            />
          </Box>
        </Box>
        {inlineDrawer ? null : <ComposerLiveDock activityNow={activity.now} activityRows={activity.rows} />}
        <box height={1} width="100%" flexShrink={0} border={['bottom']} borderColor={t.ds.hairline} />
        {inlineDrawer ? (
          <Box
            flexDirection="column"
            flexShrink={0}
            maxHeight={inlineDrawerHeightLimit(terminalRows)}
            overflow="hidden"
            width="100%"
          >
            {inlineDrawer}
          </Box>
        ) : (
          <CompletionMenu
            compIdx={composer.compIdx}
            completions={composer.completions}
            query={activeToken(composer.input)}
            width={Math.max(10, composer.cols)}
          />
        )}
        {(inlineDrawer || completionsOpen) && terminalRows >= 24 ? (
          <box height={1} width="100%" flexShrink={0} border={['bottom']} borderColor={t.ds.divider} />
        ) : null}
        <Box
          alignItems="center"
          flexDirection="row"
          flexShrink={0}
          gap={2}
          height={1}
          justifyContent="space-between"
          overflow="hidden"
          paddingX={1}
          width="100%"
        >
          {completionsOpen ? (
            <KeyboardHintFooter
              optional={[
                { key: '↑↓', action: 'navigate' },
                { key: 'Tab', action: 'accept' }
              ]}
              pinned={[{ key: 'Esc', action: 'dismiss' }]}
              t={t}
              width={statusBudget}
            />
          ) : (
            <>
              <Box alignItems="center" flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
                {statusPlan.leftText ? (
                  <Text color={t.ds.meta} wrap="truncate-end">
                    {statusPlan.leftText}
                  </Text>
                ) : null}
                {inlineDrawer || activity.error ? (
                  <BackgroundStatus gapBefore={statusPlan.leftText ? 2 : 0} leadingSeparator={false} sessionId={ui.sid} t={t} />
                ) : null}
              </Box>
              {rightSegments.length > 0 ? (
                <Box alignItems="center" flexDirection="row" flexShrink={0} justifyContent="flex-end" overflow="hidden">
                  {rightSegments.map((seg, index) => (
                    <Box
                      flexShrink={seg.key === 'model' ? 1 : 0}
                      key={seg.key}
                      {...(seg.onMouseDown ? { onMouseDown: seg.onMouseDown } : {})}
                    >
                      <Text wrap="truncate-end">
                        <Span color={seg.color}>{seg.text}</Span>
                        {index < rightSegments.length - 1 ? <Span color={t.ds.separator}>{' · '}</Span> : null}
                      </Text>
                    </Box>
                  ))}
                </Box>
              ) : null}
            </>
          )}
        </Box>
        {ui.info?.local_provider_label ? (
          <Box flexShrink={0} paddingX={1}>
            <Text color={t.ds.meta} wrap="truncate-end">{ui.info.local_provider_label}</Text>
          </Box>
        ) : null}
      </Box>
    </Box>
  )
}

// ── Full-screen pager (/help, /status, Alt+N notice, …) ────────────────────

function PagerOverlay({ composer, cwdLabel }: { composer: AppLayoutProps['composer']; cwdLabel: string }) {
  const overlay = useStore($overlayState)
  const t = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const pager = overlay.pager

  if (!pager) {
    return null
  }

  const fullWidth = Math.max(20, Math.floor(width))
  const fullHeight = Math.max(12, Math.floor(height))
  const padX = fullWidth >= 50 ? 2 : 1
  const innerWidth = Math.max(16, fullWidth - padX * 2)
  const canvasBg = solidCanvasBg(t)
  const chromeRows = (fullHeight >= 20 ? 1 : 0) + (fullHeight >= 24 ? 4 : 3)
  const size = Math.max(3, Math.min(composer.pagerPageSize, Math.max(3, fullHeight - chromeRows)))
  const slice = pager.lines.slice(pager.offset, pager.offset + size)
  const atEnd = pager.offset + size >= pager.lines.length
  const position = atEnd
    ? `${pager.lines.length} lines`
    : `${Math.min(pager.offset + size, pager.lines.length)}/${pager.lines.length}`

  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      width="100%"
    >
      {fullHeight >= 20 ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box
        flexDirection="column"
        flexGrow={1}
        minHeight={0}
        paddingTop={fullHeight >= 24 ? 1 : 0}
        paddingX={padX}
        width="100%"
      >
        <SectionRuleHeader
          label={pager.title || 'View'}
          meta={innerWidth >= 42 ? position : ''}
          t={t}
          width={innerWidth}
        />
        <Box flexDirection="column" flexGrow={1} minHeight={0} overflow="hidden" width="100%">
          {slice.map((line, i) => (
            <Text color={t.color.text} key={i} wrap="truncate-end">
              {line || ' '}
            </Text>
          ))}
        </Box>
        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          width="100%"
        >
          <KeyboardHintFooter
            optional={[
              { key: '↑/↓', action: 'scroll' },
              { key: atEnd ? 'b/⌃b' : 'space/⌃f', action: atEnd ? 'back' : 'page' },
              { key: 'g/G', action: 'top/end' }
            ]}
            pinned={[{ key: 'esc/q', action: 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
      </Box>
    </box>
  )
}

// ── Startup welcome ─────────────────────────────────────────────────────────

export function StartupWelcome({
  cols,
  rows
}: {
  cols: number
  composer?: AppLayoutProps['composer']
  /** Optional legacy prop kept for backwards compatibility with callers. */
  pulse?: RepoPulse
  rows: number
}) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const leftPad = cols < 50 ? 1 : 2
  const rawVersion = ui.info?.version?.trim() ?? ''
  const versionTag = rawVersion ? (rawVersion.startsWith('v') ? rawVersion : `v${rawVersion}`) : ''
  const rawModel = ui.info?.model?.trim() ?? ''
  const modelLabel = rawModel ? configuredModelLabel(rawModel) : 'choose model (/provider)'
  const effort = ui.info?.reasoning_effort?.trim() ?? ''
  const mode = ui.info?.mode?.trim() ?? ''
  const modelDetail = effort || (mode && mode !== 'code' ? mode : '')
  const modelLine = modelDetail ? `${modelLabel} · ${modelDetail}` : modelLabel
  const rawCwd = ui.info?.cwd?.trim() ?? ''
  const textCols = Math.max(16, cols - leftPad * 2)
  const cwdLine = rawCwd ? shortCwd(rawCwd, Math.min(84, textCols)) : ''

  return (
    <Box
      alignItems="flex-start"
      flexDirection="column"
      flexShrink={0}
      paddingLeft={leftPad}
      paddingRight={leftPad}
      paddingTop={rows >= 20 ? 1 : 0}
      width="100%"
    >
      <Text wrap="truncate-end">
        <Span bold color={t.ds.strong}>Xerxes</Span>
        {versionTag ? <Span color={t.ds.secondary}>{` ${versionTag}`}</Span> : null}
      </Text>
      <Text color={t.ds.secondary} wrap="truncate-end">{modelLine}</Text>
      {cwdLine ? <Text color={t.ds.meta} wrap="truncate-end">{cwdLine}</Text> : null}
      <Text color={t.ds.meta} wrap="truncate-end">{t.brand.welcome}</Text>
    </Box>
  )
}

function LiveTailFollower({ scrollRef }: { scrollRef: AppLayoutProps['transcript']['scrollRef'] }) {
  const active = useTurnSelector(isLiveTailActive)
  const changeKey = useTurnSelector(liveTailScrollKey)
  const terminalFocused = useTerminalFocus()
  const sync = useCallback(() => {
    const scroll = scrollRef.current

    if (!shouldAutoScrollLiveTail(active, scroll)) {
      return
    }

    queueMicrotask(() => {
      if (shouldAutoScrollLiveTail(active, scrollRef.current)) {
        scrollRef.current?.scrollToBottom()
      }
    })
  }, [active, scrollRef])

  useEffect(sync, [changeKey, sync])
  useEffect(() => {
    if (terminalFocused) {
      sync()
    }
  }, [sync, terminalFocused])

  return null
}

/** Smooth macOS/trackpad velocity curve for the main transcript scrollbox. */
export const createTranscriptScrollAcceleration = () => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 })

/**
 * Memoized settled transcript item: isolates settled history rows from 90ms
 * shimmer ticks, composer keystrokes, and live streaming tail updates.
 */
const MemoTranscriptRow = memo(function MemoTranscriptRow({
  cols,
  measureRef,
  row,
  t
}: {
  cols: number
  measureRef: (key: string) => (el: unknown) => void
  row: AppLayoutProps['transcript']['virtualRows'][number]
  t: Theme
}) {
  return (
    <box
      flexDirection="column"
      flexShrink={0}
      ref={measureRef(row.key)}
    >
      <MessageLine
        cols={cols}
        leadGap={row.leadGap}
        msg={row.msg}
        msgKey={row.key}
        rail={row.rail}
        t={t}
        turnSeconds={row.turnSeconds}
        turnTools={row.turnTools}
      />
    </box>
  )
})

const MemoTranscriptList = memo(function MemoTranscriptList({
  cols,
  end,
  measureRef,
  rows,
  start,
  t,
  topSpacer
}: {
  cols: number
  end: number
  measureRef: (key: string) => (el: unknown) => void
  rows: AppLayoutProps['transcript']['virtualRows']
  start: number
  t: Theme
  topSpacer: number
}) {
  const visibleRows = rows.slice(start, end)
  return (
    <>
      {topSpacer > 0 ? <Box flexShrink={0} height={topSpacer} /> : null}
      {visibleRows.map(row => (
        <MemoTranscriptRow cols={cols} key={row.key} measureRef={measureRef} row={row} t={t} />
      ))}
    </>
  )
})

export function openTuiScrollAdapter(scrollbox: ScrollBoxRenderable): ScrollBoxHandle {
  let clampMin: number | undefined
  let clampMax: number | undefined
  let lastManualScrollAt = 0
  let userScrolledUp = false
  let applyingAutoBottom = false
  let prevScrollTop = scrollbox.scrollTop

  const maxScrollTop = () => Math.max(0, scrollbox.scrollHeight - scrollbox.viewport.height)
  const clamp = (value: number) =>
    Math.max(clampMin ?? 0, Math.min(clampMax ?? Number.POSITIVE_INFINITY, Math.max(0, value)))
  const markManual = () => {
    lastManualScrollAt = Date.now()
  }

  const syncUserScrollIntent = () => {
    const current = scrollbox.scrollTop
    const maxScroll = maxScrollTop()

    if (!applyingAutoBottom) {
      if (current < prevScrollTop && current < maxScroll) {
        // Any upward scroll (even a gentle 1-line macOS trackpad flick) immediately
        // disengages OpenTUI's native stickyScroll so recalculateBarProps cannot
        // snap the viewport back down to the bottom.
        userScrolledUp = true
        markManual()
        if (scrollbox.stickyScroll) {
          scrollbox.stickyScroll = false
        }
      } else if (userScrolledUp && current > prevScrollTop && current >= maxScroll) {
        // Scrolling actively back down to the true bottom cleanly re-engages follow.
        userScrolledUp = false
        if (!scrollbox.stickyScroll) {
          scrollbox.stickyScroll = true
        }
      }
    }

    prevScrollTop = current
  }

  const scrollToManual = (nextRaw: number) => {
    markManual()
    const next = clamp(nextRaw)
    const maxScroll = maxScrollTop()
    if (next < maxScroll) {
      userScrolledUp = true
      if (scrollbox.stickyScroll) {
        scrollbox.stickyScroll = false
      }
    } else {
      userScrolledUp = false
      if (!scrollbox.stickyScroll) {
        scrollbox.stickyScroll = true
      }
    }
    scrollbox.scrollTo(next)
    prevScrollTop = scrollbox.scrollTop
  }

  return {
    getFreshScrollHeight: () => scrollbox.scrollHeight,
    getLastManualScrollAt: () => lastManualScrollAt,
    getPendingDelta: () => 0,
    getScrollHeight: () => scrollbox.scrollHeight,
    getScrollTop: () => scrollbox.scrollTop,
    getViewportHeight: () => scrollbox.viewport.height,
    getViewportTop: () => scrollbox.scrollTop,
    isSticky: () => !userScrolledUp && scrollbox.scrollTop >= maxScrollTop(),
    scrollBy: delta => {
      scrollToManual(scrollbox.scrollTop + delta)
    },
    scrollTo: y => {
      scrollToManual(y)
    },
    scrollToBottom: () => {
      const target = maxScrollTop()
      userScrolledUp = false
      applyingAutoBottom = true
      try {
        if (!scrollbox.stickyScroll) {
          scrollbox.stickyScroll = true
        }
        scrollbox.scrollTo(target)
        prevScrollTop = scrollbox.scrollTop
      } finally {
        applyingAutoBottom = false
      }
    },
    scrollToElement: element => {
      const id = typeof element === 'object' && element && 'id' in element ? String(element.id) : ''

      if (id) {
        scrollbox.scrollChildIntoView(id)
      }
    },
    setClampBounds: (min, max) => {
      clampMin = min
      clampMax = max
    },
    subscribe: listener => {
      const onScrollChange = () => {
        syncUserScrollIntent()
        listener()
      }
      const onLayoutChange = () => {
        listener()
      }

      scrollbox.verticalScrollBar.on('change', onScrollChange)
      scrollbox.on('layout-changed', onLayoutChange)

      return () => {
        scrollbox.verticalScrollBar.off('change', onScrollChange)
        scrollbox.off('layout-changed', onLayoutChange)
      }
    }
  }
}

function InfoOverlay({ kind }: { kind: 'pluginsHub' | 'skillsHub' }) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()
  const guideScroll = useRef<ScrollBoxRenderable | null>(null)
  const close = () => patchOverlayState({ [kind]: false })

  useKeyboard(event => {
    if (event.name === 'home' || event.name === 'end') {
      event.preventDefault(); event.stopPropagation()
      guideScroll.current?.scrollTo(event.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
      return
    }
    if (isPageUpKey(event) || isPageDownKey(event) || event.name === 'up' || event.name === 'down') {
      event.preventDefault(); event.stopPropagation()
      const paging = isPageUpKey(event) || isPageDownKey(event)
      guideScroll.current?.scrollBy((event.name === 'up' || isPageUpKey(event) ? -1 : 1) * (paging ? Math.max(1, height - 10) : 1))
      return
    }
    if (event.name === 'escape' || event.sequence === 'q') {
      event.preventDefault()
      event.stopPropagation()
      close()
    }
  })

  const skills = kind === 'skillsHub'
  const drawerHeight = Math.min(inlineDrawerHeightLimit(height), skills ? 14 : 18)
  const title = skills ? 'Native skills' : 'Native plugins'
  const cards = skills ? [
    ['Discover', '/skills', 'Find instructions and workflows available to this session.'],
    ['Add a skill', '/skills install <local-path>', 'Install a local bundle with its examples and reference files.'],
    ['Validate', '/skills lint', 'Report every authoring problem, including missing helper scripts and shadowed skills.'],
    ['Use it', '/skill <name>', 'Activate a skill for the work in front of you.'],
  ] : [
    ['Inspect', '/plugins', 'See installed native tools and their status.'],
    ['Create', '/plugin-creator', 'Build a tool plugin with tests and usage examples.'],
    ['Install', '/plugins install <local-module.ts>', 'Enable a reviewed local module. It runs in its own process (not a sandbox).'],
    ['From git', '/plugins install <git-url>', 'Clone and preview files, permissions and README; nothing runs until /plugins install --confirm <token>.'],
    ['Manage', '/plugins enable <name> · disable <name>', 'Choose which installed plugins are available.'],
    ['Update', '/plugins reload <name>', 'Load edited plugin code in a fresh plugin process without restarting Xerxes.'],
    ['Project', '/plugins trust <name>', 'Trust .xerxes/plugins/<name>/ in this workspace; editing it withdraws trust.'],
    ['Secrets', '/plugins secret list <name>', 'See which declared secrets are set. Set values in a terminal: xerxes plugins secret set <plugin> <NAME>.'],
    ['Share', '/plugins export <name> <new-directory>', 'Copy the plugin source and tests; secrets are never exported.'],
    ['Remove', '/plugins uninstall <name>', 'Drop a plugin from Xerxes; its source files stay where they are.'],
  ]
  return (
    <Box flexDirection="column" flexShrink={0} height={drawerHeight} paddingX={1} width="100%">
      <Text bold color={t.ds.strong} wrap="truncate-end">{title}</Text>
      <Text color={t.ds.meta} wrap="truncate-end">{skills ? 'Reusable expertise for the way you work.' : 'Extend your agent with tools of your own.'}</Text>
      <scrollbox ref={guideScroll} flexGrow={1} minHeight={0} contentOptions={{ flexDirection: 'column' }}>
        {cards.map(([label, command, description]) => (
          <Box key={label} flexDirection="column" flexShrink={0} marginTop={1}>
            <Text wrap="truncate-end">
              <Span bold color={t.ds.title}>{label}</Span>
              <Span color={t.color.accent}>{`  ${command}`}</Span>
            </Text>
            <Text color={t.ds.secondary} wrap="wrap">{`  ${description}`}</Text>
          </Box>
        ))}
      </scrollbox>
      <InlineKeyboardFooter
        items={[
          ['↑/↓', 'Scroll'],
          ['⌃b/⌃f', 'Page'],
          ['esc/q', 'Close']
        ]}
        t={t}
      />
    </Box>
  )
}

// ── Layout root ─────────────────────────────────────────────────────────────

/**
 * Keyboard session/agent navigation: with an empty composer, Left walks one
 * tab to the left, and Left on the LEFTMOST tab (or with a single tab) leaves
 * the attached session for the agent view without cancelling its work.
 */
export function SessionTabsHotkey({
  actions,
  activeId,
  composerEmpty,
  disabled,
  onOpenAgentView,
  tabs
}: {
  actions: Pick<AppLayoutActions, 'activateLiveSession' | 'newLiveSession'>
  activeId: null | string
  busy: boolean
  composerEmpty: boolean
  disabled: boolean
  onOpenAgentView: () => void
  tabs: readonly SessionTab[]
}) {
  useKeyboard(event => {
    if (disabled || !composerEmpty || event.name !== 'left') {
      return
    }
    if (event.ctrl || event.meta || event.super || event.shift) {
      return
    }

    // A tab to the left wins over the agent view: the first Left detaches one
    // step, and only the Left that has nowhere left to go backgrounds the
    // session. An untracked active id (the startup screen) has no tabs at
    // all, so it falls through to the view exactly as before.
    const activeIndex = activeId ? tabs.findIndex(tab => tab.id === activeId) : -1
    const leftNeighbor = activeIndex > 0 ? tabs[activeIndex - 1] : undefined

    consumeKey(event)

    if (leftNeighbor) {
      actions.activateLiveSession(leftNeighbor.id)
    } else {
      onOpenAgentView()
    }
  })

  return null
}

export function AppLayout({
  actions,
  composer,
  progress,
  status,
  transcript
}: Pick<AppLayoutProps, 'actions' | 'composer' | 'progress' | 'status' | 'transcript'>) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const overlay = useStore($overlayState)
  const liveAgents = useTurnSelector(state => state.subagents)
  const hasLiveTurn = useTurnSelector(state =>
    Boolean(
      state.streaming ||
        state.streamSegments.length ||
        state.streamPendingTools.length ||
        state.tools.length ||
        state.reasoning ||
        state.activity.length ||
        state.turnTrail.length ||
        state.todos.length ||
        state.outcome ||
        state.subagents.length
    )
  )
  const allSpawnHistory = useStore($spawnHistory)
  const spawnHistory = useMemo(
    () => spawnHistoryForSession(allSpawnHistory, ui.sid),
    [allSpawnHistory, ui.sid]
  )
  const { height } = useTerminalDimensions()
  const scrollAcceleration = useMemo(createTranscriptScrollAcceleration, [])
  const scrollboxRef = useCallback(
    (scrollbox: ScrollBoxRenderable | null) => {
      transcript.virtualHistory.setScrollHandle(scrollbox ? openTuiScrollAdapter(scrollbox) : null)
    },
    [transcript.virtualHistory.setScrollHandle]
  )
  // Derived from the overlayStore policy table (OVERLAY_BLOCKS_BACKGROUND_HOTKEYS):
  // every overlay blocks the background hotkeys except `agents` itself, whose
  // F6 chord must stay live so it can also close the agents overlay.
  const agentHotkeyBlocked = overlayBlocksBackgroundHotkeys(overlay)
  useKeyboard(event => {
    if (event.name === 'f10' && (!agentHotkeyBlocked || overlay.goal) && !overlay.agents) {
      event.preventDefault()
      event.stopPropagation()
      patchOverlayState({ goal: !overlay.goal })
      return
    }
    if (event.name === 'f9' && !agentHotkeyBlocked && !overlay.agents) {
      event.preventDefault()
      event.stopPropagation()
      toggleAllToolRuns()
      return
    }
    if (
      event.name === 's' &&
      (event.meta || event.option) &&
      !event.ctrl &&
      !event.super &&
      (!agentHotkeyBlocked || overlay.swarm) &&
      !overlay.agents
    ) {
      event.preventDefault()
      event.stopPropagation()
      patchOverlayState({ swarm: !overlay.swarm })
      return
    }
  })
  const pendingInteraction = Boolean(
    overlay.approval || overlay.clarify || overlay.confirm || overlay.secret || overlay.sudo
  )
  const showStartupWelcome = shouldShowStartupWelcome({
    busy: ui.busy,
    hasLiveTurn,
    pendingInteraction,
    transcriptEmpty: composer.empty
  })
  const hasProviderPrompt = isProviderPrompt(overlay.clarify)
  const hasPromptZone = Boolean(
    overlay.approval || overlay.confirm || (overlay.clarify && !hasProviderPrompt) || overlay.secret || overlay.sudo
  )
  // Slot 1: Compact Inline Bottom Drawer rendered directly below the bottom composer hairline
  // and above the bottom status bar (borderless, transparent, strictly height-capped).
  const hasInlineDrawer = Boolean(
    hasPromptZone ||
      hasProviderPrompt ||
      overlay.modelPicker ||
      overlay.reasoningPicker ||
      overlay.sessions ||
      overlay.copyPicker ||
      overlay.machinePicker ||
      overlay.sideQuestion ||
      overlay.skillsHub ||
      overlay.pluginsHub
  )
  const inlineDrawer = hasInlineDrawer ? (
    <>
      <PromptZone actions={actions} />
      <ProviderPromptOverlay actions={actions} />
      {overlay.modelPicker ? <ModelPicker onSelect={actions.onModelSelect} /> : null}
      {overlay.reasoningPicker ? <ReasoningPicker onSelect={actions.onReasoningSelect} /> : null}
      {overlay.sessions ? <SessionPicker actions={actions} /> : null}
      {overlay.copyPicker ? <CopyPicker onCopied={actions.sys} /> : null}
      {overlay.machinePicker ? (
        <MachinePicker
          t={t}
          initialAlias={typeof overlay.machinePicker === 'string' ? overlay.machinePicker : undefined}
          onCancel={() => patchOverlayState({ machinePicker: false })}
        />
      ) : null}
      {overlay.sideQuestion ? (
        <SideQuestionOverlay key={ui.sid ?? ui.info?.session_id ?? 'btw'} sessionId={ui.sid ?? ui.info?.session_id} t={t} />
      ) : null}
      {overlay.skillsHub ? <InfoOverlay kind="skillsHub" /> : null}
      {overlay.pluginsHub ? <InfoOverlay kind="pluginsHub" /> : null}
    </>
  ) : undefined

  // Slot 2: Edge-to-edge 100% × 100% Full-Screen Borderless Canvas for rich 2-pane,
  // inspector, settings, editor, and long-document views.
  const hasFullScreenView = Boolean(
    overlay.swarm ||
      overlay.agents ||
      overlay.diff ||
      overlay.terminals ||
      overlay.goal ||
      overlay.usage ||
      overlay.contextInspector ||
      overlay.activity ||
      overlay.forge ||
      overlay.learning ||
      overlay.pager ||
      overlay.capabilities ||
      overlay.mcpSettings ||
      overlay.lspSettings ||
      overlay.agentSettings ||
      overlay.customAgentEditor ||
      overlay.presetEditor ||
      overlay.schedules ||
      overlay.loops ||
      overlay.monitors ||
      overlay.runs ||
      overlay.snapshots ||
      overlay.workspaces ||
      overlay.artifacts ||
      overlay.superagent
  )

  return (
    <Box
      backgroundColor={t.color.statusBg}
      flexDirection="column"
      flexGrow={1}
      height="100%"
      minHeight={0}
      position="relative"
      width="100%"
    >
      <LiveTailFollower scrollRef={transcript.scrollRef} />
      <AgentPanelHotkey
        disabled={agentHotkeyBlocked}
        // Clearing the inspect target on every toggle keeps a click from
        // sticking: reopening with F6 later should land on the list.
        onToggle={agents => patchOverlayState({ agents, agentsInspectId: null })}
        open={overlay.agents}
        resizeEnabled={overlay.agents}
      />
      <DiffPanelHotkey
        disabled={agentHotkeyBlocked || overlay.agents}
        onToggle={diff => patchOverlayState({ diff })}
        open={overlay.diff}
      />
      <TerminalPanelHotkey
        disabled={agentHotkeyBlocked || overlay.agents}
        onToggle={terminals => patchOverlayState({ terminals })}
        open={overlay.terminals}
      />
      <SessionTabsHotkey
        actions={actions}
        activeId={ui.sid ?? ui.info?.session_id ?? null}
        busy={ui.busy}
        composerEmpty={!composer.input && composer.inputBuf.length === 0}
        disabled={agentHotkeyBlocked}
        onOpenAgentView={() => patchOverlayState({ sessions: true })}
        tabs={ui.sessionTabs}
      />
      <TopIdentityBar cwdLabel={status.cwdLabel} t={t} />
      {height >= 24 ? (
        <box height={1} width="100%" flexShrink={0} border={['top']} borderColor={t.ds.divider} />
      ) : null}
      <SessionTabStrip
        activeId={ui.sid ?? ui.info?.session_id ?? null}
        onNewTab={() => actions.newLiveSession()}
        onSelect={id => actions.activateLiveSession(id)}
        tabs={ui.sessionTabs}
        t={t}
        width={composer.cols}
      />
      <SessionHeader
        alertsOnly
        sessionId={ui.sid ?? ui.info?.session_id}
        t={t}
      />
      <Box flexDirection="row" flexGrow={1} marginTop={height >= 24 ? 1 : 0} minHeight={0} width="100%">
        <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} minWidth={0}>
          {showStartupWelcome ? (
            <Box key="welcome" flexDirection="column" flexGrow={1} minHeight={0} width="100%">
              <scrollbox
                style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, width: '100%' }}
                verticalScrollbarOptions={{ visible: false }}
              >
                {composer.completions.length ? null : (
                  <Box
                    alignItems="flex-start"
                    flexDirection="column"
                    flexShrink={0}
                    width="100%"
                  >
                    <StartupWelcome
                      cols={composer.cols}
                      composer={composer}
                      rows={height}
                    />
                  </Box>
                )}
              </scrollbox>
              <Box flexDirection="column" flexShrink={0} width="100%">
                <Box flexDirection="column" flexShrink={0} paddingX={1} width="100%">
                  <NoticeBanner cols={Math.max(10, composer.cols - 2)} notice={ui.notice} t={t} />
                </Box>
                <Composer composer={composer} inlineDrawer={inlineDrawer} />
              </Box>
            </Box>
          ) : (
            <Box key="session" flexDirection="column" flexGrow={1} minHeight={0} width="100%">
              {ui.detailsMode === 'expanded' ? <SessionTelemetryRow line={sessionTelemetryLine(ui.usage)} t={t} /> : null}
              <scrollbox
                ref={scrollboxRef}
                scrollAcceleration={scrollAcceleration}
                stickyScroll
                stickyStart="bottom"
                style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, width: '100%' }}
                verticalScrollbarOptions={{ visible: false }}
                viewportCulling
              >
                {/* Transcript scrollbox spans 100% width with a clean hidden vertical
                    scrollbar (matching agy's full-bleed canvas). Inner padding
                    provides balanced left and right reading gutters. */}
                <Box
                  flexDirection="column"
                  paddingLeft={2}
                  paddingRight={2}
                  width="100%"
                >
                  <MemoTranscriptList
                    cols={composer.cols}
                    end={transcript.virtualHistory.end}
                    measureRef={transcript.virtualHistory.measureRef}
                    rows={transcript.virtualRows}
                    start={transcript.virtualHistory.start}
                    t={t}
                    topSpacer={transcript.virtualHistory.topSpacer}
                  />
                  <StreamingAssistant cols={composer.cols} />
                  <CompactLiveProgress show={progress.showProgressArea} />
                  {transcript.virtualHistory.bottomSpacer > 0 ? (
                    <Box flexShrink={0} height={transcript.virtualHistory.bottomSpacer} />
                  ) : null}
                </Box>
              </scrollbox>
              <Box flexDirection="column" flexShrink={0} width="100%">
                <Box flexDirection="column" flexShrink={0} paddingX={1} width="100%">
                  <NoticeBanner cols={Math.max(10, composer.cols - 2)} notice={ui.notice} t={t} />
                </Box>
                <Composer composer={composer} inlineDrawer={inlineDrawer} />
              </Box>
            </Box>
          )}
        </Box>
      </Box>

      {hasFullScreenView ? (
        <box
          backgroundColor={solidCanvasBg(t)}
          flexDirection="column"
          height="100%"
          left={0}
          position="absolute"
          top={0}
          width="100%"
          zIndex={160}
        >
          {overlay.learning ? <LearningOverlay /> : null}
          {overlay.diff ? (
            <DiffPanelOverlay cwd={ui.info?.cwd} onClose={() => patchOverlayState({ diff: false })} t={t} />
          ) : null}
          {overlay.agents ? (
            <AgentPanelOverlay
              history={spawnHistory}
              initialInspectId={overlay.agentsInspectId}
              liveAgents={liveAgents}
              onClose={() => patchOverlayState({ agents: false, agentsInspectId: null })}
              t={t}
            />
          ) : null}
          {overlay.terminals ? (
            <TerminalPanelOverlay
              key={ui.sid ?? ui.info?.session_id}
              onClose={() => patchOverlayState({ terminals: false })}
              t={t}
            />
          ) : null}
          {overlay.goal ? <GoalOverlay t={t} /> : null}
          {overlay.contextInspector ? <ContextOverlay t={t} /> : null}
          {overlay.usage ? <UsageOverlay t={t} /> : null}
          {overlay.activity ? (
            <ActivityOverlay key={ui.sid ?? ui.info?.session_id} sessionId={ui.sid} t={t} />
          ) : null}
          {overlay.forge ? (
            <ForgeOverlay
              key={ui.sid ?? ui.info?.session_id}
              sessionId={ui.sid ?? ui.info?.session_id ?? 'unattached'}
              t={t}
              onClose={() => patchOverlayState({ forge: false })}
            />
          ) : null}
          {overlay.swarm ? (
            <SwarmOverlay key={ui.sid ?? ui.info?.session_id ?? 'swarm'} sessionId={ui.sid ?? ui.info?.session_id} t={t} />
          ) : null}
          {overlay.superagent ? <SuperagentOverlay t={t} /> : null}
          {overlay.pager ? <PagerOverlay composer={composer} cwdLabel={status.cwdLabel} /> : null}
          {overlay.capabilities ? <CapabilitiesOverlay t={t} /> : null}
          {overlay.mcpSettings ? <McpSettingsOverlay t={t} /> : null}
          {overlay.lspSettings ? <LspSettingsOverlay t={t} /> : null}
          {overlay.agentSettings ? <AgentSettingsOverlay t={t} /> : null}
          {overlay.customAgentEditor ? (
            <CustomAgentEditor t={t} onClose={() => patchOverlayState({ customAgentEditor: false })} />
          ) : null}
          {overlay.presetEditor ? (
            <PresetEditor
              key={ui.sid ?? ui.info?.session_id}
              sessionId={ui.sid ?? ui.info?.session_id ?? 'unattached'}
              t={t}
              onClose={() => patchOverlayState({ presetEditor: false })}
            />
          ) : null}
          {overlay.schedules ? <ScheduleOverlay t={t} /> : null}
          {overlay.loops ? <ScheduleOverlay t={t} followupsOnly /> : null}
          {overlay.monitors ? <MonitorOverlay t={t} /> : null}
          {overlay.runs ? <RunOverlay key={ui.sid ?? ui.info?.session_id} t={t} /> : null}
          {overlay.snapshots ? <SnapshotOverlay t={t} /> : null}
          {overlay.workspaces ? <WorkspaceOverlay t={t} /> : null}
          {overlay.artifacts ? (
            <ArtifactOverlay
              {...(typeof overlay.artifacts === 'string' ? { initialQuery: overlay.artifacts } : {})}
              t={t}
            />
          ) : null}
        </box>
      ) : null}
    </Box>
  )
}
