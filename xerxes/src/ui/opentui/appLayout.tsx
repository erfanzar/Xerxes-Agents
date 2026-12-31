// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { LEGACY_RETRY_LABEL, retryProgressLabel } from '../../client/retryProgress.js'
import { compactObj, isPlainObject } from '../../client/wireSchema.js'
import { MacOSScrollAccel, type KeyBinding, type KeyEvent, type ScrollBoxRenderable, type TextareaRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { memo, type ReactNode, type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { $attachments } from '../app/attachmentsStore.js'
import { registerComposerFocusTarget } from '../app/composerFocus.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { setInputSelection } from '../app/inputSelectionStore.js'
import type { AppLayoutActions, AppLayoutProps, Notice, SessionTab } from '../app/interfaces.js'
import { isLiveTailActive, liveTailScrollKey, shouldAutoScrollLiveTail } from '../app/liveTailScroll.js'
import { $isBlocked, $overlayState, openOverlayIfUnblocked, overlayBlocksBackgroundHotkeys, patchOverlayState } from '../app/overlayStore.js'
import { $spawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import { $swarmStore, getSwarmSliceForSession } from '../app/swarmStore.js'
import { toggleAllToolRuns } from '../app/toolRunStore.js'
import { $turnLive, getTurnPulse, useTurnSelector } from '../app/turnStore.js'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { approvalChoiceForOptionKind, approvalConsequenceForOptionKind, formatApprovalDiffPreview } from '../domain/approval.js'
import { busyInputLabels } from '../domain/busyInputLabels.js'
import { sectionMode } from '../domain/details.js'
import { GLYPH, wrapWithContinuation } from '../domain/nocturne.js'
import { shortCwd } from '../domain/paths.js'
import { isProviderPrompt, providerPromptCancelAnswer, providerPromptChoices, providerPromptIsSecret, providerPromptTitle } from '../domain/providerPrompt.js'
import { completionToApplyOnSubmit } from '../domain/slash.js'
import { contentColumnWidth, shouldShowStartupWelcome } from '../domain/startupLayout.js'
import { ctxBarColor, sessionTelemetryLine, telemetryDuration, usageCounts } from '../domain/statusFormat.js'
import { agentGroup } from '../lib/agentGroups.js'
import { selectDockBackgroundTasks } from '../lib/backgroundDock.js'
import { activeToken, isCompletionMenuVisible } from '../lib/completion.js'
import { formatAttachmentBytes, formatAttachmentSummary } from '../lib/imageAttachment.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { describeLiveness } from '../lib/liveness.js'
import { unarchivedToolLines } from '../lib/liveProgress.js'
import { openExternalUrl } from '../lib/openExternalUrl.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { compactProgressRows, type CompactProgressRow } from '../lib/progressRows.js'
import type { RepoPulse } from '../lib/repoPulse.js'
import { summarizeSwarmCounts } from '../lib/swarmFormat.js'
import { stringWidth, useTerminalFocus } from '../lib/terminalRuntime.opentui.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import { formatToolCall, toolTrailParts } from '../lib/text.js'
import type { Theme } from '../theme.js'
import type { ApprovalOption, ClarifyAnswerValue, ClarifyQuestion } from '../types.js'
import { ActivityOverlay } from './activityOverlay.js'
import { AgentPanelHotkey, AgentPanelOverlay } from './agentPanel.js'
import { AgentSettingsOverlay } from './agentSettingsOverlay.js'
import { composerModeDisplay, configuredModelLabel, planComposerStatusBar, SessionHeader, SessionTabStrip, SessionTelemetryRow, TopIdentityBar } from './appChrome.js'
import { ArtifactOverlay } from './artifactOverlay.js'
import { BackgroundStatus } from './backgroundStatus.js'
import { CapabilitiesOverlay } from './capabilitiesOverlay.js'
import { CompletionMenu } from './completionMenu.js'
import { ContextOverlay } from './contextOverlay.js'
import { CopyPicker } from './copyPicker.js'
import { CustomAgentEditor } from './customAgentEditor.js'
import { DiffPanelHotkey, DiffPanelOverlay, KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { ForgeOverlay } from './forgeOverlay.js'
import { GoalOverlay } from './goalOverlay.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { LearningOverlay } from './learningOverlay.js'
import { LspSettingsOverlay } from './lspSettingsOverlay.js'
import { MachinePicker } from './machinePicker.js'
import { McpSettingsOverlay } from './mcpSettingsOverlay.js'
import { AssistantFrame, MessageLine, StreamingMarkdown } from './messageLine.js'
import { ModelPicker } from './modelPicker.js'
import { MonitorOverlay } from './monitorOverlay.js'
import { rebasePasteResult } from './pasteRebase.js'
import { StyledMarkdownDoc } from './pickerChrome.js'
import { PresetEditor } from './presetEditor.js'
import { Box, Span, Text } from './primitives.js'
import { ReasoningPicker } from './reasoningPicker.js'
import { RunOverlay } from './runOverlay.js'
import { ScheduleOverlay } from './scheduleOverlay.js'
import { SessionPicker } from './sessionPicker.js'
import { BrailleSpinner, ShimmerText, shimmerMotionReduced, useSharedProgressTick, useShimmerTick } from './shimmerText.js'
import { SideQuestionOverlay } from './sideQuestionOverlay.js'
import { SnapshotOverlay } from './snapshotOverlay.js'
import { SuperagentOverlay } from './superagentOverlay.js'
import { SwarmOverlay } from './swarmOverlay.js'
import { TerminalPanelHotkey, TerminalPanelOverlay } from './terminalPanel.js'
import { UsageOverlay } from './usageOverlay.js'
import { useActivity, type ActivityRow } from './useActivity.js'
import { WorkspaceOverlay } from './workspaceOverlay.js'

const TEXTAREA_KEY_BINDINGS: KeyBinding[] = [
  { name: 'return', action: 'submit' }, { name: 'return', shift: true, action: 'newline' },
  { name: 'kpenter', action: 'submit' }, { name: 'kpenter', shift: true, action: 'newline' },
  { name: 'linefeed', action: 'submit' }
]
const APPROVAL_OPTS = ['once', 'session', 'always', 'deny'] as const
const APPROVAL_LABELS = { once: 'Allow once', session: 'Allow for this session', always: 'Always allow this command', deny: 'Deny' }
const APPROVAL_COMPACT_LABELS = { once: 'Allow once', session: 'Allow session', always: 'Always allow', deny: 'Deny' }
const APPROVAL_CONSEQUENCE = { once: 'asks again next time', session: 'until this session ends', always: 'writes a rule to your policy', deny: 'esc denies' }
const PLAN_APPROVAL_LABELS = { once: 'Approve plan & start building', deny: 'Keep planning' } as const
const PLAN_APPROVAL_COMPACT_LABELS = { once: 'Approve plan', deny: 'Keep planning' } as const
const PLAN_APPROVAL_CONSEQUENCE = { once: 'exits plan mode', deny: 'esc stays in plan mode' } as const
const DOCK_DETAIL_KEYS = ['command', 'cmd', 'path', 'file_path', 'file', 'pattern', 'query', 'summary', 'message'] as const
const SKILLS_CARDS = [
  ['Discover', '/skills', 'Find instructions and workflows available to this session.'],
  ['Add a skill', '/skills install <local-path>', 'Install a local bundle with its examples and reference files.'],
  ['Validate', '/skills lint', 'Report every authoring problem, including missing helper scripts and shadowed skills.'],
  ['Use it', '/skill <name>', 'Activate a skill for the work in front of you.']
] as const
const PLUGINS_CARDS = [
  ['Inspect', '/plugins', 'See installed native tools and their status.'],
  ['Create', '/plugin-creator', 'Build a tool plugin with tests and usage examples.'],
  ['Install', '/plugins install <local-module.ts>', 'Enable a reviewed local module. It runs in its own process (not a sandbox).'],
  ['From git', '/plugins install <git-url>', 'Clone and preview files, permissions and README; nothing runs until /plugins install --confirm <token>.'],
  ['Manage', '/plugins enable <name> · disable <name>', 'Choose which installed plugins are available.'],
  ['Update', '/plugins reload <name>', 'Load edited plugin code in a fresh plugin process without restarting Xerxes.'],
  ['Project', '/plugins trust <name>', 'Trust .xerxes/plugins/<name>/ in this workspace; editing it withdraws trust.'],
  ['Secrets', '/plugins secret list <name>', 'See which declared secrets are set. Set values in a terminal: xerxes plugins secret set <plugin> <NAME>.'],
  ['Share', '/plugins export <name> <new-directory>', 'Copy the plugin source and tests; secrets are never exported.'],
  ['Remove', '/plugins uninstall <name>', 'Drop a plugin from Xerxes; its source files stay where they are.']
] as const

const decodePaste = (bytes: Uint8Array): string => new TextDecoder().decode(bytes)
const consumeKey = (event: KeyEvent) => { event.preventDefault(); event.stopPropagation() }
const inlineDrawerHeightLimit = (terminalRows: number): number => Math.min(18, Math.max(8, Math.floor(terminalRows * 0.44)))

function truncateEnd(value: string, maxCols: number): string {
  const budget = Math.max(4, Math.floor(maxCols))
  if (stringWidth(value) <= budget) return value
  let used = 0
  let out = ''
  for (const ch of value) {
    const w = stringWidth(ch)
    if (used + w > budget - 1) break
    out += ch
    used += w
  }
  return `${out.trimEnd()}…`
}

function handleMaskedInputKey(event: KeyEvent, setValue: (fn: (prev: string) => string) => void, onSubmit: () => void, onCancel?: () => void): boolean {
  if (onCancel && event.name === 'escape') { onCancel(); consumeKey(event); return true }
  if (isAcceptKey(event) || event.name === 'return' || event.name === 'kpenter' || event.name === 'linefeed') { onSubmit(); consumeKey(event); return true }
  if (event.name === 'backspace' || event.name === 'delete') { setValue(v => v.slice(0, -1)); consumeKey(event); return true }
  if (!event.ctrl && !event.meta && !event.super && event.sequence >= ' ' && event.sequence.length === 1) {
    setValue(v => v + event.sequence); consumeKey(event); return true
  }
  return false
}

// ── Live streaming turn ─────────────────────────────────────────────────

export function StreamingAssistant({ cols }: { cols: number }) {
  const t = useStore($uiTheme)
  const busy = useStore($uiState).busy
  const streaming = useTurnSelector(s => s.streaming)
  const segments = useTurnSelector(s => s.streamSegments)
  const tools = useTurnSelector(s => s.tools)
  const pendingTools = useTurnSelector(s => s.streamPendingTools)
  const reasoningStreaming = useTurnSelector(s => s.reasoningStreaming)
  const providerWaiting = useTurnSelector(s => s.providerWaiting)
  const unsettledTools = unarchivedToolLines(segments, pendingTools)
  if (!streaming && !segments.length && !tools.length && !unsettledTools.length) return null

  return (
    <Box flexDirection="column" flexShrink={0}>
      {segments.map((segment, index) => {
        const thinkingActive = busy && index === segments.length - 1 && Boolean(segment.thinking?.trim()) && !segment.text?.trim() &&
          !(segment.tools?.length) && !streaming && tools.length === 0 && unsettledTools.length === 0 && (reasoningStreaming || providerWaiting)
        return <MessageLine cols={cols} key={`segment:${index}`} msg={segment} msgKey={`live-segment:${index}`} t={t} thinkingActive={thinkingActive} />
      })}
      {unsettledTools.length ? <MessageLine cols={cols} msg={{ kind: 'trail', role: 'system', text: '', tools: unsettledTools }} t={t} /> : null}
      {tools.length > 0 ? <InFlightLiveTools t={t} tools={tools} /> : null}
      {streaming ? (
        <AssistantFrame leadGap={Boolean(segments.length || unsettledTools.length || tools.length)} t={t}>
          <StreamingMarkdown text={streaming} t={t} />
        </AssistantFrame>
      ) : null}
    </Box>
  )
}

const InFlightLiveTools = memo(function InFlightLiveTools({ t, tools }: { t: Theme; tools: readonly { context?: string; id: string; name: string }[] }) {
  const tick = useShimmerTick(tools.length > 0)
  return (
    <>
      {tools.map(tool => {
        const { args, name } = toolTrailParts(formatToolCall(tool.name, tool.context))
        return (
          <Box flexDirection="column" flexShrink={0} key={tool.id} paddingLeft={3}>
            <Text wrap="truncate-end"><BrailleSpinner active t={t} tick={tick} /><ShimmerText active t={t} text={args ? `${name}  ${args}` : name} tick={tick} /></Text>
          </Box>
        )
      })}
    </>
  )
})

export function hasActiveStreamingThinkingRow(state: {
  busy: boolean; providerWaiting: boolean; reasoningStreaming: boolean; streamPendingTools: readonly string[]
  streamSegments: readonly { text?: string; thinking?: string; tools?: readonly string[] }[]; streaming: string
  thinkingVisible: boolean; tools: readonly unknown[]
}): boolean {
  if (!state.busy || !state.thinkingVisible || (!state.reasoningStreaming && !state.providerWaiting)) return false
  if (state.streaming || state.tools.length > 0 || state.streamSegments.length === 0) return false
  if (unarchivedToolLines(state.streamSegments as never, state.streamPendingTools as string[]).length > 0) return false
  const last = state.streamSegments.at(-1)
  return Boolean(last?.thinking?.trim()) && !last?.text?.trim() && !(last?.tools?.length)
}

export function LiveProgressPill({ cols, tick }: { cols?: number; tick?: number } = {}) {
  const t = useStore($uiTheme)
  const ui = useStore($uiState)
  const live = useStore($turnLive)
  const compacting = useTurnSelector(s => s.compacting)
  const providerWaiting = useTurnSelector(s => s.providerWaiting)
  const reasoningStreaming = useTurnSelector(s => s.reasoningStreaming)
  const networkRetrying = useTurnSelector(s => s.networkRetrying)
  const retryProgress = useTurnSelector(s => s.retryProgress)
  const streaming = useTurnSelector(s => s.streaming)
  const streamSegments = useTurnSelector(s => s.streamSegments)
  const streamPendingTools = useTurnSelector(s => s.streamPendingTools)
  const tools = useTurnSelector(s => s.tools)
  const { height: terminalHeight, width: terminalWidth } = useTerminalDimensions()
  const thinkingVisible = sectionMode('thinking', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  const thinkingInline = hasActiveStreamingThinkingRow({
    busy: ui.busy, providerWaiting, reasoningStreaming, streamPendingTools, streamSegments, streaming, thinkingVisible, tools
  })
  const active = (live || compacting) && !(!networkRetrying && !compacting && tools.length === 0 && thinkingInline)
  const now = Date.now(), motionReduced = shimmerMotionReduced()
  const countingDown = retryProgress !== null && now - retryProgress.receivedAt < retryProgress.delayMs
  const liveTick = useSharedProgressTick(active && tick === undefined && (!motionReduced || countingDown))
  const effectiveTick = tick ?? (motionReduced ? 0 : liveTick)
  if (!active) return null

  const pulse = getTurnPulse()
  const liveness = describeLiveness({ lastDeltaAt: pulse.lastDeltaAt, now, startedAt: pulse.startedAt, toolCount: tools.length })
  const rawPhase = networkRetrying ? (retryProgress ? retryProgressLabel(retryProgress, now) : LEGACY_RETRY_LABEL) : compacting ? 'Compacting context…' : tools.length > 0 ? 'Working…'
    : reasoningStreaming || providerWaiting ? 'Thinking…' : liveness.phase === 'stalled' ? 'Waiting…' : 'Generating…'

  return (
    <Box flexDirection="row" flexShrink={0} marginBottom={terminalHeight >= 24 ? 1 : 0} marginTop={terminalHeight >= 24 ? 1 : 0} paddingX={1}>
      <Text wrap="truncate-end">
        <BrailleSpinner active t={t} tick={effectiveTick} />
        <ShimmerText active t={t} text={truncateEnd(rawPhase, Math.max(10, (cols ?? terminalWidth) - 4))} tick={effectiveTick} />
      </Text>
    </Box>
  )
}

const progressToneColor = (tone: CompactProgressRow['tone'], t: Theme): string =>
  tone === 'error' ? t.color.error : tone === 'warn' ? t.color.warn : tone === 'success' ? t.color.ok : t.color.muted

const CompactLiveProgress = memo(function CompactLiveProgress({ show }: { show: boolean }) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const activity = useTurnSelector(s => s.activity)
  const outcome = useTurnSelector(s => s.outcome)
  const todos = useTurnSelector(s => s.todos)
  const turnTrail = useTurnSelector(s => s.turnTrail)
  const live = useStore($turnLive)
  const activityVisible = sectionMode('activity', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  const toolsVisible = sectionMode('tools', ui.detailsMode, ui.sections, ui.detailsModeCommandOverride) !== 'hidden'
  const rows = useMemo(() => compactProgressRows({ activity, outcome, todos, turnTrail }, { activityVisible, toolsVisible }), [activity, activityVisible, outcome, todos, toolsVisible, turnTrail])
  const visibleRows = useMemo(
    () => (live ? rows.filter(r => r.kind === 'outcome' || (r.kind === 'activity' && r.tone !== 'info')) : rows.filter(r => r.kind !== 'todo')),
    [live, rows]
  )
  if (!show || !visibleRows.length) return null

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={1} paddingLeft={3}>
      {visibleRows.map((row, index) => {
        const color = progressToneColor(row.tone, t)
        return (
          <Box key={`${row.kind}:${index}:${row.text}`}>
            <Text color={color} wrap="truncate-end"><Span color={color}>{row.kind === 'outcome' ? '✓' : row.kind === 'activity' ? '·' : '→'} </Span>{row.text}</Text>
          </Box>
        )
      })}
    </Box>
  )
})

export function ComposerTaskSummary({ tick }: { tick?: number } = {}) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const live = useStore($turnLive)
  const { height, width } = useTerminalDimensions()
  const compact = height < 24
  const todos = useTurnSelector(s => s.todos).filter(todo => todo.content.trim())
  const goal = ui.info?.goal?.trim()
  const todoSpinning = live && todos.some(todo => todo.status === 'in_progress')
  const headerShimmer = Boolean(goal && (Boolean(!ui.info?.goal_phase || ui.info.goal_phase === 'active') || live) && !todoSpinning)
  const liveTick = useShimmerTick((headerShimmer || todoSpinning) && tick === undefined)
  const effectiveTick = tick ?? liveTick
  if (!goal && !todos.length) return null

  const cols = Math.max(20, Math.floor(width))
  const label = todos.length ? `Tasks ${todos.filter(todo => todo.status === 'completed').length}/${todos.length}` : 'Goal'
  const hint = cols >= 64 ? 'F10 · View plan' : ''
  const goalPhase = ui.info?.goal_phase && ui.info.goal_phase !== 'active' ? ` · ${ui.info.goal_phase}` : ''
  const goalLine = goal ? truncateEnd(`${goal}${goalPhase}`, Math.max(10, cols - 2 - stringWidth(`${GLYPH.state} ${label}  `) - (hint ? stringWidth(hint) + 3 : 0))) : ''
  const todoBudget = Math.max(14, cols - 8)
  const headerText = goalLine ? `${label}  ${goalLine}` : label
  const maxVisibleTodos = compact ? Math.min(todos.length, 4) : Math.min(todos.length, Math.max(8, Math.floor(height * 0.35)))
  const activeIdx = todos.findIndex(todo => todo.status === 'in_progress')
  const startIdx = todos.length <= maxVisibleTodos ? 0
    : activeIdx >= 0 ? Math.max(0, Math.min(todos.length - maxVisibleTodos, activeIdx - Math.floor(maxVisibleTodos / 2)))
      : Math.max(0, todos.length - maxVisibleTodos)
  const visibleTodos = todos.slice(startIdx, startIdx + maxVisibleTodos)
  const hiddenBelow = Math.max(0, todos.length - (startIdx + visibleTodos.length))

  return (
    <Box backgroundColor={t.color.statusBg} flexDirection="column" flexShrink={0} marginBottom={compact ? 0 : 1} marginTop={!live && !compact ? 1 : 0}
      onClick={() => openOverlayIfUnblocked({ goal: true })} paddingX={1} width="100%">
      <Box flexDirection="row" flexShrink={0} gap={2} justifyContent="space-between" width="100%">
        <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{`${GLYPH.state} `}</Span>
            {headerShimmer ? <ShimmerText active t={t} text={headerText} tick={effectiveTick} /> : (
              <><Span bold color={t.ds.title}>{label}</Span>{goalLine ? <Span color={t.ds.secondary}>{`  ${goalLine}`}</Span> : null}</>
            )}
          </Text>
        </Box>
        {hint ? <Box flexShrink={0}><Text color={t.ds.caption}>{hint}</Text></Box> : null}
      </Box>
      {startIdx > 0 ? <Text color={t.ds.meta} wrap="truncate-end">{`  └ … +${startIdx} completed earlier`}</Text> : null}
      {visibleTodos.map((todo, idx) => {
        const todoText = truncateEnd(todo.content, todoBudget)
        const branch = idx === 0 && startIdx === 0 ? '  └ ' : '    '
        if (todo.status === 'in_progress' && live) {
          return (
            <Text key={todo.id} wrap="truncate-end">
              <Span color={t.ds.rule}>{branch}</Span><BrailleSpinner active t={t} tick={effectiveTick} /><ShimmerText active t={t} text={todoText} tick={effectiveTick} />
            </Text>
          )
        }
        const [glyph, glyphColor, textColor] = todo.status === 'completed' ? ['✓ ', t.color.statusGood, t.ds.meta]
          : todo.status === 'cancelled' ? ['× ', t.ds.meta, t.ds.meta]
            : todo.status === 'in_progress' ? ['○ ', t.color.accent, t.ds.title] : ['○ ', t.ds.meta, t.ds.prose]
        return <Text key={todo.id} wrap="truncate-end"><Span color={t.ds.rule}>{branch}</Span><Span color={glyphColor}>{glyph}</Span><Span color={textColor}>{todoText}</Span></Text>
      })}
      {hiddenBelow > 0 ? <Text color={t.ds.meta} wrap="truncate-end">{`    … +${hiddenBelow} more`}</Text> : null}
    </Box>
  )
}

// ── Prompt overlays (approval / confirm / clarify) ─────────────────────────

export type ApprovalKeyChoice = 'deny' | 'once' | 'session'
export const APPROVAL_KEY_CHOICES: Readonly<Record<string, ApprovalKeyChoice>> = { a: 'session', n: 'deny', y: 'once' }
export const approvalKeyChoice = (key: string): null | ApprovalKeyChoice => APPROVAL_KEY_CHOICES[key.toLowerCase()] ?? null
export const isPlanExitCommand = (command: string | undefined): boolean => /^ExitPlanMode(Tool)?(\(|$)/.test((command ?? '').trim())

interface PlanArtifactDoc { readonly id: string; readonly title: string; readonly content: string }

function pickLatestPlanArtifactId(rows: readonly unknown[]): string | null {
  const parsed: Array<{ id: string; title: string; updatedAt: string }> = []
  for (const row of rows) {
    if (!isPlainObject(row)) continue
    const id = typeof row.id === 'string' ? row.id.trim() : ''
    if (id) parsed.push({ id, title: typeof row.title === 'string' ? row.title : '', updatedAt: typeof row.updated_at === 'string' ? row.updated_at : '' })
  }
  if (!parsed.length) return null
  const planRows = parsed.filter(r => /\bplan\b/i.test(r.title) || /\bplan\b/i.test(r.id))
  const pool = planRows.length > 0 ? planRows : parsed
  pool.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
  return pool[0]?.id ?? null
}

const InlinePromptPanel = ({ children }: { accent?: string; children: ReactNode }) => (
  <Box flexDirection="column" flexShrink={0} paddingX={1} paddingY={0} width="100%">{children}</Box>
)

function InlineKeyboardFooter({ items, t }: { items: ReadonlyArray<readonly [key: string, action: string]>; t: Theme }) {
  return (
    <Box flexShrink={0} marginTop={1} width="100%">
      <Text wrap="truncate-end">
        <Span bold color={t.ds.strong}>Keyboard: </Span>
        {items.map(([key, action], i) => (
          <Span key={`${key}:${action}`}>{i > 0 ? '  ' : ''}<Span bold color={t.ds.title}>{key}</Span><Span color={t.ds.meta}>{` ${action}`}</Span></Span>
        ))}
      </Text>
    </Box>
  )
}

function ChoiceRow({ active, color, height, label, meta, onClick, t, wrap = 'truncate-end' }: {
  active: boolean; color?: string; height?: number; label: string; meta?: string; onClick?: () => void; t: Theme; wrap?: 'truncate-end' | 'wrap'
}) {
  return (
    <Box flexShrink={0} {...compactObj({ height, onClick })} justifyContent={meta ? 'space-between' : undefined} width={height ? '100%' : undefined}>
      <Text bold={active} color={active ? t.color.accent : (color ?? t.ds.secondary)} wrap={wrap}>
        <Span color={active ? t.color.accent : t.ds.meta}>{active ? `${t.brand.prompt} ` : '  '}</Span>{label}
      </Text>
      {meta ? <Text color={t.ds.meta} wrap="truncate-end">{meta}</Text> : null}
    </Box>
  )
}

function PromptTextarea({ focusedBackgroundColor, maxHeight, onSubmit, placeholder, textareaRef, t }: {
  focusedBackgroundColor?: string; maxHeight: number; onSubmit: () => void; placeholder: string; textareaRef: RefObject<TextareaRenderable | null>; t: Theme
}) {
  return (
    <textarea cursorColor={t.color.accent} cursorStyle={{ blinking: true, style: 'line' }} focused {...compactObj({ focusedBackgroundColor })}
      focusedTextColor={t.color.text} keyBindings={TEXTAREA_KEY_BINDINGS} maxHeight={maxHeight} minHeight={1} onSubmit={onSubmit}
      placeholder={placeholder} placeholderColor={t.color.muted} ref={textareaRef} style={{ flexGrow: 1, flexShrink: 0 }} wrapMode="word" />
  )
}

const NoticeBanner = memo(function NoticeBanner({ cols, notice, t }: { cols?: number; notice: Notice | null; t: Theme }) {
  const { width, height } = useTerminalDimensions()
  const columnWidth = cols ?? width
  const lines = useMemo(
    () => (notice?.text ?? '').split('\n').flatMap(line => wrapWithContinuation(line, Math.max(10, columnWidth - 5))),
    [notice?.text, columnWidth]
  )
  const open = () => {
    if (!notice?.text || overlayBlocksBackgroundHotkeys($overlayState.get())) return
    patchOverlayState({ pager: { title: 'Notice', lines, offset: 0 } })
  }
  useKeyboard(event => {
    if (event.name !== 'n' || !(event.meta || event.option) || event.ctrl || event.super || !notice?.text || overlayBlocksBackgroundHotkeys($overlayState.get())) return
    consumeKey(event); open()
  })
  if (!notice?.text) return null

  const color = notice.level === 'error' ? t.color.error : notice.level === 'warn' ? t.color.warn : notice.level === 'success' ? t.color.statusGood : t.color.accent
  const textColor = notice.level === 'error' ? t.color.error : notice.level === 'warn' ? t.color.warn : t.ds.secondary
  const visibleLines = lines.slice(0, Math.max(1, Math.min(3, Math.floor(height / 6))))
  const hasOverflow = lines.length > visibleLines.length || visibleLines.some(line => stringWidth(line) + 2 > columnWidth)
  const hint = notice.key === 'reflection' ? 'Alt+N full · next message dismisses' : hasOverflow || lines.length > 1 || notice.level === 'error' ? 'Alt+N full' : ''
  const inlineHint = Boolean(hint) && visibleLines.length === 1 && stringWidth(visibleLines[0] ?? '') + stringWidth(hint) + 4 <= columnWidth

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
})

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
  const totalRows = choices.length + (allowFreeform ? 1 : 0)
  const rowCount = Math.max(1, Math.min(8, Math.max(1, inlineDrawerHeightLimit(height) - 5), totalRows))
  const offset = Math.max(0, Math.min(selected - Math.floor(rowCount / 2), totalRows - rowCount))

  useEffect(() => { setCustomValue(false); setMaskedValue(''); setSelected(0); inputRef.current?.clear() }, [clarify?.requestId])

  useKeyboard(event => {
    if (!clarify) return
    const submitCancel = () => actions.answerClarify(cancelAnswer)
    if (typing) {
      if (event.name === 'escape') { customValue && choices.length ? setCustomValue(false) : submitCancel(); consumeKey(event); return }
      if (masked) handleMaskedInputKey(event, setMaskedValue, () => actions.answerClarify(maskedValue))
      return
    }
    const quick = Number.parseInt(event.sequence ?? '', 10)
    if (event.name === 'escape') submitCancel()
    else if (event.name === 'up') setSelected(c => Math.max(0, c - 1))
    else if (event.name === 'down') setSelected(c => Math.min(totalRows - 1, c + 1))
    else if (quick >= 1 && quick <= Math.min(9, choices.length)) actions.answerClarify(choices[quick - 1]!)
    else if (isAcceptKey(event)) { choices[selected] ? actions.answerClarify(choices[selected]!) : allowFreeform && setCustomValue(true) }
    else return
    consumeKey(event)
  })

  usePaste(event => {
    if (!clarify || !masked) return
    event.preventDefault(); event.stopPropagation()
    setMaskedValue(v => v + decodePaste(event.bytes))
  })

  if (!clarify) return null
  const rows = [...choices, ...(allowFreeform ? ['Type a custom value…'] : [])]

  return (
    <Box flexDirection="column" flexShrink={0} paddingX={1} width="100%">
      <Text bold color={t.ds.strong} wrap="truncate-end">{providerPromptTitle(clarify.questionId)}</Text>
      <Text color={t.ds.meta} wrap="wrap">{clarify.questionId === 'action' ? 'Switch profiles or manage provider connections.' : clarify.question}</Text>
      {typing ? (
        <>
          <Box flexDirection="row" flexShrink={0} marginTop={1} minHeight={1} width="100%">
            <Text color={t.color.accent}>{`${t.brand.prompt} `}</Text>
            {masked ? (
              <Text color={maskedValue.length > 0 ? t.color.text : t.color.muted}>
                {maskedValue.length > 0 ? '•'.repeat(Math.min(maskedValue.length, Math.max(0, Math.max(24, width - 2) - 6))) : 'API key'}
              </Text>
            ) : (
              <PromptTextarea focusedBackgroundColor={t.color.statusBg} maxHeight={4} placeholder={clarify.placeholder || 'Type a value…'} textareaRef={inputRef} t={t}
                onSubmit={() => { actions.answerClarify(inputRef.current?.plainText.trim() ?? ''); inputRef.current?.clear() }} />
            )}
          </Box>
          <InlineKeyboardFooter items={[['enter', 'Continue'], ['esc', customValue && choices.length ? 'Go back' : 'Close']]} t={t} />
        </>
      ) : (
        <>
          <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
            {rows.slice(offset, offset + rowCount).map((choice, index) => {
              const abs = offset + index
              return <ChoiceRow active={abs === selected} color={abs < choices.length ? t.ds.secondary : t.ds.meta} height={1} key={`${abs}:${choice}`} label={`${abs < choices.length && abs < 9 ? `${abs + 1}. ` : ''}${choice}`} t={t} />
            })}
          </Box>
          <InlineKeyboardFooter items={[['↑/↓', 'Navigate'], ['enter', 'Select'], ['esc', 'Close']]} t={t} />
        </>
      )}
    </Box>
  )
}

function ApprovalOptionsBlock({ compact, dynamicOptions, footerGap, footerWidth, isPlanExit, onChooseDynamic, onChooseStatic, opts, sel, t }: {
  compact: boolean; dynamicOptions: readonly ApprovalOption[] | null; footerGap: number; footerWidth: number
  isPlanExit: boolean; onChooseDynamic: (opt: ApprovalOption) => void; onChooseStatic: (opt: (typeof APPROVAL_OPTS)[number]) => void
  opts: readonly (typeof APPROVAL_OPTS)[number][]; sel: number; t: Theme
}) {
  const dynamicConsequence = !isPlanExit && compact && dynamicOptions ? approvalConsequenceForOptionKind(dynamicOptions[sel]?.kind ?? '') : ''
  const footerOptional = isPlanExit
    ? [{ key: 'o', action: 'full plan' }, { key: '⌃b/⌃f', action: 'scroll' }, { key: 'y/n', action: 'quick' }, { key: '↑↓', action: 'choose' }, { key: 'Enter', action: 'confirm' }]
    : [{ key: dynamicOptions ? `1-${dynamicOptions.length}` : 'y/a/n', action: 'quick' }, { key: '⌃b/⌃f', action: 'page' }, { key: '↑↓', action: 'choose' }, { key: 'Enter', action: 'confirm' }]
  return (
    <>
      {dynamicOptions
        ? dynamicOptions.map((opt, i) => {
            const meta = !compact ? (opt.warning || approvalConsequenceForOptionKind(opt.kind)) : ''
            return <ChoiceRow active={sel === i} key={opt.option_id} label={`${i + 1}. ${opt.name}`} {...(meta ? { meta } : {})} onClick={() => onChooseDynamic(opt)} t={t} />
          })
        : opts.map((opt, i) => {
            const planChoice = isPlanExit && (opt === 'once' || opt === 'deny')
            const label = planChoice ? (compact ? PLAN_APPROVAL_COMPACT_LABELS[opt] : PLAN_APPROVAL_LABELS[opt]) : (compact ? APPROVAL_COMPACT_LABELS[opt] : APPROVAL_LABELS[opt])
            const meta = !compact ? (planChoice ? PLAN_APPROVAL_CONSEQUENCE[opt] : APPROVAL_CONSEQUENCE[opt]) : ''
            return <ChoiceRow active={sel === i} key={opt} label={`${i + 1}. ${label}`} {...(meta ? { meta } : {})} onClick={() => onChooseStatic(opt)} t={t} />
          })}
      {dynamicConsequence ? <Text color={t.ds.meta} wrap="wrap">{dynamicConsequence}</Text> : null}
      <Box flexShrink={0} marginTop={footerGap} width="100%">
        <KeyboardHintFooter optional={footerOptional} pinned={[{ key: 'Esc', action: isPlanExit ? 'keep planning' : 'deny' }]} t={t} width={footerWidth} />
      </Box>
    </>
  )
}

export function PromptZone({ actions }: Pick<AppLayoutProps, 'actions'>) {
  const overlay = useStore($overlayState)
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const gateway = useOptionalGateway()
  const { width: composerColumns, height: terminalRows } = useTerminalDimensions()
  const approvalScroll = useRef<ScrollBoxRenderable | null>(null)
  const clarifyRef = useRef<TextareaRenderable | null>(null)
  const [sel, setSel] = useState(0)
  const [customClarify, setCustomClarify] = useState(false)
  const [stepIndex, setStepIndex] = useState(0)
  const [collectedAnswers, setCollectedAnswers] = useState<Record<string, ClarifyAnswerValue>>({})
  const [selectedMulti, setSelectedMulti] = useState<string[]>([])
  const [maskedValue, setMaskedValue] = useState('')
  const [planDoc, setPlanDoc] = useState<PlanArtifactDoc | null>(null)
  const [planLoading, setPlanLoading] = useState(false)

  const { approval, confirm, clarify, secret, sudo } = overlay
  const isPlanExit = Boolean(approval && isPlanExitCommand(approval.command))
  const providerClarify = isProviderPrompt(clarify)
  const clarifyQuestions: ClarifyQuestion[] = useMemo(() => {
    if (!clarify || providerClarify) return []
    if (clarify.questions?.length) return clarify.questions
    return [{ ...compactObj({ allowFreeform: clarify.allowFreeform, multiSelect: clarify.multiSelect, placeholder: clarify.placeholder }), choices: clarify.choices, id: clarify.questionId || 'q', question: clarify.question }]
  }, [clarify, providerClarify])
  const activeClarifyQuestion = clarifyQuestions[Math.min(stepIndex, Math.max(0, clarifyQuestions.length - 1))]
  const clarifyChoices = activeClarifyQuestion?.choices ?? []
  const clarifyAllowFreeform = activeClarifyQuestion?.allowFreeform !== false && clarify?.mode !== 'url'
  const clarifyMultiSelect = Boolean(activeClarifyQuestion?.multiSelect && clarifyChoices.length > 0)
  const clarifyCancelAnswer = clarifyChoices.find(c => c.trim().toLowerCase() === 'cancel') ?? ''
  const typingClarify = Boolean(clarify && !providerClarify && activeClarifyQuestion && (customClarify || (clarifyChoices.length === 0 && clarifyAllowFreeform)))
  const dynamicApprovalOptions = approval?.options?.length ? approval.options : null
  const opts = approval ? (isPlanExit ? (['once', 'deny'] as const) : approval.allowPermanent === false ? APPROVAL_OPTS.filter(o => o !== 'always') : APPROVAL_OPTS) : []

  useEffect(() => {
    if (!isPlanExit || !approval?.requestId || !gateway) { setPlanDoc(null); setPlanLoading(false); return }
    let alive = true
    setPlanDoc(null); setPlanLoading(true)
    const sid = ui.sid ?? ui.info?.session_id
    const baseParams = sid ? { session_id: sid } : {}
    void gateway.rpc<{ ok?: boolean; artifacts?: unknown[] }>('artifacts.list', baseParams, { reportError: false })
      .then(async listRes => {
        const targetId = alive && listRes?.ok && Array.isArray(listRes.artifacts) ? pickLatestPlanArtifactId(listRes.artifacts) : null
        if (!targetId) return
        const readRes = await gateway.rpc<{ ok?: boolean; artifact?: Record<string, unknown> }>('artifacts.read', { ...baseParams, id: targetId }, { reportError: false })
        if (!alive || !readRes?.ok || !isPlainObject(readRes.artifact)) return
        const content = typeof readRes.artifact.content === 'string' ? readRes.artifact.content : ''
        if (content.trim()) setPlanDoc({ id: targetId, title: typeof readRes.artifact.title === 'string' && readRes.artifact.title.trim() ? readRes.artifact.title.trim() : 'Plan', content })
      })
      .catch(() => {}).finally(() => { if (alive) setPlanLoading(false) })
    return () => { alive = false }
  }, [approval?.requestId, gateway, isPlanExit, ui.info?.session_id, ui.sid])

  const chooseDynamicApprovalOption = useCallback((opt: ApprovalOption) => actions.answerApproval(approvalChoiceForOptionKind(opt.kind), opt.option_id), [actions])
  const toggleMultiChoice = useCallback((choice: string) => setSelectedMulti(prev => (prev.includes(choice) ? prev.filter(i => i !== choice) : [...prev, choice])), [])
  const commitClarifyAnswer = useCallback((value: ClarifyAnswerValue) => {
    if (!activeClarifyQuestion) return
    const nextAnswers: Record<string, ClarifyAnswerValue> = { ...collectedAnswers, [activeClarifyQuestion.id]: value }
    if (stepIndex + 1 < clarifyQuestions.length) {
      setCollectedAnswers(nextAnswers); setStepIndex(stepIndex + 1); setSel(0); setSelectedMulti([]); setCustomClarify(false)
      return
    }
    actions.answerClarify(clarifyQuestions.length > 1 ? nextAnswers : value)
  }, [actions, activeClarifyQuestion, clarifyQuestions.length, collectedAnswers, stepIndex])

  useKeyboard(event => {
    const name = event.name
    if (secret || sudo) {
      handleMaskedInputKey(event, setMaskedValue, () => (secret ? actions.answerSecret(maskedValue) : actions.answerSudo(maskedValue)), () => (secret ? actions.answerSecret('') : actions.answerSudo('')))
      return
    }
    if (approval) {
      if (overlay.artifacts) return
      if ((isPageUpKey(event) || isPageDownKey(event)) && !event.shift) { approvalScroll.current?.scrollBy(isPageUpKey(event) ? -3 : 3); consumeKey(event); return }
      if (isPlanExit && (event.sequence ?? '').toLowerCase() === 'o' && !event.ctrl && !event.meta && !event.super) { patchOverlayState({ artifacts: planDoc?.id || true }); consumeKey(event); return }
      const letter = approvalKeyChoice(event.sequence ?? '')
      const n = Number.parseInt(event.sequence ?? '', 10)
      const count = dynamicApprovalOptions ? dynamicApprovalOptions.length : opts.length
      if (name === 'up') setSel(s => Math.max(0, s - 1))
      else if (name === 'down') setSel(s => Math.min(count - 1, s + 1))
      else if (dynamicApprovalOptions) {
        const rejectOption = dynamicApprovalOptions.find(o => o.kind === 'reject_once') ?? dynamicApprovalOptions.find(o => o.kind === 'reject_always')
        const allowOnceOption = dynamicApprovalOptions.find(o => o.kind === 'allow_once') ?? dynamicApprovalOptions.find(o => o.kind !== 'reject_once' && o.kind !== 'reject_always')
        const allowAlwaysOption = dynamicApprovalOptions.find(o => o.kind === 'allow_always')
        if (name === 'escape' || letter === 'deny') rejectOption ? chooseDynamicApprovalOption(rejectOption) : actions.answerApproval('deny')
        else if (letter === 'once' && allowOnceOption) chooseDynamicApprovalOption(allowOnceOption)
        else if (letter === 'session' && allowAlwaysOption) chooseDynamicApprovalOption(allowAlwaysOption)
        else if (n >= 1 && n <= dynamicApprovalOptions.length) chooseDynamicApprovalOption(dynamicApprovalOptions[n - 1]!)
        else if (isAcceptKey(event)) chooseDynamicApprovalOption(dynamicApprovalOptions[sel] ?? dynamicApprovalOptions[0]!)
        else return
      } else {
        if (name === 'escape') actions.answerApproval('deny')
        else if (letter && (!isPlanExit || letter !== 'session')) actions.answerApproval(letter)
        else if (n >= 1 && n <= opts.length) actions.answerApproval(opts[n - 1]!)
        else if (isAcceptKey(event)) actions.answerApproval(opts[sel]!)
        else return
      }
      consumeKey(event); return
    }
    if (confirm) {
      const lower = (event.sequence ?? '').toLowerCase()
      if (name === 'escape' || lower === 'n') { patchOverlayState({ confirm: null }); consumeKey(event) }
      else if (lower === 'y' || isAcceptKey(event)) { patchOverlayState({ confirm: null }); confirm.onConfirm(); consumeKey(event) }
      return
    }
    if (clarify && !providerClarify) {
      if (typingClarify) {
        if (name === 'escape') {
          if (clarifyChoices.length) setCustomClarify(false)
          else if (stepIndex > 0) { setStepIndex(s => Math.max(0, s - 1)); setSel(0); setSelectedMulti([]) }
          else actions.answerClarify('')
          consumeKey(event)
        }
        return
      }
      if (clarify.mode === 'url' && clarify.url && (event.sequence ?? '').toLowerCase() === 'o') { openExternalUrl(clarify.url); consumeKey(event); return }
      const maxIdx = clarifyAllowFreeform ? clarifyChoices.length : Math.max(0, clarifyChoices.length - 1)
      const n = Number.parseInt(event.sequence ?? '', 10)
      if (name === 'escape') {
        if (stepIndex > 0) {
          const prevIdx = Math.max(0, stepIndex - 1)
          const prevAnswer = clarifyQuestions[prevIdx] ? collectedAnswers[clarifyQuestions[prevIdx]!.id] : undefined
          setStepIndex(prevIdx); setSel(0); setSelectedMulti(Array.isArray(prevAnswer) ? prevAnswer : [])
        } else actions.answerClarify(clarifyCancelAnswer)
      } else if (name === 'up') setSel(s => Math.max(0, s - 1))
      else if (name === 'down') setSel(s => Math.min(maxIdx, s + 1))
      else if (clarifyMultiSelect && (name === 'space' || event.sequence === ' ')) { if (clarifyChoices[sel] !== undefined) toggleMultiChoice(clarifyChoices[sel]!) }
      else if (n >= 1 && n <= clarifyChoices.length) { clarifyMultiSelect ? toggleMultiChoice(clarifyChoices[n - 1]!) : commitClarifyAnswer(clarifyChoices[n - 1]!) }
      else if (isAcceptKey(event)) {
        if (clarifyAllowFreeform && sel === clarifyChoices.length) setCustomClarify(true)
        else if (clarifyMultiSelect) {
          const ordered = clarifyChoices.filter(c => selectedMulti.includes(c))
          const chosen = ordered.length > 0 ? ordered : clarifyChoices[sel] ? [clarifyChoices[sel]!] : []
          if (chosen.length > 0) commitClarifyAnswer(chosen)
        } else if (clarifyChoices[sel] !== undefined) commitClarifyAnswer(clarifyChoices[sel]!)
      } else return
      consumeKey(event)
    }
  })

  usePaste(event => {
    if (!secret && !sudo) return
    event.preventDefault(); event.stopPropagation()
    setMaskedValue(v => v + decodePaste(event.bytes))
  })

  useEffect(() => {
    setSel(0); setCustomClarify(false); setStepIndex(0); setCollectedAnswers({}); setSelectedMulti([]); setMaskedValue('')
  }, [approval, confirm, clarify, secret, sudo])

  const footerWidth = Math.max(16, composerColumns - 2)
  const footerGap = terminalRows >= 24 ? 1 : 0

  if (approval) {
    const compact = terminalRows < 32 || composerColumns < 76
    const chromeRows = 2 + (dynamicApprovalOptions ? dynamicApprovalOptions.length : opts.length) + (compact ? 1 : 0) + footerGap
    const optionsBlock = (
      <ApprovalOptionsBlock compact={compact} dynamicOptions={dynamicApprovalOptions} footerGap={footerGap} footerWidth={footerWidth}
        isPlanExit={isPlanExit} onChooseDynamic={chooseDynamicApprovalOption} onChooseStatic={actions.answerApproval} opts={opts} sel={sel} t={t} />
    )

    if (isPlanExit) {
      const planDrawerLimit = Math.min(28, Math.max(10, Math.floor(terminalRows * 0.58)))
      const planPreviewHeight = Math.max(2, Math.min(planDoc ? Math.max(4, planDoc.content.split('\n').length + 2) : 2, Math.max(3, planDrawerLimit - chromeRows)))
      return (
        <InlinePromptPanel accent={t.ds.hairline}>
          <Box flexShrink={0} justifyContent="space-between" width="100%">
            <Text bold color={t.ds.title} wrap="truncate-end">Plan ready{planDoc?.title ? ` — ${planDoc.title}` : ''}</Text>
            {!compact ? <Text color={t.ds.meta}>o full screen · ⌃b/⌃f scroll</Text> : null}
          </Box>
          <scrollbox ref={approvalScroll} style={{ height: planPreviewHeight, flexShrink: 0, width: '100%' }}>
            <Box flexDirection="column" flexShrink={0} paddingLeft={1} paddingRight={1} width="100%">
              {planDoc ? <StyledMarkdownDoc content={planDoc.content.trimStart()} marginTop={0} t={t} />
                : planLoading ? <Text color={t.ds.meta}>Loading plan artifact…</Text>
                  : <Text color={t.ds.secondary} wrap="wrap">No saved plan artifact found in this session. Press o to open /artifacts, or approve below to exit plan mode.</Text>}
            </Box>
          </scrollbox>
          {optionsBlock}
        </InlinePromptPanel>
      )
    }

    const approvalDiffs = approval.diffs?.length ? approval.diffs : approval.diff ? [approval.diff] : []
    const diffPreview = approvalDiffs.length > 0 ? formatApprovalDiffPreview(approvalDiffs, compact ? 6 : 12) : []
    const effectiveCwd = approval.cwd || ui.info?.cwd
    const commandLines = wrapWithContinuation(approval.command, Math.max(1, contentColumnWidth(composerColumns) - 8))
    const descriptionLines = approval.description || effectiveCwd
      ? Math.max(1, Math.ceil(stringWidth(`${approval.description ?? ''}${approval.description && effectiveCwd ? ' · ' : ''}${effectiveCwd ?? ''}`) / Math.max(12, contentColumnWidth(composerColumns) - 8)))
      : 0
    const previewLines = commandLines.length + descriptionLines + (approval.locations?.length ? Math.min(6, approval.locations.length) : 0) + (diffPreview.length > 0 ? diffPreview.length + 1 : 0)
    const previewHeight = Math.max(1, Math.min(previewLines, Math.max(1, inlineDrawerHeightLimit(terminalRows) - chromeRows)))

    return (
      <InlinePromptPanel accent={t.ds.hairline}>
        <Text bold color={t.ds.title}>Approve action</Text>
        <scrollbox ref={approvalScroll} style={{ height: previewHeight, flexShrink: 0 }}>
          <Box flexDirection="column" flexShrink={0}>
            {commandLines.map((line, index) => <Text color={t.ds.strong} key={index}>{'  '}{line}</Text>)}
            {approval.description ? <Text color={t.ds.secondary} wrap="wrap">{'  '}{approval.description}{effectiveCwd ? ` · ${effectiveCwd}` : ''}</Text>
              : effectiveCwd ? <Text color={t.ds.meta} wrap="wrap">{'  '}{effectiveCwd}</Text> : null}
            {approval.locations?.slice(0, 6).map((loc, idx) => (
              <Text color={t.ds.meta} key={idx} wrap="truncate-end">{'  '}{loc.path}{loc.line !== undefined ? `:${loc.line}` : ''}</Text>
            ))}
            {diffPreview.length > 0 ? (
              <>
                <Text color={t.ds.caption}>{'  '}{approvalDiffs.length > 1 ? `DIFF PREVIEW (${approvalDiffs.length} files)` : 'DIFF PREVIEW'}</Text>
                {diffPreview.map((line, idx) => (
                  <Text color={line.kind === 'add' ? t.color.statusGood : line.kind === 'del' ? t.color.error : line.kind === 'header' ? t.ds.strong : t.ds.meta} key={idx} wrap="truncate-end">
                    {'  '}{line.text}
                  </Text>
                ))}
              </>
            ) : null}
          </Box>
        </scrollbox>
        {optionsBlock}
      </InlinePromptPanel>
    )
  }

  if (confirm) {
    const accent = confirm.danger ? t.color.error : t.color.warn
    return (
      <InlinePromptPanel accent={accent}>
        <Text bold color={accent}>{confirm.title}</Text>
        {confirm.detail ? <><Box flexShrink={0} height={1} /><Text color={t.color.text} wrap="wrap">{confirm.detail}</Text></> : null}
        <Box flexShrink={0} height={1} />
        <KeyboardHintFooter optional={[{ key: 'y/enter', action: 'confirm' }]} pinned={[{ key: 'n/esc', action: 'cancel' }]} t={t} width={footerWidth} />
      </InlinePromptPanel>
    )
  }

  if (clarify && !providerClarify && activeClarifyQuestion) {
    const visibleChoices = clarifyAllowFreeform ? [...clarifyChoices, 'Other (type your answer)'] : clarifyChoices
    return (
      <InlinePromptPanel accent={t.ds.hairline}>
        {clarifyQuestions.length > 1 ? <Text color={t.color.accent}>{`Question ${stepIndex + 1} of ${clarifyQuestions.length}`}</Text> : null}
        <Text bold color={t.ds.title} wrap="wrap">{activeClarifyQuestion.question}</Text>
        {clarify.mode === 'url' && clarify.url ? <Text color={t.color.accent} wrap="wrap">{`  URL: ${clarify.url}`}</Text> : null}
        {typingClarify ? (
          <>
            <Box backgroundColor={t.color.statusBg} paddingX={1} paddingY={0}>
              <Text color={t.color.accent}>{`${t.brand.prompt} `}</Text>
              <PromptTextarea maxHeight={6} placeholder={activeClarifyQuestion.placeholder || 'Type your answer…'} textareaRef={clarifyRef} t={t}
                onSubmit={() => {
                  const answer = clarifyRef.current?.plainText.trim() ?? ''
                  if (!answer) return
                  commitClarifyAnswer(clarifyMultiSelect ? [...new Set([...clarifyChoices.filter(c => selectedMulti.includes(c)), answer])] : answer)
                  clarifyRef.current?.clear()
                }} />
            </Box>
            <Box flexShrink={0} marginTop={footerGap} width="100%">
              <KeyboardHintFooter optional={[{ key: 'enter', action: 'send' }, { key: 'shift+enter', action: 'newline' }]} pinned={[{ key: 'esc', action: clarifyChoices.length || stepIndex > 0 ? 'back' : 'cancel' }]} t={t} width={footerWidth} />
            </Box>
          </>
        ) : (
          <>
            {visibleChoices.map((choice, i) => {
              const isOther = clarifyAllowFreeform && i === clarifyChoices.length
              const checkbox = clarifyMultiSelect && !isOther ? (selectedMulti.includes(choice) ? '[x] ' : '[ ] ') : ''
              return (
                <ChoiceRow active={sel === i} key={i} label={`${i + 1}. ${checkbox}${choice}`} wrap="wrap" t={t}
                  onClick={() => (isOther ? setCustomClarify(true) : clarifyMultiSelect ? toggleMultiChoice(choice) : commitClarifyAnswer(choice))} />
              )
            })}
            <Box flexShrink={0} marginTop={footerGap} width="100%">
              <KeyboardHintFooter
                optional={clarifyMultiSelect
                  ? [{ key: '↑/↓', action: 'move' }, { key: `space/1-${clarifyChoices.length}`, action: 'toggle' }, { key: 'enter', action: 'confirm' }]
                  : [...(clarify.mode === 'url' && clarify.url ? [{ key: 'o', action: 'open link' }] : []), { key: '↑/↓', action: 'select' }, { key: `1-${clarifyChoices.length}`, action: 'quick' }, { key: 'enter', action: 'confirm' }]}
                pinned={[{ key: 'esc', action: stepIndex > 0 ? 'back' : 'cancel' }]} t={t} width={footerWidth} />
            </Box>
          </>
        )}
      </InlinePromptPanel>
    )
  }

  if (secret || sudo) {
    return (
      <InlinePromptPanel accent={t.color.warn}>
        <Text bold color={t.color.warn}>{secret?.prompt ?? 'sudo password required'}</Text>
        {secret ? <Text color={t.color.muted}>for {secret.envVar}</Text> : null}
        <Text color={maskedValue.length > 0 ? t.color.text : t.color.muted}>
          <Span color={t.color.accent}>{`${t.brand.prompt} `}</Span>
          {maskedValue.length > 0 ? '•'.repeat(Math.min(maskedValue.length, 48)) : secret ? 'Type secret…' : 'Type password…'}
        </Text>
        <Box flexShrink={0} marginTop={footerGap} width="100%">
          <KeyboardHintFooter optional={[{ key: 'enter', action: 'submit' }]} pinned={[{ key: 'esc/ctrl+c', action: 'cancel' }]} t={t} width={footerWidth} />
        </Box>
      </InlinePromptPanel>
    )
  }

  return null
}

// ── Composer ───────────────────────────────────────────────────────────────

const QueuePanel = memo(function QueuePanel({ composer }: Pick<AppLayoutProps, 'composer'>) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()
  if (!composer.queuedDisplay.length) return null
  if (height < 24) {
    const editing = composer.queueEditIdx === null ? undefined : composer.queuedDisplay[composer.queueEditIdx]
    return (
      <Box backgroundColor={t.color.completionBg} flexShrink={0} paddingX={2}>
        <Text color={editing === undefined ? t.color.muted : t.color.accent} wrap="truncate-end">
          {editing === undefined ? `→ ${composer.queuedDisplay.length} queued · ${composer.queuedDisplay.at(-1) ?? ''}` : `✎ ${editing}`}
        </Text>
      </Box>
    )
  }
  return (
    <Box backgroundColor={t.color.completionBg} flexDirection="column" flexShrink={0} paddingX={2}>
      {composer.queuedDisplay.map((message, index) => (
        <Text color={index === composer.queueEditIdx ? t.color.accent : t.color.text} key={index} wrap="truncate-end">
          {index === composer.queueEditIdx ? '✎ ' : '→ '}{message}
        </Text>
      ))}
    </Box>
  )
})

export function AttachmentsPanel() {
  const attachments = useStore($attachments)
  const t = useStore($uiTheme)
  const [expanded, setExpanded] = useState(false)
  if (!attachments.length) return null
  return (
    <Box flexDirection="column" flexShrink={0} paddingX={1}>
      <Box flexShrink={0} onClick={() => setExpanded(open => !open)}>
        <Text color={t.color.muted} wrap="truncate-end">
          <Span color={t.color.accent}>{expanded ? '▾ ' : '▸ '}</Span>
          <Span color={t.ds.secondary}>{formatAttachmentSummary(attachments)}</Span>
          <Span color={t.ds.caption}>{'  (/image clear to drop)'}</Span>
        </Text>
      </Box>
      {expanded ? attachments.map((item, idx) => (
        <Text color={t.ds.caption} key={`${item.path}:${idx}`} wrap="truncate-end">{`  ${item.name} · ${formatAttachmentBytes(item.size)} · ${item.mediaType}`}</Text>
      )) : null}
    </Box>
  )
}

export function summarizeLiveDockDetail(raw: string): string {
  const collapsed = raw.replace(/\s+/g, ' ').trim()
  if (!collapsed) return ''
  const braceIdx = collapsed.indexOf('{')
  if (braceIdx < 0) return collapsed
  const prefix = collapsed.slice(0, braceIdx).replace(/[\s:\-–—]+$/, '').trim()
  try {
    const parsed: unknown = JSON.parse(collapsed.slice(braceIdx).trim())
    if (isPlainObject(parsed)) {
      let summary = ''
      if (Array.isArray(parsed.command)) summary = parsed.command.map(String).join(' ').trim()
      else for (const key of DOCK_DETAIL_KEYS) if (typeof parsed[key] === 'string') { summary = (parsed[key] as string).trim(); break }
      if (summary) return prefix ? `${prefix} ${summary}` : summary
    }
  } catch { /* truncated or non-JSON tail */ }
  return prefix
}

const cleanSwarmDockPostPreview = (raw: string): string =>
  raw.replace(/^\s*\|?\s*[-:]+\s*(?:\|\s*[-:]+\s*)+\|?\s*$/gm, ' ').replace(/^\s*#{1,6}\s+/gm, '').replace(/^\s*[-*+]\s+/gm, '')
    .replace(/```[^\n]*/g, ' ').replace(/`+/g, '').replace(/\*\*|__/g, '').replace(/\s+#{1,6}\s+/g, ' ').replace(/\s*\|\s*/g, ' · ').replace(/\s+/g, ' ').trim()

function parseTimestampMs(raw?: number | string): number | null {
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) return raw < 1e12 ? raw * 1000 : raw
  if (typeof raw === 'string' && raw.trim()) { const parsed = Date.parse(raw); if (Number.isFinite(parsed) && parsed > 0) return parsed }
  return null
}

function activeSwarmWorkersForDock(
  swarmStatus: ReturnType<typeof getSwarmSliceForSession>['status'],
  activeSubagents: ReadonlyArray<{ id?: string; name?: string; title?: string }>
) {
  if (!swarmStatus?.active || !swarmStatus.members.length) return []
  const seen = new Set<string>()
  for (const agent of activeSubagents) for (const v of [agent.id, agent.name, agent.title]) if (v) seen.add(v.trim().toLowerCase())
  return swarmStatus.members.filter(m => {
    if (m.role === 'coordinator' || m.killed || m.state !== 'working') return false
    const nk = m.name.trim().toLowerCase()
    const ck = m.conversation_id?.trim().toLowerCase()
    return !(nk && seen.has(nk)) && !(ck && seen.has(ck))
  })
}

const DockStatusLine = ({ boldHeading, detail, dotColor, heading, onClick, shimmer, suffix, t, tick }: {
  boldHeading: boolean; detail: string; dotColor: string; heading: string; onClick: () => void; shimmer: boolean; suffix: string; t: Theme; tick: number
}) => (
  <Box flexShrink={0} onClick={onClick} width="100%">
    <Text wrap="truncate-end">
      <Span color={dotColor}>{`${GLYPH.state} `}</Span>
      <Span bold={boldHeading} color={t.ds.title}>{heading}</Span>
      {detail ? (shimmer ? <ShimmerText active t={t} text={`  ${detail}`} tick={tick} /> : <Span color={t.ds.meta}>{`  ${detail}`}</Span>) : null}
      {suffix ? <Span color={t.ds.caption}>{suffix}</Span> : null}
    </Text>
  </Box>
)

function ComposerLiveDock({ activityNow, activityRows }: { activityNow: number; activityRows: readonly ActivityRow[] }) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const swarmStore = useStore($swarmStore)
  const subagents = useTurnSelector(s => s.subagents)
  const sid = ui.sid ?? ui.info?.session_id
  const swarmSlice = getSwarmSliceForSession(swarmStore, sid)
  const swarmStatus = swarmSlice.status
  const swarmCounts = swarmStatus?.active ? summarizeSwarmCounts(swarmStatus) : null
  const hasSwarm = Boolean(swarmStatus?.active && swarmCounts)
  const swarmWorking = Boolean(swarmCounts && swarmCounts.working > 0)

  const activeAgents = useMemo(() => {
    const active = subagents.filter(a => { const g = agentGroup(a.status); return g === 'input' || g === 'working' })
    return active.sort((a, b) => (agentGroup(a.status) === 'input' ? 0 : 1) - (agentGroup(b.status) === 'input' ? 0 : 1))
  }, [subagents])
  const workingSwarmWorkers = useMemo(() => activeSwarmWorkersForDock(swarmStatus, activeAgents), [activeAgents, swarmStatus])
  const maxTaskRows = height < 20 ? 1 : height < 28 ? 2 : 3
  const backgroundTasks = useMemo(() => selectDockBackgroundTasks(activityRows, activityNow, maxTaskRows), [activityNow, activityRows, maxTaskRows])

  const swarmHead = Math.max(swarmStatus?.head ?? 0, swarmSlice.head)
  const swarmDismissKey = hasSwarm && swarmStatus ? `${sid ?? ''}:${swarmHead}:${swarmCounts?.working ?? 0}:${swarmCounts?.waiting ?? 0}` : ''
  const [dismissedSwarmKey, setDismissedSwarmKey] = useState<string | null>(null)
  const showSwarmRow = hasSwarm && !(!swarmWorking && Boolean(swarmDismissKey) && dismissedSwarmKey === swarmDismissKey)

  useKeyboard(event => {
    if (event.name !== 'x' || !(event.meta || event.option) || event.ctrl || event.super || overlayBlocksBackgroundHotkeys($overlayState.get())) return
    if (!hasSwarm || swarmWorking || !swarmDismissKey) return
    consumeKey(event); setDismissedSwarmKey(swarmDismissKey)
  })

  const dockTick = useShimmerTick((showSwarmRow && swarmWorking) || workingSwarmWorkers.length > 0 || activeAgents.some(a => agentGroup(a.status) === 'working'))
  if (!showSwarmRow && !workingSwarmWorkers.length && !activeAgents.length && !backgroundTasks.visible.length) return null

  const now = Date.now()
  const dockCols = Math.max(24, Math.floor(width) - 2)
  const maxAgents = height < 20 ? (showSwarmRow ? 0 : 1) : height < 28 ? 2 : 4
  const combinedRows = [
    ...workingSwarmWorkers.map(member => {
      const snap = swarmSlice.activities[member.name]
      const ts = parseTimestampMs(snap?.updated_at) ?? parseTimestampMs(member.parked_since) ?? parseTimestampMs(member.last_post_time)
      return {
        detail: summarizeLiveDockDetail(snap?.summary?.trim() || member.current_activity?.trim() || 'Working') || 'Working',
        dotColor: t.color.warn, elapsed: ts !== null && now >= ts ? telemetryDuration(now - ts) : '',
        heading: `Agent(worker: ${member.name})`, key: `swarm-worker:${member.name}`, onClick: () => openOverlayIfUnblocked({ swarm: true }), working: true
      }
    }),
    ...activeAgents.map(agent => {
      const group = agentGroup(agent.status)
      const working = group === 'working'
      const role = agent.agentType?.trim()
      const displayName = agent.title || agent.name
      const rawNote = agent.notes.at(-1)
      return {
        detail: (rawNote ? summarizeLiveDockDetail(rawNote) : '') || summarizeLiveDockDetail(agent.goal || '') || (agent.status || '').trim(),
        dotColor: group === 'failed' ? t.color.error : working || group === 'input' ? t.color.warn : t.color.ok,
        elapsed: agent.startedAt ? telemetryDuration(Math.max(0, now - agent.startedAt)) : '',
        heading: role ? `Agent(${role}: ${displayName})` : `Agent(${displayName})`,
        key: agent.id, onClick: () => openOverlayIfUnblocked({ agents: true, agentsInspectId: agent.id }), working
      }
    })
  ]
  const visibleRows = combinedRows.slice(0, maxAgents)
  const hiddenAgents = Math.max(0, combinedRows.length - visibleRows.length)
  const latestPost = swarmSlice.messages.at(-1)
  const latestPostText = latestPost ? cleanSwarmDockPostPreview(latestPost.text) : ''
  const swarmTitleText = `Swarm(${swarmStatus?.title.trim() || 'Immortals'})`
  const swarmTail = swarmWorking ? ` · ${swarmHead} posts · alt+s board` : ` · ${swarmHead} posts · alt+s board · alt+x dismiss`
  const rawSwarmSummary = swarmWorking
    ? (latestPost && latestPostText ? `${latestPost.agent}: ${latestPostText}` : '') || swarmStatus?.overview?.summary?.trim() || (swarmCounts ? `${swarmCounts.working} working · ${swarmCounts.waiting} waiting` : '')
    : 'Done'
  const swarmSummary = rawSwarmSummary ? truncateEnd(rawSwarmSummary, Math.max(12, dockCols - stringWidth(`${GLYPH.state} ${swarmTitleText}  ${swarmTail}`))) : ''

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={height >= 24 ? 1 : 0} paddingX={1} width="100%">
      {showSwarmRow && swarmStatus && swarmCounts ? (
        <DockStatusLine boldHeading detail={swarmSummary} dotColor={swarmWorking ? t.color.warn : t.color.ok} heading={swarmTitleText}
          onClick={() => openOverlayIfUnblocked({ swarm: true })} shimmer={swarmWorking} suffix={swarmTail} t={t} tick={dockTick} />
      ) : null}
      {visibleRows.map(row => (
        <DockStatusLine boldHeading={row.working} detail={row.detail} dotColor={row.dotColor} heading={row.heading} key={row.key}
          onClick={row.onClick} shimmer={row.working} suffix={row.elapsed ? ` · ${row.elapsed}` : ''} t={t} tick={dockTick} />
      ))}
      {hiddenAgents > 0 ? <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ agents: true })}><Text color={t.ds.caption} wrap="truncate-end">{`↓ ${hiddenAgents} more`}</Text></Box> : null}
      {backgroundTasks.visible.map(task => {
        const toneColor = task.tone === 'failed' ? t.color.error : task.tone === 'done' ? t.color.ok : t.color.warn
        const clockPrefix = task.clock ? `${task.clock} ` : ''
        const stateSuffix = ` ${task.stateLabel}`
        return (
          <Box flexShrink={0} key={`bg-task:${task.id}`} onClick={() => openOverlayIfUnblocked({ activity: true })} width="100%">
            <Text wrap="truncate-end">
              <Span color={toneColor}>{`${GLYPH.state} `}</Span>
              {clockPrefix ? <Span color={t.ds.meta}>{clockPrefix}</Span> : null}
              <Span color={t.color.accent}>{truncateEnd(task.command, Math.max(10, dockCols - stringWidth(`${GLYPH.state} ${clockPrefix}${stateSuffix}`)))}</Span>
              <Span color={toneColor}>{stateSuffix}</Span>
            </Text>
          </Box>
        )
      })}
      {backgroundTasks.hiddenCount > 0 ? (
        <Box flexShrink={0} onClick={() => openOverlayIfUnblocked({ activity: true })}><Text color={t.ds.caption} wrap="truncate-end">{`↓ ${backgroundTasks.hiddenCount} more task(s) · /activity`}</Text></Box>
      ) : null}
    </Box>
  )
}

export function Composer({ composer, inlineDrawer }: Pick<AppLayoutProps, 'composer'> & { inlineDrawer?: ReactNode }) {
  const ui = useStore($uiState)
  const isBlocked = useStore($isBlocked)
  const t = useStore($uiTheme)
  const swarmStore = useStore($swarmStore)
  const subagents = useTurnSelector(s => s.subagents)
  const ref = useRef<TextareaRenderable | null>(null)
  const { height: terminalRows } = useTerminalDimensions()

  useEffect(() => { registerComposerFocusTarget(ref.current); return () => registerComposerFocusTarget(null) }, [])

  const rawModel = ui.info?.model?.trim() ?? ''
  const modelLabel = rawModel ? configuredModelLabel(rawModel) : 'choose model (/provider)'
  const effort = ui.info?.reasoning_effort?.trim() ?? ''
  const { max: ctxMax, used: ctxUsed } = usageCounts(ui.usage)
  const ctxPercent = ctxMax > 0 ? Math.min(100, Math.round((ctxUsed / ctxMax) * 100)) : null
  const ctxLabel = ctxPercent !== null && ctxPercent > 0 ? `${ctxPercent}% ctx` : ''
  const activeSubagents = useMemo(() => subagents.filter(a => { const g = agentGroup(a.status); return g === 'working' || g === 'input' }), [subagents])
  const activeSwarmWorkerCount = activeSwarmWorkersForDock(getSwarmSliceForSession(swarmStore, ui.sid ?? ui.info?.session_id).status, activeSubagents).length
  const activity = useActivity(ui.sid ?? ui.info?.session_id ?? null)
  const activeTaskCount = useMemo(() => selectDockBackgroundTasks(activity.rows, activity.now, 0).activeCount, [activity.now, activity.rows])
  const taskLabel = activeTaskCount > 0 ? `${activeTaskCount} task(s) · /activity` : ''
  const activeSubagentCount = activeSubagents.length + activeSwarmWorkerCount
  const subagentLabel = activeSubagentCount > 0 ? `${activeSubagentCount} subagent(s)` : ''
  const modeDisplay = composerModeDisplay(ui.info?.mode, ui.info?.permission_mode)
  const modeColor = modeDisplay.tone === 'warn' ? t.color.warn : modeDisplay.tone === 'accent' ? t.color.accent : t.ds.secondary

  const syncInputSelection = useCallback(() => {
    const textarea = ref.current
    if (!textarea || isBlocked) { setInputSelection(null); return }
    const cursor = textarea.cursorOffset
    setInputSelection({ clear: () => {}, collapseToEnd: () => { if (ref.current) ref.current.cursorOffset = ref.current.plainText.length }, end: cursor, start: cursor, value: textarea.plainText })
  }, [isBlocked])

  useEffect(() => {
    const textarea = ref.current
    if (textarea && textarea.plainText !== composer.input) { textarea.setText(composer.input); textarea.cursorOffset = composer.input.length }
    syncInputSelection()
  }, [composer.input, syncInputSelection])

  useEffect(() => () => setInputSelection(null), [])

  const applyDraft = useCallback((value: string, cursor = value.length) => {
    const textarea = ref.current
    if (textarea && textarea.plainText !== value) textarea.setText(value)
    if (textarea) textarea.cursorOffset = Math.max(0, Math.min(cursor, value.length))
    composer.updateInput(value); syncInputSelection()
  }, [composer, syncInputSelection])

  const runPaste = useCallback((bracketed: boolean, hotkey: boolean, text: string) => {
    const textarea = ref.current
    if (isBlocked || !textarea) return false
    const value = textarea.plainText
    const cursor = textarea.cursorOffset
    void Promise.resolve(composer.handleTextPaste({ bracketed, cursor, hotkey, text, value })).then(result => {
      const cur = ref.current
      if (!result || !cur) return
      const rebased = rebasePasteResult({ cursor, value }, result, { cursor: cur.cursorOffset, value: cur.plainText })
      applyDraft(rebased.value, rebased.cursor)
    })
    return true
  }, [applyDraft, composer, isBlocked])

  const onSubmit = () => {
    const value = ref.current?.plainText ?? ''
    const row = isCompletionMenuVisible(terminalRows) ? composer.completions[composer.compIdx] : undefined
    const completion = completionToApplyOnSubmit(value, row?.text, composer.compReplace)
    if (completion !== null) { applyDraft(completion); return }
    composer.submit(value); ref.current?.clear(); composer.updateInput(''); syncInputSelection()
  }

  usePaste(event => {
    if (!runPaste(true, false, decodePaste(event.bytes))) return
    event.preventDefault(); event.stopPropagation()
  })
  useKeyboard(event => {
    if (event.name !== 'v' || !event.ctrl || event.meta || event.super || event.shift) return
    if (runPaste(false, true, '')) event.preventDefault()
  })

  const busyLabels = busyInputLabels(ui.busyInputMode, composer.queuedDisplay.length, composer.queueEditIdx !== null)
  const completionsOpen = !ui.busy && composer.completions.length > 0 && isCompletionMenuVisible(terminalRows)
  const statusBudget = Math.max(10, composer.cols - 2)
  const busyLeftShort = composer.queueEditIdx !== null ? 'esc to cancel edit' : 'esc to cancel'
  const busyLeftFull = composer.queuedDisplay.length > 0 && composer.queueEditIdx === null ? 'esc to cancel · ↑ edit' : busyLeftShort
  const statusPlan = planComposerStatusBar({
    width: statusBudget, mode: modeDisplay, model: modelLabel, reasoning: effort, subagentLabel, taskLabel, ctxLabel, busy: ui.busy, busyLeftFull, busyLeftShort
  })

  const rightSegments = [
    statusPlan.showMode ? { key: 'mode', text: modeDisplay.label, color: modeColor, overlay: { agentSettings: true } } : null,
    statusPlan.showModel ? { key: 'model', text: modelLabel, color: rawModel ? t.ds.meta : t.color.warn, overlay: { modelPicker: true } } : null,
    statusPlan.showReasoning && effort ? { key: 'reasoning', text: effort, color: t.ds.meta, overlay: { reasoningPicker: true } } : null,
    statusPlan.showSubagents && subagentLabel ? { key: 'subagents', text: subagentLabel, color: t.ds.meta, overlay: { agents: true } } : null,
    statusPlan.showTasks && taskLabel ? { key: 'tasks', text: taskLabel, color: t.ds.meta, overlay: { activity: true } } : null,
    statusPlan.showCtx && ctxLabel ? { key: 'ctx', text: ctxLabel, color: ctxPercent !== null && ctxPercent >= 50 ? ctxBarColor(ctxPercent, t) : t.ds.caption, overlay: { contextInspector: true } } : null
  ].filter((seg): seg is NonNullable<typeof seg> => seg !== null)

  return (
    <Box backgroundColor={t.color.statusBg} flexDirection="column" flexShrink={0} width="100%">
      {inlineDrawer ? null : <LiveProgressPill cols={composer.cols} />}
      {inlineDrawer ? null : <ComposerTaskSummary />}
      <Box flexDirection="column" flexShrink={0} width="100%">
        <box height={1} width="100%" flexShrink={0} border={['top']} borderColor={t.ds.hairline} />
        <QueuePanel composer={composer} />
        <AttachmentsPanel />
        <Box alignItems="flex-start" backgroundColor={t.color.statusBg} flexDirection="row" flexShrink={0} gap={1} minHeight={1} paddingX={1}>
          <Text color={t.color.accent}>{t.brand.prompt}</Text>
          <Box flexGrow={1} flexShrink={1} minWidth={1}>
            <textarea cursorColor={t.color.accent} cursorStyle={{ blinking: true, style: 'line' }} focused={!isBlocked}
              focusedBackgroundColor={t.color.statusBg} focusedTextColor={t.color.text} keyBindings={TEXTAREA_KEY_BINDINGS}
              maxHeight={10} minHeight={1} onContentChange={() => { composer.updateInput(ref.current?.plainText ?? ''); syncInputSelection() }}
              onCursorChange={syncInputSelection} onSubmit={onSubmit} placeholder={ui.busy ? busyLabels.placeholder : 'Ask anything, or / for commands'}
              placeholderColor={t.color.muted} ref={ref} style={{ flexGrow: 1, flexShrink: 0 }} textColor={t.color.text} wrapMode="word" />
          </Box>
        </Box>
        {inlineDrawer ? null : <ComposerLiveDock activityNow={activity.now} activityRows={activity.rows} />}
        <box height={1} width="100%" flexShrink={0} border={['bottom']} borderColor={t.ds.hairline} />
        {inlineDrawer ? (
          <Box flexDirection="column" flexShrink={0} maxHeight={inlineDrawerHeightLimit(terminalRows)} overflow="hidden" width="100%">{inlineDrawer}</Box>
        ) : (
          <CompletionMenu compIdx={composer.compIdx} completions={composer.completions} query={activeToken(composer.input)} width={Math.max(10, composer.cols)} />
        )}
        {(inlineDrawer || completionsOpen) && terminalRows >= 24 ? <box height={1} width="100%" flexShrink={0} border={['bottom']} borderColor={t.ds.divider} /> : null}
        <Box alignItems="center" flexDirection="row" flexShrink={0} gap={2} height={1} justifyContent="space-between" overflow="hidden" paddingX={1} width="100%">
          {completionsOpen ? (
            <KeyboardHintFooter optional={[{ key: '↑↓', action: 'navigate' }, { key: 'Tab', action: 'accept' }]} pinned={[{ key: 'Esc', action: 'dismiss' }]} t={t} width={statusBudget} />
          ) : (
            <>
              <Box alignItems="center" flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
                {statusPlan.leftText ? <Text color={t.ds.meta} wrap="truncate-end">{statusPlan.leftText}</Text> : null}
                {inlineDrawer || activity.error ? <BackgroundStatus gapBefore={statusPlan.leftText ? 2 : 0} leadingSeparator={false} sessionId={ui.sid} t={t} /> : null}
              </Box>
              {rightSegments.length > 0 ? (
                <Box alignItems="center" flexDirection="row" flexShrink={0} justifyContent="flex-end" overflow="hidden">
                  {rightSegments.map((seg, index) => (
                    <Box flexShrink={seg.key === 'model' ? 1 : 0} key={seg.key} onMouseDown={() => openOverlayIfUnblocked(seg.overlay)}>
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
        {ui.info?.local_provider_label ? <Box flexShrink={0} paddingX={1}><Text color={t.ds.meta} wrap="truncate-end">{ui.info.local_provider_label}</Text></Box> : null}
      </Box>
    </Box>
  )
}

// ── Full-screen pager (/help, /status, Alt+N notice, …) ────────────────────

function PagerOverlay({ composer, cwdLabel }: { composer: AppLayoutProps['composer']; cwdLabel: string }) {
  const pager = useStore($overlayState).pager
  const t = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  if (!pager) return null
  const fullWidth = Math.max(20, Math.floor(width))
  const fullHeight = Math.max(12, Math.floor(height))
  const padX = fullWidth >= 50 ? 2 : 1
  const innerWidth = Math.max(16, fullWidth - padX * 2)
  const size = Math.max(3, Math.min(composer.pagerPageSize, Math.max(3, fullHeight - ((fullHeight >= 20 ? 1 : 0) + (fullHeight >= 24 ? 4 : 3)))))
  const slice = pager.lines.slice(pager.offset, pager.offset + size)
  const atEnd = pager.offset + size >= pager.lines.length
  const position = atEnd ? `${pager.lines.length} lines` : `${Math.min(pager.offset + size, pager.lines.length)}/${pager.lines.length}`

  return (
    <box backgroundColor={solidCanvasBg(t)} flexDirection="column" height="100%" width="100%">
      {fullHeight >= 20 ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box flexDirection="column" flexGrow={1} minHeight={0} paddingTop={fullHeight >= 24 ? 1 : 0} paddingX={padX} width="100%">
        <SectionRuleHeader label={pager.title || 'View'} meta={innerWidth >= 42 ? position : ''} t={t} width={innerWidth} />
        <Box flexDirection="column" flexGrow={1} minHeight={0} overflow="hidden" width="100%">
          {slice.map((line, i) => <Text color={t.color.text} key={i} wrap="truncate-end">{line || ' '}</Text>)}
        </Box>
        <Box {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})} flexShrink={0} width="100%">
          <KeyboardHintFooter optional={[{ key: '↑/↓', action: 'scroll' }, { key: atEnd ? 'b/⌃b' : 'space/⌃f', action: atEnd ? 'back' : 'page' }, { key: 'g/G', action: 'top/end' }]}
            pinned={[{ key: 'esc/q', action: 'close' }]} t={t} width={innerWidth} />
        </Box>
      </Box>
    </box>
  )
}

// ── Startup welcome & Transcript ────────────────────────────────────────────

export function StartupWelcome({ cols, rows }: { cols: number; composer?: AppLayoutProps['composer']; pulse?: RepoPulse; rows: number }) {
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
  const cwdLine = ui.info?.cwd?.trim() ? shortCwd(ui.info.cwd.trim(), Math.min(84, Math.max(16, cols - leftPad * 2))) : ''

  return (
    <Box alignItems="flex-start" flexDirection="column" flexShrink={0} paddingLeft={leftPad} paddingRight={leftPad} paddingTop={rows >= 20 ? 1 : 0} width="100%">
      <Text wrap="truncate-end"><Span bold color={t.ds.strong}>Xerxes</Span>{versionTag ? <Span color={t.ds.secondary}>{` ${versionTag}`}</Span> : null}</Text>
      <Text color={t.ds.secondary} wrap="truncate-end">{modelDetail ? `${modelLabel} · ${modelDetail}` : modelLabel}</Text>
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
    if (!shouldAutoScrollLiveTail(active, scrollRef.current)) return
    queueMicrotask(() => { if (shouldAutoScrollLiveTail(active, scrollRef.current)) scrollRef.current?.scrollToBottom() })
  }, [active, scrollRef])
  useEffect(sync, [changeKey, sync])
  useEffect(() => { if (terminalFocused) sync() }, [sync, terminalFocused])
  return null
}

export const createTranscriptScrollAcceleration = () => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 })

const MemoTranscriptRow = memo(function MemoTranscriptRow({
  cols, measureRef, row, t
}: { cols: number; measureRef: (key: string) => (el: unknown) => void; row: AppLayoutProps['transcript']['virtualRows'][number]; t: Theme }) {
  return (
    <box flexDirection="column" flexShrink={0} ref={measureRef(row.key)}>
      <MessageLine cols={cols} leadGap={row.leadGap} msg={row.msg} msgKey={row.key} rail={row.rail} t={t} turnSeconds={row.turnSeconds} turnTools={row.turnTools} />
    </box>
  )
})

const MemoTranscriptList = memo(function MemoTranscriptList({
  cols, end, measureRef, rows, start, t, topSpacer
}: { cols: number; end: number; measureRef: (key: string) => (el: unknown) => void; rows: AppLayoutProps['transcript']['virtualRows']; start: number; t: Theme; topSpacer: number }) {
  const visibleRows = useMemo(() => rows.slice(start, end), [rows, start, end])
  return (
    <>
      {topSpacer > 0 ? <Box flexShrink={0} height={topSpacer} /> : null}
      {visibleRows.map(row => <MemoTranscriptRow cols={cols} key={row.key} measureRef={measureRef} row={row} t={t} />)}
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
  const clamp = (v: number) => Math.max(clampMin ?? 0, Math.min(clampMax ?? Number.POSITIVE_INFINITY, Math.max(0, v)))
  const setSticky = (next: boolean) => { if (scrollbox.stickyScroll !== next) scrollbox.stickyScroll = next }
  const scrollToManual = (nextRaw: number) => {
    lastManualScrollAt = Date.now()
    const next = clamp(nextRaw)
    userScrolledUp = next < maxScrollTop()
    setSticky(!userScrolledUp)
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
    scrollBy: delta => scrollToManual(scrollbox.scrollTop + delta),
    scrollTo: y => scrollToManual(y),
    scrollToBottom: () => {
      const target = maxScrollTop()
      userScrolledUp = false; applyingAutoBottom = true
      try { setSticky(true); scrollbox.scrollTo(target); prevScrollTop = scrollbox.scrollTop } finally { applyingAutoBottom = false }
    },
    scrollToElement: element => { const id = typeof element === 'object' && element && 'id' in element ? String(element.id) : ''; if (id) scrollbox.scrollChildIntoView(id) },
    setClampBounds: (min, max) => { clampMin = min; clampMax = max },
    subscribe: listener => {
      const onScrollChange = () => {
        const current = scrollbox.scrollTop
        const maxScroll = maxScrollTop()
        if (!applyingAutoBottom) {
          if (current < prevScrollTop && current < maxScroll) { userScrolledUp = true; lastManualScrollAt = Date.now(); setSticky(false) }
          else if (userScrolledUp && current > prevScrollTop && current >= maxScroll) { userScrolledUp = false; setSticky(true) }
        }
        prevScrollTop = current
        listener()
      }
      const onLayoutChange = () => listener()
      scrollbox.verticalScrollBar.on('change', onScrollChange)
      scrollbox.on('layout-changed', onLayoutChange)
      return () => { scrollbox.verticalScrollBar.off('change', onScrollChange); scrollbox.off('layout-changed', onLayoutChange) }
    }
  }
}

const InfoOverlay = memo(function InfoOverlay({ kind }: { kind: 'pluginsHub' | 'skillsHub' }) {
  const t = useStore($uiTheme)
  const { height } = useTerminalDimensions()
  const guideScroll = useRef<ScrollBoxRenderable | null>(null)
  useKeyboard(event => {
    if (event.name === 'home' || event.name === 'end') { consumeKey(event); guideScroll.current?.scrollTo(event.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER); return }
    if (isPageUpKey(event) || isPageDownKey(event) || event.name === 'up' || event.name === 'down') {
      consumeKey(event)
      guideScroll.current?.scrollBy((event.name === 'up' || isPageUpKey(event) ? -1 : 1) * (isPageUpKey(event) || isPageDownKey(event) ? Math.max(1, height - 10) : 1))
      return
    }
    if (event.name === 'escape' || event.sequence === 'q') { consumeKey(event); patchOverlayState({ [kind]: false }) }
  })

  const skills = kind === 'skillsHub'
  return (
    <Box flexDirection="column" flexShrink={0} height={Math.min(inlineDrawerHeightLimit(height), skills ? 14 : 18)} paddingX={1} width="100%">
      <Text bold color={t.ds.strong} wrap="truncate-end">{skills ? 'Native skills' : 'Native plugins'}</Text>
      <Text color={t.ds.meta} wrap="truncate-end">{skills ? 'Reusable expertise for the way you work.' : 'Extend your agent with tools of your own.'}</Text>
      <scrollbox ref={guideScroll} flexGrow={1} minHeight={0} contentOptions={{ flexDirection: 'column' }}>
        {(skills ? SKILLS_CARDS : PLUGINS_CARDS).map(([label, command, description]) => (
          <Box key={label} flexDirection="column" flexShrink={0} marginTop={1}>
            <Text wrap="truncate-end"><Span bold color={t.ds.title}>{label}</Span><Span color={t.color.accent}>{`  ${command}`}</Span></Text>
            <Text color={t.ds.secondary} wrap="wrap">{`  ${description}`}</Text>
          </Box>
        ))}
      </scrollbox>
      <InlineKeyboardFooter items={[['↑/↓', 'Scroll'], ['⌃b/⌃f', 'Page'], ['esc/q', 'Close']]} t={t} />
    </Box>
  )
})

// ── Layout root ─────────────────────────────────────────────────────────────

export function SessionTabsHotkey({ actions, activeId, composerEmpty, disabled, onOpenAgentView, tabs }: {
  actions: Pick<AppLayoutActions, 'activateLiveSession' | 'newLiveSession'>
  activeId: null | string; busy: boolean; composerEmpty: boolean; disabled: boolean; onOpenAgentView: () => void; tabs: readonly SessionTab[]
}) {
  useKeyboard(event => {
    if (disabled || !composerEmpty || event.name !== 'left' || event.ctrl || event.meta || event.super || event.shift) return
    const activeIndex = activeId ? tabs.findIndex(tab => tab.id === activeId) : -1
    const leftNeighbor = activeIndex > 0 ? tabs[activeIndex - 1] : undefined
    consumeKey(event)
    leftNeighbor ? actions.activateLiveSession(leftNeighbor.id) : onOpenAgentView()
  })
  return null
}

export function AppLayout({ actions, composer, progress, status, transcript }: Pick<AppLayoutProps, 'actions' | 'composer' | 'progress' | 'status' | 'transcript'>) {
  const ui = useStore($uiState)
  const t = useStore($uiTheme)
  const overlay = useStore($overlayState)
  const liveAgents = useTurnSelector(s => s.subagents)
  const hasLiveTurn = useTurnSelector(s =>
    Boolean(s.streaming || s.streamSegments.length || s.streamPendingTools.length || s.tools.length || s.reasoning || s.activity.length || s.turnTrail.length || s.todos.length || s.outcome || s.subagents.length)
  )
  const allSpawnHistory = useStore($spawnHistory)
  const spawnHistory = useMemo(() => spawnHistoryForSession(allSpawnHistory, ui.sid), [allSpawnHistory, ui.sid])
  const { height } = useTerminalDimensions()
  const scrollAcceleration = useMemo(createTranscriptScrollAcceleration, [])
  const scrollboxRef = useCallback(
    (scrollbox: ScrollBoxRenderable | null) => transcript.virtualHistory.setScrollHandle(scrollbox ? openTuiScrollAdapter(scrollbox) : null),
    [transcript.virtualHistory.setScrollHandle]
  )
  const agentHotkeyBlocked = overlayBlocksBackgroundHotkeys(overlay)

  useKeyboard(event => {
    if (event.name === 'f10' && (!agentHotkeyBlocked || overlay.goal) && !overlay.agents) { consumeKey(event); patchOverlayState({ goal: !overlay.goal }); return }
    if (event.name === 'f9' && !agentHotkeyBlocked && !overlay.agents) { consumeKey(event); toggleAllToolRuns(); return }
    if (event.name === 's' && (event.meta || event.option) && !event.ctrl && !event.super && (!agentHotkeyBlocked || overlay.swarm) && !overlay.agents) {
      consumeKey(event); patchOverlayState({ swarm: !overlay.swarm })
    }
  })

  const sid = ui.sid ?? ui.info?.session_id
  const pendingInteraction = Boolean(overlay.approval || overlay.clarify || overlay.confirm || overlay.secret || overlay.sudo)
  const showStartupWelcome = shouldShowStartupWelcome({ busy: ui.busy, hasLiveTurn, pendingInteraction, transcriptEmpty: composer.empty })
  const hasProviderPrompt = isProviderPrompt(overlay.clarify)
  const hasPromptZone = Boolean(overlay.approval || overlay.confirm || (overlay.clarify && !hasProviderPrompt) || overlay.secret || overlay.sudo)
  const hasInlineDrawer = Boolean(
    hasPromptZone || hasProviderPrompt || overlay.modelPicker || overlay.reasoningPicker || overlay.sessions || overlay.copyPicker ||
    overlay.machinePicker || overlay.sideQuestion || overlay.skillsHub || overlay.pluginsHub
  )
  const inlineDrawer = hasInlineDrawer ? (
    <>
      <PromptZone actions={actions} />
      <ProviderPromptOverlay actions={actions} />
      {overlay.modelPicker ? <ModelPicker onSelect={actions.onModelSelect} /> : null}
      {overlay.reasoningPicker ? <ReasoningPicker onSelect={actions.onReasoningSelect} /> : null}
      {overlay.sessions ? <SessionPicker actions={actions} /> : null}
      {overlay.copyPicker ? <CopyPicker onCopied={actions.sys} /> : null}
      {overlay.machinePicker ? <MachinePicker t={t} initialAlias={typeof overlay.machinePicker === 'string' ? overlay.machinePicker : undefined} onCancel={() => patchOverlayState({ machinePicker: false })} /> : null}
      {overlay.sideQuestion ? <SideQuestionOverlay key={sid ?? 'btw'} sessionId={sid} t={t} /> : null}
      {overlay.skillsHub ? <InfoOverlay kind="skillsHub" /> : null}
      {overlay.pluginsHub ? <InfoOverlay kind="pluginsHub" /> : null}
    </>
  ) : undefined

  const fullScreenViews: ReactNode[] = []
  if (overlay.learning) fullScreenViews.push(<LearningOverlay key="learning" />)
  if (overlay.diff) fullScreenViews.push(<DiffPanelOverlay key="diff" cwd={ui.info?.cwd} onClose={() => patchOverlayState({ diff: false })} t={t} />)
  if (overlay.agents) fullScreenViews.push(<AgentPanelOverlay key="agents" history={spawnHistory} initialInspectId={overlay.agentsInspectId} liveAgents={liveAgents} onClose={() => patchOverlayState({ agents: false, agentsInspectId: null })} t={t} />)
  if (overlay.terminals) fullScreenViews.push(<TerminalPanelOverlay key={`terminals:${sid ?? ''}`} onClose={() => patchOverlayState({ terminals: false })} t={t} />)
  if (overlay.goal) fullScreenViews.push(<GoalOverlay key="goal" t={t} />)
  if (overlay.contextInspector) fullScreenViews.push(<ContextOverlay key="ctx" t={t} />)
  if (overlay.usage) fullScreenViews.push(<UsageOverlay key="usage" t={t} />)
  if (overlay.activity) fullScreenViews.push(<ActivityOverlay key={`activity:${sid ?? ''}`} sessionId={ui.sid} t={t} />)
  if (overlay.forge) fullScreenViews.push(<ForgeOverlay key={`forge:${sid ?? ''}`} sessionId={sid ?? 'unattached'} t={t} onClose={() => patchOverlayState({ forge: false })} />)
  if (overlay.swarm) fullScreenViews.push(<SwarmOverlay key={`swarm:${sid ?? 'swarm'}`} sessionId={sid} t={t} />)
  if (overlay.superagent) fullScreenViews.push(<SuperagentOverlay key="superagent" t={t} />)
  if (overlay.pager) fullScreenViews.push(<PagerOverlay key="pager" composer={composer} cwdLabel={status.cwdLabel} />)
  if (overlay.capabilities) fullScreenViews.push(<CapabilitiesOverlay key="capabilities" t={t} />)
  if (overlay.mcpSettings) fullScreenViews.push(<McpSettingsOverlay key="mcp" t={t} />)
  if (overlay.lspSettings) fullScreenViews.push(<LspSettingsOverlay key="lsp" t={t} />)
  if (overlay.agentSettings) fullScreenViews.push(<AgentSettingsOverlay key="agentSettings" t={t} />)
  if (overlay.customAgentEditor) fullScreenViews.push(<CustomAgentEditor key="customAgent" t={t} onClose={() => patchOverlayState({ customAgentEditor: false })} />)
  if (overlay.presetEditor) fullScreenViews.push(<PresetEditor key={`preset:${sid ?? ''}`} sessionId={sid ?? 'unattached'} t={t} onClose={() => patchOverlayState({ presetEditor: false })} />)
  if (overlay.schedules) fullScreenViews.push(<ScheduleOverlay key="schedules" t={t} />)
  if (overlay.loops) fullScreenViews.push(<ScheduleOverlay key="loops" t={t} followupsOnly />)
  if (overlay.monitors) fullScreenViews.push(<MonitorOverlay key="monitors" t={t} />)
  if (overlay.runs) fullScreenViews.push(<RunOverlay key={`runs:${sid ?? ''}`} t={t} />)
  if (overlay.snapshots) fullScreenViews.push(<SnapshotOverlay key="snapshots" t={t} />)
  if (overlay.workspaces) fullScreenViews.push(<WorkspaceOverlay key="workspaces" t={t} />)
  if (overlay.artifacts) fullScreenViews.push(<ArtifactOverlay key="artifacts" {...(typeof overlay.artifacts === 'string' ? { initialQuery: overlay.artifacts } : {})} t={t} />)

  const bottomDock = (
    <Box flexDirection="column" flexShrink={0} width="100%">
      <Box flexDirection="column" flexShrink={0} paddingX={1} width="100%"><NoticeBanner cols={Math.max(10, composer.cols - 2)} notice={ui.notice} t={t} /></Box>
      <Composer composer={composer} inlineDrawer={inlineDrawer} />
    </Box>
  )

  return (
    <Box backgroundColor={t.color.statusBg} flexDirection="column" flexGrow={1} height="100%" minHeight={0} position="relative" width="100%">
      <LiveTailFollower scrollRef={transcript.scrollRef} />
      <AgentPanelHotkey disabled={agentHotkeyBlocked} onToggle={agents => patchOverlayState({ agents, agentsInspectId: null })} open={overlay.agents} resizeEnabled={overlay.agents} />
      <DiffPanelHotkey disabled={agentHotkeyBlocked || overlay.agents} onToggle={diff => patchOverlayState({ diff })} open={overlay.diff} />
      <TerminalPanelHotkey disabled={agentHotkeyBlocked || overlay.agents} onToggle={terminals => patchOverlayState({ terminals })} open={overlay.terminals} />
      <SessionTabsHotkey actions={actions} activeId={sid ?? null} busy={ui.busy} composerEmpty={!composer.input && composer.inputBuf.length === 0} disabled={agentHotkeyBlocked} onOpenAgentView={() => patchOverlayState({ sessions: true })} tabs={ui.sessionTabs} />
      <TopIdentityBar cwdLabel={status.cwdLabel} t={t} />
      {height >= 24 ? <box height={1} width="100%" flexShrink={0} border={['top']} borderColor={t.ds.divider} /> : null}
      <SessionTabStrip activeId={sid ?? null} onNewTab={() => actions.newLiveSession()} onSelect={id => actions.activateLiveSession(id)} tabs={ui.sessionTabs} t={t} width={composer.cols} />
      <SessionHeader alertsOnly sessionId={sid} t={t} />
      <Box flexDirection="row" flexGrow={1} marginTop={height >= 24 ? 1 : 0} minHeight={0} width="100%">
        <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} minWidth={0}>
          {showStartupWelcome ? (
            <Box key="welcome" flexDirection="column" flexGrow={1} minHeight={0} width="100%">
              <scrollbox style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, width: '100%' }} verticalScrollbarOptions={{ visible: false }}>
                {composer.completions.length ? null : <Box alignItems="flex-start" flexDirection="column" flexShrink={0} width="100%"><StartupWelcome cols={composer.cols} composer={composer} rows={height} /></Box>}
              </scrollbox>
              {bottomDock}
            </Box>
          ) : (
            <Box key="session" flexDirection="column" flexGrow={1} minHeight={0} width="100%">
              {ui.detailsMode === 'expanded' ? <SessionTelemetryRow line={sessionTelemetryLine(ui.usage)} t={t} /> : null}
              <scrollbox ref={scrollboxRef} scrollAcceleration={scrollAcceleration} stickyScroll stickyStart="bottom"
                style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, width: '100%' }} verticalScrollbarOptions={{ visible: false }} viewportCulling>
                <Box flexDirection="column" paddingLeft={2} paddingRight={2} width="100%">
                  <MemoTranscriptList cols={composer.cols} end={transcript.virtualHistory.end} measureRef={transcript.virtualHistory.measureRef} rows={transcript.virtualRows} start={transcript.virtualHistory.start} t={t} topSpacer={transcript.virtualHistory.topSpacer} />
                  <StreamingAssistant cols={composer.cols} />
                  <CompactLiveProgress show={progress.showProgressArea} />
                  {transcript.virtualHistory.bottomSpacer > 0 ? <Box flexShrink={0} height={transcript.virtualHistory.bottomSpacer} /> : null}
                </Box>
              </scrollbox>
              {bottomDock}
            </Box>
          )}
        </Box>
      </Box>
      {fullScreenViews.length > 0 ? (
        <box backgroundColor={solidCanvasBg(t)} flexDirection="column" height="100%" left={0} position="absolute" top={0} width="100%" zIndex={160}>{fullScreenViews}</box>
      ) : null}
    </Box>
  )
}
