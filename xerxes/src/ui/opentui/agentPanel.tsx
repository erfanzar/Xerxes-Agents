// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */

import { DialogEmpty } from './dialogChrome.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { useStore } from '@nanostores/react'
import type { KeyEvent, ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { type MutableRefObject, memo, useEffect, useMemo, useRef, useState } from 'react'

import { useOptionalGateway } from '../app/gatewayContext.js'
import { $panelWidthDelta, toggleAgentRail, adjustPanelWidth, PANEL_WIDTH_STEP } from '../app/panelSizeStore.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { useTurnSelector } from '../app/turnStore.js'
import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'

import {
  AGENT_GROUP_LABEL,
  AGENT_GROUP_STATE,
  agentGroup,
  agentHeading,
  orderAgentRecords,
  type AgentGroup
} from '../lib/agentGroups.js'
import {
  densityFor,
  GLYPH,
  RAIL_DENSITY,
  type NocturneDensity,
  type StateSkin,
  stateSkin
} from '../domain/nocturne.js'

import { agentSidebarWidth } from '../domain/agentPanelLayout.js'

import { OVERLAY_PANEL_SPECS, overlayPanelWidth } from './overlayLayout.js'
import type { SpawnSnapshot } from '../app/spawnHistoryStore.js'
import type { SubagentInterruptResponse } from '../gatewayTypes.js'
export { AGENT_SIDEBAR_BREAKPOINT, shouldShowAgentSidebar } from '../domain/agentPanelLayout.js'
import { retrySubagent, subagentFailed, subagentRetryable } from '../lib/agentRetry.js'
import { fmtDuration, fmtTokens, subagentElapsedSeconds } from '../lib/subagentElapsed.js'
import type { Theme } from '../theme.js'
import type { SubagentProgress } from '../types.js'

import { TopIdentityBar } from './appChrome.js'
import { isPanelResizeKey, KeyboardHintFooter, solidCanvasBg, type KeyboardHintItem } from './diffPanel.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'

import { LeaderRow } from './nocturne.js'
import {
  ImmortalCrestSprite,
  ImmortalRosterStrip,
  memberAccentColor,
  SectionRuleHeader,
  type ImmortalRosterItem,
  type ImmortalSpriteState
} from './immortalSprites.js'
import { cleanToolDisplayArgs, displayToolName } from './messageLine.js'
import { StyledMarkdownDoc, truncateEnd } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner } from './shimmerText.js'

export const AGENT_TITLE_MAX_LENGTH = 24

const TERMINAL_STATUSES = new Set<SubagentProgress['status']>([
  'completed',
  'error',
  'failed',
  'interrupted',
  'timeout'
])

export interface AgentPanelRecord {
  archived: boolean
  childCount: number
  creatorTitle: string
  item: SubagentProgress
  snapshotLabel?: string
  title: string
}

interface AgentPanelProps {
  history: readonly SpawnSnapshot[]
  liveAgents: readonly SubagentProgress[]
  /** Show retry affordances; false when no daemon gateway is connected. */
  retryEnabled?: boolean
  /** Per-agent retry feedback keyed by agent id. */
  retryNotes?: ReadonlyMap<string, string>
  /** Keyboard-selected agent id (overlay only). */
  selectedId?: null | string
  t: Theme
  variant: 'overlay' | 'sidebar'
  /** Drop the header counts — panels too narrow to fit them legibly. */
  compactHeader?: boolean
}

interface AgentPanelOverlayProps extends Omit<AgentPanelProps, 'variant'> {
  /** Open straight into one agent's inspector — set by clicking a rail card. */
  initialInspectId?: null | string
  onClose: () => void
}

const compactLine = (value: string, max: number): string => {
  const line = value.replace(/\s+/g, ' ').trim()

  return line.length > max ? `${line.slice(0, Math.max(1, max - 1)).trimEnd()}…` : line
}

const titleCase = (value: string): string => value.replace(/\b[a-z]/g, letter => letter.toUpperCase())

/**
 * Always provide a concise human label, including for older daemon events
 * that predate the required `title` field. Explicit titles win; a goal-based
 * fallback is more useful than a generic role such as "researcher".
 */
export function shortAgentTitle(agent: SubagentProgress, max = AGENT_TITLE_MAX_LENGTH): string {
  const explicit = agent.title?.trim() || agent.name?.trim()
  const fallback = agent.goal?.trim() || agent.agentType?.trim() || agent.model?.trim() || 'Agent task'
  const withoutRuntimeSuffix = (explicit || fallback).split('#', 1)[0] ?? fallback
  const normalized = titleCase(
    withoutRuntimeSuffix
      .replace(/^\/?root\//i, '')
      .replace(/[-_]+/g, ' ')
      .trim()
  )

  return compactLine(normalized || 'Agent task', Math.max(8, max))
}

const titleForId = (agents: readonly SubagentProgress[]): Map<string, string> => {
  const titles = new Map<string, string>()

  for (const agent of agents) {
    if (!titles.has(agent.id)) {
      titles.set(agent.id, shortAgentTitle(agent))
    }
  }

  return titles
}

/** Live rows come first. Archived snapshots then supply every unique prior agent. */
export function collectAgentPanelRecords(
  liveAgents: readonly SubagentProgress[],
  history: readonly Pick<SpawnSnapshot, 'label' | 'subagents'>[]
): AgentPanelRecord[] {
  const all = [...liveAgents, ...history.flatMap(snapshot => snapshot.subagents)]
  const titles = titleForId(all)
  const seen = new Set<string>()
  const rows: Array<{ archived: boolean; item: SubagentProgress; snapshotLabel?: string }> = []

  for (const item of liveAgents) {
    if (!seen.has(item.id)) {
      rows.push({ archived: false, item })
      seen.add(item.id)
    }
  }

  for (const snapshot of history) {
    for (const item of snapshot.subagents) {
      if (seen.has(item.id)) continue
      rows.push({ archived: true, item, snapshotLabel: snapshot.label })
      seen.add(item.id)
    }
  }

  const childCounts = new Map<string, number>()
  for (const { item } of rows) {
    if (item.parentId) {
      childCounts.set(item.parentId, (childCounts.get(item.parentId) ?? 0) + 1)
    }
  }

  // Ordered here, at the single place records are built, so the overlay, the
  // sidebar, keyboard selection and the inspector all walk the same sequence.
  return orderAgentRecords(rows).map(row => ({
    ...row,
    childCount: childCounts.get(row.item.id) ?? 0,
    creatorTitle:
      (row.item.creatorId && titles.get(row.item.creatorId)) ||
      (row.item.parentId && titles.get(row.item.parentId)) ||
      'Xerxes',
    title: shortAgentTitle(row.item)
  }))
}

const basename = (path: string): string => path.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) || path

const RAW_TOOL_NAME_MAP: Record<string, string> = {
  agent: 'Agent',
  agenttool: 'Agent',
  applypatch: 'Apply Patch',
  applypatchtool: 'Apply Patch',
  artifact: 'Artifact',
  artifacttool: 'Artifact',
  askuserquestion: 'Ask User',
  askuserquestiontool: 'Ask User',
  bash: 'Bash',
  checkcommand: 'Check Command',
  creategoal: 'Create Goal',
  editfile: 'Edit',
  execcommand: 'Bash',
  fileedit: 'Edit',
  fileedittool: 'Edit',
  getgoal: 'Goal',
  glob: 'Glob',
  globtool: 'Glob',
  grep: 'Grep',
  greptool: 'Grep',
  listdir: 'List',
  listdirectory: 'List',
  listdirectorytool: 'List',
  readfile: 'Read',
  readfiletool: 'Read',
  runcommand: 'Bash',
  skill: 'Skill',
  skilltool: 'Skill',
  spawnagents: 'Spawn Agents',
  spawnagentstool: 'Spawn Agents',
  taskoutput: 'Task Output',
  taskoutputtool: 'Task Output',
  todowrite: 'Todo',
  todowritetool: 'Todo',
  toolsearch: 'Tool Search',
  toolsearchtool: 'Tool Search',
  updategoal: 'Update Goal',
  webfetch: 'Web Fetch',
  webfetchtool: 'Web Fetch',
  websearch: 'Web Search',
  websearchtool: 'Web Search',
  writefile: 'Write',
  writefiletool: 'Write'
}

/** Normalize raw runtime tool names (`GrepTool`, `exec_command`, `ReadFileTool`) to crisp human labels. */
export function formatAgentToolName(rawName: string): string {
  const trimmed = rawName.trim()
  if (!trimmed) return 'Tool'
  const canonical = trimmed.toLowerCase().replace(/[^a-z0-9]/g, '')
  const direct = RAW_TOOL_NAME_MAP[canonical]
  if (direct) return direct
  const spaced = trimmed
    .replace(/_/g, ' ')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/\s+/g, ' ')
    .trim()
  return displayToolName(spaced)
}

function extractKvValue(preview: string, key: string): string | null {
  const re = new RegExp(`(?:^|,\\s*|·\\s*)${key}=([^,·]+?)(?=,\\s*[a-zA-Z_][a-zA-Z0-9_]*=|\\s*·\\s*[a-zA-Z_]|$)`)
  const match = re.exec(preview)
  return match?.[1]?.trim() || null
}

function compactShortPath(rawPath: string): string {
  const cleaned = rawPath.trim().replace(/^["'`]|["'`]$/g, '').replaceAll('\\', '/')
  if (!cleaned) return ''
  const parts = cleaned.split('/').filter(Boolean)
  if (parts.length <= 2) return cleaned
  return parts.at(-1) || cleaned
}

/** Format a subagent tool call (`GrepTool`, `ApplyPatchTool`, `exec_command`, `check_command`, etc.) cleanly. */
export function formatAgentToolCall(rawName: string, rawPreview?: string): { label: string; target: string } {
  const label = formatAgentToolName(rawName)
  const preview = (rawPreview ?? '').replace(/\s+/g, ' ').trim()
  if (!preview) return { label, target: '' }

  // JSON payload -> delegate to summarizeToolStartDisplay + cleanToolDisplayArgs
  if (/^[{[]/.test(preview)) {
    const summarized = summarizeToolStartDisplay(rawName, preview, preview).context
    const cleaned = cleanToolDisplayArgs(label, summarized)
    return { label, target: compactLine(cleaned, 72) }
  }

  // Apply Patch previews: extract the patched filename cleanly.
  if (label === 'Apply Patch') {
    const patchFile =
      /\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*([^\s,]+)/i.exec(preview)?.[1] ??
      /\+\+\+\s+(?:b\/)?([^\s,]+)/.exec(preview)?.[1] ??
      /\b[MAD]\s+([^\s,;]+)/.exec(preview)?.[1]
    if (patchFile) return { label, target: compactShortPath(patchFile.replace(/\.$/, '')) }
  }

  // Check Command previews: turn `proc_id=..., wait_ms=60000` into `waiting 60s`.
  if (label === 'Check Command' && /\b(?:proc_id|wait_ms|max_output_chars)=/.test(preview)) {
    const waitMatch = /\bwait_ms=(\d+)\b/.exec(preview)
    const waitMs = waitMatch ? Number(waitMatch[1]) : 0
    if (waitMs >= 1000) return { label, target: `waiting ${Math.round(waitMs / 1000)}s` }
    if (waitMs > 0) return { label, target: `waiting ${Math.round(waitMs)}ms` }
    return { label, target: 'checking shell' }
  }

  // Bash / exec_command `cmd=..., args=...` previews
  if (label === 'Bash' && /\b(?:cmd|command)=/.test(preview)) {
    const cmd = extractKvValue(preview, 'cmd') ?? extractKvValue(preview, 'command') ?? ''
    const args = extractKvValue(preview, 'args') ?? extractKvValue(preview, 'arguments') ?? ''
    const combined = [cmd, args].filter(Boolean).join(' ').trim()
    if (combined) return { label, target: compactLine(combined, 72) }
  }

  // File/Search `file_path=...` / `path=...` previews
  const filePath = extractKvValue(preview, 'file_path') ?? extractKvValue(preview, 'path')
  if (filePath && (label === 'Read' || label === 'Edit' || label === 'Write' || label === 'Grep' || label === 'Glob' || label === 'List')) {
    return { label, target: compactShortPath(filePath) }
  }

  const cleaned = cleanToolDisplayArgs(label, preview)
  return { label, target: compactLine(cleaned, 72) }
}

/**
 * Turn raw subagent activity or Markdown result text into a calm, scannable
 * single-line summary for list rows (stripping JSON blobs, pipe tables, raw
 * heading `#`s, and inline backticks).
 */
export function sanitizeAgentSummary(raw: string, max = 140): string {
  const trimmed = raw.trim()
  if (!trimmed) return ''

  // Handle tool activity lines like `✓ exec_command — {"command":[...]}` or `ApplyPatchTool — ...`
  const toolActivity = /^(?:[✓✗●○!]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+[—–-]\s+(.+)$/s.exec(trimmed)
  if (toolActivity) {
    const rawTool = toolActivity[1]!
    const rest = toolActivity[2]!.trim()
    const canonical = rawTool.toLowerCase().replace(/[^a-z0-9]/g, '')
    if (canonical in RAW_TOOL_NAME_MAP || /tool$|_command$|_file$|_patch$/i.test(rawTool)) {
      const formatted = formatAgentToolCall(rawTool, rest)
      return compactLine(formatted.target ? `${formatted.label} ${formatted.target}` : formatted.label, max)
    }
  }

  // Drop Markdown pipe tables when a plain-English intro precedes them.
  const withoutTables = trimmed
    .replace(/\r\n/g, '\n')
    .split('\n')
    .filter(line => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(line))
    .map(line => line.replace(/^\s*#{1,6}\s+/, '').trim())
    .filter(Boolean)
    .join(' ')

  const pipeIdx = withoutTables.indexOf('|')
  const cleanedTable =
    pipeIdx > 20
      ? withoutTables.slice(0, pipeIdx).replace(/[:\s]+$/, '').trim() + '.'
      : withoutTables.replace(/\|(?:\s*-{2,}\s*\|)+/g, ' ').replace(/\s*\|\s*/g, ' · ')

  const plain = cleanedTable
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/__([^_]+)__/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()

  return compactLine(plain, max)
}

function activitySummary(item: SubagentProgress): string {
  if (TERMINAL_STATUSES.has(item.status) && item.summary?.trim()) return item.summary.trim()
  if (item.notes.at(-1)?.trim()) return item.notes.at(-1)!.trim()
  if (item.tools.at(-1)?.trim()) return item.tools.at(-1)!.trim()
  if (item.thinking.at(-1)?.trim()) return item.thinking.at(-1)!.trim()
  if (item.summary?.trim()) return item.summary.trim()

  return item.status === 'queued' ? 'Waiting to start' : item.status === 'running' ? 'Working' : 'No summary reported'
}

const agentToolCount = (item: SubagentProgress): number =>
  Math.max(item.toolCount, item.toolCalls?.length ?? 0, item.tools.length, item.outputTail?.length ?? 0)

/**
 * The row's one metrics line: spend, time, work done.
 *
 * Tokens lead because that is the number the list exists to answer — what an
 * agent cost. What it is saying right now belongs in the inspector, not here:
 * a rail of live chatter re-rendered every delta and still told you nothing
 * you could compare between agents.
 */
/** Row-width token summary: in/out, with cached appended when it is earning its place. */
function tokenSummary(item: SubagentProgress): string {
  const input = item.inputTokens ?? 0
  const output = item.outputTokens ?? 0
  const cached = item.cacheReadTokens ?? 0
  if (!input && !output && !cached) {
    return "no tokens yet"
  }
  const parts = [`${fmtTokens(input)} in`, `${fmtTokens(output)} out`]
  if (cached > 0) parts.push(`${fmtTokens(cached)} cached`)
  return parts.join("/")
}

/** Full token breakdown, shown only in the inspector where there is room. */
function tokenDetail(item: SubagentProgress): string {
  const parts: string[] = []
  if ((item.inputTokens ?? 0) > 0) parts.push(`${fmtTokens(item.inputTokens!)} in`)
  if ((item.outputTokens ?? 0) > 0) parts.push(`${fmtTokens(item.outputTokens!)} out`)
  if ((item.cacheReadTokens ?? 0) > 0) parts.push(`${fmtTokens(item.cacheReadTokens!)} cached`)
  if ((item.cacheCreationTokens ?? 0) > 0) parts.push(`${fmtTokens(item.cacheCreationTokens!)} cache write`)
  if ((item.reasoningTokens ?? 0) > 0) parts.push(`${fmtTokens(item.reasoningTokens!)} reasoning`)
  if ((item.apiCalls ?? 0) > 0) parts.push(`${item.apiCalls} API call${item.apiCalls === 1 ? '' : 's'}`)
  if (typeof item.costUsd === 'number' && item.costUsd > 0) parts.push(`$${item.costUsd.toFixed(4)}`)

  return parts.length ? parts.join(' · ') : 'no usage reported yet'
}

/** Milliseconds as "820ms" / "4.2s" / "1m 12s"; the tool-call list's whole point. */
function fmtMillis(ms: number): string {
  if (ms < 1_000) return `${Math.max(0, Math.round(ms))}ms`
  if (ms < 60_000) return `${(ms / 1_000).toFixed(1)}s`

  return fmtDuration(ms / 1_000)
}

/**
 * Renderable id for one card, so the overlay can scroll its selection into view.
 *
 * The overlay frame is bounded by the terminal, so ←/→ can move the selection
 * to a row below the fold; without this the selected agent — and the retry hint
 * that only renders on it — was simply invisible until the user scrolled by hand.
 */
export const agentCardRenderableId = (agentId: string): string => `agent-card:${agentId}`

/**
 * The card's voice. One lookup through the Nocturne state table, which also
 * hands back the tinted ground and edge the card is drawn on, so "needs you"
 * and "went wrong" differ in surface as well as in dot.
 */
function agentCardVoice(item: SubagentProgress, t: Theme): { color: string; group: AgentGroup; skin: StateSkin } {
  const group = agentGroup(item.status)
  const skin = stateSkin(AGENT_GROUP_STATE[group], t.ds)

  return { color: skin.dot, group, skin }
}

/**
 * Right-aligned budget for the card's first row: elapsed time plus tokens.
 *
 * The same shape on every card, so a runaway agent shows up as a wide right
 * column. `withTokens` is the first thing screen 09 gives up as the terminal
 * narrows — the elapsed clock answers "is this stuck", which is the question
 * you are scanning for; the token count answers "what did it cost", which
 * can wait for a wider window.
 */
function cardBudget(item: SubagentProgress, now: number, withTokens = true): string {
  const tokens = (item.inputTokens ?? 0) + (item.outputTokens ?? 0)
  const elapsed = subagentElapsedSeconds(item, now)
  const parts = [elapsed != null ? fmtDuration(elapsed) : item.status]

  if (withTokens && tokens > 0) {
    parts.push(`${fmtTokens(tokens)} tok`)
  }

  return parts.join(' · ')
}

/** The one line of substance under the title, per action group. */
function cardSecondLine(item: SubagentProgress): { color: keyof Theme['color'] | undefined; text: string } | null {
  const group = agentGroup(item.status)

  if (group === 'working') {
    const activity = sanitizeAgentSummary(activitySummary(item), 140)

    return activity ? { color: undefined, text: activity } : null
  }

  if (group === 'review') {
    const summary = item.summary?.trim() ? sanitizeAgentSummary(item.summary, 140) : ''

    return summary ? { color: undefined, text: summary } : null
  }

  // Needs input / failed: the agent's last clean word is what you are walking into.
  const rawNote = item.notes.at(-1)?.trim() || item.summary?.trim() || ''
  const note = rawNote ? sanitizeAgentSummary(rawNote, 140) : ''

  return note
    ? { color: undefined, text: note }
    : { color: 'muted', text: `waiting · ${item.status}` }
}

function AgentCardView({
  collapseCards,
  density,
  listWidth = 80,
  now,
  onOpen,
  record,
  retryNote,
  selected,
  t
}: {
  /**
   * Collapse every card except the blocked one to its single-line form.
   */
  collapseCards: boolean
  /** What this width can afford. See `densityFor` for the order of sacrifice. */
  density: NocturneDensity
  /** Available columns in the list pane for clean end-truncation. */
  listWidth?: number
  now: number
  onOpen?: (agentId: string) => void
  record: AgentPanelRecord
  retryNote?: string
  selected?: boolean
  t: Theme
}) {
  const { item } = record
  const voice = agentCardVoice(item, t)
  const role = item.agentType?.trim() || ''
  const depth = Math.min(4, Math.max(0, item.depth))
  const second = cardSecondLine(item)
  const budgetText = cardBudget(item, now, density.cardBudget)
  const titleBudget = Math.max(12, listWidth - budgetText.length - (role ? role.length + 2 : 0) - 8)
  const secondBudget = Math.max(14, listWidth - 6)
  const working = voice.group === 'working'
  const dotColor =
    voice.group === 'review'
      ? t.color.ok
      : voice.group === 'failed'
        ? t.color.error
        : voice.group === 'input'
          ? t.color.warn
          : voice.color

  // A failed run or narrow viewport collapses unselected rows cleanly to one line.
  const collapsed = (voice.group === 'failed' || (collapseCards && voice.group !== 'input')) && !selected

  if (collapsed) {
    return (
      <Box
        backgroundColor={selected ? t.ds.selected : undefined}
        flexDirection="row"
        flexShrink={0}
        id={agentCardRenderableId(item.id)}
        marginLeft={depth}
        {...(onOpen ? { onClick: () => onOpen(item.id) } : {})}
        paddingX={1}
        width="100%"
      >
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{selected ? '> ' : '  '}</Span>
            {working ? <BrailleSpinner t={t} /> : <Span color={dotColor}>{`${GLYPH.state} `}</Span>}
            <Span bold={Boolean(selected)} color={selected ? t.color.accent : t.ds.secondary}>
              {truncateEnd(record.title, titleBudget)}
            </Span>
            {density.goals && second ? (
              <Span color={t.ds.meta}>{`  ${truncateEnd(second.text, Math.max(12, secondBudget - record.title.length - 4))}`}</Span>
            ) : null}
          </Text>
        </Box>
        <Box flexShrink={0}>
          <Text color={t.ds.numeric}>{` ${budgetText}`}</Text>
        </Box>
      </Box>
    )
  }

  return (
    <Box
      backgroundColor={selected ? t.ds.selected : undefined}
      flexDirection="column"
      flexShrink={0}
      id={agentCardRenderableId(item.id)}
      marginBottom={1}
      marginLeft={depth}
      {...(onOpen ? { onClick: () => onOpen(item.id) } : {})}
      paddingX={1}
      width="100%"
    >
      {/* Row 1: cursor, live spinner/dot, bold title, quiet role tag — right-aligned duration & tokens. */}
      <Box flexDirection="row" flexShrink={0} width="100%">
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span bold={Boolean(selected)} color={selected ? t.color.accent : t.ds.meta}>
              {selected ? '> ' : '  '}
            </Span>
            {working ? <BrailleSpinner t={t} /> : <Span color={dotColor}>{`${GLYPH.state} `}</Span>}
            <Span bold color={selected ? t.color.accent : t.ds.title}>
              {truncateEnd(record.title, titleBudget)}
            </Span>
            {role && density.goals ? <Span color={t.ds.meta}>{`  ${role}`}</Span> : null}
          </Text>
        </Box>
        <Box flexShrink={0}>
          <Text color={t.ds.numeric}>{` ${budgetText}`}</Text>
        </Box>
      </Box>
      {/* Row 2: single sanitized activity or result line, aligned cleanly under the title. */}
      {second ? (
        <Box flexShrink={0} paddingLeft={4} width="100%">
          <Text color={second.color ? t.color[second.color] : t.ds.secondary} wrap="truncate-end">
            {truncateEnd(second.text, secondBudget)}
          </Text>
        </Box>
      ) : null}
      {/* Only show inline feedback when a retry/cancel action actually produced a verdict. */}
      {retryNote ? (
        <Box flexShrink={0} paddingLeft={4} width="100%">
          <Text color={retryNote.startsWith('↻') ? t.color.accent : t.color.error} wrap="truncate-end">
            {truncateEnd(compactLine(retryNote, 140), secondBudget)}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

const AgentCard = memo(
  AgentCardView,
  (previous, next) =>
    previous.t === next.t &&
    previous.collapseCards === next.collapseCards &&
    previous.density === next.density &&
    previous.listWidth === next.listWidth &&
    previous.now === next.now &&
    previous.onOpen === next.onOpen &&
    previous.retryNote === next.retryNote &&
    previous.selected === next.selected &&
    previous.record.item === next.record.item &&
    previous.record.archived === next.record.archived &&
    previous.record.childCount === next.record.childCount &&
    previous.record.creatorTitle === next.record.creatorTitle &&
    previous.record.snapshotLabel === next.record.snapshotLabel &&
    previous.record.title === next.record.title
)

/**
 * The inspector: one agent, in full.
 *
 * Everything the borderless list row deliberately omits lives here — role,
 * model, profile, effort, styled Markdown result, clean human-formatted tool
 * calls with aligned durations, files touched, cost, and policy.
 */
function AgentDetailView({
  now,
  paneWidth,
  record,
  retryNote,
  scrollRef,
  t
}: {
  now: number
  /** Columns this pane owns; absent means it has the whole overlay. */
  paneWidth?: number
  record: AgentPanelRecord
  retryNote?: string
  scrollRef?: MutableRefObject<ScrollBoxRenderable | null>
  t: Theme
}) {
  const { item } = record
  const voice = agentCardVoice(item, t)
  const working = voice.group === 'working'
  const dotColor =
    voice.group === 'review'
      ? t.color.ok
      : voice.group === 'failed'
        ? t.color.error
        : voice.group === 'input'
          ? t.color.warn
          : voice.color
  const elapsed = subagentElapsedSeconds(item, now)
  const tokens = (item.inputTokens ?? 0) + (item.outputTokens ?? 0)
  const rules = item.rules?.length ? item.rules.join(', ') : 'inherited defaults'
  const toolsets = item.toolsets?.length ? item.toolsets.join(', ') : 'runtime policy'
  const read = item.filesRead ?? []
  const written = item.filesWritten ?? []
  const calls = item.toolCalls ?? []
  // Newest first: on a long run the call you want is the one happening now.
  const ordered = [...calls].reverse()
  const thinking = item.thinking.at(-1)?.trim()
  const notes = item.notes.slice(-3).filter(note => note.trim())
  const { width } = useTerminalDimensions()

  /** Columns a rule or leader row may run to inside the inspector pane. */
  const rowWidth = Math.max(24, paneWidth ?? width)
  const roleLabel = item.agentType?.trim() || 'agent'
  const primaryMetaParts = [
    item.model?.trim() || '',
    `${agentToolCount(item)} tools`,
    tokens > 0 ? `${fmtTokens(tokens)} tok` : ''
  ].filter(Boolean)
  const profileMetaParts = [
    item.providerProfile ? `profile ${item.providerProfile}` : '',
    item.reasoningEffort ? `effort ${item.reasoningEffort}` : ''
  ].filter(Boolean)
  const combinedMetaParts = [
    item.model?.trim() || '',
    ...profileMetaParts,
    `${agentToolCount(item)} tools`,
    tokens > 0 ? `${fmtTokens(tokens)} tok` : ''
  ].filter(Boolean)
  const combinedMetaLen = roleLabel.length + (combinedMetaParts.length ? 3 + combinedMetaParts.join(' · ').length : 0)
  const splitInspectorMeta = profileMetaParts.length > 0 && combinedMetaLen > rowWidth

  return (
    <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0}>
      {/* Compact borderless inspector header */}
      <Box flexDirection="column" flexShrink={0} marginBottom={1}>
        <Box flexDirection="row" flexShrink={0}>
          <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              {working ? <BrailleSpinner t={t} /> : <Span color={dotColor}>{`${GLYPH.state} `}</Span>}
              <Span bold color={t.ds.title}>
                {record.title}
              </Span>
            </Text>
          </Box>
          <Box flexShrink={0}>
            <Text color={t.ds.numeric}>
              {elapsed == null ? item.status : ` ${fmtDuration(elapsed)}`}
            </Text>
          </Box>
        </Box>
        {splitInspectorMeta ? (
          <>
            <Text wrap="wrap">
              <Span color={t.color.accent}>{roleLabel}</Span>
              {primaryMetaParts.length ? <Span color={t.ds.meta}>{` · ${primaryMetaParts.join(' · ')}`}</Span> : null}
            </Text>
            <Text color={t.ds.meta} wrap="wrap">
              {profileMetaParts.join(' · ')}
            </Text>
          </>
        ) : (
          <Text wrap="wrap">
            <Span color={t.color.accent}>{roleLabel}</Span>
            {combinedMetaParts.length ? <Span color={t.ds.meta}>{` · ${combinedMetaParts.join(' · ')}`}</Span> : null}
          </Text>
        )}
        {item.goal?.trim() ? (
          <Text color={t.ds.secondary} wrap="truncate-end">
            {truncateEnd(compactLine(item.goal.trim(), 200), rowWidth)}
          </Text>
        ) : null}
      </Box>
      <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column" flexShrink={0}>
          {TERMINAL_STATUSES.has(item.status) && item.summary?.trim() ? (
            <>
              <SectionRuleHeader label="RESULT" t={t} width={rowWidth} />
              <StyledMarkdownDoc content={item.summary.trim()} marginTop={0} t={t} />
            </>
          ) : (
            <>
              <SectionRuleHeader label="LIVE" t={t} width={rowWidth} />
              <Text color={t.color.text} wrap="wrap">
                {sanitizeAgentSummary(activitySummary(item), 400)}
              </Text>
              {thinking ? (
                <Text color={t.ds.meta} wrap="wrap">
                  {`  ${compactLine(thinking, 300)}`}
                </Text>
              ) : null}
            </>
          )}

          <Box flexShrink={0} marginTop={1}>
            <SectionRuleHeader
              label="TOOL CALLS"
              meta={String(calls.length ? calls.length : agentToolCount(item))}
              t={t}
              width={rowWidth}
            />
          </Box>
          {ordered.length ? (
            ordered.map(call => {
              const finished = call.endedAt !== undefined
              const took = finished ? fmtMillis(call.endedAt! - call.startedAt) : fmtMillis(now - call.startedAt)
              const failedCall = call.ok === false
              const duration = finished ? took : 'running…'
              const formatted = formatAgentToolCall(call.name, call.preview)

              return (
                <LeaderRow
                  glyph={GLYPH.tool}
                  glyphColor={failedCall ? t.ds.failed : finished ? t.ds.done : t.ds.working}
                  key={call.id}
                  label={formatted.label}
                  quiet={!finished}
                  right={duration}
                  rightColor={finished ? t.ds.numeric : t.color.accent}
                  t={t}
                  {...(formatted.target ? { target: formatted.target } : {})}
                  width={rowWidth}
                />
              )
            })
          ) : (
            <Text color={t.ds.meta} wrap="wrap">
              {agentToolCount(item)
                ? 'this agent ran before the inspector was recording call timings'
                : 'no tool calls yet'}
            </Text>
          )}

          {notes.length ? (
            <>
              <Box flexShrink={0} marginTop={1}>
                <SectionRuleHeader label="ACTIVITY" t={t} width={rowWidth} />
              </Box>
              {notes.map((note, index) => (
                <Text color={t.ds.secondary} key={index} wrap="truncate-end">
                  {sanitizeAgentSummary(note, 200)}
                </Text>
              ))}
            </>
          ) : null}

          <Box flexShrink={0} marginTop={1}>
            <SectionRuleHeader label="FILES TOUCHED" t={t} width={rowWidth} />
          </Box>
          {written.length || read.length ? (
            <>
              {[...written.map(path => `+${basename(path)}`), ...read.map(basename)]
                .slice(0, 8)
                .map((entry, index) => (
                  <Text color={t.color.label} key={index} wrap="truncate-end">
                    {entry}
                  </Text>
                ))}
              {written.length + read.length > 8 ? (
                <Text color={t.ds.meta} wrap="truncate-end">
                  {`+${written.length + read.length - 8} more`}
                </Text>
              ) : null}
            </>
          ) : (
            <Text color={t.ds.meta} wrap="wrap">
              none touched
            </Text>
          )}

          <Box flexShrink={0} marginTop={1}>
            <SectionRuleHeader label="COST" t={t} width={rowWidth} />
          </Box>
          <Text color={t.ds.secondary} wrap="wrap">
            {tokenDetail(item)}
            {` · parent: ${record.creatorTitle}`}
          </Text>

          <Box flexShrink={0} marginTop={1}>
            <SectionRuleHeader label="POLICY" t={t} width={rowWidth} />
          </Box>
          <Text color={t.ds.secondary} wrap="wrap">
            rules · {rules}
          </Text>
          <Text color={t.ds.secondary} wrap="wrap">
            access · {toolsets}
          </Text>

          {retryNote ? (
            <Box flexShrink={0} marginTop={1}>
              <Text color={retryNote.startsWith('↻') ? t.color.accent : t.color.error} wrap="wrap">
                {compactLine(retryNote, 300)}
              </Text>
            </Box>
          ) : null}
        </Box>
      </scrollbox>
    </Box>
  )
}

const rosterStateForAgent = (status: SubagentProgress['status']): ImmortalSpriteState => {
  switch (agentGroup(status)) {
    case 'working':
      return 'working'
    case 'input':
      return 'waiting'
    case 'failed':
      return 'failed'
    default:
      return 'done'
  }
}

function buildAgentRosterItems(
  records: readonly AgentPanelRecord[],
  now: number,
  t: Theme
): ImmortalRosterItem[] {
  return records.map(record => {
    const { item } = record
    const elapsed = subagentElapsedSeconds(item, now)
    const tools = agentToolCount(item)
    const toolText = `${tools} tool${tools === 1 ? '' : 's'}`
    const subtitle = elapsed != null ? `${fmtDuration(elapsed)} · ${toolText}` : toolText

    return {
      color: memberAccentColor(record.title, t),
      id: item.id,
      name: record.title,
      state: rosterStateForAgent(item.status),
      subtitle
    }
  })
}

function AgentPanelBody({
  compactHeader,
  availableWidth,
  detailScrollRef,
  history,
  liveAgents,
  now,
  onOpen,
  onSelectRoster,
  openRecord,
  panelHeight,
  retryEnabled,
  retryNotes,
  scrollRef,
  selectedId,
  shortFrame,
  spriteFrame = 0,
  t,
  variant
}: AgentPanelProps & {
  now?: number
  availableWidth?: number
  detailScrollRef?: MutableRefObject<ScrollBoxRenderable | null>
  onOpen?: (agentId: string) => void
  onSelectRoster?: (agentId: string) => void
  openRecord?: AgentPanelRecord | undefined
  panelHeight?: number
  scrollRef?: MutableRefObject<ScrollBoxRenderable | null>
  /** Too few rows for the header/footer hairlines — spend them on content. */
  shortFrame?: boolean
  /** Animation tick counter for Simurgh crest & working roster sprites. */
  spriteFrame?: number
}) {
  const records = useMemo(() => collectAgentPanelRecords(liveAgents, history), [history, liveAgents])
  // Columns a caption's rule may run to. The rail and the overlay have very
  // different widths, so a constant here would either overshoot in the rail
  // or stop short in the overlay.
  const { height: terminalHeight, width: terminalWidth } = useTerminalDimensions()
  const widthDelta = useStore($panelWidthDelta)
  const panelWidth = Math.max(
    24,
    availableWidth ?? (variant === 'sidebar' ? agentSidebarWidth(terminalWidth) - 6 : overlayPanelWidth(terminalWidth, OVERLAY_PANEL_SPECS.agents) - 6)
  )
  const density = useMemo(
    () => (variant === 'overlay' ? densityFor(panelWidth) : RAIL_DENSITY),
    [panelWidth, variant]
  )
  const twoPane = variant === 'overlay' && panelWidth >= 108 && widthDelta > -24
  const inspectorWidth = twoPane
    ? Math.max(34, Math.min(Math.floor(panelWidth * 0.58), Math.floor(panelWidth * 0.42) + widthDelta))
    : 0
  const listWidth = twoPane ? Math.max(24, panelWidth - inspectorWidth - 2) : panelWidth
  const inspectRecord =
    openRecord ?? records.find(record => record.item.id === selectedId) ?? records[0]
  const activeCount = records.filter(
    record => record.item.status === 'running' || record.item.status === 'queued'
  ).length
  const tick = now ?? Date.now()
  const footerBudget = Math.max(10, panelWidth)
  const selectedRecordForHints = records.find(record => record.item.id === selectedId) ?? records[0]
  const footerHints: { optional: KeyboardHintItem[]; pinned: KeyboardHintItem[] } = !records.length
    ? { optional: [], pinned: [{ key: 'F6 / Esc', action: 'close' }] }
    : openRecord
      ? {
          optional: retryEnabled
            ? [
                { key: '↑↓', action: 'scroll' },
                subagentRetryable(openRecord.item.status)
                  ? { key: 'r', action: subagentFailed(openRecord.item.status) ? 'retry' : 'run again' }
                  : { key: 'c', action: 'cancel' }
              ]
            : [{ key: '⌃b/⌃f', action: 'page' }, { key: '↑↓', action: 'scroll' }],
          pinned: [{ key: 'Esc', action: 'back' }]
        }
      : {
          optional: [
            ...(retryEnabled && selectedRecordForHints && subagentRetryable(selectedRecordForHints.item.status)
              ? [{ key: 'r', action: subagentFailed(selectedRecordForHints.item.status) ? 'retry' : 'run again' }]
              : [{ key: '⌃b/⌃f', action: 'page' }]),
            { key: '↑↓', action: 'select' },
            { key: 'Enter', action: twoPane ? 'pin' : 'inspect' }
          ],
          pinned: [{ key: 'Esc', action: 'close' }]
        }

  const hairlines = variant === 'overlay' && !shortFrame
  const showCrest = variant === 'overlay' && records.length > 0 && terminalHeight >= 26 && !shortFrame && !compactHeader
  const showRoster =
    variant === 'overlay' &&
    records.length > 0 &&
    terminalHeight >= 24 &&
    !shortFrame &&
    !compactHeader &&
    !openRecord
  const allRosterItems = useMemo(
    () => (showRoster ? buildAgentRosterItems(records, tick, t) : []),
    [records, showRoster, t, tick]
  )
  const maxRosterRows = (panelHeight ?? terminalHeight) >= 40 ? 2 : 1
  const rosterPerRow = Math.max(1, Math.floor((panelWidth + 2) / 30))
  const rosterCap = rosterPerRow * maxRosterRows
  const visibleRosterItems = useMemo(() => {
    if (allRosterItems.length <= rosterCap) return allRosterItems
    const sliced = allRosterItems.slice(0, rosterCap)
    if (selectedId && !sliced.some(item => item.id === selectedId)) {
      const selectedItem = allRosterItems.find(item => item.id === selectedId)
      if (selectedItem) {
        return [...sliced.slice(0, Math.max(0, rosterCap - 1)), selectedItem]
      }
    }
    return sliced
  }, [allRosterItems, rosterCap, selectedId])
  const hiddenRosterCount = Math.max(0, allRosterItems.length - visibleRosterItems.length)
  const waitingCount = records.filter(record => agentGroup(record.item.status) === 'input').length
  const rosterMeta = [
    `${records.length} agent${records.length === 1 ? '' : 's'}`,
    activeCount > 0 ? `${activeCount} working` : waitingCount > 0 ? `${waitingCount} waiting` : 'idle',
    ...(hiddenRosterCount > 0 ? [`+${hiddenRosterCount} more`] : [])
  ].join(' · ')

  return (
    <Box
      flexDirection="column"
      flexShrink={1}
      height="100%"
      minHeight={0}
      overflow="hidden"
      paddingBottom={variant === 'overlay' && !shortFrame && terminalHeight >= 24 ? 1 : 0}
      paddingX={2}
      paddingTop={variant === 'overlay' && !shortFrame && terminalHeight >= 24 ? 1 : 0}
      width="100%"
    >
      <box
        {...(hairlines ? { border: ['bottom' as const], borderColor: t.ds.hairline } : {})}
        alignItems="center"
        flexDirection="row"
        flexShrink={0}
        gap={showCrest ? 2 : 0}
        justifyContent="space-between"
        marginBottom={hairlines && (showCrest || showRoster) ? 0 : 1}
      >
        {/* Title and counts live in separate clipped boxes rather than one
            truncating Text: span-heavy truncate at narrow widths can blank
            the whole run, while flex clipping degrades gracefully. */}
        <Box alignItems="center" flexDirection="row" flexShrink={1} gap={showCrest ? 2 : 0} minWidth={0} overflow="hidden">
          {showCrest ? <ImmortalCrestSprite active={activeCount > 0} frame={spriteFrame} t={t} /> : null}
          <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
            <Text bold color={t.color.text} wrap="truncate-end">
              {openRecord ? 'Agent' : 'Agent View'}
            </Text>
            {openRecord || compactHeader || !records.length ? null : (
              <Text color={t.color.muted} wrap="truncate-end">
                {`  ${records.length} agent${records.length === 1 ? '' : 's'} · ${activeCount} working`}
              </Text>
            )}
          </Box>
        </Box>
        {openRecord ? (
          <Box flexShrink={0}>
            <Text color={t.color.muted} wrap="truncate-end">
              {openRecord.item.status}
            </Text>
          </Box>
        ) : (
          <Box flexShrink={0}>
            <Text color={activeCount ? t.color.accent : t.color.muted}>{activeCount ? 'live' : 'idle'}</Text>
          </Box>
        )}
      </box>
      {showRoster ? (
        <Box flexDirection="column" flexShrink={0} marginBottom={terminalHeight >= 40 ? 1 : 0} width="100%">
          <SectionRuleHeader label="Roster" meta={rosterMeta} t={t} width={panelWidth} />
          <ImmortalRosterStrip
            frame={spriteFrame}
            items={visibleRosterItems}
            {...(onSelectRoster || onOpen ? { onSelect: onSelectRoster ?? onOpen } : {})}
            selectedId={selectedId ?? null}
            t={t}
          />
        </Box>
      ) : null}
      {openRecord && !twoPane ? (
        <AgentDetailView
          now={tick}
          record={openRecord}
          {...(retryNotes?.get(openRecord.item.id) ? { retryNote: retryNotes.get(openRecord.item.id) } : {})}
          scrollRef={detailScrollRef}
          paneWidth={panelWidth}
          t={t}
        />
      ) : records.length ? (
      <Box flexDirection="row" flexGrow={1} minHeight={0} width="100%">
      <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} minWidth={0} paddingRight={twoPane ? 2 : 0}>
      <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column" flexShrink={0}>
          {records.map((record, index) => {
            const heading = agentHeading(records, index)
            const group = agentGroup(record.item.status)
            const groupCount = records.filter(row => agentGroup(row.item.status) === group).length

            return (
              <Box
                flexDirection="column"
                flexShrink={0}
                key={`${record.archived ? 'past' : 'live'}:${record.item.id}`}
              >
                {heading ? (
                  <Box flexShrink={0} marginTop={index > 0 ? 1 : 0}>
                    <SectionRuleHeader
                      label={AGENT_GROUP_LABEL[group]}
                      meta={String(groupCount)}
                      t={t}
                      width={Math.max(18, listWidth)}
                    />
                  </Box>
                ) : null}
                <AgentCard
                  collapseCards={variant === 'overlay' && !density.goals}
                  density={density}
                  listWidth={Math.max(24, listWidth)}
                  now={tick}
                  {...(onOpen ? { onOpen } : {})}
                  record={record}
                  {...(retryNotes?.get(record.item.id) ? { retryNote: retryNotes.get(record.item.id) } : {})}
                  selected={record.item.id === selectedId}
                  t={t}
                />
              </Box>
            )
          })}
        </Box>
      </scrollbox>
      </Box>
      {twoPane && inspectRecord ? (
        <Box
          borderColor={t.ds.divider}
          borderSides={['left']}
          flexDirection="column"
          flexShrink={0}
          minHeight={0}
          paddingLeft={2}
          width={inspectorWidth}
        >
          <AgentDetailView
            now={tick}
            paneWidth={Math.max(24, inspectorWidth - 3)}
            scrollRef={detailScrollRef}
            record={inspectRecord}
            {...(retryNotes?.get(inspectRecord.item.id) ? { retryNote: retryNotes.get(inspectRecord.item.id) } : {})}
            t={t}
          />
        </Box>
      ) : null}
      </Box>
      ) : (
        // The empty panel has a compact frame and only the close action.
        <DialogEmpty t={t} title="No agents yet" description="Delegated work appears here." symbol="○" />
      )}
      {variant === 'overlay' && records.length ? <TodoPanel t={t} /> : null}
      {/* Truncate rather than wrap: on a narrow panel this hint wrapped to two
          rows and, now that the frame is bounded, those rows came out of the
          agent list rather than out of the terminal. */}
      <box
        {...(hairlines ? { border: ['top' as const], borderColor: t.ds.hairline } : {})}
        flexDirection="column"
        flexShrink={0}
      >
        {variant === 'sidebar' ? (
          <Text color={t.color.muted} dimColor wrap="truncate-end">
            F6 inspect · /agents
          </Text>
        ) : (
          <KeyboardHintFooter
            optional={footerHints.optional}
            pinned={footerHints.pinned}
            t={t}
            width={footerBudget}
          />
        )}
      </box>
      {variant === 'sidebar' && records.length ? <TodoPanel t={t} /> : null}
    </Box>
  )
}

/** The session's todo checklist, pinned above the footer in overlay mode. */
function TodoPanel({ t }: { t: Theme }) {
  const compact = useTerminalDimensions().height < 32
  const todos = useTurnSelector(state => state.todos)
  if (!todos.length) return null
  const done = todos.filter(todo => todo.status === 'completed').length
  return (
    <Box flexDirection="column" flexShrink={0} paddingY={compact ? 0 : 1} onClick={() => patchOverlayState({ goal: true })}>
      <Text bold color={t.ds.title}>{done}/{todos.length} todos</Text>
      {!compact ? <Text color={t.ds.secondary}>F10 open task plan →</Text> : null}
    </Box>
  )
}

/** Quiet rail; the full F6 inspector retains every archived record and action. */
export function AgentPanel({
  onInspect,
  ...props
}: Omit<AgentPanelProps, 'variant'> & {
  onInspect?: (agentId: string) => void
}) {
  const records = collectAgentPanelRecords(props.liveAgents, props.history)
  const [showCompleted, setShowCompleted] = useState(false)
  const completed = records.filter((record) => agentGroup(record.item.status) === 'review')
  const visible = records.filter((record) => showCompleted || agentGroup(record.item.status) !== 'review')
  if (!records.length) return null
  return (
    <Box
      flexDirection="column"
      height="100%"
      minHeight={0}
      paddingLeft={2}
      borderSides={['left']}
      borderColor={props.t.ds.hairline}
    >
      <Box flexShrink={0} marginBottom={1} justifyContent="space-between">
        <Text color={props.t.ds.caption}>
          AGENTS · {records.filter((record) => agentGroup(record.item.status) === 'working').length} working
        </Text>
        <Box onClick={toggleAgentRail}>
          <Text color={props.t.ds.meta}>hide</Text>
        </Box>
      </Box>
      <scrollbox style={{ flexGrow: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column">
          {visible.map((record) => {
            const { item } = record
            const voice = agentCardVoice(item, props.t)
            return (
              <Box key={item.id} flexDirection="column" paddingY={1} paddingRight={1} borderSides={['bottom']} borderColor={props.t.ds.hairline} onClick={() => onInspect?.(item.id)}>
                <Text color={props.t.ds.title} wrap="wrap">
                  <Span color={voice.color}>{GLYPH.state + ' '}</Span>
                  {record.title}
                </Text>
                <Text
                  color={
                    voice.group === 'failed'
                      ? props.t.color.error
                      : voice.group === 'input'
                        ? props.t.color.warn
                        : props.t.ds.meta
                  }
                  wrap="truncate-end"
                >
                  {TERMINAL_STATUSES.has(item.status) && item.summary?.trim() ? sanitizeAgentSummary(item.summary, 100) : item.status === 'queued' ? 'Queued · waiting to start' : item.status}
                </Text>
                <Text color={props.t.ds.meta} wrap="truncate-end">
                  {String(item.toolCount) + ' tools · ' + cardBudget(item, Date.now())}
                </Text>
              </Box>
            )
          })}
          {completed.length ? (
            <Box onClick={() => setShowCompleted((value) => !value)}>
              <Text color={props.t.ds.meta}>{(showCompleted ? '▾' : '▸') + ' Completed · ' + completed.length}</Text>
            </Box>
          ) : null}
        </Box>
      </scrollbox>
      <Text color={props.t.ds.caption} wrap="wrap">
        F6 inspect · Ctrl+F6 hide
      </Text>
      <TodoPanel t={props.t} />
    </Box>
  )
}

const consumeKey = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}


/**
 * F6 in every encoding a terminal can deliver. Kitty-protocol terminals send
 * Shift+F6 as name 'f6' with the shift flag set; legacy xterm encodes
 * Shift+F6 as the F18 key. Both toggle the agents panel.
 */
const isAgentsToggleKey = (event: KeyEvent): boolean =>
  event.name === 'f6' || event.name === 'f18'

export function AgentPanelHotkey({
  disabled,
  open,
  onToggle,
  onToggleRail,
  resizeEnabled = false
}: {
  disabled: boolean
  open: boolean
  onToggle: (open: boolean) => void
  onToggleRail?: () => void
  /** Allow Shift+Cmd/Ctrl/Option+←/→ panel-width chords (sidebar or overlay visible). */
  resizeEnabled?: boolean
}) {
  useKeyboard(event => {
    if (!disabled && resizeEnabled && isPanelResizeKey(event)) {
      adjustPanelWidth(event.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP)
      consumeKey(event)
      return
    }
    if (disabled || !isAgentsToggleKey(event)) return
    if (event.ctrl && onToggleRail && !open) onToggleRail()
    else onToggle(!open)
    consumeKey(event)
  })

  return null
}

export function AgentPanelOverlay({
  history,
  initialInspectId,
  liveAgents,
  onClose,
  t
}: AgentPanelOverlayProps) {
  useStore($panelWidthDelta)
  const scrollRef = useRef<ScrollBoxRenderable | null>(null)
  const detailScrollRef = useRef<ScrollBoxRenderable | null>(null)
  const { height, width } = useTerminalDimensions()
  const uiState = useStore($uiState)
  const gateway = useOptionalGateway()
  const records = useMemo(() => collectAgentPanelRecords(liveAgents, history), [history, liveAgents])
  const fullWidth = Math.max(20, Math.floor(width))
  const fullHeight = Math.max(4, Math.floor(height))
  const showIdentityBar = fullHeight >= 20
  const panelHeight = Math.max(4, fullHeight - (showIdentityBar ? 1 : 0))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))
  const page = Math.max(4, panelHeight - 8)
  const [selectedId, setSelectedId] = useState<null | string>(null)
  const [openId, setOpenId] = useState<null | string>(initialInspectId ?? null)
  const [retryNotes, setRetryNotes] = useState<ReadonlyMap<string, string>>(new Map())
  const pendingRetries = useRef(new Set<string>())
  const pendingCancels = useRef(new Set<string>())
  // Elapsed time has to advance on its own. A queued agent publishes no events
  // at all, and a thinking one can go a minute between them — without a clock
  // its "running for 4s" sat frozen at 4s and read as a hung agent.
  const [now, setNow] = useState(() => Date.now())
  const [spriteFrame, setSpriteFrame] = useState(0)
  const hasRunningClock = records.some(record => record.item.status === 'running' || record.item.status === 'queued')
  useEffect(() => {
    if (!hasRunningClock) return
    const timer = setInterval(() => setNow(Date.now()), 1_000)
    timer.unref?.()
    return () => clearInterval(timer)
  }, [hasRunningClock])
  useEffect(() => {
    if (!hasRunningClock) return
    const timer = setInterval(() => setSpriteFrame(frame => (frame + 1) % 2), 450)
    timer.unref?.()
    return () => clearInterval(timer)
  }, [hasRunningClock])

  // Default the selection to the first retryable (dead) agent — the rows a
  // user most likely opened the overlay to act on — else the first row.
  const selectedRecord = useMemo(() => {
    if (!records.length) return undefined
    const explicit = selectedId ? records.find(record => record.item.id === selectedId) : undefined
    return explicit ?? records.find(record => subagentFailed(record.item.status)) ?? records[0]
  }, [records, selectedId])

  // Keep the selected card on screen now that the frame is bounded by the
  // terminal instead of overflowing it.
  //
  // The scroll is attempted twice on purpose. On the commit that first mounts a
  // card, Yoga has not positioned it yet — every renderable still reports y=0
  // and height=0, so scrollChildIntoView computes a zero delta and silently
  // does nothing. The deferred call runs after that layout pass, one frame
  // later, which is imperceptible interactively. The list length is a dependency
  // because adding or removing an agent shifts every offset below it.
  const selectedCardId = selectedRecord?.item.id
  const openRecord = openId ? records.find(record => record.item.id === openId) : undefined
  useEffect(() => {
    // The detail view replaces the list, so there is no card to scroll to and
    // the scrollbox belongs to the inspector's own content.
    if (!selectedCardId || openId) return
    const target = agentCardRenderableId(selectedCardId)
    scrollRef.current?.scrollChildIntoView(target)
    const settle = setTimeout(() => scrollRef.current?.scrollChildIntoView(target), 0)
    return () => clearTimeout(settle)
  }, [openId, records.length, selectedCardId])

  const setRetryNote = (id: string, note: string) => {
    setRetryNotes(previous => {
      const next = new Map(previous)
      next.set(id, note)
      return next
    })
  }

  const moveSelection = (delta: number) => {
    if (!records.length) return
    const currentIndex = selectedRecord ? records.indexOf(selectedRecord) : 0
    const nextIndex = Math.min(records.length - 1, Math.max(0, currentIndex + delta))
    const next = records[nextIndex]
    if (next) setSelectedId(next.item.id)
  }

  const retrySelected = () => {
    const record = openRecord ?? selectedRecord
    if (!record) return
    const item = record.item
    if (!gateway) {
      setRetryNote(item.id, 'retry unavailable: not connected to the daemon')
      return
    }
    if (!subagentRetryable(item.status)) {
      setRetryNote(item.id, `cannot retry: agent is still ${item.status} — wait or stop it first`)
      return
    }
    // One in-flight retry per agent; the daemon additionally deduplicates a
    // retry of an already-running task, so a double-press never double-spawns.
    if (pendingRetries.current.has(item.id)) return
    pendingRetries.current.add(item.id)
    setRetryNote(item.id, '↻ retry requested — resuming agent with its prior conversation…')
    retrySubagent(gateway.rpc, item.name?.trim() || item.id)
      .then(response => {
        if (response.ok === false) {
          setRetryNote(item.id, `retry failed: ${response.error?.trim() || 'the daemon rejected the retry'}`)
          return
        }
        const status = response.agent?.status?.trim() || 'running'
        setRetryNote(item.id, `↻ retry accepted — same agent resumed (${status}); watch for live progress`)
      })
      .catch((error: unknown) => {
        setRetryNote(item.id, `retry failed: ${error instanceof Error && error.message ? error.message : 'request failed'}`)
      })
      .finally(() => {
        pendingRetries.current.delete(item.id)
      })
  }

  // Mockup 05: `c` cancels the inspected agent. The only existing
  // agent-cancel surface is the documented `subagent.interrupt` RPC, so the
  // request routes through it and its typed failure is surfaced verbatim in
  // the same note channel retry uses — never a fabricated success. When the
  // daemon grows real cancellation, this binding starts working unchanged.
  const cancelSelected = () => {
    const record = openRecord ?? selectedRecord
    if (!record) return
    const item = record.item
    if (!gateway) {
      setRetryNote(item.id, 'cancel unavailable: not connected to the daemon')
      return
    }
    if (subagentRetryable(item.status)) {
      setRetryNote(item.id, `cannot cancel: agent already ${item.status} — nothing to stop`)
      return
    }
    if (pendingCancels.current.has(item.id)) return
    pendingCancels.current.add(item.id)
    setRetryNote(item.id, 'cancel requested…')
    gateway.rpc<SubagentInterruptResponse>('subagent.interrupt', { task: item.name?.trim() || item.id })
      .then(response => {
        if (response?.found === false) {
          setRetryNote(item.id, 'cancel failed: the daemon no longer tracks that agent')
          return
        }
        setRetryNote(item.id, '✕ cancel accepted — the daemon was asked to stop the agent')
      })
      .catch((error: unknown) => {
        setRetryNote(item.id, `cancel unavailable: ${error instanceof Error && error.message ? error.message : 'request failed'}`)
      })
      .finally(() => {
        pendingCancels.current.delete(item.id)
      })
  }

  useKeyboard(event => {
    const activeScroll = openId ? detailScrollRef.current : scrollRef.current
    const isEnter = isAcceptKey(event)

    if (isPanelResizeKey(event)) {
      if (!records.length) return
      adjustPanelWidth(event.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP)
    } else if (event.name === 'escape' || isAgentsToggleKey(event) || event.sequence === 'q') {
      // Esc steps back to the list before it closes the panel: the inspector is
      // a place inside /agents, not a modal stacked on top of it. Only from the
      // list does Esc return you to the main agent.
      if (openId) setOpenId(null)
      else onClose()
    } else if (isEnter || (event.name === 'right' && !openId)) {
      if (!openId && selectedRecord) setOpenId(selectedRecord.item.id)
    } else if (event.name === 'left') {
      if (openId) setOpenId(null)
      else moveSelection(-1)
    } else if (event.name === 'right') {
      moveSelection(1)
    } else if (event.sequence === 'r') {
      retrySelected()
    } else if (event.sequence === 'c') {
      // Scoped to the inspector: a stray press while browsing the list
      // must never stop an agent the user was only reading about.
      if (openId) cancelSelected()
      else return
    } else if (event.name === 'up') {
      if (openId) activeScroll?.scrollBy(-1)
      else moveSelection(-1)
    } else if (event.name === 'down') {
      if (openId) activeScroll?.scrollBy(1)
      else moveSelection(1)
    } else if (isPageUpKey(event)) {
      activeScroll?.scrollBy(-page)
    } else if (isPageDownKey(event)) {
      activeScroll?.scrollBy(page)
    } else if (event.name === 'home') {
      activeScroll?.scrollTo(0)
    } else if (event.name === 'end') {
      activeScroll?.scrollTo(Number.MAX_SAFE_INTEGER)
    } else {
      return
    }

    consumeKey(event)
  })

  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      position="absolute"
      top={0}
      width="100%"
      zIndex={180}
    >
      {showIdentityBar ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box flexDirection="column" flexGrow={1} minHeight={0} width="100%">
        <AgentPanelBody
          availableWidth={innerWidth}
          detailScrollRef={detailScrollRef}
          compactHeader={innerWidth < 56}
          history={history}
          liveAgents={liveAgents}
          now={now}
          onOpen={setOpenId}
          onSelectRoster={id => {
            setSelectedId(id)
            setOpenId(id)
          }}
          openRecord={openRecord}
          panelHeight={panelHeight}
          retryEnabled={Boolean(gateway)}
          retryNotes={retryNotes}
          scrollRef={scrollRef}
          selectedId={selectedRecord?.item.id ?? null}
          shortFrame={panelHeight <= 16}
          spriteFrame={spriteFrame}
          t={t}
          variant="overlay"
        />
      </Box>
    </box>
  )
}
