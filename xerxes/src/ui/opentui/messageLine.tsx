// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { turnOutcomeLabel, type TurnOutcomeReason } from '../../types/turnOutcome.js'
// OpenTUI message renderer. One Msg becomes one flat transcript block.
// Assistant text renders through OpenTUI's native <markdown> (tables, code,
// emphasis). Tool-call trail lines stay compact like Grok's transcript: the
// call is always visible, while diagnostic and diff detail remains available
// when it carries information the one-line result cannot safely summarize.
import { useTerminalDimensions } from '@opentui/react'
import { computed } from 'nanostores'
import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useMemo, useRef, useState } from 'react'

import {
  $thinkingVisibility,
  thinkingRowExpanded,
  toggleThinkingRow
} from '../app/thinkingVisibilityStore.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $spawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import { $toolRunVisibility, toggleToolRun, toolRunExpanded } from '../app/toolRunStore.js'
import { $toolStepVisibility, toggleToolStep, toolStepExpanded } from '../app/toolStepStore.js'
import { $uiDetailVisibility, $uiState } from '../app/uiStore.js'
import { useTurnSelector } from '../app/turnStore.js'
import { sectionMode } from '../domain/details.js'
import { GLYPH } from '../domain/nocturne.js'
import { VOICE } from '../domain/roles.js'
import { contentColumnWidth } from '../domain/startupLayout.js'
import { withoutTurnContext } from '../gatewayAdapter.js'
import { formatAttachmentBytes, formatAttachmentSummary } from '../lib/imageAttachment.js'
import { messageHasVisibleDetails, trailHasRenderableContent } from '../lib/liveProgress.js'
import { reconcileSpawnRoster, spawnRosterFromLine, workflowRunFromLine } from '../lib/toolStartDisplay.js'
import { fmtDuration, subagentElapsedSeconds } from '../lib/subagentElapsed.js'
import { groupToolRun, type ToolRunGroup } from '../lib/toolRun.js'
import { formatSwarmMarkdownHint, SWARM_BOARD_TUI_HINT } from '../lib/swarmFormat.js'
import { compactPreview, estimateTokensRough, fmtK, parseToolTrailResultLine, toolTrailParts } from '../lib/text.js'
import { splitStreamingRender, STREAMING_CHUNKS_EMPTY, type StreamingChunks } from '../lib/streamingMarkdown.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'
import type { Msg, SubagentProgress } from '../types.js'

import { PanelMessage } from './panelView.js'
import { WorkflowRoster } from './workflowRoster.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner, ShimmerText, useShimmerTick } from './shimmerText.js'
import { getSyntaxStyle } from './syntax.js'

const ERROR_DETAIL_MAX_LINES = 16
const DIFF_DETAIL_MAX_LINES = 20
const TOOL_RESULT_MAX_LINES = 12
const TOOL_RESULT_COMPACT_CHARS = 180
const TOOL_DOT = GLYPH.tool
const DETAIL_INDENT = '  '
const DIFF_STAT_RE = /^(\+\d+)\s+([−-]\d+)$/

const DISPLAY_TOOL_ALIASES: Record<string, string> = {
  'Agent Tool': 'Agent',
  'Artifact Tool': 'Artifact',
  'Ask User Question Tool': 'Ask User',
  'Edit File': 'Edit',
  'Exec Command': 'Bash',
  'File Edit': 'Edit',
  'File Edit Tool': 'Edit',
  'Glob Tool': 'Glob',
  'Grep Tool': 'Grep',
  'List Dir': 'List',
  'List Directory': 'List',
  'Read File': 'Read',
  'Run Command': 'Bash',
  'Skill Tool': 'Skill',
  'Task Output Tool': 'Task Output',
  'Todo Write': 'Todo',
  'Todo Write Tool': 'Todo',
  'Tool Search Tool': 'Tool Search',
  'Web Fetch Tool': 'Web Fetch',
  'Web Search Tool': 'Web Search',
  'Write File': 'Write'
}

/** Concise display name for a tool call without altering persisted trail strings. */
export function displayToolName(name: string): string {
  const trimmed = name.trim()
  const mapped = DISPLAY_TOOL_ALIASES[trimmed]
  if (mapped) return mapped
  const mcpDunder = trimmed.match(/^mcp__([^_]+)__(.+)$/i)
  if (mcpDunder) {
    return `${mcpDunder[1]}: ${mcpDunder[2]!.replace(/_/g, ' ')}`
  }
  const mcpSpaced = trimmed.match(/^Mcp\s+(\S+)\s+(.+)$/)
  if (mcpSpaced) {
    return `${mcpSpaced[1]!.toLowerCase()}: ${mcpSpaced[2]!.toLowerCase()}`
  }
  if (trimmed.endsWith(' Tool') && trimmed.length > 5) return trimmed.slice(0, -5)
  return trimmed
}

const LEGACY_GOAL_ID_RE = /\bgoal_id=[^\s·]+(?:\s*·\s*)?/g
const LEGACY_REVISION_RE = /\brevision=(\d+)…?/g
const RAW_UUID_KV_RE = /\b(?:criterion_id|tool_call_id|evidence_tool_call_id|proc_id|run_id)=[^\s·]+(?:\s*·\s*)?/g
const LEGACY_CHECK_CMD_WAIT_RE = /\bwait_ms=(\d+)\b/

/** Clean duplicated verb prefixes, raw goal/internal UUIDs, and legacy blob noise on display. */
export function cleanToolDisplayArgs(displayName: string, rawArgs: string): string {
  let args = rawArgs.trim()
  if (!args) return ''

  // Clean legacy persisted Check Command lines (`proc_id=... · wait_ms=60000 · max_output_chars=300`).
  if (displayName === 'Check Command' && /\b(?:proc_id|wait_ms|max_output_chars)=/.test(args)) {
    const waitMatch = LEGACY_CHECK_CMD_WAIT_RE.exec(args)
    const waitMs = waitMatch ? Number(waitMatch[1]) : 0
    if (waitMs >= 1000) return `waiting ${Math.round(waitMs / 1000)}s`
    if (waitMs > 0) return `waiting ${Math.round(waitMs)}ms`
    return 'checking shell'
  }

  // Clean legacy persisted Agent Memory Journal lines (`scope=project · note=...`).
  if ((displayName === 'Agent Memory Journal' || displayName === 'Memory Journal') && /\b(?:scope|note)=/.test(args)) {
    args = args.replace(/\bscope=[^\s·]+(?:\s*·\s*)?/g, '').replace(/\bnote=/g, '').trim()
    if (!args) return ''
  }

  // Format JSON-encoded comma-rich Spawn Agents rosters cleanly for display.
  const spawnJson = args.match(/^(\d+ agents?: )(\[.*\])(.*)$/)
  if (spawnJson) {
    try {
      const parsed: unknown = JSON.parse(spawnJson[2]!)
      if (Array.isArray(parsed) && parsed.every(item => typeof item === 'string')) {
        args = `${spawnJson[1]}${parsed.join(', ')}${spawnJson[3]}`
      }
    } catch { /* keep original */ }
  }

  // Strip raw JSON objects/arrays that leaked into legacy transcripts.
  if (/^[{[]/.test(args)) return ''

  // Strip raw internal UUID key-values from legacy persisted goal/tool lines.
  args = args
    .replace(LEGACY_GOAL_ID_RE, '')
    .replace(RAW_UUID_KV_RE, '')
    .replace(LEGACY_REVISION_RE, 'rev $1')
    .replace(/^(?:\s*·\s*)+|(?:\s*·\s*)+$/g, '')
    .trim()

  if (!args) return ''

  const lowerArgs = args.toLowerCase()
  const lowerName = displayName.toLowerCase()
  if (lowerArgs === lowerName) return ''
  if (lowerName === 'write' && lowerArgs === 'write content') return ''
  if (lowerArgs.startsWith(`${lowerName} `)) {
    args = args.slice(displayName.length).trim()
  }

  return args
}

// One space either side, no blank line above or below, columns sized to their
// content: a uniform `cellPadding: 1` at full width drew a 4-row table in 21
// lines, pushing the tool call above it off a 36-row screen. Wide tables still
// shrink to the terminal through the column fitter.
const TABLE_OPTIONS = {
  borderStyle: 'rounded' as const,
  borders: true,
  cellPaddingX: 1,
  cellPaddingY: 0,
  columnFitter: 'balanced' as const,
  outerBorder: true,
  widthMode: 'content' as const,
  wrapMode: 'word' as const
}

/**
 * Convert ASCII unordered list markers (`- `, `* `, `+ `) outside fenced code
 * blocks into crisp round `• ` bullets matching agy, while leaving code blocks,
 * horizontal rules (`---`), and task-list checkboxes (`- [ ]` / `- [x]`) untouched.
 */
export function formatMarkdownForDisplay(content: string): string {
  let fence: { char: '`' | '~'; len: number } | null = null

  return content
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
      return line.replace(/^(\s*)[-*+]\s+(?!\[[ xX]\])/, `$1${GLYPH.bullet} `)
    })
    .join('\n')
}

function Markdown({ content, t }: { content: string; t: Theme }) {
  const { content: cleanContent, hasSwarmBoardLink } = formatSwarmMarkdownHint(content)
  const displayContent = formatMarkdownForDisplay(cleanContent)

  if (!hasSwarmBoardLink) {
    return (
      <markdown
        conceal
        content={displayContent}
        flexShrink={0}
        selectable
        syntaxStyle={getSyntaxStyle(t)}
        tableOptions={{ ...TABLE_OPTIONS, borderColor: t.color.border }}
      />
    )
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      {displayContent ? (
        <markdown
          conceal
          content={displayContent}
          flexShrink={0}
          selectable
          syntaxStyle={getSyntaxStyle(t)}
          tableOptions={{ ...TABLE_OPTIONS, borderColor: t.color.border }}
        />
      ) : null}
      <Box flexShrink={0} marginTop={displayContent ? 1 : 0} onClick={() => patchOverlayState({ swarm: true })}>
        <Text color={t.color.muted} wrap="truncate-end">
          {SWARM_BOARD_TUI_HINT}
        </Text>
      </Box>
    </Box>
  )
}

const MarkdownChunk = memo(Markdown)

/**
 * Live-streaming assistant text. Re-parsing the whole growing buffer into one
 * native <markdown> element on every delta is O(total) per delta, so the
 * fence-aware chunker (lib/streamingMarkdown) freezes completed blocks into
 * memoized chunks that never re-parse; only the unstable tail does.
 *
 * Visual parity with a single whole-buffer <markdown>: a lone document
 * inserts one blank row between top-level blocks, so chunk elements are
 * interleaved with a one-row spacer and each chunk is stripped of its
 * trailing blank line by the chunker (OpenTUI preserves a trailing "\n\n"
 * after heading blocks, which would otherwise double the spacing).
 */
export function StreamingMarkdown({ text, t }: { text: string; t: Theme }) {
  const stateRef = useRef<StreamingChunks>(STREAMING_CHUNKS_EMPTY)
  const render = splitStreamingRender(text, stateRef.current)
  stateRef.current = render.state

  return (
    <>
      {render.chunks.map((chunk, index) => (
        <Box flexDirection="column" flexShrink={0} key={index}>
          <MarkdownChunk content={chunk} t={t} />
          <Box flexShrink={0} height={1} />
        </Box>
      ))}
      {render.tail ? <Markdown content={render.tail} t={t} /> : null}
    </>
  )
}

function UserMessage({ msg, t }: { msg: Msg; t: Theme }) {
  const [attachmentsOpen, setAttachmentsOpen] = useState(false)
  const text = withoutTurnContext(msg.text)
  const images = msg.images ?? []
  if (!text.trim() && images.length === 0) {
    return null
  }

  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1}>
      {text.trim() ? (
        <Box
          backgroundColor={t.color.userBandBg}
          flexDirection="row"
          flexGrow={1}
          paddingLeft={1}
          paddingRight={1}
          paddingY={0}
        >
          <Box flexShrink={0}>
            <Text bold color={t.color.accent}>{`${GLYPH.prompt} `}</Text>
          </Box>
          <Box flexDirection="column" flexGrow={1} minWidth={0}>
            <Text color={t.color.accent} wrap="wrap">
              {text}
            </Text>
          </Box>
        </Box>
      ) : null}
      {images.length > 0 ? (
        <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
          <Box flexShrink={0} onClick={() => setAttachmentsOpen(open => !open)}>
            <Text color={t.color.muted} wrap="truncate-end">
              <Span color={t.color.accent}>{attachmentsOpen ? '▾ ' : '▸ '}</Span>
              <Span color={t.ds.secondary}>{formatAttachmentSummary(images)}</Span>
            </Text>
          </Box>
          {attachmentsOpen
            ? images.map((item, idx) => (
                <Text color={t.ds.caption} key={`${item.name}:${idx}`} wrap="truncate-end">
                  {`  ${item.name}${item.size ? ` · ${formatAttachmentBytes(item.size)}` : ''}${item.mediaType ? ` · ${item.mediaType}` : ''}`}
                </Text>
              ))
            : null}
        </Box>
      ) : null}
    </Box>
  )
}

/** Shared live/settled message layout: clean column-0 Markdown prose with breathing room above & below. */
export function AssistantFrame({ children }: { children: ReactNode; leadGap?: boolean; t: Theme }) {
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1} minWidth={0}>
      {children}
    </Box>
  )
}

function AssistantMessage({ leadGap, msg, t }: { leadGap?: boolean; msg: Msg; rail?: TurnRail; t: Theme }) {
  return (
    <AssistantFrame leadGap={leadGap} t={t}>
      <Markdown content={msg.text} t={t} />
    </AssistantFrame>
  )
}

export type TurnRail = 'end' | 'mid' | 'none'

/** 4.2 → "4.2s", 83 → "1m 23s", 7500 → "2h 5m": never thousands of seconds. */
export function ledgerDuration(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const whole = Math.round(seconds)
  if (whole < 3600) return `${Math.floor(whole / 60)}m ${whole % 60}s`
  return `${Math.floor(whole / 3600)}h ${Math.floor((whole % 3600) / 60)}m`
}

const capitalizeFirst = (value: string): string =>
  value ? `${value[0]!.toUpperCase()}${value.slice(1)}` : value

export interface TurnLedgerSpec {
  checksFailing?: number
  cols?: number
  outcome?: TurnOutcomeReason
  seconds: number
  tools: number
}

/**
 * Format a quiet single-line turn status footer ONLY when a turn stopped
 * abnormally or has failing checks. Normal completed turns stay silent.
 */
export function formatTurnLedgerFacts({
  checksFailing = 0,
  cols,
  outcome,
  seconds,
  tools
}: TurnLedgerSpec): { checksFact: string; facts: string[] } {
  const checksFact = checksFailing > 0 ? `${checksFailing} check${checksFailing === 1 ? '' : 's'} failing` : ''
  const toolsFact = tools > 0 ? `${tools} tool${tools === 1 ? '' : 's'}` : ''
  const durationFact = seconds >= 0.05 ? ledgerDuration(seconds) : ''
  const abnormal = outcome !== undefined && outcome !== 'completed' && outcome !== 'objective_verified'

  if (!abnormal && !checksFact) {
    return { checksFact, facts: [] }
  }

  const all = abnormal
    ? [capitalizeFirst(turnOutcomeLabel(outcome)), checksFact, toolsFact, durationFact].filter(Boolean)
    : [checksFact, toolsFact, durationFact].filter(Boolean)

  // Drop whole secondary facts (tool count, then duration, then failing-check detail)
  // instead of letting the renderer cut mid-word on narrow 40-col screens.
  const budget = cols === undefined ? Number.POSITIVE_INFINITY : Math.max(10, contentColumnWidth(cols) - 6)
  const facts = [...all]
  const width = () => stringWidth(facts.join(` ${GLYPH.separator} `))
  for (const droppable of [toolsFact, durationFact, checksFact]) {
    if (width() <= budget) break
    if (!droppable) continue
    const idx = facts.indexOf(droppable)
    if (idx >= 0 && facts.length > 1) facts.splice(idx, 1)
  }

  return { checksFact, facts }
}

function TurnLedger({
  checksFailing = 0,
  cols,
  seconds,
  tools,
  t,
  outcome
}: {
  checksFailing?: number
  cols?: number
  seconds: number
  tools: number
  t: Theme
  outcome?: TurnOutcomeReason
}) {
  const { checksFact, facts } = formatTurnLedgerFacts({
    checksFailing,
    ...(cols === undefined ? {} : { cols }),
    ...(outcome === undefined ? {} : { outcome }),
    seconds,
    tools
  })

  if (facts.length === 0) {
    return null
  }

  const failedOutcome = outcome === 'provider_failed' || outcome === 'turn_failed'
  const glyphColor = failedOutcome ? t.color.error : t.color.warn

  return (
    <Box flexDirection="row" flexShrink={0}>
      <Text color={t.ds.caption} wrap="truncate-end">
        <Span color={glyphColor}>{`${TOOL_DOT} `}</Span>
        {facts.map((fact, index) => (
          <Span key={fact}>
            {index ? <Span color={t.ds.rule}>{` ${GLYPH.separator} `}</Span> : null}
            <Span color={fact === checksFact ? t.color.warn : t.ds.caption}>{fact}</Span>
          </Span>
        ))}
      </Text>
    </Box>
  )
}

const COMPACTION_REPLAY_RE = /^(?:Auto-compacted\b|Compacted\s+\d+\s+message|Conversation compacted\b|Context compacted\b)/
const COMPACTION_FAIL_RE = /\b(?:fail(?:ed|ure)?|error|could not|unable|aborted|cancelled|canceled)\b/i
const COMPACTION_TOKENS_RE = /(\d[\d,.]*[kKmM]?\s*(?:→|->)\s*\d[\d,.]*[kKmM]?\s*tokens?)/

export const isCompactionDividerMessage = (msg: Msg): boolean => {
  if (msg.role !== 'system') return false
  const text = msg.text.trim()
  if (COMPACTION_FAIL_RE.test(text)) return false
  return msg.kind === 'compaction' || COMPACTION_REPLAY_RE.test(text)
}

export const formatCompactionDividerLabel = (rawText: string, maxLabelCols: number): string => {
  const tokenMatch = COMPACTION_TOKENS_RE.exec(rawText)
  const full = tokenMatch ? `Conversation compacted · ${tokenMatch[1]}` : 'Conversation compacted'
  if (stringWidth(full) <= maxLabelCols) return full
  return 'Conversation compacted'
}

function CompactionDivider({ cols, msg, t }: { cols?: number; msg: Msg; t: Theme }) {
  const { width: terminalWidth } = useTerminalDimensions()
  const totalWidth = Math.max(24, (cols ?? terminalWidth) - 4)
  const label = formatCompactionDividerLabel(msg.text, Math.max(22, totalWidth - 10))
  const labelCols = stringWidth(label)
  const ruleBudget = Math.max(4, totalWidth - labelCols - 2)
  const leftCols = Math.floor(ruleBudget / 2)
  const rightCols = ruleBudget - leftCols
  const leftRule = '─'.repeat(leftCols)
  const rightRule = '─'.repeat(rightCols)

  return (
    <Box flexDirection="row" flexShrink={0} marginBottom={1} marginTop={1} width="100%">
      <Text color={t.ds.rule} wrap="truncate-end">
        {leftRule}
        <Span color={t.ds.meta}>{` ${label} `}</Span>
        {rightRule}
      </Text>
    </Box>
  )
}

function SystemMessage({ msg, t }: { msg: Msg; t: Theme }) {
  return (
    <Box flexShrink={0}>
      <Text color={VOICE.system(t).body} wrap="wrap">
        <Span color={VOICE.system(t).glyphColor}>{VOICE.system(t).glyph} </Span>
        {msg.text}
      </Text>
    </Box>
  )
}

function DetailLine({
  diagnostic,
  line,
  t
}: {
  diagnostic: boolean
  line: string
  t: Theme
}) {
  const added = /^\+(?!\+\+)/.test(line)
  const removed = /^-(?!---)/.test(line)
  const hunk = /^@@ /.test(line)

  if (added || removed) {
    return (
      <Box backgroundColor={added ? t.ds.diffAddRow : t.ds.diffDelRow} flexShrink={0}>
        <Text wrap="wrap">
          <Span color={t.ds.caption}>{DETAIL_INDENT}</Span>
          <Span color={added ? t.color.ok : t.color.error}>{line}</Span>
        </Text>
      </Box>
    )
  }

  if (!diagnostic) {
    const stat = DIFF_STAT_RE.exec(line.trim())
    if (stat) {
      return (
        <Text wrap="wrap">
          <Span color={t.ds.caption}>{DETAIL_INDENT}</Span>
          <Span color={t.color.ok}>{stat[1]}</Span>
          <Span color={t.ds.caption}>{' '}</Span>
          <Span color={t.color.error}>{stat[2]}</Span>
        </Text>
      )
    }
  }

  const color = hunk ? t.color.diffHunk : diagnostic && !/^Args:\s*$/.test(line) ? t.color.error : t.color.muted

  return (
    <Text color={color} wrap="wrap">
      <Span color={t.ds.caption}>{DETAIL_INDENT}</Span>
      {line || ' '}
    </Text>
  )
}

function ToolResultMessage({ msg, t }: { msg: Msg; t: Theme }) {
  const text = msg.text.trim()
  const lines = text.split('\n')
  const first = lines.find(line => line.trim())?.trim() ?? ''
  const diagnostic = /^(?:error|exception|failed|failure|denied|fatal)(?:\b|:)/i.test(first)
  const diff = looksLikeDiff(lines)

  // Successful tool return values are already represented by their compact
  // chronological tool row. Rendering the protocol payload as a second block
  // is what produced the screenfuls of Args/Result JSON in the old view.
  if (!diagnostic && !diff) {
    return null
  }

  const maxLines = diff ? DIFF_DETAIL_MAX_LINES : diagnostic ? TOOL_RESULT_MAX_LINES : 1
  const shown = lines.slice(0, maxLines)
  let preview = shown.join('\n')
  if (!diff && !diagnostic && preview.length > TOOL_RESULT_COMPACT_CHARS) {
    preview = `${preview.slice(0, TOOL_RESULT_COMPACT_CHARS)}…`
  } else if (lines.length > shown.length) {
    preview += `\n… +${lines.length - shown.length} more line${lines.length - shown.length === 1 ? '' : 's'}`
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      {preview ? (
        preview.split('\n').map((line, i) => (
          <DetailLine diagnostic={diagnostic} key={i} line={line} t={t} />
        ))
      ) : (
        <Text color={t.color.muted}>
          {`${DETAIL_INDENT}(empty tool result)`}
        </Text>
      )}
    </Box>
  )
}

function isDiffLine(line: string): boolean {
  return /^(?:diff --git |index |@@ |--- |\+\+\+ |[-+](?![-+]))/.test(line)
}

function looksLikeDiff(lines: readonly string[]): boolean {
  return lines.some(isDiffLine)
}

function usefulToolDetail(detail: string, failed: boolean): { diagnostic: boolean; lines: string[]; overflow: number } {
  const trimmed = detail.trim()
  if (!trimmed) {
    return { diagnostic: failed, lines: [], overflow: 0 }
  }

  const all = detail.split('\n')
  if (failed) {
    const errorStart = all.findIndex(line => /^Error:\s*$/.test(line))
    const relevant = errorStart >= 0 ? all.slice(errorStart) : all
    const lines = relevant.slice(0, ERROR_DETAIL_MAX_LINES)

    return { diagnostic: true, lines, overflow: relevant.length - lines.length }
  }

  const diffStart = all.findIndex(isDiffLine)
  if (diffStart >= 0) {
    const relevant = all.slice(diffStart)
    const lines = relevant.slice(0, DIFF_DETAIL_MAX_LINES)

    return { diagnostic: false, lines, overflow: relevant.length - lines.length }
  }

  if (/^[{[]/.test(trimmed)) {
    return { diagnostic: false, lines: [], overflow: 0 }
  }

  const summaryLines = all.map(line => line.trimEnd()).filter(Boolean)
  const lines = summaryLines.slice(0, 3)

  return { diagnostic: false, lines, overflow: summaryLines.length - lines.length }
}

/**
 * Quiet, read-only calls tint their outcome glyph faint instead of ok-green
 * (anatomy element ④: dim=read, green=ok, red=fail) so a wall of reads never
 * masquerades as a wall of wins. Classified from the call's leading verb —
 * the transcript only ever sees the display name ('Read File', 'Glob').
 */
const QUIET_TOOL_VERBS = new Set(['cat', 'find', 'glob', 'grep', 'head', 'list', 'ls', 'read', 'search', 'tail', 'view'])

export function isQuietToolName(name: string): boolean {
  const verb = name
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean)[0]

  return verb !== undefined && QUIET_TOOL_VERBS.has(verb)
}


type FleetRowState = 'done' | 'failed' | 'missing' | 'working'

const fleetRowState = (entry: SubagentProgress | undefined): FleetRowState => {
  if (!entry) return 'missing'
  if (entry.status === 'completed') return 'done'
  if (entry.status === 'error' || entry.status === 'failed' || entry.status === 'interrupted' || entry.status === 'timeout') return 'failed'
  return 'working'
}

/**
 * Live per-agent status roster under a Spawn Agents transcript row:
 * Braille spinner in lapis while working, emerald `●` on completion,
 * coral `●` on failure, muted `○` when missing, cleanly indented by 2 spaces.
 */
export function SpawnFleetRoster({
  archived = [],
  names,
  t
}: {
  archived?: readonly SubagentProgress[]
  names: readonly string[]
  t: Theme
}) {
  const live = useTurnSelector(state => state.subagents)
  const history = useStore($spawnHistory)
  const sessionId = useStore($uiState).sid
  const fleet = useMemo(() => {
    const byName = new Map<string, SubagentProgress>()
    const remember = (agent: SubagentProgress) => {
      for (const alias of [agent.name, agent.title]) {
        const key = alias?.trim().toLowerCase()
        if (key) byName.set(key, agent)
      }
    }
    // Oldest first, so the most recent snapshot wins for a reused title.
    for (const snapshot of [...spawnHistoryForSession(history, sessionId)].reverse()) {
      for (const agent of snapshot.subagents) remember(agent)
    }
    for (const agent of archived) remember(agent)
    // Live entries win: their status is fresher than any archived snapshot.
    for (const agent of live) remember(agent)
    return byName
  }, [archived, history, live, sessionId])
  const resolve = (name: string) => fleet.get(name.trim().toLowerCase())
  const rosterNames = reconcileSpawnRoster(names, fleet)
  const anyWorking = rosterNames.some(name => fleetRowState(resolve(name)) === 'working')
  const shimmerTick = useShimmerTick(anyWorking)

  return (
    <Box flexDirection="column" flexShrink={0}>
      {rosterNames.map(name => {
        const entry = resolve(name)
        const stableName = entry?.name?.trim()
        const label = stableName && stableName !== 'subagent' ? stableName : entry?.title?.trim() || stableName || name
        const state = fleetRowState(entry)
        const color =
          state === 'working'
            ? t.color.accent
            : state === 'done'
              ? t.color.ok
              : state === 'failed'
                ? t.color.error
                : t.color.muted
        const elapsed = entry ? subagentElapsedSeconds(entry) : null
        const tokens =
          entry && entry.inputTokens !== undefined
            ? fmtK(entry.inputTokens + (entry.outputTokens ?? 0))
            : ''
        const timing = elapsed === null ? '' : ` [${fmtDuration(elapsed)}]`
        const tokenText = tokens ? ` · ${tokens} tok` : ''
        const activity = entry?.status ?? 'status unavailable'
        return (
          <Box
            key={name}
            onClick={entry ? () => patchOverlayState({ agents: true, agentsInspectId: entry.id }) : undefined}
          >
            <Text wrap="truncate-end">
              {state === 'working' ? (
                <>
                  <Span color={t.ds.caption}>{DETAIL_INDENT}</Span>
                  <BrailleSpinner t={t} tick={shimmerTick} />
                  <ShimmerText bold t={t} text={label} tick={shimmerTick} />
                </>
              ) : (
                <>
                  <Span color={color}>{`${DETAIL_INDENT}${state === 'missing' ? '○' : TOOL_DOT} `}</Span>
                  <Span bold color={t.ds.title}>{label}</Span>
                </>
              )}
              <Span color={t.color.muted}>{` · ${activity}${timing}${tokenText} · ${entry?.toolCount ?? 0} tools`}</Span>
            </Text>
          </Box>
        )
      })}
    </Box>
  )
}

function InFlightToolLine({
  bodyColor,
  t,
  text,
  tick
}: {
  bodyColor: string
  t: Theme
  text: string
  tick?: number
}) {
  const liveTick = useShimmerTick(tick === undefined)
  const effectiveTick = tick ?? liveTick
  return (
    <Text color={bodyColor} wrap="truncate-end">
      <BrailleSpinner t={t} tick={effectiveTick} />
      <ShimmerText t={t} text={text} tick={effectiveTick} />
    </Text>
  )
}

function ToolStep({
  archived,
  saved,
  line,
  msgKey,
  shimmerTick,
  t
}: {
  archived?: readonly SubagentProgress[]
  saved?: Msg
  cols?: number
  line: string
  msgKey?: string
  shimmerTick?: number
  t: Theme
}) {
  const parsed = parseToolTrailResultLine(line)

  const voice = VOICE.tool(t)

  const roster = spawnRosterFromLine(line)
  const workflowRun = workflowRunFromLine(line)

  if (!parsed) {
    // In-flight / transient call line: unified Braille spinner + blue light beam shimmer.
    const transient = line.startsWith('drafting ') || line === 'analyzing tool output…'
    const { args, name } = toolTrailParts(line)
    const displayName = displayToolName(name)
    const cleanArgs = cleanToolDisplayArgs(displayName, args)
    const activeText = transient ? line : (cleanArgs ? `${displayName} ${cleanArgs}` : displayName)

    return (
      <Box flexDirection="column" flexShrink={0}>
        <InFlightToolLine bodyColor={voice.body} t={t} text={activeText} {...(shimmerTick === undefined ? {} : { tick: shimmerTick })} />
        {workflowRun !== null ? <WorkflowRoster archived={archived ?? []} label={workflowRun} t={t} /> : null}
      </Box>
    )
  }

  const failed = parsed.mark === '✗'
  const dotColor = failed ? t.color.error : t.color.ok
  const detail = usefulToolDetail(parsed.detail, failed)
  const { args, duration, name } = toolTrailParts(parsed.call)
  const displayName = displayToolName(name)
  const cleanArgs = cleanToolDisplayArgs(displayName, args)
  const visibleDuration = duration && duration !== '0.0s' ? duration : ''

  // Keep concise single-line summaries (including diff stats like `+21 −6`)
  // inline on the call row so collapsed tool activity stays tight and one-line.
  const firstDetailLine = detail.lines[0]?.trim() ?? ''
  const inlineSummary =
    !failed && detail.lines.length === 1 && (DIFF_STAT_RE.test(firstDetailLine) || !isDiffLine(detail.lines[0]!))
      ? firstDetailLine
      : ''
  const inlineStat = inlineSummary ? DIFF_STAT_RE.exec(inlineSummary) : null
  const nestedLines = inlineSummary ? [] : detail.lines

  // Expandable detail: the step id is stable for the message's lifetime so
  // scrolling away and back does not collapse it.
  const stepId = msgKey ? `${msgKey}:${line}` : line
  const expanded = toolStepExpanded(useStore($toolStepVisibility), stepId)
  const record = useTurnSelector(state => {
    const savedId = saved?.toolLineToId?.[line]
    if (saved?.toolRecords) return savedId ? saved.toolRecords[savedId] : undefined
    const toolId = state.toolLineToId[line]
    return toolId ? state.toolRecords[toolId] : undefined
  })

  const expandedLines: Array<{ diagnostic: boolean; text: string }> = []
  if (expanded && record) {
    if (record.reasoning) expandedLines.push({ diagnostic: false, text: `reasoning: ${record.reasoning}` })
    if (record.args) expandedLines.push({ diagnostic: false, text: `call: ${record.args}` })
    if (record.result) {
      for (const resultLine of record.result.split('\n')) {
        expandedLines.push({ diagnostic: false, text: resultLine })
      }
    }
    if (record.error) expandedLines.push({ diagnostic: true, text: `error: ${record.error}` })
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box flexShrink={0} onClick={() => toggleToolStep(stepId)}>
        <Text color={voice.body} wrap="truncate-end">
          <Span color={dotColor}>{`${TOOL_DOT} `}</Span>
          <Span color={t.color.toolName}>{displayName}</Span>
          {cleanArgs ? <Span color={t.ds.secondary}>{` ${cleanArgs}`}</Span> : null}
          {inlineStat ? (
            <>
              <Span color={t.ds.caption}>{' ('}</Span>
              <Span color={t.color.ok}>{inlineStat[1]}</Span>
              <Span color={t.ds.caption}>{' '}</Span>
              <Span color={t.color.error}>{inlineStat[2]}</Span>
              <Span color={t.ds.caption}>{')'}</Span>
            </>
          ) : inlineSummary ? (
            <Span color={t.ds.caption}>{` (${inlineSummary})`}</Span>
          ) : null}
          {visibleDuration ? <Span color={t.ds.caption}>{` ${visibleDuration}`}</Span> : null}
        </Text>
      </Box>
      {nestedLines.map((d, i) => (
        <DetailLine diagnostic={detail.diagnostic} key={i} line={d} t={t} />
      ))}
      {expandedLines.map((item, i) => (
        <DetailLine diagnostic={item.diagnostic} key={`exp-${i}`} line={item.text} t={t} />
      ))}
      {workflowRun !== null ? <WorkflowRoster archived={archived ?? []} label={workflowRun} t={t} /> : null}
      {expanded && roster ? (
        <>
          <SpawnFleetRoster archived={archived ?? []} names={roster.names} t={t} />
          {roster.extra > 0 ? (
            <Text color={t.color.muted} wrap="truncate-end">{`${DETAIL_INDENT}… +${roster.extra} more in the agents panel (F6)`}</Text>
          ) : null}
        </>
      ) : null}
      {nestedLines.length > 0 && detail.overflow > 0 ? (
        <Text color={t.ds.caption}>
          {`${DETAIL_INDENT}… +${detail.overflow} more line${detail.overflow === 1 ? '' : 's'}`}
        </Text>
      ) : null}
    </Box>
  )
}

interface DetailVisibility {
  subagents: boolean
  thinking: boolean
  tools: boolean
}

const detailVisibility = (snapshot: string): DetailVisibility => {
  const [thinking, tools, subagents] = snapshot.split(':')

  return { subagents: subagents === 'true', thinking: thinking === 'true', tools: tools === 'true' }
}

// Inline agent cards (mockups 02 / 03⑥) key off the same /details machinery
// as thinking and tools. `$uiDetailVisibility` still pins `subagents` to
// false from the era when spawn trees lived only in the agent panel, so the
// transcript resolves its own section mode here; useMainApp derives the same
// value from the same inputs when filtering rows and estimating heights.
const $subagentCardsVisible = computed($uiState, state =>
  sectionMode('subagents', state.detailsMode, state.sections, state.detailsModeCommandOverride) !== 'hidden'
)

// Stable per-message identity for thinking toggles when the caller has no
// row key (direct MessageLine consumers). Settled transcript rows should
// pass their virtual row key so the toggle survives virtualization; live
// stream segments pass their segment key so it survives per-delta Msg
// object replacement.
const fallbackRowIds = new WeakMap<Msg, string>()
let fallbackRowIdSeq = 0

const thinkingRowId = (msg: Msg, msgKey?: string): string => {
  if (msgKey) {
    return msgKey
  }

  let id = fallbackRowIds.get(msg)

  if (!id) {
    id = `thinking:${++fallbackRowIdSeq}`
    fallbackRowIds.set(msg, id)
  }

  return id
}

/**
 * Quiet agy-style thinking header: `○ Thought` / `○ Thought for 6s` once
 * settled, or `○ Thinking…` only while actively streaming.
 * Collapsed by default with a concise single-line snippet; clicking or Ctrl+T
 * expands the full 2-space indented trace.
 */
export function thinkingHeaderLabel({
  active = false,
  durationSeconds
}: {
  active?: boolean
  durationSeconds?: number
  expanded: boolean
}): string {
  if (typeof durationSeconds === 'number' && Number.isFinite(durationSeconds)) {
    return `${GLYPH.thinking} Thought for ${fmtDuration(Math.max(0, durationSeconds))}`
  }

  return active ? `${GLYPH.thinking} Thinking…` : `${GLYPH.thinking} Thought`
}

function ThinkingBlock({
  msg,
  rowId,
  shimmerTick,
  streaming = false,
  t
}: {
  cols?: number
  msg: Msg
  rowId: string
  shimmerTick?: number
  streaming?: boolean
  t: Theme
}) {
  const visibility = useStore($thinkingVisibility)
  const expanded = thinkingRowExpanded(visibility, rowId)
  const liveTick = useShimmerTick(streaming && shimmerTick === undefined)
  const effectiveTick = shimmerTick ?? liveTick
  const thinking = msg.thinking?.trim() ?? ''
  const tokens = msg.thinkingTokens && msg.thinkingTokens > 0 ? msg.thinkingTokens : estimateTokensRough(thinking)
  const tokenLabel = tokens > 0 ? `~${fmtK(tokens)} tok` : ''
  const label = thinkingHeaderLabel({ active: streaming, expanded })
  const firstLine = thinking.split('\n').find(line => line.trim()) ?? ''
  const snippet = !expanded && firstLine ? compactPreview(firstLine, 72) : ''

  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box flexShrink={0} onClick={() => toggleThinkingRow(rowId)}>
        <Text color={t.color.muted} wrap="truncate-end">
          {streaming ? (
            <>
              <BrailleSpinner t={t} tick={effectiveTick} />
              <ShimmerText t={t} text="Thinking…" tick={effectiveTick} />
            </>
          ) : (
            <>
              <Span color={t.ds.caption}>{label.slice(0, 2)}</Span>
              <Span color={t.color.muted}>{label.slice(2)}</Span>
            </>
          )}
          {tokenLabel ? <Span color={t.ds.caption}>{` · ${tokenLabel}`}</Span> : null}
          {snippet ? <Span color={t.ds.caption}>{` (${snippet})`}</Span> : null}
        </Text>
      </Box>
      {expanded
        ? thinking.split('\n').map((line, i) => (
            <Text color={t.color.muted} key={i} wrap="wrap">
              {DETAIL_INDENT}
              {line || ' '}
            </Text>
          ))
        : null}
    </Box>
  )
}

function ToolRun({
  archived,
  saved,
  cols,
  group,
  runId,
  t
}: {
  archived: readonly SubagentProgress[]
  saved?: Msg
  cols?: number
  group: Extract<ToolRunGroup, { kind: 'run' }>
  runId: string
  t: Theme
}) {
  const visibility = useStore($toolRunVisibility)
  const expanded = toolRunExpanded(visibility, runId)
  const { duration, tally, total } = group.summary

  if (expanded) {
    return (
      <Box flexDirection="column" flexShrink={0}>
        <Box flexShrink={0} onClick={() => toggleToolRun(runId)}>
          <Text color={t.color.muted} wrap="truncate-end">
            <Span color={t.color.ok}>{`${TOOL_DOT} `}</Span>
            <Span color={t.color.toolName}>{`Used ${total} tools`}</Span>
            <Span color={t.ds.caption}>{' (expanded)'}</Span>
          </Text>
        </Box>
        {group.lines.map((line, i) => (
          <ToolStep archived={archived} saved={saved} cols={cols} key={i} line={line} msgKey={runId} t={t} />
        ))}
      </Box>
    )
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box flexShrink={0} onClick={() => toggleToolRun(runId)}>
        <Text color={t.color.muted} wrap="truncate-end">
          <Span color={t.color.ok}>{`${TOOL_DOT} `}</Span>
          <Span color={t.color.toolName}>{`Used ${total} tools`}</Span>
          {tally ? <Span color={t.ds.secondary}>{` (${tally})`}</Span> : null}
          {duration > 0 ? <Span color={t.ds.caption}>{` ${duration.toFixed(1)}s`}</Span> : null}
        </Text>
      </Box>
    </Box>
  )
}

function ToolTrail({
  cols,
  leadGap,
  msg,
  msgKey,
  shimmerTick,
  t,
  thinkingActive = false,
  visibility
}: {
  cols?: number
  leadGap?: boolean
  msg: Msg
  msgKey?: string
  rail?: TurnRail
  shimmerTick?: number
  subagentsVisible?: boolean
  t: Theme
  thinkingActive?: boolean
  visibility: DetailVisibility
}) {
  const thinking = msg.thinking?.trim()
  const tools = msg.tools ?? []
  const showThinking = Boolean(thinking && visibility.thinking)
  const toolGroups = visibility.tools ? groupToolRun(tools) : []
  const showTools = toolGroups.length > 0

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={leadGap ? 1 : 0}>
      {showThinking ? (
        <ThinkingBlock
          cols={cols}
          msg={msg}
          rowId={thinkingRowId(msg, msgKey)}
          {...(shimmerTick === undefined ? {} : { shimmerTick })}
          streaming={thinkingActive}
          t={t}
        />
      ) : null}

      {showTools ? (
        <Box flexDirection="column" flexShrink={0}>
          {toolGroups.map((group, i) =>
            group.kind === 'row' ? (
              <ToolStep
                archived={msg.subagents}
                saved={msg}
                cols={cols}
                key={i}
                line={group.line}
                msgKey={msgKey}
                {...(shimmerTick === undefined ? {} : { shimmerTick })}
                t={t}
              />
            ) : (
              <ToolRun
                archived={msg.subagents ?? []}
                saved={msg}
                cols={cols}
                group={group}
                key={i}
                runId={`${thinkingRowId(msg, msgKey)}:run${i}`}
                t={t}
              />
            )
          )}
        </Box>
      ) : null}
    </Box>
  )
}

/** Append the closing ledger when this row is the last of its turn. */
function withLedger(
  body: ReactNode,
  rail: TurnRail | undefined,
  tools: number,
  seconds: number,
  t: Theme,
  cols?: number
) {
  if (rail !== 'end') {
    return body
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      {body}
      <TurnLedger {...(cols === undefined ? {} : { cols })} seconds={seconds} t={t} tools={tools} />
    </Box>
  )
}

function MessageLineView({
  cols,
  leadGap,
  msg,
  msgKey,
  rail,
  shimmerTick,
  t,
  thinkingActive = false,
  turnSeconds = 0,
  turnTools = 0
}: {
  cols?: number
  leadGap?: boolean
  msg: Msg
  msgKey?: string
  rail?: TurnRail
  shimmerTick?: number
  t: Theme
  thinkingActive?: boolean
  turnSeconds?: number
  turnTools?: number
}) {
  const visibility = detailVisibility(useStore($uiDetailVisibility))
  const hasVisibleDetails = messageHasVisibleDetails(msg, visibility)

  if (msg.kind === 'outcome') return <TurnLedger checksFailing={msg.checksFailing} {...(cols === undefined ? {} : { cols })} outcome={msg.outcome} seconds={turnSeconds} tools={turnTools} t={t} />

  if (isCompactionDividerMessage(msg)) {
    return <CompactionDivider {...(cols === undefined ? {} : { cols })} msg={msg} t={t} />
  }

  if (msg.kind === 'intro') {
    return null
  }

  if (msg.kind === 'panel' && msg.panelData) {
    return <PanelMessage cols={cols} panel={msg.panelData} t={t} />
  }

  if (msg.kind === 'trail') {
    if (!trailHasRenderableContent(msg) || !hasVisibleDetails) {
      return null
    }

    return withLedger(
      <ToolTrail
        cols={cols}
        leadGap={leadGap}
        msg={msg}
        msgKey={msgKey}
        rail={rail}
        {...(shimmerTick === undefined ? {} : { shimmerTick })}
        t={t}
        thinkingActive={thinkingActive}
        visibility={visibility}
      />,
      rail,
      turnTools,
      turnSeconds,
      t,
      cols
    )
  }

  if (msg.role === 'user') {
    return <UserMessage msg={msg} t={t} />
  }

  if (msg.role === 'assistant') {
    return withLedger(hasVisibleDetails ? (
      <Box flexDirection="column" flexShrink={0}>
        <ToolTrail
          cols={cols}
          leadGap={leadGap}
          msg={msg}
          msgKey={msgKey}
          rail={rail}
          {...(shimmerTick === undefined ? {} : { shimmerTick })}
          t={t}
          thinkingActive={thinkingActive}
          visibility={visibility}
        />
        {/* The speaker label keeps its own breathing room after the trail. */}
        {msg.text ? <AssistantMessage msg={msg} rail={rail} t={t} /> : null}
      </Box>
    ) : (
      <AssistantMessage leadGap={leadGap} msg={msg} rail={rail} t={t} />
    ), rail, turnTools, turnSeconds, t, cols)
  }

  if (msg.role === 'tool') {
    return <ToolResultMessage msg={msg} t={t} />
  }

  return hasVisibleDetails ? (
    <Box flexDirection="column" flexShrink={0}>
      <ToolTrail
        msg={msg}
        msgKey={msgKey}
        {...(shimmerTick === undefined ? {} : { shimmerTick })}
        t={t}
        thinkingActive={thinkingActive}
        visibility={visibility}
      />
      {msg.text ? <SystemMessage msg={msg} t={t} /> : null}
    </Box>
  ) : (
    <SystemMessage msg={msg} t={t} />
  )
}

export const MessageLine = memo(MessageLineView)
