// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { turnOutcomeLabel, type TurnOutcomeReason } from '../../types/turnOutcome.js'
import { compactObj } from '../../client/wireSchema.js'
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useMemo, useRef, useState } from 'react'
import { $thinkingVisibility, thinkingRowExpanded, toggleThinkingRow } from '../app/thinkingVisibilityStore.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $spawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import { $toolRunVisibility, toggleToolRun, toolRunExpanded } from '../app/toolRunStore.js'
import { $toolStepVisibility, toggleToolStep, toolStepExpanded } from '../app/toolStepStore.js'
import { $uiDetailVisibility, $uiState } from '../app/uiStore.js'
import { useTurnSelector } from '../app/turnStore.js'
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
import { replaceBreakTags } from '../../client/markdownAst.js'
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
const LEGACY_GOAL_ID_RE = /\bgoal_id=[^\s·]+(?:\s*·\s*)?/g
const LEGACY_REVISION_RE = /\brevision=(\d+)…?/g
const RAW_UUID_KV_RE = /\b(?:criterion_id|tool_call_id|evidence_tool_call_id|proc_id|run_id)=[^\s·]+(?:\s*·\s*)?/g
const LEGACY_CHECK_CMD_WAIT_RE = /\bwait_ms=(\d+)\b/
const COMPACTION_REPLAY_RE = /^(?:Auto-compacted\b|Compacted\s+\d+\s+message|Conversation compacted\b|Context compacted\b)/
const COMPACTION_FAIL_RE = /\b(?:fail(?:ed|ure)?|error|could not|unable|aborted|cancelled|canceled)\b/i
const COMPACTION_TOKENS_RE = /(\d[\d,.]*[kKmM]?\s*(?:→|->)\s*\d[\d,.]*[kKmM]?\s*tokens?)/
const QUIET_TOOL_VERBS = new Set(['cat', 'find', 'glob', 'grep', 'head', 'list', 'ls', 'read', 'search', 'tail', 'view'])
const DISPLAY_TOOL_ALIASES: Record<string, string> = {
  'Agent Tool': 'Agent', 'Artifact Tool': 'Artifact', 'Ask User Question Tool': 'Ask User',
  'Edit File': 'Edit', 'Exec Command': 'Bash', 'File Edit': 'Edit', 'File Edit Tool': 'Edit',
  'Glob Tool': 'Glob', 'Grep Tool': 'Grep', 'List Dir': 'List', 'List Directory': 'List',
  'Read File': 'Read', 'Run Command': 'Bash', 'Skill Tool': 'Skill', 'Task Output Tool': 'Task Output',
  'Todo Write': 'Todo', 'Todo Write Tool': 'Todo', 'Tool Search Tool': 'Tool Search',
  'Web Fetch Tool': 'Web Fetch', 'Web Search Tool': 'Web Search', 'Write File': 'Write'
}
const TABLE_OPTIONS = {
  borderStyle: 'rounded' as const, borders: true, cellPaddingX: 1, cellPaddingY: 0,
  columnFitter: 'balanced' as const, outerBorder: true, widthMode: 'content' as const, wrapMode: 'word' as const
}

export function displayToolName(name: string): string {
  const trimmed = name.trim()
  const mapped = DISPLAY_TOOL_ALIASES[trimmed]
  if (mapped) return mapped
  const mcpDunder = trimmed.match(/^mcp__([^_]+)__(.+)$/i)
  if (mcpDunder) return `${mcpDunder[1]}: ${mcpDunder[2]!.replace(/_/g, ' ')}`
  const mcpSpaced = trimmed.match(/^Mcp\s+(\S+)\s+(.+)$/)
  if (mcpSpaced) return `${mcpSpaced[1]!.toLowerCase()}: ${mcpSpaced[2]!.toLowerCase()}`
  return trimmed.endsWith(' Tool') && trimmed.length > 5 ? trimmed.slice(0, -5) : trimmed
}

export function cleanToolDisplayArgs(displayName: string, rawArgs: string): string {
  let args = rawArgs.trim()
  if (!args) return ''
  if (displayName === 'Check Command' && /\b(?:proc_id|wait_ms|max_output_chars)=/.test(args)) {
    const waitMs = Number(LEGACY_CHECK_CMD_WAIT_RE.exec(args)?.[1] ?? 0)
    return waitMs >= 1000 ? `waiting ${Math.round(waitMs / 1000)}s` : waitMs > 0 ? `waiting ${Math.round(waitMs)}ms` : 'checking shell'
  }
  if ((displayName === 'Agent Memory Journal' || displayName === 'Memory Journal') && /\b(?:scope|note)=/.test(args)) {
    args = args.replace(/\bscope=[^\s·]+(?:\s*·\s*)?/g, '').replace(/\bnote=/g, '').trim()
    if (!args) return ''
  }
  const spawnJson = args.match(/^(\d+ agents?: )(\[.*\])(.*)$/)
  if (spawnJson) {
    try {
      const parsed: unknown = JSON.parse(spawnJson[2]!)
      if (Array.isArray(parsed) && parsed.every(item => typeof item === 'string')) args = `${spawnJson[1]}${parsed.join(', ')}${spawnJson[3]}`
    } catch { /* keep original */ }
  }
  if (/^[{[]/.test(args)) return ''
  args = args.replace(LEGACY_GOAL_ID_RE, '').replace(RAW_UUID_KV_RE, '').replace(LEGACY_REVISION_RE, 'rev $1').replace(/^(?:\s*·\s*)+|(?:\s*·\s*)+$/g, '').trim()
  if (!args) return ''
  const lowerArgs = args.toLowerCase()
  const lowerName = displayName.toLowerCase()
  if (lowerArgs === lowerName || (lowerName === 'write' && lowerArgs === 'write content')) return ''
  return lowerArgs.startsWith(`${lowerName} `) ? args.slice(displayName.length).trim() : args
}

export function formatMarkdownForDisplay(content: string): string {
  let fence: { char: '`' | '~'; len: number } | null = null
  return content.split('\n').map(line => {
    const m = line.match(/^\s*(`{3,}|~{3,})/)
    if (m) {
      const marker = m[1]!
      if (!fence) fence = { char: marker[0] as '`' | '~', len: marker.length }
      else if (marker[0] === fence.char && marker.length >= fence.len) fence = null
      return line
    }
    return fence || /^\s*(?:[-*_]\s*){3,}$/.test(line) ? line : replaceBreakTags(line).replace(/^(\s*)[-*+]\s+(?!\[[ xX]\])/, `$1${GLYPH.bullet} `)
  }).join('\n')
}

const Markdown = memo(function Markdown({ content, t }: { content: string; t: Theme }) {
  const { displayContent, hasSwarmBoardLink } = useMemo(() => {
    const { content: cleanContent, hasSwarmBoardLink: hasLink } = formatSwarmMarkdownHint(content)
    return { displayContent: formatMarkdownForDisplay(cleanContent), hasSwarmBoardLink: hasLink }
  }, [content])
  const tableOptions = useMemo(() => ({ ...TABLE_OPTIONS, borderColor: t.color.border }), [t.color.border])
  const md = <markdown conceal content={displayContent} flexShrink={0} selectable syntaxStyle={getSyntaxStyle(t)} tableOptions={tableOptions} />
  if (!hasSwarmBoardLink) return md
  return (
    <Box flexDirection="column" flexShrink={0}>
      {displayContent ? md : null}
      <Box flexShrink={0} marginTop={displayContent ? 1 : 0} onClick={() => patchOverlayState({ swarm: true })}>
        <Text color={t.color.muted} wrap="truncate-end">{SWARM_BOARD_TUI_HINT}</Text>
      </Box>
    </Box>
  )
})

export function StreamingMarkdown({ text, t }: { text: string; t: Theme }) {
  const stateRef = useRef<StreamingChunks>(STREAMING_CHUNKS_EMPTY)
  const render = splitStreamingRender(text, stateRef.current)
  stateRef.current = render.state
  return (
    <>
      {render.chunks.map((chunk, index) => (
        <Box flexDirection="column" flexShrink={0} key={index}>
          <Markdown content={chunk} t={t} />
          <Box flexShrink={0} height={1} />
        </Box>
      ))}
      {render.tail ? <Markdown content={render.tail} t={t} /> : null}
    </>
  )
}

const UserMessage = memo(function UserMessage({ msg, t }: { msg: Msg; t: Theme }) {
  const [attachmentsOpen, setAttachmentsOpen] = useState(false)
  const text = withoutTurnContext(msg.text)
  const images = msg.images ?? []
  if (!text.trim() && images.length === 0) return null
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1}>
      {text.trim() ? (
        <Box backgroundColor={t.color.userBandBg} flexDirection="row" flexGrow={1} paddingLeft={1} paddingRight={1} paddingY={0}>
          <Box flexShrink={0}><Text bold color={t.color.accent}>{`${GLYPH.prompt} `}</Text></Box>
          <Box flexDirection="column" flexGrow={1} minWidth={0}><Text color={t.color.accent} wrap="wrap">{text}</Text></Box>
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
          {attachmentsOpen ? images.map((item, idx) => (
            <Text color={t.ds.caption} key={`${item.name}:${idx}`} wrap="truncate-end">
              {`  ${item.name}${item.size ? ` · ${formatAttachmentBytes(item.size)}` : ''}${item.mediaType ? ` · ${item.mediaType}` : ''}`}
            </Text>
          )) : null}
        </Box>
      ) : null}
    </Box>
  )
})

export function AssistantFrame({ children }: { children: ReactNode; leadGap?: boolean; t: Theme }) {
  return <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1} minWidth={0}>{children}</Box>
}

const AssistantMessage = memo(function AssistantMessage({ leadGap, msg, t }: { leadGap?: boolean; msg: Msg; rail?: TurnRail; t: Theme }) {
  return <AssistantFrame {...compactObj({ leadGap })} t={t}><Markdown content={msg.text} t={t} /></AssistantFrame>
})

export type TurnRail = 'end' | 'mid' | 'none'

export function ledgerDuration(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const whole = Math.round(seconds)
  return whole < 3600 ? `${Math.floor(whole / 60)}m ${whole % 60}s` : `${Math.floor(whole / 3600)}h ${Math.floor((whole % 3600) / 60)}m`
}

const capitalizeFirst = (value: string): string => (value ? `${value[0]!.toUpperCase()}${value.slice(1)}` : value)

export interface TurnLedgerSpec { checksFailing?: number; cols?: number; outcome?: TurnOutcomeReason; seconds: number; tools: number }

export function formatTurnLedgerFacts({ checksFailing = 0, cols, outcome, seconds, tools }: TurnLedgerSpec): { checksFact: string; facts: string[] } {
  const checksFact = checksFailing > 0 ? `${checksFailing} check${checksFailing === 1 ? '' : 's'} failing` : ''
  const toolsFact = tools > 0 ? `${tools} tool${tools === 1 ? '' : 's'}` : ''
  const durationFact = seconds >= 0.05 ? ledgerDuration(seconds) : ''
  const abnormal = outcome !== undefined && outcome !== 'completed' && outcome !== 'objective_verified'
  if (!abnormal && !checksFact) return { checksFact, facts: [] }

  const facts = [abnormal ? capitalizeFirst(turnOutcomeLabel(outcome)) : '', checksFact, toolsFact, durationFact].filter(Boolean)
  const budget = cols === undefined ? Number.POSITIVE_INFINITY : Math.max(10, contentColumnWidth(cols) - 6)
  for (const droppable of [toolsFact, durationFact, checksFact]) {
    if (stringWidth(facts.join(` ${GLYPH.separator} `)) <= budget) break
    if (!droppable) continue
    const idx = facts.indexOf(droppable)
    if (idx >= 0 && facts.length > 1) facts.splice(idx, 1)
  }
  return { checksFact, facts }
}

const TurnLedger = memo(function TurnLedger({
  checksFailing = 0, cols, seconds, tools, t, outcome
}: { checksFailing?: number; cols?: number; seconds: number; tools: number; t: Theme; outcome?: TurnOutcomeReason }) {
  const { checksFact, facts } = formatTurnLedgerFacts({ checksFailing, ...compactObj({ cols, outcome }), seconds, tools })
  if (facts.length === 0) return null
  const glyphColor = outcome === 'provider_failed' || outcome === 'turn_failed' ? t.color.error : t.color.warn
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
})

export const isCompactionDividerMessage = (msg: Msg): boolean =>
  msg.role === 'system' && !COMPACTION_FAIL_RE.test(msg.text.trim()) && (msg.kind === 'compaction' || COMPACTION_REPLAY_RE.test(msg.text.trim()))

export const formatCompactionDividerLabel = (rawText: string, maxLabelCols: number): string => {
  const tokenMatch = COMPACTION_TOKENS_RE.exec(rawText)
  const full = tokenMatch ? `Conversation compacted · ${tokenMatch[1]}` : 'Conversation compacted'
  return stringWidth(full) <= maxLabelCols ? full : 'Conversation compacted'
}

const CompactionDivider = memo(function CompactionDivider({ cols, msg, t }: { cols?: number; msg: Msg; t: Theme }) {
  const { width: terminalWidth } = useTerminalDimensions()
  const totalWidth = Math.max(24, (cols ?? terminalWidth) - 4)
  const label = formatCompactionDividerLabel(msg.text, Math.max(22, totalWidth - 10))
  const ruleBudget = Math.max(4, totalWidth - stringWidth(label) - 2)
  const leftCols = Math.floor(ruleBudget / 2)
  return (
    <Box flexDirection="row" flexShrink={0} marginBottom={1} marginTop={1} width="100%">
      <Text color={t.ds.rule} wrap="truncate-end">
        {'─'.repeat(leftCols)}<Span color={t.ds.meta}>{` ${label} `}</Span>{'─'.repeat(ruleBudget - leftCols)}
      </Text>
    </Box>
  )
})

const SystemMessage = memo(function SystemMessage({ msg, t }: { msg: Msg; t: Theme }) {
  const voice = VOICE.system(t)
  return (
    <Box flexShrink={0}>
      <Text color={voice.body} wrap="wrap"><Span color={voice.glyphColor}>{voice.glyph} </Span>{msg.text}</Text>
    </Box>
  )
})

const DetailLine = memo(function DetailLine({ diagnostic, line, t }: { diagnostic: boolean; line: string; t: Theme }) {
  const added = /^\+(?!\+\+)/.test(line)
  const removed = /^-(?!---)/.test(line)
  if (added || removed) {
    return (
      <Box backgroundColor={added ? t.ds.diffAddRow : t.ds.diffDelRow} flexShrink={0}>
        <Text wrap="wrap"><Span color={t.ds.caption}>{DETAIL_INDENT}</Span><Span color={added ? t.color.ok : t.color.error}>{line}</Span></Text>
      </Box>
    )
  }
  const stat = !diagnostic ? DIFF_STAT_RE.exec(line.trim()) : null
  if (stat) {
    return (
      <Text wrap="wrap">
        <Span color={t.ds.caption}>{DETAIL_INDENT}</Span><Span color={t.color.ok}>{stat[1]}</Span>
        <Span color={t.ds.caption}>{' '}</Span><Span color={t.color.error}>{stat[2]}</Span>
      </Text>
    )
  }
  const color = /^@@ /.test(line) ? t.color.diffHunk : diagnostic && !/^Args:\s*$/.test(line) ? t.color.error : t.color.muted
  return <Text color={color} wrap="wrap"><Span color={t.ds.caption}>{DETAIL_INDENT}</Span>{line || ' '}</Text>
})

const isDiffLine = (line: string): boolean => /^(?:diff --git |index |@@ |--- |\+\+\+ |[-+](?![-+]))/.test(line)

const ToolResultMessage = memo(function ToolResultMessage({ msg, t }: { msg: Msg; t: Theme }) {
  const lines = msg.text.trim().split('\n')
  const first = lines.find(line => line.trim())?.trim() ?? ''
  const diagnostic = /^(?:error|exception|failed|failure|denied|fatal)(?:\b|:)/i.test(first)
  const diff = lines.some(isDiffLine)
  if (!diagnostic && !diff) return null

  const shown = lines.slice(0, diff ? DIFF_DETAIL_MAX_LINES : diagnostic ? TOOL_RESULT_MAX_LINES : 1)
  let preview = shown.join('\n')
  if (!diff && !diagnostic && preview.length > TOOL_RESULT_COMPACT_CHARS) preview = `${preview.slice(0, TOOL_RESULT_COMPACT_CHARS)}…`
  else if (lines.length > shown.length) preview += `\n… +${lines.length - shown.length} more line${lines.length - shown.length === 1 ? '' : 's'}`

  return (
    <Box flexDirection="column" flexShrink={0}>
      {preview
        ? preview.split('\n').map((line, i) => <DetailLine diagnostic={diagnostic} key={i} line={line} t={t} />)
        : <Text color={t.color.muted}>{`${DETAIL_INDENT}(empty tool result)`}</Text>}
    </Box>
  )
})

function usefulToolDetail(detail: string, failed: boolean): { diagnostic: boolean; lines: string[]; overflow: number } {
  const trimmed = detail.trim()
  if (!trimmed) return { diagnostic: failed, lines: [], overflow: 0 }
  const all = detail.split('\n')
  if (failed) {
    const start = all.findIndex(line => /^Error:\s*$/.test(line))
    const relevant = start >= 0 ? all.slice(start) : all
    const lines = relevant.slice(0, ERROR_DETAIL_MAX_LINES)
    return { diagnostic: true, lines, overflow: relevant.length - lines.length }
  }
  const diffStart = all.findIndex(isDiffLine)
  if (diffStart >= 0) {
    const relevant = all.slice(diffStart)
    const lines = relevant.slice(0, DIFF_DETAIL_MAX_LINES)
    return { diagnostic: false, lines, overflow: relevant.length - lines.length }
  }
  if (/^[{[]/.test(trimmed)) return { diagnostic: false, lines: [], overflow: 0 }
  const summaryLines = all.map(line => line.trimEnd()).filter(Boolean)
  const lines = summaryLines.slice(0, 3)
  return { diagnostic: false, lines, overflow: summaryLines.length - lines.length }
}

export function isQuietToolName(name: string): boolean {
  const verb = name.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)[0]
  return verb !== undefined && QUIET_TOOL_VERBS.has(verb)
}

type FleetRowState = 'done' | 'failed' | 'missing' | 'working'
const fleetRowState = (entry: SubagentProgress | undefined): FleetRowState =>
  !entry ? 'missing' : entry.status === 'completed' ? 'done'
    : entry.status === 'error' || entry.status === 'failed' || entry.status === 'interrupted' || entry.status === 'timeout' ? 'failed' : 'working'

export function SpawnFleetRoster({ archived = [], names, t }: { archived?: readonly SubagentProgress[]; names: readonly string[]; t: Theme }) {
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
    for (const snapshot of [...spawnHistoryForSession(history, sessionId)].reverse()) for (const agent of snapshot.subagents) remember(agent)
    for (const agent of archived) remember(agent)
    for (const agent of live) remember(agent)
    return byName
  }, [archived, history, live, sessionId])
  const resolve = (name: string) => fleet.get(name.trim().toLowerCase())
  const rosterNames = reconcileSpawnRoster(names, fleet)
  const shimmerTick = useShimmerTick(rosterNames.some(name => fleetRowState(resolve(name)) === 'working'))

  return (
    <Box flexDirection="column" flexShrink={0}>
      {rosterNames.map(name => {
        const entry = resolve(name)
        const stableName = entry?.name?.trim()
        const label = stableName && stableName !== 'subagent' ? stableName : entry?.title?.trim() || stableName || name
        const state = fleetRowState(entry)
        const color = state === 'working' ? t.color.accent : state === 'done' ? t.color.ok : state === 'failed' ? t.color.error : t.color.muted
        const elapsed = entry ? subagentElapsedSeconds(entry) : null
        const tokens = entry && entry.inputTokens !== undefined ? fmtK(entry.inputTokens + (entry.outputTokens ?? 0)) : ''
        const meta = ` · ${entry?.status ?? 'status unavailable'}${elapsed === null ? '' : ` [${fmtDuration(elapsed)}]`}${tokens ? ` · ${tokens} tok` : ''} · ${entry?.toolCount ?? 0} tools`
        return (
          <Box key={name} onClick={entry ? () => patchOverlayState({ agents: true, agentsInspectId: entry.id }) : undefined}>
            <Text wrap="truncate-end">
              {state === 'working' ? (
                <><Span color={t.ds.caption}>{DETAIL_INDENT}</Span><BrailleSpinner t={t} tick={shimmerTick} /><ShimmerText bold t={t} text={label} tick={shimmerTick} /></>
              ) : (
                <><Span color={color}>{`${DETAIL_INDENT}${state === 'missing' ? '○' : TOOL_DOT} `}</Span><Span bold color={t.ds.title}>{label}</Span></>
              )}
              <Span color={t.color.muted}>{meta}</Span>
            </Text>
          </Box>
        )
      })}
    </Box>
  )
}

function InFlightToolLine({ bodyColor, t, text, tick }: { bodyColor: string; t: Theme; text: string; tick?: number }) {
  const liveTick = useShimmerTick(tick === undefined)
  const effectiveTick = tick ?? liveTick
  return <Text color={bodyColor} wrap="truncate-end"><BrailleSpinner t={t} tick={effectiveTick} /><ShimmerText t={t} text={text} tick={effectiveTick} /></Text>
}

const ToolStep = memo(function ToolStep({
  archived, saved, line, msgKey, shimmerTick, t
}: { archived?: readonly SubagentProgress[]; saved?: Msg; cols?: number; line: string; msgKey?: string; shimmerTick?: number; t: Theme }) {
  const parsed = parseToolTrailResultLine(line)
  const voice = VOICE.tool(t)
  const roster = spawnRosterFromLine(line)
  const workflowRun = workflowRunFromLine(line)

  if (!parsed) {
    const transient = line.startsWith('drafting ') || line === 'analyzing tool output…'
    const { args, name } = toolTrailParts(line)
    const displayName = displayToolName(name)
    const cleanArgs = cleanToolDisplayArgs(displayName, args)
    return (
      <Box flexDirection="column" flexShrink={0}>
        <InFlightToolLine bodyColor={voice.body} t={t} text={transient ? line : (cleanArgs ? `${displayName} ${cleanArgs}` : displayName)} {...compactObj({ tick: shimmerTick })} />
        {workflowRun !== null ? <WorkflowRoster archived={archived ?? []} label={workflowRun} t={t} /> : null}
      </Box>
    )
  }

  const failed = parsed.mark === '✗'
  const detail = usefulToolDetail(parsed.detail, failed)
  const { args, duration, name } = toolTrailParts(parsed.call)
  const displayName = displayToolName(name)
  const cleanArgs = cleanToolDisplayArgs(displayName, args)
  const visibleDuration = duration && duration !== '0.0s' ? duration : ''
  const firstDetailLine = detail.lines[0]?.trim() ?? ''
  const inlineSummary = !failed && detail.lines.length === 1 && (DIFF_STAT_RE.test(firstDetailLine) || !isDiffLine(detail.lines[0]!)) ? firstDetailLine : ''
  const inlineStat = inlineSummary ? DIFF_STAT_RE.exec(inlineSummary) : null
  const nestedLines = inlineSummary ? [] : detail.lines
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
    if (record.result) for (const resultLine of record.result.split('\n')) expandedLines.push({ diagnostic: false, text: resultLine })
    if (record.error) expandedLines.push({ diagnostic: true, text: `error: ${record.error}` })
  }

  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box flexShrink={0} onClick={() => toggleToolStep(stepId)}>
        <Text color={voice.body} wrap="truncate-end">
          <Span color={failed ? t.color.error : t.color.ok}>{`${TOOL_DOT} `}</Span>
          <Span color={t.color.toolName}>{displayName}</Span>
          {cleanArgs ? <Span color={t.ds.secondary}>{` ${cleanArgs}`}</Span> : null}
          {inlineStat ? (
            <><Span color={t.ds.caption}>{' ('}</Span><Span color={t.color.ok}>{inlineStat[1]}</Span><Span color={t.ds.caption}>{' '}</Span><Span color={t.color.error}>{inlineStat[2]}</Span><Span color={t.ds.caption}>{')'}</Span></>
          ) : inlineSummary ? <Span color={t.ds.caption}>{` (${inlineSummary})`}</Span> : null}
          {visibleDuration ? <Span color={t.ds.caption}>{` ${visibleDuration}`}</Span> : null}
        </Text>
      </Box>
      {nestedLines.map((d, i) => <DetailLine diagnostic={detail.diagnostic} key={i} line={d} t={t} />)}
      {expandedLines.map((item, i) => <DetailLine diagnostic={item.diagnostic} key={`exp-${i}`} line={item.text} t={t} />)}
      {workflowRun !== null ? <WorkflowRoster archived={archived ?? []} label={workflowRun} t={t} /> : null}
      {expanded && roster ? (
        <>
          <SpawnFleetRoster archived={archived ?? []} names={roster.names} t={t} />
          {roster.extra > 0 ? <Text color={t.color.muted} wrap="truncate-end">{`${DETAIL_INDENT}… +${roster.extra} more in the agents panel (F6)`}</Text> : null}
        </>
      ) : null}
      {nestedLines.length > 0 && detail.overflow > 0 ? (
        <Text color={t.ds.caption}>{`${DETAIL_INDENT}… +${detail.overflow} more line${detail.overflow === 1 ? '' : 's'}`}</Text>
      ) : null}
    </Box>
  )
})

interface DetailVisibility { subagents: boolean; thinking: boolean; tools: boolean }
const detailVisibility = (snapshot: string): DetailVisibility => {
  const [thinking, tools, subagents] = snapshot.split(':')
  return { subagents: subagents === 'true', thinking: thinking === 'true', tools: tools === 'true' }
}

const fallbackRowIds = new WeakMap<Msg, string>()
let fallbackRowIdSeq = 0
const thinkingRowId = (msg: Msg, msgKey?: string): string => {
  if (msgKey) return msgKey
  let id = fallbackRowIds.get(msg)
  if (!id) { id = `thinking:${++fallbackRowIdSeq}`; fallbackRowIds.set(msg, id) }
  return id
}

export function thinkingHeaderLabel({ active = false, durationSeconds }: { active?: boolean; durationSeconds?: number; expanded: boolean }): string {
  if (typeof durationSeconds === 'number' && Number.isFinite(durationSeconds)) {
    return `${GLYPH.thinking} Thought for ${fmtDuration(Math.max(0, durationSeconds))}`
  }
  return active ? `${GLYPH.thinking} Thinking…` : `${GLYPH.thinking} Thought`
}

const ThinkingBlock = memo(function ThinkingBlock({
  msg, rowId, shimmerTick, streaming = false, t
}: { cols?: number; msg: Msg; rowId: string; shimmerTick?: number; streaming?: boolean; t: Theme }) {
  const expanded = thinkingRowExpanded(useStore($thinkingVisibility), rowId)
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
            <><BrailleSpinner t={t} tick={effectiveTick} /><ShimmerText t={t} text="Thinking…" tick={effectiveTick} /></>
          ) : (
            <><Span color={t.ds.caption}>{label.slice(0, 2)}</Span><Span color={t.color.muted}>{label.slice(2)}</Span></>
          )}
          {tokenLabel ? <Span color={t.ds.caption}>{` · ${tokenLabel}`}</Span> : null}
          {snippet ? <Span color={t.ds.caption}>{` (${snippet})`}</Span> : null}
        </Text>
      </Box>
      {expanded ? thinking.split('\n').map((line, i) => (
        <Text color={t.color.muted} key={i} wrap="wrap">{DETAIL_INDENT}{line || ' '}</Text>
      )) : null}
    </Box>
  )
})

const ToolRun = memo(function ToolRun({
  archived, saved, cols, group, runId, t
}: { archived: readonly SubagentProgress[]; saved?: Msg; cols?: number; group: Extract<ToolRunGroup, { kind: 'run' }>; runId: string; t: Theme }) {
  const expanded = toolRunExpanded(useStore($toolRunVisibility), runId)
  const { duration, tally, total } = group.summary
  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box flexShrink={0} onClick={() => toggleToolRun(runId)}>
        <Text color={t.color.muted} wrap="truncate-end">
          <Span color={t.color.ok}>{`${TOOL_DOT} `}</Span>
          <Span color={t.color.toolName}>{`Used ${total} tools`}</Span>
          {expanded ? <Span color={t.ds.caption}>{' (expanded)'}</Span> : (
            <>{tally ? <Span color={t.ds.secondary}>{` (${tally})`}</Span> : null}{duration > 0 ? <Span color={t.ds.caption}>{` ${duration.toFixed(1)}s`}</Span> : null}</>
          )}
        </Text>
      </Box>
      {expanded ? group.lines.map((line, i) => (
        <ToolStep archived={archived} {...compactObj({ cols, saved })} key={i} line={line} msgKey={runId} t={t} />
      )) : null}
    </Box>
  )
})

const ToolTrail = memo(function ToolTrail({
  cols, leadGap, msg, msgKey, shimmerTick, t, thinkingActive = false, visibility
}: {
  cols?: number; leadGap?: boolean; msg: Msg; msgKey?: string; rail?: TurnRail
  shimmerTick?: number; subagentsVisible?: boolean; t: Theme; thinkingActive?: boolean; visibility: DetailVisibility
}) {
  const showThinking = Boolean(msg.thinking?.trim() && visibility.thinking)
  const tools = msg.tools ?? []
  const toolGroups = useMemo(() => (visibility.tools ? groupToolRun(tools) : []), [tools, visibility.tools])
  const rowId = thinkingRowId(msg, msgKey)

  return (
    <Box flexDirection="column" flexShrink={0} marginTop={leadGap ? 1 : 0}>
      {showThinking ? <ThinkingBlock {...compactObj({ cols, shimmerTick })} msg={msg} rowId={rowId} streaming={thinkingActive} t={t} /> : null}
      {toolGroups.length > 0 ? (
        <Box flexDirection="column" flexShrink={0}>
          {toolGroups.map((group, i) =>
            group.kind === 'row'
              ? <ToolStep {...compactObj({ archived: msg.subagents, cols, msgKey, shimmerTick })} key={i} line={group.line} saved={msg} t={t} />
              : <ToolRun archived={msg.subagents ?? []} {...compactObj({ cols })} group={group} key={i} runId={`${rowId}:run${i}`} saved={msg} t={t} />
          )}
        </Box>
      ) : null}
    </Box>
  )
})

const withLedger = (body: ReactNode, rail: TurnRail | undefined, tools: number, seconds: number, t: Theme, cols?: number) =>
  rail !== 'end' ? body : (
    <Box flexDirection="column" flexShrink={0}>{body}<TurnLedger {...compactObj({ cols })} seconds={seconds} t={t} tools={tools} /></Box>
  )

function MessageLineView({
  cols, leadGap, msg, msgKey, rail, shimmerTick, t, thinkingActive = false, turnSeconds = 0, turnTools = 0
}: {
  cols?: number; leadGap?: boolean; msg: Msg; msgKey?: string; rail?: TurnRail
  shimmerTick?: number; t: Theme; thinkingActive?: boolean; turnSeconds?: number; turnTools?: number
}) {
  const visibility = detailVisibility(useStore($uiDetailVisibility))
  const hasVisibleDetails = messageHasVisibleDetails(msg, visibility)

  if (msg.kind === 'outcome') return <TurnLedger {...compactObj({ checksFailing: msg.checksFailing, cols, outcome: msg.outcome })} seconds={turnSeconds} tools={turnTools} t={t} />
  if (isCompactionDividerMessage(msg)) return <CompactionDivider {...compactObj({ cols })} msg={msg} t={t} />
  if (msg.kind === 'intro') return null
  if (msg.kind === 'panel' && msg.panelData) return <PanelMessage {...compactObj({ cols })} panel={msg.panelData} t={t} />

  const renderTrail = (withLayout: boolean) => (
    <ToolTrail {...compactObj(withLayout ? { cols, leadGap, msgKey, rail, shimmerTick } : { msgKey, shimmerTick })} msg={msg} t={t} thinkingActive={thinkingActive} visibility={visibility} />
  )

  if (msg.kind === 'trail') {
    if (!trailHasRenderableContent(msg) || !hasVisibleDetails) return null
    return withLedger(renderTrail(true), rail, turnTools, turnSeconds, t, cols)
  }
  if (msg.role === 'user') return <UserMessage msg={msg} t={t} />
  if (msg.role === 'assistant') {
    return withLedger(
      hasVisibleDetails ? (
        <Box flexDirection="column" flexShrink={0}>{renderTrail(true)}{msg.text ? <AssistantMessage msg={msg} {...compactObj({ rail })} t={t} /> : null}</Box>
      ) : <AssistantMessage {...compactObj({ leadGap, rail })} msg={msg} t={t} />,
      rail, turnTools, turnSeconds, t, cols
    )
  }
  if (msg.role === 'tool') return <ToolResultMessage msg={msg} t={t} />
  return hasVisibleDetails
    ? <Box flexDirection="column" flexShrink={0}>{renderTrail(false)}{msg.text ? <SystemMessage msg={msg} t={t} /> : null}</Box>
    : <SystemMessage msg={msg} t={t} />
}

export const MessageLine = memo(MessageLineView)
