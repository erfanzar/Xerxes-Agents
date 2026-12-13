// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useStore } from '@nanostores/react'
import type { KeyEvent, ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { type MutableRefObject, memo, useEffect, useMemo, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $panelWidthDelta, adjustPanelWidth, PANEL_WIDTH_STEP, toggleAgentRail } from '../app/panelSizeStore.js'
import type { SpawnSnapshot } from '../app/spawnHistoryStore.js'
import { useTurnSelector } from '../app/turnStore.js'
import { densityFor, GLYPH, type NocturneDensity, stateSkin, type StateSkin } from '../domain/nocturne.js'
import type { SubagentInterruptResponse } from '../gatewayTypes.js'
import { AGENT_GROUP_LABEL, AGENT_GROUP_STATE, agentGroup, agentHeading, orderAgentRecords, type AgentGroup } from '../lib/agentGroups.js'
import { retrySubagent, subagentFailed, subagentRetryable } from '../lib/agentRetry.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { fmtDuration, fmtTokens, subagentElapsedSeconds } from '../lib/subagentElapsed.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import type { Theme } from '../theme.js'
import type { SubagentProgress } from '../types.js'
import { TopIdentityBar } from './appChrome.js'
import { DialogEmpty } from './dialogChrome.js'
import { consumeKey, isPanelResizeKey, KeyboardHintFooter, useOverlayChrome, type KeyboardHintItem } from './diffPanel.js'
import { ImmortalCrestSprite, ImmortalRosterStrip, memberAccentColor, SectionRuleHeader, type ImmortalRosterItem, type ImmortalSpriteState } from './immortalSprites.js'
import { cleanToolDisplayArgs, displayToolName } from './messageLine.js'
import { LeaderRow } from './nocturne.js'
import { StyledMarkdownDoc, truncateEnd } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner } from './shimmerText.js'

export { AGENT_SIDEBAR_BREAKPOINT, shouldShowAgentSidebar } from '../domain/agentPanelLayout.js'
export const AGENT_TITLE_MAX_LENGTH = 24

const TERMINAL_STATUSES = new Set<SubagentProgress['status']>(['completed', 'error', 'failed', 'interrupted', 'timeout'])
const FILE_SEARCH_TOOLS = new Set(['Read', 'Edit', 'Write', 'Grep', 'Glob', 'List'])
const RAW_TOOL_NAME_MAP: Record<string, string> = {
  agent: 'Agent', applypatch: 'Apply Patch', artifact: 'Artifact', askuserquestion: 'Ask User',
  bash: 'Bash', execcommand: 'Bash', runcommand: 'Bash', checkcommand: 'Check Command',
  creategoal: 'Create Goal', editfile: 'Edit', fileedit: 'Edit', getgoal: 'Goal',
  glob: 'Glob', grep: 'Grep', listdir: 'List', listdirectory: 'List', readfile: 'Read',
  skill: 'Skill', spawnagents: 'Spawn Agents', taskoutput: 'Task Output', todowrite: 'Todo',
  toolsearch: 'Tool Search', updategoal: 'Update Goal', webfetch: 'Web Fetch', websearch: 'Web Search', writefile: 'Write'
}

export interface AgentPanelRecord {
  archived: boolean; childCount: number; creatorTitle: string; item: SubagentProgress; snapshotLabel?: string; title: string
}
interface AgentPanelProps {
  history: readonly SpawnSnapshot[]; liveAgents: readonly SubagentProgress[]; retryEnabled?: boolean
  retryNotes?: ReadonlyMap<string, string>; selectedId?: null | string; t: Theme; variant: 'overlay' | 'sidebar'; compactHeader?: boolean
}
interface AgentPanelOverlayProps extends Omit<AgentPanelProps, 'variant'> { initialInspectId?: null | string; onClose: () => void }

const compactLine = (value: string, max: number) => {
  const line = value.replace(/\s+/g, ' ').trim()
  return line.length > max ? `${line.slice(0, Math.max(1, max - 1)).trimEnd()}…` : line
}
const titleCase = (value: string) => value.replace(/\b[a-z]/g, ch => ch.toUpperCase())
const basename = (path: string) => path.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) || path
const isAgentsToggleKey = (e: KeyEvent) => e.name === 'f6' || e.name === 'f18'
export const agentCardRenderableId = (agentId: string): string => `agent-card:${agentId}`

export function shortAgentTitle(agent: SubagentProgress, max = AGENT_TITLE_MAX_LENGTH): string {
  const explicit = agent.title?.trim() || agent.name?.trim()
  const fallback = agent.goal?.trim() || agent.agentType?.trim() || agent.model?.trim() || 'Agent task'
  const base = (explicit || fallback).split('#', 1)[0] ?? fallback
  return compactLine(titleCase(base.replace(/^\/?root\//i, '').replace(/[-_]+/g, ' ').trim()) || 'Agent task', Math.max(8, max))
}

export function collectAgentPanelRecords(
  liveAgents: readonly SubagentProgress[],
  history: readonly Pick<SpawnSnapshot, 'label' | 'subagents'>[]
): AgentPanelRecord[] {
  const titles = new Map<string, string>()
  for (const a of [...liveAgents, ...history.flatMap(s => s.subagents)]) if (!titles.has(a.id)) titles.set(a.id, shortAgentTitle(a))
  const seen = new Set<string>()
  const rows: Array<{ archived: boolean; item: SubagentProgress; snapshotLabel?: string }> = []
  for (const item of liveAgents) if (!seen.has(item.id)) { rows.push({ archived: false, item }); seen.add(item.id) }
  for (const snap of history) for (const item of snap.subagents) if (!seen.has(item.id)) { rows.push({ archived: true, item, snapshotLabel: snap.label }); seen.add(item.id) }
  const childCounts = new Map<string, number>()
  for (const { item } of rows) if (item.parentId) childCounts.set(item.parentId, (childCounts.get(item.parentId) ?? 0) + 1)
  return orderAgentRecords(rows).map(row => ({
    ...row,
    childCount: childCounts.get(row.item.id) ?? 0,
    creatorTitle: (row.item.creatorId && titles.get(row.item.creatorId)) || (row.item.parentId && titles.get(row.item.parentId)) || 'Xerxes',
    title: shortAgentTitle(row.item)
  }))
}

export function formatAgentToolName(rawName: string): string {
  const trimmed = rawName.trim()
  if (!trimmed) return 'Tool'
  const canonical = trimmed.toLowerCase().replace(/[^a-z0-9]/g, '')
  const direct = RAW_TOOL_NAME_MAP[canonical] ?? RAW_TOOL_NAME_MAP[canonical.replace(/tool$/, '')]
  if (direct) return direct
  return displayToolName(trimmed.replace(/_/g, ' ').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/\s+/g, ' ').trim())
}

const extractKvValue = (preview: string, key: string) =>
  new RegExp(`(?:^|,\\s*|·\\s*)${key}=([^,·]+?)(?=,\\s*[a-zA-Z_][a-zA-Z0-9_]*=|\\s*·\\s*[a-zA-Z_]|$)`).exec(preview)?.[1]?.trim() || null

function compactShortPath(rawPath: string): string {
  const cleaned = rawPath.trim().replace(/^["'`]|["'`]$/g, '').replaceAll('\\', '/')
  if (!cleaned) return ''
  const parts = cleaned.split('/').filter(Boolean)
  return parts.length <= 2 ? cleaned : parts.at(-1) || cleaned
}

export function formatAgentToolCall(rawName: string, rawPreview?: string): { label: string; target: string } {
  const label = formatAgentToolName(rawName), preview = (rawPreview ?? '').replace(/\s+/g, ' ').trim()
  if (!preview) return { label, target: '' }
  if (/^[{[]/.test(preview)) return { label, target: compactLine(cleanToolDisplayArgs(label, summarizeToolStartDisplay(rawName, preview, preview).context), 72) }
  if (label === 'Apply Patch') {
    const patchFile = /\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*([^\s,]+)/i.exec(preview)?.[1] ?? /\+\+\+\s+(?:b\/)?([^\s,]+)/.exec(preview)?.[1] ?? /\b[MAD]\s+([^\s,;]+)/.exec(preview)?.[1]
    if (patchFile) return { label, target: compactShortPath(patchFile.replace(/\.$/, '')) }
  }
  if (label === 'Check Command' && /\b(?:proc_id|wait_ms|max_output_chars)=/.test(preview)) {
    const waitMs = Number(/\bwait_ms=(\d+)\b/.exec(preview)?.[1] ?? 0)
    return { label, target: waitMs >= 1000 ? `waiting ${Math.round(waitMs / 1000)}s` : waitMs > 0 ? `waiting ${Math.round(waitMs)}ms` : 'checking shell' }
  }
  if (label === 'Bash' && /\b(?:cmd|command)=/.test(preview)) {
    const combined = [extractKvValue(preview, 'cmd') ?? extractKvValue(preview, 'command') ?? '', extractKvValue(preview, 'args') ?? extractKvValue(preview, 'arguments') ?? ''].filter(Boolean).join(' ').trim()
    if (combined) return { label, target: compactLine(combined, 72) }
  }
  const filePath = extractKvValue(preview, 'file_path') ?? extractKvValue(preview, 'path')
  if (filePath && FILE_SEARCH_TOOLS.has(label)) return { label, target: compactShortPath(filePath) }
  return { label, target: compactLine(cleanToolDisplayArgs(label, preview), 72) }
}

export function sanitizeAgentSummary(raw: string, max = 140): string {
  const trimmed = raw.trim()
  if (!trimmed) return ''
  const toolActivity = /^(?:[✓✗●○!]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+[—–-]\s+(.+)$/s.exec(trimmed)
  if (toolActivity) {
    const rawTool = toolActivity[1]!, rest = toolActivity[2]!.trim(), canonical = rawTool.toLowerCase().replace(/[^a-z0-9]/g, '')
    if (canonical in RAW_TOOL_NAME_MAP || canonical.replace(/tool$/, '') in RAW_TOOL_NAME_MAP || /tool$|_command$|_file$|_patch$/i.test(rawTool)) {
      const f = formatAgentToolCall(rawTool, rest)
      return compactLine(f.target ? `${f.label} ${f.target}` : f.label, max)
    }
  }
  const withoutTables = trimmed.replace(/\r\n/g, '\n').split('\n')
    .filter(l => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(l))
    .map(l => l.replace(/^\s*#{1,6}\s+/, '').trim()).filter(Boolean).join(' ')
  const pipeIdx = withoutTables.indexOf('|')
  const cleaned = pipeIdx > 20 ? `${withoutTables.slice(0, pipeIdx).replace(/[:\s]+$/, '').trim()}.` : withoutTables.replace(/\|(?:\s*-{2,}\s*\|)+/g, ' ').replace(/\s*\|\s*/g, ' · ')
  return compactLine(cleaned.replace(/`([^`]+)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1').replace(/__([^_]+)__/g, '$1').replace(/\s+/g, ' ').trim(), max)
}

function activitySummary(item: SubagentProgress): string {
  if (TERMINAL_STATUSES.has(item.status) && item.summary?.trim()) return item.summary.trim()
  return item.notes.at(-1)?.trim() || item.tools.at(-1)?.trim() || item.thinking.at(-1)?.trim() || item.summary?.trim()
    || (item.status === 'queued' ? 'Waiting to start' : item.status === 'running' ? 'Working' : 'No summary reported')
}
const agentToolCount = (item: SubagentProgress) => Math.max(item.toolCount, item.toolCalls?.length ?? 0, item.tools.length, item.outputTail?.length ?? 0)
const fmtMillis = (ms: number) => (ms < 1_000 ? `${Math.max(0, Math.round(ms))}ms` : ms < 60_000 ? `${(ms / 1_000).toFixed(1)}s` : fmtDuration(ms / 1_000))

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

function agentCardVoice(item: SubagentProgress, t: Theme): { color: string; dotColor: string; group: AgentGroup; skin: StateSkin } {
  const group = agentGroup(item.status), skin = stateSkin(AGENT_GROUP_STATE[group], t.ds)
  const dotColor = group === 'review' ? t.color.ok : group === 'failed' ? t.color.error : group === 'input' ? t.color.warn : skin.dot
  return { color: skin.dot, dotColor, group, skin }
}

function cardBudget(item: SubagentProgress, now: number, withTokens = true): string {
  const tokens = (item.inputTokens ?? 0) + (item.outputTokens ?? 0), elapsed = subagentElapsedSeconds(item, now)
  const parts = [elapsed != null ? fmtDuration(elapsed) : item.status]
  if (withTokens && tokens > 0) parts.push(`${fmtTokens(tokens)} tok`)
  return parts.join(' · ')
}

function cardSecondLine(item: SubagentProgress): { color: keyof Theme['color'] | undefined; text: string } | null {
  const group = agentGroup(item.status)
  if (group === 'working') { const text = sanitizeAgentSummary(activitySummary(item), 140); return text ? { color: undefined, text } : null }
  if (group === 'review') { const text = item.summary?.trim() ? sanitizeAgentSummary(item.summary, 140) : ''; return text ? { color: undefined, text } : null }
  const note = sanitizeAgentSummary(item.notes.at(-1)?.trim() || item.summary?.trim() || '', 140)
  return note ? { color: undefined, text: note } : { color: 'muted', text: `waiting · ${item.status}` }
}

const AgentCard = memo(function AgentCard({ collapseCards, density, listWidth = 80, now, onOpen, record, retryNote, selected, t }: {
  collapseCards: boolean; density: NocturneDensity; listWidth?: number; now: number
  onOpen?: (agentId: string) => void; record: AgentPanelRecord; retryNote?: string; selected?: boolean; t: Theme
}) {
  const { item } = record, voice = agentCardVoice(item, t), role = item.agentType?.trim() || ''
  const depth = Math.min(4, Math.max(0, item.depth)), second = cardSecondLine(item)
  const budgetText = cardBudget(item, now, density.cardBudget), working = voice.group === 'working'
  const titleBudget = Math.max(12, listWidth - budgetText.length - (role ? role.length + 2 : 0) - 8)
  const secondBudget = Math.max(14, listWidth - 6)
  const collapsed = (voice.group === 'failed' || (collapseCards && voice.group !== 'input')) && !selected
  const clickProp = onOpen ? { onClick: () => onOpen(item.id) } : {}
  const dot = working ? <BrailleSpinner t={t} /> : <Span color={voice.dotColor}>{`${GLYPH.state} `}</Span>

  if (collapsed) {
    return (
      <Box backgroundColor={selected ? t.ds.selected : undefined} flexDirection="row" flexShrink={0} id={agentCardRenderableId(item.id)} marginLeft={depth} {...clickProp} paddingX={1} width="100%">
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{selected ? '> ' : '  '}</Span>{dot}
            <Span bold={Boolean(selected)} color={selected ? t.color.accent : t.ds.secondary}>{truncateEnd(record.title, titleBudget)}</Span>
            {density.goals && second ? <Span color={t.ds.meta}>{`  ${truncateEnd(second.text, Math.max(12, secondBudget - record.title.length - 4))}`}</Span> : null}
          </Text>
        </Box>
        <Box flexShrink={0}><Text color={t.ds.numeric}>{` ${budgetText}`}</Text></Box>
      </Box>
    )
  }
  return (
    <Box backgroundColor={selected ? t.ds.selected : undefined} flexDirection="column" flexShrink={0} id={agentCardRenderableId(item.id)} marginBottom={1} marginLeft={depth} {...clickProp} paddingX={1} width="100%">
      <Box flexDirection="row" flexShrink={0} width="100%">
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span bold={Boolean(selected)} color={selected ? t.color.accent : t.ds.meta}>{selected ? '> ' : '  '}</Span>{dot}
            <Span bold color={selected ? t.color.accent : t.ds.title}>{truncateEnd(record.title, titleBudget)}</Span>
            {role && density.goals ? <Span color={t.ds.meta}>{`  ${role}`}</Span> : null}
          </Text>
        </Box>
        <Box flexShrink={0}><Text color={t.ds.numeric}>{` ${budgetText}`}</Text></Box>
      </Box>
      {second ? <Box flexShrink={0} paddingLeft={4} width="100%"><Text color={second.color ? t.color[second.color] : t.ds.secondary} wrap="truncate-end">{truncateEnd(second.text, secondBudget)}</Text></Box> : null}
      {retryNote ? <Box flexShrink={0} paddingLeft={4} width="100%"><Text color={retryNote.startsWith('↻') ? t.color.accent : t.color.error} wrap="truncate-end">{truncateEnd(compactLine(retryNote, 140), secondBudget)}</Text></Box> : null}
    </Box>
  )
}, (a, b) => a.t === b.t && a.collapseCards === b.collapseCards && a.density === b.density && a.listWidth === b.listWidth && a.now === b.now && a.onOpen === b.onOpen && a.retryNote === b.retryNote && a.selected === b.selected && a.record.item === b.record.item && a.record.archived === b.record.archived && a.record.childCount === b.record.childCount && a.record.creatorTitle === b.record.creatorTitle && a.record.snapshotLabel === b.record.snapshotLabel && a.record.title === b.record.title)

function AgentDetailView({ now, paneWidth, record, retryNote, scrollRef, t }: {
  now: number; paneWidth?: number; record: AgentPanelRecord; retryNote?: string; scrollRef?: MutableRefObject<ScrollBoxRenderable | null>; t: Theme
}) {
  const { item } = record, voice = agentCardVoice(item, t), elapsed = subagentElapsedSeconds(item, now)
  const tokens = (item.inputTokens ?? 0) + (item.outputTokens ?? 0), calls = item.toolCalls ?? [], ordered = [...calls].reverse()
  const read = item.filesRead ?? [], written = item.filesWritten ?? [], thinking = item.thinking.at(-1)?.trim()
  const notes = item.notes.slice(-3).filter(n => n.trim()), { width } = useTerminalDimensions()
  const rowWidth = Math.max(24, paneWidth ?? width), roleLabel = item.agentType?.trim() || 'agent'
  const primaryMeta = [item.model?.trim() || '', `${agentToolCount(item)} tools`, tokens > 0 ? `${fmtTokens(tokens)} tok` : ''].filter(Boolean)
  const profileMeta = [item.providerProfile ? `profile ${item.providerProfile}` : '', item.reasoningEffort ? `effort ${item.reasoningEffort}` : ''].filter(Boolean)
  const combinedMeta = [item.model?.trim() || '', ...profileMeta, `${agentToolCount(item)} tools`, tokens > 0 ? `${fmtTokens(tokens)} tok` : ''].filter(Boolean)
  const splitMeta = profileMeta.length > 0 && roleLabel.length + (combinedMeta.length ? 3 + combinedMeta.join(' · ').length : 0) > rowWidth
  const section = (label: string, meta?: string) => <Box flexShrink={0} marginTop={1}><SectionRuleHeader label={label} {...(meta !== undefined ? { meta } : {})} t={t} width={rowWidth} /></Box>

  return (
    <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0}>
      <Box flexDirection="column" flexShrink={0} marginBottom={1}>
        <Box flexDirection="row" flexShrink={0}>
          <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">{voice.group === 'working' ? <BrailleSpinner t={t} /> : <Span color={voice.dotColor}>{`${GLYPH.state} `}</Span>}<Span bold color={t.ds.title}>{record.title}</Span></Text>
          </Box>
          <Box flexShrink={0}><Text color={t.ds.numeric}>{elapsed == null ? item.status : ` ${fmtDuration(elapsed)}`}</Text></Box>
        </Box>
        {splitMeta ? <>
          <Text wrap="wrap"><Span color={t.color.accent}>{roleLabel}</Span>{primaryMeta.length ? <Span color={t.ds.meta}>{` · ${primaryMeta.join(' · ')}`}</Span> : null}</Text>
          <Text color={t.ds.meta} wrap="wrap">{profileMeta.join(' · ')}</Text>
        </> : <Text wrap="wrap"><Span color={t.color.accent}>{roleLabel}</Span>{combinedMeta.length ? <Span color={t.ds.meta}>{` · ${combinedMeta.join(' · ')}`}</Span> : null}</Text>}
        {item.goal?.trim() ? <Text color={t.ds.secondary} wrap="truncate-end">{truncateEnd(compactLine(item.goal.trim(), 200), rowWidth)}</Text> : null}
      </Box>
      <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column" flexShrink={0}>
          {TERMINAL_STATUSES.has(item.status) && item.summary?.trim() ? <>
            <SectionRuleHeader label="RESULT" t={t} width={rowWidth} />
            <StyledMarkdownDoc content={item.summary.trim()} marginTop={0} t={t} />
          </> : <>
            <SectionRuleHeader label="LIVE" t={t} width={rowWidth} />
            <Text color={t.color.text} wrap="wrap">{sanitizeAgentSummary(activitySummary(item), 400)}</Text>
            {thinking ? <Text color={t.ds.meta} wrap="wrap">{`  ${compactLine(thinking, 300)}`}</Text> : null}
          </>}
          {section('TOOL CALLS', String(calls.length || agentToolCount(item)))}
          {ordered.length ? ordered.map(call => {
            const done = call.endedAt !== undefined, formatted = formatAgentToolCall(call.name, call.preview)
            return <LeaderRow key={call.id} glyph={GLYPH.tool} glyphColor={call.ok === false ? t.ds.failed : done ? t.ds.done : t.ds.working} label={formatted.label} quiet={!done} right={done ? fmtMillis(call.endedAt! - call.startedAt) : 'running…'} rightColor={done ? t.ds.numeric : t.color.accent} t={t} {...(formatted.target ? { target: formatted.target } : {})} width={rowWidth} />
          }) : <Text color={t.ds.meta} wrap="wrap">{agentToolCount(item) ? 'this agent ran before the inspector was recording call timings' : 'no tool calls yet'}</Text>}
          {notes.length ? <>{section('ACTIVITY')}{notes.map((n, i) => <Text color={t.ds.secondary} key={i} wrap="truncate-end">{sanitizeAgentSummary(n, 200)}</Text>)}</> : null}
          {section('FILES TOUCHED')}
          {written.length || read.length ? <>
            {[...written.map(p => `+${basename(p)}`), ...read.map(basename)].slice(0, 8).map((e, i) => <Text color={t.color.label} key={i} wrap="truncate-end">{e}</Text>)}
            {written.length + read.length > 8 ? <Text color={t.ds.meta} wrap="truncate-end">{`+${written.length + read.length - 8} more`}</Text> : null}
          </> : <Text color={t.ds.meta} wrap="wrap">none touched</Text>}
          {section('COST')}
          <Text color={t.ds.secondary} wrap="wrap">{tokenDetail(item)}{` · parent: ${record.creatorTitle}`}</Text>
          {section('POLICY')}
          <Text color={t.ds.secondary} wrap="wrap">rules · {item.rules?.length ? item.rules.join(', ') : 'inherited defaults'}</Text>
          <Text color={t.ds.secondary} wrap="wrap">access · {item.toolsets?.length ? item.toolsets.join(', ') : 'runtime policy'}</Text>
          {retryNote ? <Box flexShrink={0} marginTop={1}><Text color={retryNote.startsWith('↻') ? t.color.accent : t.color.error} wrap="wrap">{compactLine(retryNote, 300)}</Text></Box> : null}
        </Box>
      </scrollbox>
    </Box>
  )
}

const rosterState = (s: SubagentProgress['status']): ImmortalSpriteState => {
  const g = agentGroup(s)
  return g === 'working' ? 'working' : g === 'input' ? 'waiting' : g === 'failed' ? 'failed' : 'done'
}

function TodoPanel({ t }: { t: Theme }) {
  const compact = useTerminalDimensions().height < 32, todos = useTurnSelector(s => s.todos)
  if (!todos.length) return null
  const done = todos.filter(item => item.status === 'completed').length
  return (
    <Box flexDirection="column" flexShrink={0} paddingY={compact ? 0 : 1} onClick={() => patchOverlayState({ goal: true })}>
      <Text bold color={t.ds.title}>{done}/{todos.length} todos</Text>
      {!compact ? <Text color={t.ds.secondary}>F10 open task plan →</Text> : null}
    </Box>
  )
}

export function AgentPanel({ onInspect, ...props }: Omit<AgentPanelProps, 'variant'> & { onInspect?: (agentId: string) => void }) {
  const records = useMemo(() => collectAgentPanelRecords(props.liveAgents, props.history), [props.history, props.liveAgents])
  const [showCompleted, setShowCompleted] = useState(false)
  const completed = records.filter(r => agentGroup(r.item.status) === 'review')
  const visible = records.filter(r => showCompleted || agentGroup(r.item.status) !== 'review')
  if (!records.length) return null
  return (
    <Box flexDirection="column" height="100%" minHeight={0} paddingLeft={2} borderSides={['left']} borderColor={props.t.ds.hairline}>
      <Box flexShrink={0} marginBottom={1} justifyContent="space-between">
        <Text color={props.t.ds.caption}>AGENTS · {records.filter(r => agentGroup(r.item.status) === 'working').length} working</Text>
        <Box onClick={toggleAgentRail}><Text color={props.t.ds.meta}>hide</Text></Box>
      </Box>
      <scrollbox style={{ flexGrow: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column">
          {visible.map(record => {
            const { item } = record, voice = agentCardVoice(item, props.t)
            return (
              <Box key={item.id} flexDirection="column" paddingY={1} paddingRight={1} borderSides={['bottom']} borderColor={props.t.ds.hairline} onClick={() => onInspect?.(item.id)}>
                <Text color={props.t.ds.title} wrap="wrap"><Span color={voice.color}>{`${GLYPH.state} `}</Span>{record.title}</Text>
                <Text color={voice.group === 'failed' ? props.t.color.error : voice.group === 'input' ? props.t.color.warn : props.t.ds.meta} wrap="truncate-end">
                  {TERMINAL_STATUSES.has(item.status) && item.summary?.trim() ? sanitizeAgentSummary(item.summary, 100) : item.status === 'queued' ? 'Queued · waiting to start' : item.status}
                </Text>
                <Text color={props.t.ds.meta} wrap="truncate-end">{`${item.toolCount} tools · ${cardBudget(item, Date.now())}`}</Text>
              </Box>
            )
          })}
          {completed.length ? <Box onClick={() => setShowCompleted(v => !v)}><Text color={props.t.ds.meta}>{`${showCompleted ? '▾' : '▸'} Completed · ${completed.length}`}</Text></Box> : null}
        </Box>
      </scrollbox>
      <Text color={props.t.ds.caption} wrap="wrap">F6 inspect · Ctrl+F6 hide</Text>
      <TodoPanel t={props.t} />
    </Box>
  )
}

export function AgentPanelHotkey({ disabled, open, onToggle, onToggleRail, resizeEnabled = false }: {
  disabled: boolean; open: boolean; onToggle: (open: boolean) => void; onToggleRail?: () => void; resizeEnabled?: boolean
}) {
  useKeyboard(e => {
    if (!disabled && resizeEnabled && isPanelResizeKey(e)) { adjustPanelWidth(e.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP); consumeKey(e); return }
    if (disabled || !isAgentsToggleKey(e)) return
    if (e.ctrl && onToggleRail && !open) onToggleRail(); else onToggle(!open)
    consumeKey(e)
  })
  return null
}

export function AgentPanelOverlay({ history, initialInspectId, liveAgents, onClose, t }: AgentPanelOverlayProps) {
  const widthDelta = useStore($panelWidthDelta), gateway = useOptionalGateway()
  const scrollRef = useRef<ScrollBoxRenderable | null>(null), detailScrollRef = useRef<ScrollBoxRenderable | null>(null)
  const pendingRetries = useRef(new Set<string>()), pendingCancels = useRef(new Set<string>())
  const { canvasBg, cwdLabel, fullHeight, innerWidth, showIdentityBar, terminalHeight } = useOverlayChrome(t, undefined, 4)
  const records = useMemo(() => collectAgentPanelRecords(liveAgents, history), [history, liveAgents])
  const panelHeight = Math.max(4, fullHeight - (showIdentityBar ? 1 : 0)), page = Math.max(4, panelHeight - 8)
  const panelWidth = Math.max(24, innerWidth), shortFrame = panelHeight <= 16, compactHeader = innerWidth < 56
  const [selectedId, setSelectedId] = useState<null | string>(null), [openId, setOpenId] = useState<null | string>(initialInspectId ?? null)
  const [retryNotes, setRetryNotes] = useState<ReadonlyMap<string, string>>(new Map())
  const [now, setNow] = useState(() => Date.now()), [spriteFrame, setSpriteFrame] = useState(0)

  const activeCount = records.filter(r => r.item.status === 'running' || r.item.status === 'queued').length
  const hasRunningClock = activeCount > 0
  useEffect(() => {
    if (!hasRunningClock) return
    const clock = setInterval(() => setNow(Date.now()), 1_000), anim = setInterval(() => setSpriteFrame(f => (f + 1) % 2), 450)
    clock.unref?.(); anim.unref?.()
    return () => { clearInterval(clock); clearInterval(anim) }
  }, [hasRunningClock])

  const selectedRecord = useMemo(() => {
    if (!records.length) return undefined
    return (selectedId ? records.find(r => r.item.id === selectedId) : undefined) ?? records.find(r => subagentFailed(r.item.status)) ?? records[0]
  }, [records, selectedId])
  const selectedCardId = selectedRecord?.item.id, openRecord = openId ? records.find(r => r.item.id === openId) : undefined

  useEffect(() => {
    if (!selectedCardId || openId) return
    const target = agentCardRenderableId(selectedCardId)
    scrollRef.current?.scrollChildIntoView(target)
    const settle = setTimeout(() => scrollRef.current?.scrollChildIntoView(target), 0)
    return () => clearTimeout(settle)
  }, [openId, records.length, selectedCardId])

  const setNote = (id: string, note: string) => setRetryNotes(prev => { const next = new Map(prev); next.set(id, note); return next })
  const moveSelection = (delta: number) => {
    if (!records.length) return
    const cur = selectedRecord ? records.indexOf(selectedRecord) : 0
    const next = records[Math.min(records.length - 1, Math.max(0, cur + delta))]
    if (next) setSelectedId(next.item.id)
  }

  const runAction = (mode: 'retry' | 'cancel') => {
    const record = openRecord ?? selectedRecord
    if (!record) return
    const { item } = record, task = item.name?.trim() || item.id, isRetry = mode === 'retry'
    if (!gateway) { setNote(item.id, `${mode} unavailable: not connected to the daemon`); return }
    const retryable = subagentRetryable(item.status)
    if (isRetry && !retryable) { setNote(item.id, `cannot retry: agent is still ${item.status} — wait or stop it first`); return }
    if (!isRetry && retryable) { setNote(item.id, `cannot cancel: agent already ${item.status} — nothing to stop`); return }
    const pending = isRetry ? pendingRetries.current : pendingCancels.current
    if (pending.has(item.id)) return
    pending.add(item.id)
    setNote(item.id, isRetry ? '↻ retry requested — resuming agent with its prior conversation…' : 'cancel requested…')
    const req = isRetry
      ? retrySubagent(gateway.rpc, task).then(res => setNote(item.id, res.ok === false ? `retry failed: ${res.error?.trim() || 'the daemon rejected the retry'}` : `↻ retry accepted — same agent resumed (${res.agent?.status?.trim() || 'running'}); watch for live progress`))
      : gateway.rpc<SubagentInterruptResponse>('subagent.interrupt', { task }).then(res => setNote(item.id, res?.found === false ? 'cancel failed: the daemon no longer tracks that agent' : '✕ cancel accepted — the daemon was asked to stop the agent'))
    void req.catch((e: unknown) => setNote(item.id, `${isRetry ? 'retry failed' : 'cancel unavailable'}: ${e instanceof Error && e.message ? e.message : 'request failed'}`))
      .finally(() => { pending.delete(item.id) })
  }

  useKeyboard(e => {
    const scroller = openId ? detailScrollRef.current : scrollRef.current
    if (isPanelResizeKey(e)) { if (!records.length) return; adjustPanelWidth(e.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP) }
    else if (e.name === 'escape' || isAgentsToggleKey(e) || e.sequence === 'q') { if (openId) setOpenId(null); else onClose() }
    else if (isAcceptKey(e) || (e.name === 'right' && !openId)) { if (!openId && selectedRecord) setOpenId(selectedRecord.item.id) }
    else if (e.name === 'left') { if (openId) setOpenId(null); else moveSelection(-1) }
    else if (e.name === 'right') moveSelection(1)
    else if (e.sequence === 'r') runAction('retry')
    else if (e.sequence === 'c') { if (openId) runAction('cancel'); else return }
    else if (e.name === 'up' || e.name === 'down') { const d = e.name === 'up' ? -1 : 1; if (openId) scroller?.scrollBy(d); else moveSelection(d) }
    else if (isPageUpKey(e) || isPageDownKey(e)) scroller?.scrollBy(isPageUpKey(e) ? -page : page)
    else if (e.name === 'home' || e.name === 'end') scroller?.scrollTo(e.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else return
    consumeKey(e)
  })

  const density = useMemo(() => densityFor(panelWidth), [panelWidth])
  const twoPane = panelWidth >= 108 && widthDelta > -24
  const inspectorWidth = twoPane ? Math.max(34, Math.min(Math.floor(panelWidth * 0.58), Math.floor(panelWidth * 0.42) + widthDelta)) : 0
  const listWidth = twoPane ? Math.max(24, panelWidth - inspectorWidth - 2) : panelWidth
  const inspectRecord = openRecord ?? selectedRecord ?? records[0], retryEnabled = Boolean(gateway), hairlines = !shortFrame
  const showCrest = records.length > 0 && terminalHeight >= 26 && !shortFrame && !compactHeader
  const showRoster = records.length > 0 && terminalHeight >= 24 && !shortFrame && !compactHeader && !openRecord
  const groupCounts = useMemo(() => {
    const m = new Map<AgentGroup, number>()
    for (const r of records) { const g = agentGroup(r.item.status); m.set(g, (m.get(g) ?? 0) + 1) }
    return m
  }, [records])
  const allRosterItems = useMemo<ImmortalRosterItem[]>(() => (showRoster ? records.map(r => {
    const elapsed = subagentElapsedSeconds(r.item, now), tools = agentToolCount(r.item), toolText = `${tools} tool${tools === 1 ? '' : 's'}`
    return { color: memberAccentColor(r.title, t), id: r.item.id, name: r.title, state: rosterState(r.item.status), subtitle: elapsed != null ? `${fmtDuration(elapsed)} · ${toolText}` : toolText }
  }) : []), [now, records, showRoster, t])
  const rosterCap = Math.max(1, Math.floor((panelWidth + 2) / 30)) * (panelHeight >= 40 ? 2 : 1)
  const visibleRoster = useMemo(() => {
    if (allRosterItems.length <= rosterCap) return allRosterItems
    const sliced = allRosterItems.slice(0, rosterCap)
    if (selectedCardId && !sliced.some(i => i.id === selectedCardId)) {
      const sel = allRosterItems.find(i => i.id === selectedCardId)
      if (sel) return [...sliced.slice(0, Math.max(0, rosterCap - 1)), sel]
    }
    return sliced
  }, [allRosterItems, rosterCap, selectedCardId])
  const hiddenRoster = Math.max(0, allRosterItems.length - visibleRoster.length)
  const waitingCount = groupCounts.get('input') ?? 0
  const rosterMeta = [`${records.length} agent${records.length === 1 ? '' : 's'}`, activeCount > 0 ? `${activeCount} working` : waitingCount > 0 ? `${waitingCount} waiting` : 'idle', ...(hiddenRoster > 0 ? [`+${hiddenRoster} more`] : [])].join(' · ')
  const footerHints: { optional: KeyboardHintItem[]; pinned: KeyboardHintItem[] } = !records.length
    ? { optional: [], pinned: [{ key: 'F6 / Esc', action: 'close' }] }
    : openRecord
      ? { optional: retryEnabled ? [{ key: '↑↓', action: 'scroll' }, subagentRetryable(openRecord.item.status) ? { key: 'r', action: subagentFailed(openRecord.item.status) ? 'retry' : 'run again' } : { key: 'c', action: 'cancel' }] : [{ key: '⌃b/⌃f', action: 'page' }, { key: '↑↓', action: 'scroll' }], pinned: [{ key: 'Esc', action: 'back' }] }
      : { optional: [retryEnabled && selectedRecord && subagentRetryable(selectedRecord.item.status) ? { key: 'r', action: subagentFailed(selectedRecord.item.status) ? 'retry' : 'run again' } : { key: '⌃b/⌃f', action: 'page' }, { key: '↑↓', action: 'select' }, { key: 'Enter', action: twoPane ? 'pin' : 'inspect' }], pinned: [{ key: 'Esc', action: 'close' }] }
  const openNote = openRecord ? retryNotes.get(openRecord.item.id) : undefined
  const inspectNote = inspectRecord ? retryNotes.get(inspectRecord.item.id) : undefined

  return (
    <box backgroundColor={canvasBg} flexDirection="column" height="100%" left={0} position="absolute" top={0} width="100%" zIndex={180}>
      {showIdentityBar ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box flexDirection="column" flexGrow={1} minHeight={0} width="100%">
        <Box flexDirection="column" flexShrink={1} height="100%" minHeight={0} overflow="hidden" paddingBottom={!shortFrame && terminalHeight >= 24 ? 1 : 0} paddingX={2} paddingTop={!shortFrame && terminalHeight >= 24 ? 1 : 0} width="100%">
          <box {...(hairlines ? { border: ['bottom' as const], borderColor: t.ds.hairline } : {})} alignItems="center" flexDirection="row" flexShrink={0} gap={showCrest ? 2 : 0} justifyContent="space-between" marginBottom={hairlines && (showCrest || showRoster) ? 0 : 1}>
            <Box alignItems="center" flexDirection="row" flexShrink={1} gap={showCrest ? 2 : 0} minWidth={0} overflow="hidden">
              {showCrest ? <ImmortalCrestSprite active={activeCount > 0} frame={spriteFrame} t={t} /> : null}
              <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
                <Text bold color={t.color.text} wrap="truncate-end">{openRecord ? 'Agent' : 'Agent View'}</Text>
                {openRecord || compactHeader || !records.length ? null : <Text color={t.color.muted} wrap="truncate-end">{`  ${records.length} agent${records.length === 1 ? '' : 's'} · ${activeCount} working`}</Text>}
              </Box>
            </Box>
            <Box flexShrink={0}><Text color={openRecord ? t.color.muted : activeCount ? t.color.accent : t.color.muted} wrap="truncate-end">{openRecord ? openRecord.item.status : activeCount ? 'live' : 'idle'}</Text></Box>
          </box>
          {showRoster ? (
            <Box flexDirection="column" flexShrink={0} marginBottom={terminalHeight >= 40 ? 1 : 0} width="100%">
              <SectionRuleHeader label="Roster" meta={rosterMeta} t={t} width={panelWidth} />
              <ImmortalRosterStrip frame={spriteFrame} items={visibleRoster} onSelect={id => { setSelectedId(id); setOpenId(id) }} selectedId={selectedCardId ?? null} t={t} />
            </Box>
          ) : null}
          {openRecord && !twoPane ? (
            <AgentDetailView now={now} paneWidth={panelWidth} record={openRecord} {...(openNote ? { retryNote: openNote } : {})} scrollRef={detailScrollRef} t={t} />
          ) : records.length ? (
            <Box flexDirection="row" flexGrow={1} minHeight={0} width="100%">
              <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} minWidth={0} paddingRight={twoPane ? 2 : 0}>
                <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
                  <Box flexDirection="column" flexShrink={0}>
                    {records.map((record, i) => {
                      const group = agentGroup(record.item.status), note = retryNotes.get(record.item.id)
                      return (
                        <Box flexDirection="column" flexShrink={0} key={`${record.archived ? 'past' : 'live'}:${record.item.id}`}>
                          {agentHeading(records, i) ? <Box flexShrink={0} marginTop={i > 0 ? 1 : 0}><SectionRuleHeader label={AGENT_GROUP_LABEL[group]} meta={String(groupCounts.get(group) ?? 0)} t={t} width={Math.max(18, listWidth)} /></Box> : null}
                          <AgentCard collapseCards={!density.goals} density={density} listWidth={Math.max(24, listWidth)} now={now} onOpen={setOpenId} record={record} {...(note ? { retryNote: note } : {})} selected={record.item.id === selectedCardId} t={t} />
                        </Box>
                      )
                    })}
                  </Box>
                </scrollbox>
              </Box>
              {twoPane && inspectRecord ? (
                <Box borderColor={t.ds.divider} borderSides={['left']} flexDirection="column" flexShrink={0} minHeight={0} paddingLeft={2} width={inspectorWidth}>
                  <AgentDetailView now={now} paneWidth={Math.max(24, inspectorWidth - 3)} record={inspectRecord} {...(inspectNote ? { retryNote: inspectNote } : {})} scrollRef={detailScrollRef} t={t} />
                </Box>
              ) : null}
            </Box>
          ) : <DialogEmpty t={t} title="No agents yet" description="Delegated work appears here." symbol="○" />}
          {records.length ? <TodoPanel t={t} /> : null}
          <box {...(hairlines ? { border: ['top' as const], borderColor: t.ds.hairline } : {})} flexDirection="column" flexShrink={0}>
            <KeyboardHintFooter optional={footerHints.optional} pinned={footerHints.pinned} t={t} width={Math.max(10, panelWidth)} />
          </box>
        </Box>
      </Box>
    </box>
  )
}
