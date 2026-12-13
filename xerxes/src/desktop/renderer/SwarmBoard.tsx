// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Calm, flat-hairline Native Swarm surface for Xerxes Desktop and VS Code.
 * Consumes Daemon v35 `swarm.*` RPCs & `'swarm_event'` stream updates via `store.ts` (never imports `src/swarm/`).
 */

import {
  Fragment,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactElement,
  type RefObject,
} from 'react'

import { isExternalAcpBinding } from './AcpRuntimePicker.js'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { Markdown } from './markdown.js'
import { PickerLayer } from './Overlays.js'
import { ImmortalsDraft } from './RailStarters.js'
import { store, type Snapshot } from './store.js'
import { SwarmGraph } from './SwarmGraph.js'
import { parseSwarmTimestampMs, type SwarmGraphModeInput } from './swarmGraphModel.js'
import { formatInspectorToolArgs, formatInspectorToolResult, stripInspectorSystemEnvelope } from './swarmInspectorFormat.js'
import {
  applySwarmMentionCandidate,
  filterSwarmMembers,
  formatSwarmShortTime,
  parseSwarmMessageBlocks,
  previewSwarmMessage,
  sortSwarmMembers,
  swarmChannelsOf,
  swarmMemberCounts,
  swarmMentionCandidates,
  tokenizeSwarmMessage,
  type SwarmBoardMessage,
  type SwarmChannelSnapshot,
  type SwarmMemberCounts,
  type SwarmMemberFilter,
  type SwarmMemberInspectResult,
  type SwarmMemberSnapshot,
  type SwarmStatusSnapshot,
  type SwarmTextToken,
} from './swarmState.js'
import type { ModelChoice } from './types.js'
import { resolveSimurghRole, SimurghSprite, type SimurghSpriteState } from './XerxesSprites.js'

export type SwarmSurfaceTab = 'overview' | 'board' | 'members' | 'graph'
export type SwarmBoardQuickFilter = 'all' | 'mentions' | 'done' | 'stall'
export const SWARM_BOARD_TAIL_LIMIT = 50

export interface SwarmBoardActions {
  refresh(channel?: string): Promise<void> | void
  post(input: { readonly text: string; readonly channel: string; readonly asFeedback?: boolean }): Promise<boolean> | boolean
  kill(name: string): Promise<boolean> | boolean
  switchModel(name: string, model?: string): Promise<boolean> | boolean
  inspect?(name: string): Promise<SwarmMemberInspectResult | null> | SwarmMemberInspectResult | null
}

export interface SwarmBoardProps {
  readonly onPrepared?: () => void
  readonly snap?: Snapshot
  readonly status?: SwarmStatusSnapshot | null
  readonly messages?: readonly SwarmBoardMessage[]
  readonly inspect?: SwarmMemberInspectResult | null
  readonly models?: readonly ModelChoice[]
  readonly online?: boolean
  readonly loading?: boolean
  readonly error?: string | null
  readonly actions?: SwarmBoardActions
  readonly initialTab?: SwarmSurfaceTab
  readonly initialGraphMode?: SwarmGraphModeInput
  readonly initialChannel?: string
  readonly initialFeedbackOpen?: boolean
  readonly initialFeedbackDraft?: string
  readonly initialPostDraft?: string
  readonly initialModelSwitchMember?: string
  readonly initialModelDrafts?: Readonly<Record<string, string>>
  readonly initialInspectMember?: string
  readonly initialExpandedSeqs?: readonly number[]
  readonly initialMemberFilter?: SwarmMemberFilter
  readonly initialMemberQuery?: string
  readonly initialArmedKillTarget?: string | null
  readonly initialSplitView?: boolean
}

export interface SwarmBoardViewProps {
  readonly externalAcp?: boolean
  readonly onPrepared?: () => void
  readonly status: SwarmStatusSnapshot | null
  readonly channels: readonly SwarmChannelSnapshot[]
  readonly members: readonly SwarmMemberSnapshot[]
  readonly counts: SwarmMemberCounts
  readonly messages: readonly SwarmBoardMessage[]
  readonly visibleMessages: readonly SwarmBoardMessage[]
  readonly visibleMessageLimit?: number
  readonly onShowEarlierMessages?: () => void
  readonly memoizeRows?: boolean
  readonly models: readonly ModelChoice[]
  readonly modelsLoading?: boolean
  readonly modelListId?: string
  readonly online: boolean
  readonly loading: boolean
  readonly busyAction: string
  readonly error: string
  readonly activeTab?: SwarmSurfaceTab
  readonly isSplitView?: boolean
  readonly boardRef?: RefObject<HTMLElement | null>
  readonly armedKillTarget?: string | null
  readonly onArmKill?: (target: string) => void
  readonly onCancelArmKill?: () => void
  readonly initialGraphMode?: SwarmGraphModeInput
  readonly selectedChannel: string
  readonly highlightedSeq: number | null
  readonly expandedSeqs?: ReadonlySet<number>
  readonly memberFilter?: SwarmMemberFilter
  readonly memberQuery?: string
  readonly boardQuery?: string
  readonly boardFilter?: SwarmBoardQuickFilter
  readonly boardFilterOpen?: boolean
  readonly feedbackOpen: boolean
  readonly feedbackDraft: string
  readonly postDraft: string
  readonly mentionIndex?: number
  readonly mentionsDismissed?: boolean
  readonly switchingMember: string
  readonly modelDrafts: Readonly<Record<string, string>>
  readonly inspectedMember?: string
  readonly inspectResult?: SwarmMemberInspectResult | null
  readonly inspectLoading?: boolean
  readonly feedRef?: RefObject<HTMLDivElement | null>
  readonly showJumpLatest?: boolean
  readonly unseenLatestCount?: number
  readonly onFeedScroll?: () => void
  readonly onJumpToLatest?: () => void
  readonly composerInputRef?: RefObject<HTMLTextAreaElement | null>
  readonly modelAnchorRef?: RefObject<HTMLElement | null>
  readonly onSelectTab?: (tab: SwarmSurfaceTab) => void
  readonly onRefresh: () => void
  readonly onStopAll: () => void
  readonly onToggleFeedback: () => void
  readonly onChangeFeedbackDraft: (value: string) => void
  readonly onSubmitFeedback: (event?: FormEvent) => void
  readonly onCloseFeedback: () => void
  readonly onSelectChannel: (channel: string) => void
  readonly onInsertMention: (name: string) => void
  readonly onPickMentionCandidate?: (name: string) => void
  readonly onMoveMentionIndex?: (delta: number, total: number) => void
  readonly onDismissMentions?: () => void
  readonly onInsertSeqRef: (seq: number) => void
  readonly onJumpToSeq: (seq: number) => void
  readonly onToggleExpandMessage?: (seq: number) => void
  readonly onChangeMemberFilter?: (filter: SwarmMemberFilter) => void
  readonly onChangeMemberQuery?: (query: string) => void
  readonly onChangeBoardQuery?: (query: string) => void
  readonly onChangeBoardFilter?: (filter: SwarmBoardQuickFilter) => void
  readonly onToggleBoardFilterOpen?: () => void
  readonly onKillMember: (name: string) => void
  readonly onInspectMember?: (name: string) => void
  readonly onCloseInspect?: () => void
  readonly onToggleModelSwitch: (member: SwarmMemberSnapshot) => void
  readonly onPickModel?: (member: SwarmMemberSnapshot, modelId: string) => void
  readonly onChangeModelDraft: (name: string, value: string) => void
  readonly onSubmitModelSwitch: (member: SwarmMemberSnapshot, event?: FormEvent) => void
  readonly onCancelModelSwitch: () => void
  readonly onChangePostDraft: (value: string) => void
  readonly onSubmitPost: (event?: FormEvent) => void
}

const DEFAULT_STORE_ACTIONS: SwarmBoardActions = {
  refresh: channel => store.refreshSwarm(channel ? { channel } : {}),
  post: input => store.postToSwarm(input),
  kill: name => store.killSwarmMember(name),
  switchModel: (name, model) => store.switchSwarmMemberModel(name, model),
  inspect: name => store.inspectSwarmMember(name),
}

export function swarmLiveBadgeState(
  online: boolean,
  status: Pick<SwarmStatusSnapshot, 'active'> | null,
  counts: Pick<SwarmMemberCounts, 'working' | 'waiting' | 'stopped'>,
): { readonly label: 'Live' | 'Waiting' | 'Paused' | 'Offline' | 'Idle'; readonly live: boolean; readonly ariaLabel: string } {
  if (!online) return { label: 'Offline', live: false, ariaLabel: 'Immortals offline' }
  if (status?.active && counts.working === 0 && counts.waiting > 0) return { label: 'Waiting', live: false, ariaLabel: 'Team waiting for work' }
  if (status?.active && counts.working > 0) return { label: 'Live', live: true, ariaLabel: 'Live Immortals updates' }
  if (counts.stopped > 0 && counts.working === 0 && counts.waiting === 0) return { label: 'Paused', live: false, ariaLabel: 'Immortals paused' }
  return { label: 'Idle', live: false, ariaLabel: 'Immortals idle' }
}

export function shouldEnableSwarmFeedScroll(activeTab: SwarmSurfaceTab, isSplitView: boolean, inspecting: boolean): boolean {
  return !inspecting && (activeTab === 'board' || (isSplitView && activeTab === 'members'))
}

const stateLabelOf = (m: SwarmMemberSnapshot): string => (m.killed || m.state === 'killed' ? 'killed' : m.state)
const ROLE_LABELS: Record<SwarmMemberSnapshot['role'], string> = { coordinator: 'Coordinator', narrator: 'Narrator', monitor: 'Monitor', worker: 'worker' }
const WORKSPACE_LABELS: Record<SwarmMemberSnapshot['workspace'], string> = { share: 'worktree', branch: 'clone', inherit: 'inherit' }
const roleLabelOf = (r: SwarmMemberSnapshot['role']): string => ROLE_LABELS[r] ?? 'worker'
const workspaceBadgeLabel = (mode: SwarmMemberSnapshot['workspace']): string => WORKSPACE_LABELS[mode] ?? 'inherit'
const canSwitchMemberModel = (m: SwarmMemberSnapshot): boolean => !(m.killed || m.state === 'killed') && (m.state === 'waiting' || m.state === 'stopped')

type SwarmAvatarTint = 'accent' | 'sky' | 'emerald' | 'amber' | 'rose'
const WORKER_TINTS: readonly SwarmAvatarTint[] = ['sky', 'emerald', 'rose', 'amber', 'accent']

function memberAvatarTint(name: string, role: SwarmMemberSnapshot['role']): SwarmAvatarTint {
  if (role === 'coordinator') return 'accent'
  if (role === 'narrator') return 'sky'
  if (role === 'monitor') return 'amber'
  if (resolveSimurghRole(name, role) === 'verifier') return 'emerald'
  let hash = 0
  for (let i = 0; i < name.length; i += 1) hash = ((hash * 31) + name.charCodeAt(i)) >>> 0
  return WORKER_TINTS[hash % WORKER_TINTS.length] ?? 'sky'
}

function cleanSingleLineSnippet(raw: string, maxChars = 120): string {
  const firstLine = raw.split(/\r?\n/).map(l => l.trim()).find(Boolean) ?? ''
  const stripped = firstLine.replace(/^(?:(?:@[a-z0-9_#-]+|\[done\]|\[stall\]|#+\s+)+\s*)+/i, '').replace(/[*_`~]/g, '').replace(/\s+/g, ' ').trim()
  const chosen = stripped || firstLine.replace(/\s+/g, ' ').trim()
  return chosen.length <= maxChars ? chosen : `${chosen.slice(0, maxChars - 1).trimEnd()}…`
}

interface SwarmMemberInsight {
  readonly latestPost: SwarmBoardMessage | null
  readonly latestSnippet: string
  readonly briefTitle: string
  readonly done: boolean
}

function buildMemberInsights(members: readonly SwarmMemberSnapshot[], messages: readonly SwarmBoardMessage[]): ReadonlyMap<string, SwarmMemberInsight> {
  const latestByAgent = new Map<string, SwarmBoardMessage>()
  const briefByMember = new Map<string, string>()
  for (const msg of messages) {
    latestByAgent.set(msg.agent, msg)
    if (msg.mentions.length > 0) {
      const headline = cleanSingleLineSnippet(msg.text, 96)
      if (headline) for (const target of msg.mentions) if (!briefByMember.has(target)) briefByMember.set(target, headline)
    }
  }
  const insights = new Map<string, SwarmMemberInsight>()
  for (const m of members) {
    const latestPost = latestByAgent.get(m.name) ?? null
    const latestSnippet = latestPost ? cleanSingleLineSnippet(latestPost.text, 140) : ''
    const briefTitle = briefByMember.get(m.name) || (m.current_activity ? cleanSingleLineSnippet(m.current_activity, 96) : '') || (m.group ? `${m.group} · @${m.name}` : '')
    insights.set(m.name, { latestPost, latestSnippet, briefTitle, done: Boolean(latestPost && /\[done\]/i.test(latestPost.text)) && m.state !== 'working' })
  }
  return insights
}

function messageRecipientLabels(message: SwarmBoardMessage): readonly string[] {
  return message.broadcast
    ? ['@all', ...message.mentions.filter(n => n !== 'all').slice(0, 2).map(n => `@${n}`)]
    : message.mentions.slice(0, 3).map(n => `@${n}`)
}

function matchesBoardQuery(msg: SwarmBoardMessage, query: string, filter: SwarmBoardQuickFilter): boolean {
  if (filter === 'mentions' && msg.mentions.length === 0 && !msg.broadcast) return false
  if (filter === 'done' && !/\[done\]/i.test(msg.text)) return false
  if (filter === 'stall' && !/\[stall\]/i.test(msg.text)) return false
  const needle = query.trim().toLowerCase()
  if (!needle || `#${msg.seq}` === needle) return true
  return msg.agent.toLowerCase().includes(needle) || msg.channel.toLowerCase().includes(needle) || msg.text.toLowerCase().includes(needle) || msg.mentions.some(n => n.toLowerCase().includes(needle))
}

function OverviewAssignee({ worker, status }: { worker: SwarmMemberSnapshot; status?: string }): ReactElement {
  return (
    <span className="swarm-ov-task-row__meta">
      <span className="swarm-ov-member-chip" title={worker.name}>
        <SimurghSprite role={resolveSimurghRole(worker.name, worker.role)} state={worker.error ? 'error' : worker.state} size={14} animate={false} />
        <span>{worker.name}</span>
      </span>
      {status && <span className="swarm-ov-pill">{status}</span>}
    </span>
  )
}

const AVATAR_ICON_SIZES = { sm: 15, md: 20, tile: 22, lg: 24 } as const

function SwarmAvatarTile({
  name, role, state, size = 'md', showDot = false, dotState, showSleep = false, active = false, className = '',
}: {
  readonly name: string
  readonly role: SwarmMemberSnapshot['role']
  readonly state: SimurghSpriteState
  readonly size?: 'sm' | 'md' | 'lg' | 'tile'
  readonly showDot?: boolean
  readonly dotState?: string
  readonly showSleep?: boolean
  readonly active?: boolean
  readonly className?: string
}): ReactElement {
  const ds = dotState ?? state
  return (
    <span className={`swarm-avatar-tile swarm-avatar-tile--${size}${active ? ' is-active' : ''}${className ? ` ${className}` : ''}`} data-tint={memberAvatarTint(name, role)} data-state={ds}>
      {showSleep && <span className="swarm-avatar-tile__sleep" aria-hidden="true">z</span>}
      <SimurghSprite role={resolveSimurghRole(name, role)} state={state} size={AVATAR_ICON_SIZES[size]} animate={state === 'working'} className="swarm-member__sprite" />
      {showDot && <span className="swarm-member__dot" data-state={ds} aria-hidden="true" />}
    </span>
  )
}

interface MessageRenderOptions {
  readonly onMentionClick: (name: string) => void
  readonly onChannelClick: (channel: string) => void
  readonly onJumpToSeq: (seq: number) => void
}
interface InlineFormatFlags { readonly allowBold: boolean; readonly allowItalic: boolean; readonly allowStrike: boolean }
const ALL_INLINE_FORMATS: InlineFormatFlags = { allowBold: true, allowItalic: true, allowStrike: true }

function renderMessageTokens(text: string, options: MessageRenderOptions, formats: InlineFormatFlags = ALL_INLINE_FORMATS): ReactElement[] {
  return tokenizeSwarmMessage(text, formats).map((token: SwarmTextToken, i) => {
    switch (token.kind) {
      case 'code': return <code key={i} className="swarm-msg__code" style={{ fontFamily: 'var(--mono)' }}>{token.code}</code>
      case 'bold': return <strong key={i} style={{ color: 'var(--x-title)', fontWeight: 600 }}>{renderMessageTokens(token.text, options, { ...formats, allowBold: false })}</strong>
      case 'italic': return <em key={i} className="swarm-msg__em">{renderMessageTokens(token.text, options, { ...formats, allowItalic: false })}</em>
      case 'strike': return <del key={i} className="swarm-msg__del">{renderMessageTokens(token.text, options, { ...formats, allowStrike: false })}</del>
      case 'done': return <span key={i} className="swarm-badge swarm-badge--done">{token.raw}</span>
      case 'stall': return <span key={i} className="swarm-badge swarm-badge--stall">{token.raw}</span>
      case 'broadcast': return <span key={i} className="swarm-token swarm-token--broadcast">{token.raw}</span>
      case 'channel_mention': return <button key={i} type="button" className="swarm-token swarm-token--channel" title={`Filter channel #${token.channel}`} onClick={() => options.onChannelClick(token.channel)}>{token.raw}</button>
      case 'mention': return <button key={i} type="button" className="swarm-token swarm-token--mention" title={`Mention @${token.name} in composer`} onClick={() => options.onMentionClick(token.name)}>{token.raw}</button>
      case 'seq_ref': return <button key={i} type="button" className="swarm-token swarm-token--seq" aria-label={`Jump to message #${token.seq}`} title={`Jump to message #${token.seq}`} onClick={() => options.onJumpToSeq(token.seq)}>{token.raw}</button>
      default: return <Fragment key={i}>{token.raw}</Fragment>
    }
  })
}

function renderSwarmMessageText(text: string, options: MessageRenderOptions): ReactElement[] {
  const blocks = parseSwarmMessageBlocks(text)
  if (blocks.length === 0) return []
  if (blocks.length === 1 && blocks[0]?.kind === 'paragraph') return renderMessageTokens(blocks[0].text, options)
  return blocks.map((b, i) => {
    const isLast = i === blocks.length - 1
    const listMargin = isLast ? '4px 0 0' : '4px 0 6px'
    switch (b.kind) {
      case 'heading': {
        const Tag = b.level <= 2 ? 'h3' : 'h4'
        return <Tag key={i} className="swarm-msg__heading" data-level={b.level}>{renderMessageTokens(b.text, options)}</Tag>
      }
      case 'list':
        return <ul key={i} className="swarm-msg__list" style={{ margin: listMargin, paddingLeft: '18px', whiteSpace: 'normal' }}>{b.items.map((item, j) => <li key={j} style={{ margin: '2px 0' }}>{renderMessageTokens(item, options)}</li>)}</ul>
      case 'ordered_list':
        return <ol key={i} className="swarm-msg__list swarm-msg__list--ordered" start={b.start !== 1 ? b.start : undefined} style={{ margin: listMargin, paddingLeft: '20px', whiteSpace: 'normal' }}>{b.items.map((item, j) => <li key={j} style={{ margin: '2px 0' }}>{renderMessageTokens(item, options)}</li>)}</ol>
      case 'code':
        return <pre key={i} className="swarm-msg__pre" data-lang={b.language || undefined}><code>{b.code}</code></pre>
      case 'quote':
        return <blockquote key={i} className="swarm-msg__quote">{renderMessageTokens(b.text, options)}</blockquote>
      case 'hr':
        return <hr key={i} className="swarm-msg__hr" />
      case 'table':
        return (
          <div key={i} className="swarm-msg__tablewrap">
            <table className="swarm-msg__table">
              <thead><tr>{b.headers.map((c, j) => <th key={j}>{renderMessageTokens(c, options)}</th>)}</tr></thead>
              <tbody>{b.rows.map((r, ri) => <tr key={ri}>{r.map((c, ci) => <td key={ci}>{renderMessageTokens(c, options)}</td>)}</tr>)}</tbody>
            </table>
          </div>
        )
      default:
        return <p key={i} className="swarm-msg__para" style={{ margin: isLast ? 0 : '0 0 6px' }}>{renderMessageTokens(b.text, options)}</p>
    }
  })
}

type InspectorToolCategory = 'read' | 'edit' | 'run' | 'search' | 'swarm' | 'web' | 'tool'
const TOOL_CATEGORY_RULES: readonly [RegExp, InspectorToolCategory, string][] = [
  [/swarm|immortal|board|message/, 'swarm', 'Immortals'],
  [/read|view|cat/, 'read', 'Read'],
  [/edit|write|patch|replace/, 'edit', 'Edit'],
  [/grep|glob|find|search/, 'search', 'Search'],
  [/bash|exec|run|shell|cmd/, 'run', 'Run'],
  [/web|fetch|http|browser/, 'web', 'Web'],
]

function inspectorToolCategory(toolName: string): { readonly kind: InspectorToolCategory; readonly label: string } {
  const lower = toolName.toLowerCase()
  for (const [re, kind, label] of TOOL_CATEGORY_RULES) if (re.test(lower)) return { kind, label }
  return { kind: 'tool', label: 'Tool' }
}

function formatInspectorDuration(startedAt: string, finishedAt?: string): string {
  if (!finishedAt) return ''
  const start = parseSwarmTimestampMs(startedAt), end = parseSwarmTimestampMs(finishedAt)
  if (start === null || end === null) return ''
  const ms = Math.max(0, end - start)
  if (ms < 1000) return `${ms}ms`
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)}s`
  return `${Math.floor(ms / 60_000)}m ${String(Math.round((ms % 60_000) / 1000)).padStart(2, '0')}s`
}

const PRIMARY_ARG_KEYS = ['file_path', 'path', 'command', 'pattern', 'query', 'url', 'name', 'text'] as const
function summarizeToolArgs(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return ''
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const parsed: unknown = JSON.parse(trimmed)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        const rec = parsed as Record<string, unknown>
        for (const k of PRIMARY_ARG_KEYS) {
          const v = rec[k]
          if (typeof v === 'string' && v.trim()) return v.trim().slice(0, 96)
        }
        const pairs = Object.entries(rec).slice(0, 3).map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`)
        if (pairs.length > 0) return pairs.join(' · ').slice(0, 96)
      }
    } catch { /* fall back */ }
  }
  return trimmed.slice(0, 96)
}

function renderKillControls(opts: {
  readonly armed: boolean
  readonly disabled: boolean
  readonly confirmAria: string
  readonly cancelAria: string
  readonly idleAria: string
  readonly idleLabel: string
  readonly confirmTitle?: string
  readonly idleTitle?: string
  readonly idleClass?: string
  readonly confirmClass?: string
  readonly withStopIcon?: boolean
  readonly onConfirm: () => void
  readonly onCancel?: () => void
  readonly onArm: () => void
}): ReactElement {
  return opts.armed ? (
    <>
      <button type="button" className={opts.confirmClass ?? 'swarm-btn swarm-btn--xs swarm-btn--danger'} aria-label={opts.confirmAria} title={opts.confirmTitle} disabled={opts.disabled} onClick={opts.onConfirm}>
        {opts.withStopIcon ? <span>Confirm stop?</span> : 'Confirm stop?'}
      </button>
      <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs" aria-label={opts.cancelAria} onClick={() => opts.onCancel?.()}>Cancel</button>
    </>
  ) : (
    <button type="button" className={opts.idleClass ?? 'swarm-btn swarm-btn--xs swarm-btn--danger'} aria-label={opts.idleAria} title={opts.idleTitle} disabled={opts.disabled} onClick={opts.onArm}>
      {opts.withStopIcon ? <><Icon name="stop" size={12} /><span>{opts.idleLabel}</span></> : opts.idleLabel}
    </button>
  )
}

export function resolveSwarmModelChoices(
  models: readonly ModelChoice[],
  member: SwarmMemberSnapshot,
): { readonly choices: readonly ModelChoice[]; readonly activeId: string } {
  const seen = new Set<string>()
  const choices: ModelChoice[] = []
  for (const c of models) {
    const id = c.id.trim()
    if (!id) continue
    const key = id.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    choices.push({ ...c, id })
  }
  const currentRaw = member.model.trim()
  const currentLower = currentRaw.toLowerCase()
  const displayLower = member.model_display_name.trim().toLowerCase()
  let activeId = ''
  if (currentLower) {
    const exact = choices.find(c => c.id.toLowerCase() === currentLower)
    if (exact) activeId = exact.id
    else {
      const byBareOrLabel = choices.find(c => (c.id.split('/').pop() ?? c.id).toLowerCase() === currentLower || (displayLower && c.label?.trim().toLowerCase() === displayLower))
      if (byBareOrLabel) activeId = byBareOrLabel.id
      else {
        choices.unshift({
          id: currentRaw,
          provider: currentRaw.includes('/') ? currentRaw.split('/')[0]! : '',
          ...(member.model_display_name && member.model_display_name !== currentRaw ? { label: member.model_display_name } : {}),
        })
        activeId = currentRaw
      }
    }
  }
  return { choices, activeId }
}

export interface SwarmModelPickerProps {
  readonly member: SwarmMemberSnapshot
  readonly models: readonly ModelChoice[]
  readonly modelsLoading?: boolean
  readonly online: boolean
  readonly busy: boolean
  readonly customDraft: string
  readonly anchorRef?: RefObject<HTMLElement | null>
  readonly onPickModel: (modelId: string) => void
  readonly onChangeCustomDraft: (value: string) => void
  readonly onSubmitCustom: (event?: FormEvent) => void
  readonly onClose: () => void
}

export function SwarmModelPicker({
  member, models, modelsLoading = false, online, busy, customDraft, anchorRef, onPickModel, onChangeCustomDraft, onSubmitCustom, onClose,
}: SwarmModelPickerProps): ReactElement {
  const [query, setQuery] = useState('')
  const popoverRef = useRef<HTMLDivElement>(null)
  const searchInputRef = useRef<HTMLInputElement>(null)
  const { choices, activeId } = useMemo(() => resolveSwarmModelChoices(models, member), [models, member])
  const showSearch = choices.length > 6
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return needle ? choices.filter(c => c.id.toLowerCase().includes(needle) || (c.label?.toLowerCase().includes(needle) ?? false) || c.provider.toLowerCase().includes(needle)) : choices
  }, [choices, query])

  const closeAndFocus = useCallback((): void => { onClose(); anchorRef?.current?.focus() }, [onClose, anchorRef])

  useLayoutEffect(() => {
    const popup = popoverRef.current, anchor = anchorRef?.current
    if (!popup || !anchor || typeof window === 'undefined') return
    const place = (): void => {
      const rect = anchor.getBoundingClientRect()
      Object.assign(popup.style, { position: 'fixed', right: 'auto', bottom: 'auto', maxWidth: 'calc(100vw - 24px)', maxHeight: `${Math.max(160, window.innerHeight - 24)}px` })
      const w = popup.getBoundingClientRect().width || 280, h = popup.getBoundingClientRect().height || 240
      const left = Math.max(12, Math.min(rect.right - w, window.innerWidth - w - 12))
      const below = rect.bottom + 6, above = rect.top - h - 6
      const top = below + h <= window.innerHeight - 12 ? below : above >= 12 ? above : Math.max(12, Math.min(below, window.innerHeight - h - 12))
      popup.style.left = `${left}px`
      popup.style.top = `${top}px`
    }
    place()
    const obs = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    obs?.observe(popup)
    obs?.observe(anchor)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => { obs?.disconnect(); window.removeEventListener('resize', place); window.removeEventListener('scroll', place, true) }
  }, [anchorRef, filtered.length])

  useEffect(() => { (showSearch ? searchInputRef.current : popoverRef.current)?.focus() }, [showSearch])
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onEscape = (e: globalThis.KeyboardEvent): void => {
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeAndFocus() }
    }
    window.addEventListener('keydown', onEscape, true)
    return () => window.removeEventListener('keydown', onEscape, true)
  }, [closeAndFocus])

  return (
    <PickerLayer>
      <div className="backdrop backdrop--clear" onClick={closeAndFocus} />
      <div
        ref={popoverRef}
        className="swarm-model-picker"
        role="dialog"
        aria-label={`Switch model for @${member.name}`}
        tabIndex={-1}
        onKeyDown={(e: KeyboardEvent<HTMLDivElement>) => {
          if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeAndFocus(); return }
          if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'Home' || e.key === 'End') {
            const items = [...(popoverRef.current?.querySelectorAll<HTMLButtonElement>('[role="option"]:not(:disabled)') ?? [])]
            if (!items.length || (e.target instanceof HTMLInputElement && (e.key === 'Home' || e.key === 'End'))) return
            e.preventDefault()
            const cur = items.findIndex(item => item === document.activeElement)
            const next = e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1 : cur < 0 ? (e.key === 'ArrowDown' ? 0 : items.length - 1) : (cur + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length
            items[next]?.focus()
          }
        }}
      >
        <header className="swarm-model-picker__head">
          <span className="swarm-model-picker__title">Switch model</span>
          <span className="swarm-model-picker__member">@{member.name}</span>
          <button type="button" className="swarm-model-picker__close" aria-label="Close model picker" onClick={closeAndFocus}><Icon name="close" size={11} /></button>
        </header>
        {showSearch && (
          <label className="swarm-model-picker__search">
            <Icon name="search" size={12} />
            <input ref={searchInputRef} type="search" className="swarm-model-picker__filter" aria-label="Filter models" placeholder="Filter models…" spellCheck={false} value={query} onChange={e => setQuery(e.target.value)} />
          </label>
        )}
        <div className="swarm-model-picker__list" role="listbox" aria-label={`Available models for ${member.name}`}>
          {modelsLoading && models.length === 0 && <p className="swarm-model-picker__empty" role="status">Loading models…</p>}
          {filtered.length === 0 ? (
            <p className="swarm-model-picker__empty">{query.trim() ? 'No matching models. Enter a custom ID below.' : 'No discovered models. Enter a custom ID below.'}</p>
          ) : filtered.map(c => {
            const isActive = c.id === activeId
            const displayName = c.label?.trim() || (c.id.split('/').pop() || c.id)
            const providerTag = c.provider.trim() || (c.id.includes('/') ? c.id.split('/')[0]! : '')
            return (
              <button key={c.id} type="button" role="option" aria-selected={isActive} className={`swarm-model-picker__item${isActive ? ' is-active' : ''}`} title={c.id} disabled={!online || busy} onClick={() => onPickModel(c.id)}>
                <span className="swarm-model-picker__check" aria-hidden="true">{isActive ? <Icon name="check" size={12} /> : null}</span>
                <span className="swarm-model-picker__name">{displayName}</span>
                {providerTag && <span className="swarm-model-picker__provider">{providerTag}</span>}
              </button>
            )
          })}
        </div>
        <form className="swarm-model-picker__custom" onSubmit={e => { e.preventDefault(); if (!online || busy || !customDraft.trim()) return; onSubmitCustom(e) }}>
          <input type="text" className="swarm-model-picker__custom-input" aria-label={`Target model for ${member.name}`} placeholder="Custom model ID…" spellCheck={false} value={customDraft} disabled={!online || busy} onChange={e => onChangeCustomDraft(e.target.value)} />
          <button type="submit" className="swarm-model-picker__custom-submit" aria-label={`Apply model for ${member.name}`} title="Switch to custom model ID" disabled={!online || busy || !customDraft.trim()}><Icon name="enter" size={12} /></button>
        </form>
      </div>
    </PickerLayer>
  )
}

export interface ScrollMetrics { readonly scrollTop: number; readonly clientHeight: number; readonly scrollHeight: number }

export function isNearScrollBottom(m: ScrollMetrics, thresholdPx = 48): boolean {
  return m.scrollHeight <= m.clientHeight + 1 || m.scrollHeight - m.scrollTop - m.clientHeight <= thresholdPx
}

export function nextUnseenCount(currentUnseen: number, previousCount: number, nextCount: number, pinnedAtBottom: boolean): number {
  if (pinnedAtBottom) return 0
  const delta = nextCount - previousCount
  return delta > 0 ? currentUnseen + delta : currentUnseen
}

function scrollElementToBottom(el: HTMLElement | null, behavior: ScrollBehavior): void {
  if (!el) return
  const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  if (typeof el.scrollTo === 'function') el.scrollTo({ top: el.scrollHeight, behavior: reduce ? 'auto' : behavior })
  else el.scrollTop = el.scrollHeight
}

function useFollowLatestScroll({ ref, itemCount, resetKey, enabled = true, thresholdPx = 48, initialAtBottom = true, initialUnseenCount = 0 }: {
  readonly ref: RefObject<HTMLDivElement | null>
  readonly itemCount: number
  readonly resetKey: string
  readonly enabled?: boolean
  readonly thresholdPx?: number
  readonly initialAtBottom?: boolean
  readonly initialUnseenCount?: number
}) {
  const [atBottom, setAtBottom] = useState(initialAtBottom)
  const [unseenCount, setUnseenCount] = useState(initialUnseenCount)
  const atBottomRef = useRef(initialAtBottom)
  const prevCountRef = useRef(itemCount)
  const prevResetKeyRef = useRef(resetKey)
  const smoothScrollUntilRef = useRef(0)
  const lastScrollTopRef = useRef(0)

  const pin = useCallback((resetUnseen = true): void => {
    smoothScrollUntilRef.current = 0
    atBottomRef.current = true
    setAtBottom(true)
    if (resetUnseen) setUnseenCount(0)
  }, [])

  const unpin = useCallback((): void => {
    smoothScrollUntilRef.current = 0
    atBottomRef.current = false
    setAtBottom(false)
  }, [])

  const handleScroll = useCallback((): void => {
    const el = ref.current
    if (!el) return
    const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
    const clampedTop = Math.min(Math.max(0, el.scrollTop), maxTop)
    const clampedPrev = Math.min(Math.max(0, lastScrollTopRef.current), maxTop)
    lastScrollTopRef.current = clampedTop
    if (maxTop <= 2 || maxTop - clampedTop <= 2) { pin(); return }
    if (clampedTop < clampedPrev - 1) { unpin(); return }
    const near = isNearScrollBottom({ scrollTop: clampedTop, clientHeight: el.clientHeight, scrollHeight: el.scrollHeight }, thresholdPx)
    if (near && (clampedTop >= clampedPrev || atBottomRef.current)) { pin(); return }
    if (Date.now() < smoothScrollUntilRef.current && clampedTop >= clampedPrev) return
    unpin()
  }, [ref, thresholdPx, pin, unpin])

  const jumpToLatest = useCallback((behavior: ScrollBehavior = 'smooth'): void => {
    atBottomRef.current = true
    setAtBottom(true)
    setUnseenCount(0)
    if (behavior === 'smooth') smoothScrollUntilRef.current = Date.now() + 700
    const run = (): void => { const el = ref.current; if (el) lastScrollTopRef.current = el.scrollTop; scrollElementToBottom(el, behavior) }
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(run)
    else run()
  }, [ref])

  const pauseFollow = useCallback((): void => { atBottomRef.current = false; setAtBottom(false) }, [])

  useLayoutEffect(() => {
    if (!enabled) return
    const snapBottom = (): void => {
      scrollElementToBottom(ref.current, 'auto')
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => { if (atBottomRef.current) scrollElementToBottom(ref.current, 'auto') })
    }
    if (prevResetKeyRef.current !== resetKey) {
      prevResetKeyRef.current = resetKey
      prevCountRef.current = itemCount
      atBottomRef.current = true
      setAtBottom(true)
      setUnseenCount(0)
      snapBottom()
      return
    }
    const prevCount = prevCountRef.current
    prevCountRef.current = itemCount
    if (atBottomRef.current) { if (itemCount !== prevCount) snapBottom(); return }
    if (itemCount > prevCount) setUnseenCount(c => nextUnseenCount(c, prevCount, itemCount, false))
  }, [enabled, itemCount, resetKey, ref])

  useLayoutEffect(() => {
    if (!enabled) return
    const el = ref.current
    if (!el) return
    const snapAndSync = (): void => {
      const node = ref.current
      if (!node || !atBottomRef.current) return
      const maxTop = Math.max(0, node.scrollHeight - node.clientHeight)
      if (node.scrollTop < maxTop - 1) scrollElementToBottom(node, 'auto')
      lastScrollTopRef.current = maxTop
    }
    if (initialAtBottom && atBottomRef.current) {
      snapAndSync()
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(snapAndSync)
    }
    const onWheel = (e: WheelEvent): void => { if (e.deltaY < 0 && el.scrollHeight > el.clientHeight + 1) unpin() }
    el.addEventListener('wheel', onWheel, { passive: true })
    const obs = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(snapAndSync) : null
    obs?.observe(el)
    return () => { el.removeEventListener('wheel', onWheel); obs?.disconnect() }
  }, [enabled, initialAtBottom, ref, unpin])

  return { atBottom, unseenCount, handleScroll, jumpToLatest, pauseFollow }
}

export function SwarmJumpLatestButton({ visible, unseenCount = 0, onClick, label = 'Latest' }: {
  readonly visible: boolean
  readonly unseenCount?: number
  readonly onClick: () => void
  readonly label?: string
}): ReactElement | null {
  if (!visible) return null
  return (
    <button type="button" className="swarm-jump-latest" aria-label={unseenCount > 0 ? `Jump to latest (${unseenCount} new)` : 'Jump to latest'} onClick={onClick}>
      <Icon name="arrowDown" size={14} />
      <span className="swarm-jump-latest__label">{label}</span>
      {unseenCount > 0 && <span className="swarm-jump-latest__count" aria-hidden="true">{unseenCount}</span>}
    </button>
  )
}

function SwarmMemberInspector({
  member, inspect, loading, online, busyAction, models, modelsLoading = false, switchingMember, modelDrafts, armedKillTarget = null,
  onArmKill, onCancelArmKill, onBack, onKillMember, onToggleModelSwitch, onPickModel, onChangeModelDraft, onSubmitModelSwitch, onCancelModelSwitch,
}: {
  readonly member: SwarmMemberSnapshot
  readonly inspect: SwarmMemberInspectResult | null
  readonly loading: boolean
  readonly online: boolean
  readonly busyAction: string
  readonly models: readonly ModelChoice[]
  readonly modelsLoading?: boolean
  readonly switchingMember: string
  readonly modelDrafts: Readonly<Record<string, string>>
  readonly armedKillTarget?: string | null
  readonly onArmKill?: (target: string) => void
  readonly onCancelArmKill?: () => void
  readonly onBack: () => void
  readonly onKillMember: (name: string) => void
  readonly onToggleModelSwitch: (member: SwarmMemberSnapshot) => void
  readonly onPickModel?: (member: SwarmMemberSnapshot, modelId: string) => void
  readonly onChangeModelDraft: (name: string, value: string) => void
  readonly onSubmitModelSwitch: (member: SwarmMemberSnapshot, event?: FormEvent) => void
  readonly onCancelModelSwitch: () => void
}): ReactElement {
  const m = inspect?.member ?? member
  const stateLabel = stateLabelOf(m)
  const spriteState = m.error ? 'error' : m.state
  const isKilled = m.killed || m.state === 'killed'
  const canKill = !isKilled && m.role !== 'coordinator'
  const canSwitch = canSwitchMemberModel(m)
  const modelFormOpen = canSwitch && switchingMember === m.name
  const modelAnchorRef = useRef<HTMLElement | null>(null)
  const inspectorBodyRef = useRef<HTMLDivElement>(null)
  const activity = inspect?.activity
  const activeTools = activity?.active_tools ?? []
  const recentTools = activity?.recent_tools ?? []
  const transcript = inspect?.messages ?? []
  const inspectorScroll = useFollowLatestScroll({
    ref: inspectorBodyRef,
    itemCount: transcript.length + activeTools.length + recentTools.length + (activity?.live_text_preview?.length ?? 0),
    resetKey: m.name,
  })
  const liveSubtitle = m.current_activity || activity?.summary || (activity?.phase && activity.phase !== 'idle' ? activity.phase : '')
  const busy = Boolean(busyAction)

  return (
    <section className="swarm-inspector" aria-label={`Worker inspector for @${m.name}`}>
      <header className="swarm-inspector__bar">
        <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs" aria-label="Back to members" onClick={onBack}>← Back</button>
        <span className="swarm-member__dot" data-state={stateLabel} aria-hidden="true" />
        <SimurghSprite role={resolveSimurghRole(m.name, m.role)} state={spriteState} size={18} animate={spriteState === 'working'} className="swarm-member__sprite" />
        <strong className="swarm-inspector__name">@{m.name}</strong>
        <span className="swarm-role" data-role={m.role}>{roleLabelOf(m.role)}</span>
        <span className="swarm-state" data-state={stateLabel}>{stateLabel}</span>
        <span className="swarm-inspector__spacer" />
        {canKill && renderKillControls({
          armed: armedKillTarget === m.name,
          disabled: !online || busy,
          confirmAria: `Confirm stop ${m.name}`,
          cancelAria: `Cancel stop ${m.name}`,
          idleAria: `Kill ${m.name}`,
          idleLabel: 'Stop',
          onConfirm: () => onKillMember(m.name),
          ...(onCancelArmKill ? { onCancel: onCancelArmKill } : {}),
          onArm: () => (onArmKill ? onArmKill(m.name) : onKillMember(m.name)),
        })}
      </header>

      <div className="swarm-inspector__facts">
        {canSwitch ? (
          <button
            ref={el => { if (el) modelAnchorRef.current = el }}
            type="button"
            className={`swarm-member__model swarm-member__model--btn${modelFormOpen ? ' is-open' : ''}`}
            title={`Model: ${m.model} (click to switch)`}
            aria-label={`Switch model for ${m.name}`}
            aria-haspopup="dialog"
            aria-expanded={modelFormOpen}
            disabled={!online || busy}
            onClick={e => { modelAnchorRef.current = e.currentTarget; onToggleModelSwitch(m) }}
          >
            <span>{m.model_display_name || m.model || 'Switch model'}</span>
            <Icon name="caretDown" size={9} />
          </button>
        ) : <span>{m.model_display_name || m.model}</span>}
        <span>·</span>
        <span>{workspaceBadgeLabel(m.workspace)}</span>
        <span>·</span>
        <span>read #{m.last_read_seq}{m.last_post_seq !== undefined ? ` · posted #${m.last_post_seq}` : ''}</span>
        {liveSubtitle && <><span>·</span><span className="swarm-member__activity">{liveSubtitle}</span></>}
      </div>

      {modelFormOpen && (
        <SwarmModelPicker
          member={m} models={models} modelsLoading={modelsLoading} online={online} busy={busy}
          customDraft={modelDrafts[m.name] ?? ''} anchorRef={modelAnchorRef}
          onPickModel={id => { if (onPickModel) onPickModel(m, id); else { onChangeModelDraft(m.name, id); onSubmitModelSwitch(m) } }}
          onChangeCustomDraft={v => onChangeModelDraft(m.name, v)}
          onSubmitCustom={e => onSubmitModelSwitch(m, e)}
          onClose={onCancelModelSwitch}
        />
      )}

      {m.error && <p className="swarm-member__error" role="alert">{m.error}</p>}

      <div className="swarm-inspector__stage">
        <div className="swarm-inspector__body" ref={inspectorBodyRef} onScroll={inspectorScroll.handleScroll}>
          {(activeTools.length > 0 || recentTools.length > 0 || activity?.live_text_preview) && (
            <section className="swarm-inspector__section" aria-label="Live worker activity">
              <h4 className="swarm-inspector__cap">Activity</h4>
              {activity?.live_text_preview && <p className="swarm-inspector__preview">{activity.live_text_preview}</p>}
              <div className="swarm-inspector__tools">
                {[...activeTools, ...recentTools.filter(t => !activeTools.some(a => a.id === t.id))].slice(0, 12).map(tool => {
                  const cat = inspectorToolCategory(tool.name)
                  const dur = tool.status === 'running' ? 'live' : formatInspectorDuration(tool.started_at, tool.finished_at)
                  const rowBody = (
                    <>
                      <span className="swarm-inspector__tool-dot" data-status={tool.status} aria-hidden="true" />
                      <span className="swarm-inspector__tool-badge" data-category={cat.kind}>{cat.label}</span>
                      <code className="swarm-inspector__tool-name">{tool.name}</code>
                      {tool.summary && <span className="swarm-inspector__tool-sum" title={tool.summary}>{tool.summary}</span>}
                      {dur && <span className="swarm-inspector__tool-dur">{dur}</span>}
                      <span className="swarm-inspector__tool-state" data-status={tool.status}>{tool.status}</span>
                    </>
                  )
                  return tool.result_preview?.trim() ? (
                    <details key={tool.id} className="swarm-inspector__tool-details" data-status={tool.status}>
                      <summary className="swarm-inspector__tool">{rowBody}</summary>
                      <pre className="swarm-inspector__tool-output">{tool.result_preview}</pre>
                    </details>
                  ) : <div key={tool.id} className="swarm-inspector__tool" data-status={tool.status}>{rowBody}</div>
                })}
              </div>
            </section>
          )}

          <section className="swarm-inspector__section" aria-label="Worker conversation">
            <h4 className="swarm-inspector__cap">Conversation{inspect ? ` · ${inspect.total_messages}` : ''}</h4>
            {loading && !inspect ? (
              <p className="swarm-board__empty" role="status">Loading worker conversation…</p>
            ) : transcript.length === 0 ? (
              <p className="swarm-board__empty">{m.role === 'coordinator' ? 'Coordinator runs in the main conversation on the left.' : 'No worker turns recorded yet.'}</p>
            ) : (
              <div className="swarm-inspector__turns">
                {transcript.map(entry => {
                  if (entry.role === 'tool') {
                    const fmt = formatInspectorToolResult(entry.tool_name, entry.text)
                    const cat = inspectorToolCategory(entry.tool_name ?? 'tool')
                    return (
                      <div key={entry.index} className="swarm-inspector__turn swarm-inspector__turn--tool" data-role="tool">
                        {fmt.collapsible ? (
                          <details className="swarm-inspector__call-details swarm-inspector__result-details">
                            <summary className="swarm-inspector__call-row">
                              <span className="swarm-inspector__tool-badge" data-category={cat.kind}>{cat.label}</span>
                              <code className="swarm-inspector__tool-name">{entry.tool_name || 'tool'}</code>
                              <span className="swarm-inspector__tool-sum" title={fmt.summary}>{fmt.summary}</span>
                            </summary>
                            <div className="swarm-inspector__result-body">
                              {fmt.isJson ? <pre className="swarm-inspector__tool-output">{fmt.body}</pre> : <div className="swarm-inspector__turn-text">{fmt.body}</div>}
                            </div>
                          </details>
                        ) : (
                          <div className="swarm-inspector__result-inline">
                            <span className="swarm-inspector__tool-badge" data-category={cat.kind}>{cat.label}</span>
                            <code className="swarm-inspector__tool-name">{entry.tool_name || 'tool'}</code>
                            <span className="swarm-inspector__result-summary">{fmt.summary}</span>
                          </div>
                        )}
                      </div>
                    )
                  }
                  const cleaned = entry.role === 'user' ? stripInspectorSystemEnvelope(entry.text) : { text: entry.text.trim(), isSystemWake: false }
                  if (cleaned.isSystemWake) {
                    return (
                      <div key={entry.index} className="swarm-inspector__turn swarm-inspector__turn--wake" data-role="system">
                        <span className="swarm-inspector__wake-badge">board</span>
                        <span className="swarm-inspector__wake-text">{cleaned.text}</span>
                      </div>
                    )
                  }
                  return (
                    <div key={entry.index} className="swarm-inspector__turn" data-role={entry.role}>
                      <header className="swarm-inspector__turn-head"><span className="swarm-inspector__turn-role">{entry.role}</span></header>
                      {cleaned.text && (entry.role === 'assistant' ? <Markdown text={cleaned.text} className="swarm-inspector__md" /> : <div className="swarm-inspector__turn-text">{cleaned.text}</div>)}
                      {entry.tool_calls && entry.tool_calls.length > 0 && (
                        <div className="swarm-inspector__turn-calls">
                          {entry.tool_calls.map(call => {
                            const cat = inspectorToolCategory(call.name)
                            const summary = summarizeToolArgs(call.args_preview)
                            const pretty = formatInspectorToolArgs(call.args_preview)
                            return (
                              <details key={call.id} className="swarm-inspector__call-details">
                                <summary className="swarm-inspector__call-row">
                                  <span className="swarm-inspector__tool-badge" data-category={cat.kind}>{cat.label}</span>
                                  <code className="swarm-inspector__tool-name">{call.name}</code>
                                  {summary && <span className="swarm-inspector__tool-sum">{summary}</span>}
                                </summary>
                                {pretty && <pre className="swarm-inspector__tool-output">{pretty}</pre>}
                              </details>
                            )
                          })}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </section>
        </div>
        <SwarmJumpLatestButton visible={!inspectorScroll.atBottom} unseenCount={inspectorScroll.unseenCount} onClick={() => inspectorScroll.jumpToLatest('smooth')} />
      </div>
    </section>
  )
}

interface SwarmBoardPostRowProps {
  readonly message: SwarmBoardMessage
  readonly authorMember?: SwarmMemberSnapshot
  readonly hasCustomChannels: boolean
  readonly highlighted: boolean
  readonly expanded: boolean
  readonly onInsertSeqRef: (seq: number) => void
  readonly onInsertMention: (name: string) => void
  readonly onSelectChannel: (channel: string) => void
  readonly onJumpToSeq: (seq: number) => void
  readonly onToggleExpandMessage?: (seq: number) => void
}

function renderSwarmBoardPostArticle(
  { message, authorMember, hasCustomChannels, highlighted, expanded, onInsertSeqRef, onInsertMention, onSelectChannel, onToggleExpandMessage }: SwarmBoardPostRowProps,
  preview: ReturnType<typeof previewSwarmMessage>,
  renderedBody: readonly ReactElement[],
): ReactElement {
  const isExpanded = !preview.foldable || expanded
  const authorRole: SwarmMemberSnapshot['role'] = authorMember?.role ?? (message.agent === 'coordinator' || message.agent === 'narrator' || message.agent === 'monitor' ? message.agent : 'worker')
  const authorState: SimurghSpriteState = authorMember ? (authorMember.error ? 'error' : authorMember.state) : 'waiting'
  const recipients = messageRecipientLabels(message)
  return (
    <article key={message.seq} id={`swarm-msg-${message.seq}`} data-seq={message.seq} data-highlighted={highlighted ? 'true' : undefined} data-folded={preview.foldable && !isExpanded ? 'true' : undefined} className="swarm-msg">
      <div className="swarm-msg__avatar" aria-hidden="true">
        <SwarmAvatarTile name={message.agent} role={authorRole} state={authorState} size="sm" />
      </div>
      <div className="swarm-msg__main">
        <header className="swarm-msg__head">
          <button type="button" className="swarm-msg__author" data-agent={message.agent} title={`Reply to @${message.agent}`} onClick={() => onInsertMention(message.agent)}>@{message.agent}</button>
          {recipients.length > 0 && <><span className="swarm-msg__arrow" aria-hidden="true">→</span><span className="swarm-msg__recipients">{recipients.join(' ')}</span></>}
          {(hasCustomChannels || message.channel !== 'main') && (
            <button type="button" className="swarm-msg__channel" title={`Filter channel #${message.channel}`} onClick={() => onSelectChannel(message.channel)}>#{message.channel}</button>
          )}
          {message.broadcast && <span className="swarm-badge swarm-badge--broadcast">@all</span>}
          <span className="swarm-msg__spacer" />
          <button type="button" className="swarm-msg__seq" title={`Reference #${message.seq}`} onClick={() => onInsertSeqRef(message.seq)}>#{message.seq}</button>
          {message.time && <><span className="swarm-msg__sep" aria-hidden="true">·</span><time className="swarm-msg__time" dateTime={message.time} title={message.time}>{formatSwarmShortTime(message.time)}</time></>}
        </header>
        <div className="swarm-msg__body">{renderedBody}</div>
        {preview.foldable && (
          <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs swarm-msg__fold" aria-expanded={isExpanded} aria-label={isExpanded ? `Show less of message #${message.seq}` : `Show more of message #${message.seq}`} onClick={() => onToggleExpandMessage?.(message.seq)}>
            {isExpanded ? 'Show less' : `Show more · ${preview.displayLines} lines`}
          </button>
        )}
      </div>
    </article>
  )
}

function renderSwarmBoardPostInline(props: SwarmBoardPostRowProps): ReactElement {
  const preview = previewSwarmMessage(props.message.text)
  const text = !preview.foldable || props.expanded ? props.message.text : preview.preview
  return renderSwarmBoardPostArticle(props, preview, renderSwarmMessageText(text, { onMentionClick: props.onInsertMention, onChannelClick: props.onSelectChannel, onJumpToSeq: props.onJumpToSeq }))
}

const SwarmBoardPostRow = memo(function SwarmBoardPostRow(props: SwarmBoardPostRowProps): ReactElement {
  const { message, expanded, onInsertMention, onSelectChannel, onJumpToSeq } = props
  const preview = useMemo(() => previewSwarmMessage(message.text), [message.text])
  const displayText = !preview.foldable || expanded ? message.text : preview.preview
  const renderedBody = useMemo(
    () => renderSwarmMessageText(displayText, { onMentionClick: onInsertMention, onChannelClick: onSelectChannel, onJumpToSeq }),
    [displayText, onInsertMention, onSelectChannel, onJumpToSeq],
  )
  return renderSwarmBoardPostArticle(props, preview, renderedBody)
})

interface SwarmMemberRowProps {
  readonly member: SwarmMemberSnapshot
  readonly insight?: SwarmMemberInsight
  readonly online: boolean
  readonly busy: boolean
  readonly modelFormOpen: boolean
  readonly killArmed?: boolean
  readonly models: readonly ModelChoice[]
  readonly modelsLoading: boolean
  readonly customDraft: string
  readonly modelAnchorRef?: RefObject<HTMLElement | null>
  readonly onInsertMention: (name: string) => void
  readonly onSelectTab?: (tab: SwarmSurfaceTab) => void
  readonly onInspectMember?: (name: string) => void
  readonly onArmKill?: (name: string) => void
  readonly onCancelArmKill?: () => void
  readonly onKillMember: (name: string) => void
  readonly onToggleModelSwitch: (member: SwarmMemberSnapshot) => void
  readonly onPickModel?: (member: SwarmMemberSnapshot, modelId: string) => void
  readonly onChangeModelDraft: (name: string, value: string) => void
  readonly onSubmitModelSwitch: (member: SwarmMemberSnapshot, event?: FormEvent) => void
  readonly onCancelModelSwitch: () => void
}

const MUTED_STATE_COPY: Record<string, string> = { waiting: 'Standing by', stopped: 'Paused · Wakes on mention', killed: 'Stopped' }

function renderSwarmMemberRow({
  member, insight, online, busy, modelFormOpen, killArmed = false, models, modelsLoading, customDraft, modelAnchorRef,
  onInsertMention, onSelectTab, onInspectMember, onArmKill, onCancelArmKill, onKillMember, onToggleModelSwitch, onPickModel, onChangeModelDraft, onSubmitModelSwitch, onCancelModelSwitch,
}: SwarmMemberRowProps): ReactElement {
  const stateLabel = stateLabelOf(member)
  const isKilled = member.killed || member.state === 'killed'
  const canKill = !isKilled && member.role !== 'coordinator'
  const canSwitch = canSwitchMemberModel(member)
  const isHelper = Boolean(member.added_by && member.added_by !== 'coordinator' && member.role !== 'coordinator')
  const customChannels = member.channels.filter(ch => ch !== 'main' && ch !== '*')
  const latestSnippet = insight?.latestSnippet ?? ''
  const briefTitle = insight?.briefTitle ?? ''

  return (
    <div key={member.name} role="listitem" className={`swarm-member${isHelper ? ' swarm-member--helper' : ''}${member.role === 'coordinator' ? ' swarm-member--coordinator' : ''}${modelFormOpen || killArmed ? ' is-picker-open' : ''}`} data-state={stateLabel} data-role={member.role}>
      <div className="swarm-member__avatar">
        <SwarmAvatarTile name={member.name} role={member.role} state={member.error ? 'error' : member.state} size="md" showDot dotState={stateLabel} showSleep={stateLabel === 'waiting' && member.role !== 'coordinator'} active={stateLabel === 'working'} />
      </div>
      <div className="swarm-member__content">
        <div className="swarm-member__top">
          <button type="button" className="swarm-member__name" title={`Mention @${member.name} in board composer`} onClick={() => { onInsertMention(member.name); onSelectTab?.('board') }}>@{member.name}</button>
          {member.role !== 'worker' && <span className="swarm-role" data-role={member.role}>{roleLabelOf(member.role)}</span>}
          {member.role === 'coordinator' && stateLabel === 'working' && <span className="swarm-member__live-tag">· Working</span>}
          {isHelper && <span className="swarm-member__lineage is-helper" title={`Helper spawned by @${member.added_by}`}>↳ helper of @{member.added_by}</span>}
          {!isHelper && member.role !== 'coordinator' && briefTitle && <span className="swarm-member__brief" title={briefTitle}>{briefTitle}</span>}
          <span className="swarm-member__spacer" />
          <div className="swarm-member__right-meta">
            {canSwitch ? (
              <button
                ref={el => { if (modelFormOpen && modelAnchorRef && el) modelAnchorRef.current = el }}
                type="button"
                className={`swarm-member__model swarm-member__model--btn${modelFormOpen ? ' is-open' : ''}`}
                title={member.model ? `Model: ${member.model} (click to switch)` : 'Click to switch model'}
                aria-label={`Switch model for ${member.name}`}
                aria-haspopup="dialog"
                aria-expanded={modelFormOpen}
                disabled={!online || busy}
                onClick={e => { if (modelAnchorRef) modelAnchorRef.current = e.currentTarget; onToggleModelSwitch(member) }}
              >
                <span>{member.model_display_name || member.model || 'Switch model'}</span>
                <Icon name="caretDown" size={9} />
              </button>
            ) : (member.model_display_name || member.model) ? (
              <span className="swarm-member__model" title={member.model}>{member.model_display_name || member.model}</span>
            ) : null}
            {member.last_post_seq !== undefined && <><span className="swarm-member__seq-sep" aria-hidden="true">·</span><span className="swarm-member__seq-tag">#{member.last_post_seq}</span></>}
          </div>
        </div>

        {member.current_activity && stateLabel === 'working' ? (
          <div className="swarm-member__activity" title={member.current_activity}>{member.current_activity}</div>
        ) : latestSnippet ? (
          <div className="swarm-member__preview" title={latestSnippet}>{latestSnippet}</div>
        ) : (
          <div className="swarm-member__preview swarm-member__preview--muted">{MUTED_STATE_COPY[stateLabel] ?? 'Ready'}</div>
        )}

        <div className="swarm-member__meta">
          <span className="swarm-seq-meta">read #{member.last_read_seq}{member.last_post_seq !== undefined ? ` · posted #${member.last_post_seq}` : ''}</span>
          <span className="swarm-workspace" data-workspace={member.workspace} title={member.workspace_path || `Workspace mode: ${member.workspace}`}>{workspaceBadgeLabel(member.workspace)}</span>
          <span className="swarm-state" data-state={stateLabel}>{stateLabel}</span>
          {customChannels.map(ch => <span key={ch} className="swarm-chip swarm-chip--channel">#{ch}</span>)}
          <span className="swarm-member__spacer" />
          <div className="swarm-member__actions">
            {member.role !== 'coordinator' && onInspectMember && (
              <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs" aria-label={`Inspect ${member.name}`} onClick={() => onInspectMember(member.name)}>Inspect</button>
            )}
            {canKill && renderKillControls({
              armed: killArmed,
              disabled: !online || busy,
              confirmAria: `Confirm stop ${member.name}`,
              cancelAria: `Cancel stop ${member.name}`,
              idleAria: `Kill ${member.name}`,
              idleLabel: 'Stop',
              onConfirm: () => onKillMember(member.name),
              ...(onCancelArmKill ? { onCancel: onCancelArmKill } : {}),
              onArm: () => (onArmKill ? onArmKill(member.name) : onKillMember(member.name)),
            })}
          </div>
        </div>

        {member.error && <p className="swarm-member__error" role="alert">{member.error}</p>}

        {modelFormOpen && (
          <SwarmModelPicker
            member={member} models={models} modelsLoading={modelsLoading} online={online} busy={busy} customDraft={customDraft}
            {...(modelAnchorRef ? { anchorRef: modelAnchorRef } : {})}
            onPickModel={id => { if (onPickModel) onPickModel(member, id); else { onChangeModelDraft(member.name, id); onSubmitModelSwitch(member) } }}
            onChangeCustomDraft={v => onChangeModelDraft(member.name, v)}
            onSubmitCustom={e => onSubmitModelSwitch(member, e)}
            onClose={onCancelModelSwitch}
          />
        )}
      </div>
    </div>
  )
}

const SwarmMemberRow = memo(function SwarmMemberRow(props: SwarmMemberRowProps): ReactElement {
  return renderSwarmMemberRow(props)
})

function moveSwarmTab(e: KeyboardEvent<HTMLDivElement>): void {
  if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
  const tabs = [...e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
  const cur = tabs.findIndex(t => t === e.target)
  if (cur < 0 || tabs.length < 2) return
  let next: number
  switch (e.key) {
    case 'Home': next = 0; break
    case 'End': next = tabs.length - 1; break
    case 'ArrowLeft': next = (cur + tabs.length - 1) % tabs.length; break
    case 'ArrowRight': next = (cur + 1) % tabs.length; break
    case 'ArrowUp':
    case 'ArrowDown':
      if (tabs.length !== 4 || tabs[0]?.offsetTop === tabs[2]?.offsetTop || !tabs[0]?.classList.contains('swarm-tab')) return
      next = (cur + 2) % tabs.length; break
    default: return
  }
  e.preventDefault()
  e.stopPropagation()
  tabs[next]?.focus()
  tabs[next]?.click()
}

const QUICK_FILTERS: readonly { readonly id: SwarmBoardQuickFilter; readonly label: string }[] = [
  { id: 'all', label: 'All' }, { id: 'mentions', label: '@mentions' }, { id: 'done', label: '[done]' }, { id: 'stall', label: '[stall]' },
]

export function SwarmBoardView(props: SwarmBoardViewProps): ReactElement {
  const {
    status, channels, members, counts, messages, visibleMessages, visibleMessageLimit, onShowEarlierMessages,
    memoizeRows = false, models, modelsLoading = false, online, loading, busyAction, error,
    activeTab = 'overview', isSplitView = false, boardRef, armedKillTarget = null, onArmKill, onCancelArmKill,
    initialGraphMode, selectedChannel, highlightedSeq, expandedSeqs, memberFilter = 'all', memberQuery = '',
    boardQuery = '', boardFilter = 'all', boardFilterOpen = false, feedbackOpen, feedbackDraft, postDraft,
    mentionIndex = 0, mentionsDismissed = false, switchingMember, modelDrafts, inspectedMember = '',
    inspectResult = null, inspectLoading = false, feedRef, showJumpLatest = false, unseenLatestCount = 0,
    onFeedScroll, onJumpToLatest, composerInputRef, modelAnchorRef, onSelectTab, onRefresh, onStopAll,
    onChangeFeedbackDraft, onSubmitFeedback, onCloseFeedback, onSelectChannel, onInsertMention,
    onPickMentionCandidate, onMoveMentionIndex, onDismissMentions, onInsertSeqRef, onJumpToSeq,
    onToggleExpandMessage, onChangeMemberFilter, onChangeMemberQuery, onChangeBoardQuery, onChangeBoardFilter,
    onToggleBoardFilterOpen, onKillMember, onInspectMember, onCloseInspect, onToggleModelSwitch, onPickModel,
    onChangeModelDraft, onSubmitModelSwitch, onCancelModelSwitch, onChangePostDraft, onSubmitPost,
  } = props

  const postChannel = selectedChannel === '*' ? 'main' : selectedChannel
  const postChannelArchived = channels.find(e => e.name === postChannel)?.archived === true
  const allTabStop = selectedChannel === '*' || !channels.some(ch => ch.name === selectedChannel)
  const hasCustomChannels = channels.some(ch => ch.name !== 'main' || ch.archived)
  const title = status?.title.trim() || 'Immortals'
  const overview = status?.overview ?? null
  const idle = !status?.active && !members.length && !messages.length && !overview?.markdown.trim() && !inspectedMember

  if (idle && activeTab === 'overview' && !props.externalAcp) {
    return (
      <section ref={boardRef} className="swarm-board" data-tab="overview" aria-label="Immortals Board">
        <div className="team-start">
          <header>
            <span>{loading ? 'Checking team status…' : !online ? 'Offline' : error ? 'Status unavailable' : 'Immortals ready'}</span>
            <button type="button" className="rsec__icon" aria-label="Refresh Immortals Board" title="Refresh team status" disabled={!online || loading} onClick={onRefresh}><Icon name="retry" size={14} /></button>
          </header>
          {error && <p className="studio-error" role="alert">{error}</p>}
          <ImmortalsDraft online={online} onPrepared={() => props.onPrepared?.()} />
        </div>
      </section>
    )
  }

  const summary = overview?.summary?.trim()
  const firstHeading = overview?.markdown.trimStart().match(/^#{1,6}[ \t]+([^\n]+)/)?.[1]?.trim()
  const boardSelected = activeTab === 'board' || (isSplitView && activeTab === 'members')
  const hasNarrator = members.some(m => m.role === 'narrator' && !m.killed)
  const showNarratorFeedback = Boolean(hasNarrator || overview?.markdown.trim() || feedbackOpen)
  const mentionCandidates = !postChannelArchived && !mentionsDismissed ? swarmMentionCandidates(postDraft, members) : []
  const activeMentionIndex = mentionCandidates.length > 0 ? ((mentionIndex % mentionCandidates.length) + mentionCandidates.length) % mentionCandidates.length : 0
  const openMemberForInspect = inspectedMember ? (members.find(m => m.name === inspectedMember) ?? inspectResult?.member) : undefined
  // Keep the feed, drafts and scroll positions mounted across tab changes.
  const showBoard = !openMemberForInspect && boardSelected
  const showMembers = !openMemberForInspect && (activeTab === 'members' || (isSplitView && activeTab === 'board'))

  const memberByName = new Map<string, SwarmMemberSnapshot>()
  for (const m of members) memberByName.set(m.name, m)
  const memberInsights = buildMemberInsights(members, messages)

  const showMemberFilter = members.length > 8
  const filteredMembers = showMemberFilter
    ? filterSwarmMembers(members, memberFilter, memberQuery)
    : memberQuery.trim() ? filterSwarmMembers(members, 'all', memberQuery) : members
  const retiredCount = counts.killed + counts.stopped

  const activeCommandMembers: SwarmMemberSnapshot[] = []
  const standingByMembers: SwarmMemberSnapshot[] = []
  const retiredMembers: SwarmMemberSnapshot[] = []
  for (const m of filteredMembers) {
    const isRetired = m.killed || m.state === 'killed' || m.state === 'stopped'
    if (m.role === 'coordinator' || (!isRetired && m.state === 'working')) activeCommandMembers.push(m)
    else if (isRetired) retiredMembers.push(m)
    else standingByMembers.push(m)
  }

  const coordinatorMember = members.find(m => m.role === 'coordinator') ?? null
  const workerMembers = members.filter(m => m.role !== 'coordinator')
  const runningWorkers = workerMembers.filter(m => !m.killed && m.state === 'working')
  const completedWorkers = workerMembers.filter(m => memberInsights.get(m.name)?.done === true)
  const threadGroupMap = new Map<string, SwarmMemberSnapshot[]>()
  for (const w of workerMembers) {
    const raw = w.group?.trim()
    const key = raw ? `${raw.slice(0, 1).toUpperCase()}${raw.slice(1)}` : 'Tasks'
    const bucket = threadGroupMap.get(key)
    if (bucket) bucket.push(w)
    else threadGroupMap.set(key, [w])
  }
  const threadGroups = [...threadGroupMap.entries()].filter(([, ws]) => ws.some(w => w.killed || w.state !== 'working'))

  const isBoardFiltering = Boolean(boardQuery.trim()) || boardFilter !== 'all'
  const filteredBoardMessages = isBoardFiltering ? visibleMessages.filter(m => matchesBoardQuery(m, boardQuery, boardFilter)) : visibleMessages
  const effectiveMessageLimit = isBoardFiltering ? Math.max(filteredBoardMessages.length, visibleMessageLimit ?? SWARM_BOARD_TAIL_LIMIT) : (visibleMessageLimit ?? SWARM_BOARD_TAIL_LIMIT)
  const hiddenEarlierCount = Math.max(0, filteredBoardMessages.length - effectiveMessageLimit)
  const windowedMessages = hiddenEarlierCount > 0 ? filteredBoardMessages.slice(hiddenEarlierCount) : filteredBoardMessages
  const liveBadge = swarmLiveBadgeState(online, status, counts)
  const busy = Boolean(busyAction)

  const renderMemberList = (list: readonly SwarmMemberSnapshot[]): ReactElement[] => list.map(member => {
    const insight = memberInsights.get(member.name)
    const rowProps: SwarmMemberRowProps = {
      member, ...(insight ? { insight } : {}), online, busy,
      modelFormOpen: showMembers && canSwitchMemberModel(member) && switchingMember === member.name,
      killArmed: armedKillTarget === member.name,
      models, modelsLoading, customDraft: modelDrafts[member.name] ?? '',
      ...(modelAnchorRef ? { modelAnchorRef } : {}),
      onInsertMention, ...(onSelectTab ? { onSelectTab } : {}), ...(onInspectMember ? { onInspectMember } : {}),
      ...(onArmKill ? { onArmKill } : {}), ...(onCancelArmKill ? { onCancelArmKill } : {}),
      onKillMember, onToggleModelSwitch, ...(onPickModel ? { onPickModel } : {}),
      onChangeModelDraft, onSubmitModelSwitch, onCancelModelSwitch,
    }
    return memoizeRows ? <SwarmMemberRow key={member.name} {...rowProps} /> : renderSwarmMemberRow(rowProps)
  })

  const memberFilterOptions: readonly { readonly id: SwarmMemberFilter; readonly label: string; readonly count: number }[] = [
    { id: 'all', label: 'All', count: members.length },
    { id: 'active', label: 'Active', count: counts.working },
    { id: 'waiting', label: 'Waiting', count: counts.waiting },
    { id: 'retired', label: 'Retired', count: retiredCount },
  ]

  return (
    <section ref={boardRef} className="swarm-board" data-tab={activeTab} data-split={isSplitView ? 'true' : undefined} data-inspecting={openMemberForInspect ? 'true' : undefined} aria-label="Immortals Board">
      <header className="swarm-board__header">
        <div className="swarm-board__title-row">
          <h3 className="swarm-board__title" title={title}>{title}</h3>
          <span className="swarm-board__header-spacer" />
          <div className="swarm-board__controls">
            <span className="swarm-board__live" data-live={liveBadge.live ? 'true' : undefined} data-status={liveBadge.label.toLowerCase()} aria-label={liveBadge.ariaLabel}>
              <span className="swarm-board__live-dot" aria-hidden="true" />
              <span>{liveBadge.label}</span>
            </span>
            <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs swarm-board__icon-btn" aria-label="Refresh Immortals Board" title={status?.head ? `Refresh Immortals status and board · Latest message #${status.head}` : 'Refresh Immortals status and board'} disabled={!online || busy} onClick={onRefresh}>
              <Icon name="retry" size={12} />
            </button>
            {counts.livingWorkers > 0 && renderKillControls({
              armed: armedKillTarget === 'all',
              disabled: !online || busy || counts.livingWorkers === 0,
              confirmAria: 'Confirm stop all Immortals workers',
              cancelAria: 'Cancel stop all Immortals workers',
              idleAria: 'Stop all Immortals workers',
              idleLabel: 'Stop all',
              confirmTitle: 'Permanently stop all living workers and delete their share/branch workspaces',
              idleTitle: counts.livingWorkers > 0 ? 'Stop all living workers permanently' : 'No living workers to stop',
              confirmClass: 'swarm-btn swarm-btn--xs swarm-btn--danger swarm-board__stop-btn',
              idleClass: `swarm-btn swarm-btn--xs ${counts.livingWorkers > 0 ? 'swarm-btn--danger' : 'swarm-btn--ghost'} swarm-board__stop-btn`,
              withStopIcon: true,
              onConfirm: onStopAll,
              ...(onCancelArmKill ? { onCancel: onCancelArmKill } : {}),
              onArm: () => (onArmKill ? onArmKill('all') : onStopAll()),
            })}
          </div>
        </div>

        {armedKillTarget === 'all' && counts.livingWorkers > 0 && (
          <p className="team-stop-warning" role="alert">Stopping all workers permanently deletes their share and branch workspaces.</p>
        )}
        <div className="swarm-board__bar">
          <div className="swarm-tabs" role="tablist" aria-label="Immortals views" onKeyDown={moveSwarmTab}>
            <button type="button" role="tab" aria-selected={activeTab === 'overview'} tabIndex={activeTab === 'overview' ? 0 : -1} className={`swarm-tab${activeTab === 'overview' ? ' is-selected' : ''}`} onClick={() => { onCloseInspect?.(); onSelectTab?.('overview') }}>
              <span>Overview</span>
              {overview?.markdown.trim() && <span className="swarm-tab__dot" aria-hidden="true" />}
            </button>
            <button type="button" role="tab" aria-selected={boardSelected} tabIndex={boardSelected ? 0 : -1} className={`swarm-tab${boardSelected ? ' is-selected' : ''}`} onClick={() => { onCloseInspect?.(); onSelectTab?.('board') }}>
              <span>{isSplitView ? 'Board & Members' : 'Board'}</span>
              {messages.length > 0 && <span className="swarm-tab__count">{messages.length}</span>}
            </button>
            {!isSplitView && (
              <button type="button" role="tab" aria-selected={activeTab === 'members'} tabIndex={activeTab === 'members' ? 0 : -1} className={`swarm-tab${activeTab === 'members' ? ' is-selected' : ''}`} onClick={() => { onCloseInspect?.(); onSelectTab?.('members') }}>
                <span>Members</span>
                {members.length > 0 && <span className="swarm-tab__count">{members.length}</span>}
              </button>
            )}
            <button type="button" role="tab" aria-selected={activeTab === 'graph'} tabIndex={activeTab === 'graph' ? 0 : -1} className={`swarm-tab${activeTab === 'graph' ? ' is-selected' : ''}`} onClick={() => { onCloseInspect?.(); onSelectTab?.('graph') }}>
              <span>Graph</span>
            </button>
          </div>
        </div>
      </header>

      {(loading || busy) && (
        <div className="swarm-board__status" role="status" aria-live="polite">
          <span className="studio-spinner" aria-hidden="true" />
          <span>{busy ? 'Updating Immortals…' : 'Syncing Immortals…'}</span>
        </div>
      )}
      {error && <p className="swarm-board__error studio-error" role="alert">{error}</p>}

      {openMemberForInspect && (
        <SwarmMemberInspector
          member={openMemberForInspect}
          inspect={inspectResult && inspectResult.member.name === openMemberForInspect.name ? inspectResult : null}
          loading={inspectLoading} online={online} busyAction={busyAction} models={models} modelsLoading={modelsLoading}
          switchingMember={switchingMember} modelDrafts={modelDrafts} armedKillTarget={armedKillTarget}
          {...(onArmKill ? { onArmKill } : {})} {...(onCancelArmKill ? { onCancelArmKill } : {})}
          onBack={() => onCloseInspect?.()} onKillMember={onKillMember} onToggleModelSwitch={onToggleModelSwitch}
          {...(onPickModel ? { onPickModel } : {})} onChangeModelDraft={onChangeModelDraft} onSubmitModelSwitch={onSubmitModelSwitch} onCancelModelSwitch={onCancelModelSwitch}
        />
      )}

      {activeTab === 'graph' && !openMemberForInspect && (
        <section className="swarm-board__graph" data-pane="graph" aria-label="Immortals graph">
          <SwarmGraph status={status} messages={messages} {...(initialGraphMode ? { initialMode: initialGraphMode } : {})} {...(onInspectMember ? { onInspectMember } : {})} />
        </section>
      )}

      <section className="swarm-board__overview" data-pane="overview" aria-label="Narrator overview" hidden={!!openMemberForInspect || activeTab !== 'overview'}>
        <div className="swarm-board__overview-scroll">
          {members.length === 0 && !overview?.markdown.trim() ? (
            <div className="swarm-ov-card swarm-ov-card--empty">
              <SwarmAvatarTile name="coordinator" role="coordinator" state="waiting" size="lg" />
              <div className="swarm-ov-empty__copy">
                <h4 className="swarm-ov-empty__title">Immortals ready</h4>
                <p className="swarm-ov-empty__sub">Run <code>/immortals &lt;task&gt;</code> in chat to dispatch parallel workers on a shared board.</p>
              </div>
            </div>
          ) : (
            <div className="swarm-ov-stack">
              {members.length > 0 && (
                <div className="team-progress">
                  <div className="team-progress__summary">
                    {workerMembers.length > 0 ? (
                      <span className="swarm-ov-progress__label"><strong>{completedWorkers.length} of {workerMembers.length}</strong> tasks done</span>
                    ) : <span>Coordinator only</span>}
                    <span className="swarm-board__counts" aria-label="Member status counts">
                      {counts.working > 0 && <span className="swarm-count" data-tone="working"><strong>{counts.working}</strong> active</span>}
                      {counts.waiting > 0 && <span className="swarm-count" data-tone="waiting"><strong>{counts.waiting}</strong> waiting</span>}
                      {counts.stopped > 0 && <span className="swarm-count" data-tone="stopped"><strong>{counts.stopped}</strong> stopped</span>}
                      {counts.killed > 0 && <span className="swarm-count" data-tone="killed"><strong>{counts.killed}</strong> killed</span>}
                    </span>
                  </div>
                  {workerMembers.length > 0 && <progress aria-label="Workers reporting completion" value={completedWorkers.length} max={workerMembers.length} />}
                </div>
              )}

              {runningWorkers.length > 0 && (
                <div className="swarm-ov-card swarm-ov-card--running">
                  <div className="swarm-ov-card__head swarm-ov-card__head--static">
                    <span className="swarm-ov-dot swarm-ov-dot--working" aria-hidden="true" />
                    <span className="swarm-ov-card__title">Running</span>
                    <span className="swarm-ov-card__count">{runningWorkers.length}</span>
                  </div>
                  <div className="swarm-ov-list">
                    {runningWorkers.map(w => {
                      const insight = memberInsights.get(w.name)
                      const headline = insight?.briefTitle || w.current_activity || `@${w.name}`
                      const snippet = [w.current_activity, insight?.latestSnippet].find(t => t && t !== headline)
                      return (
                        <button key={w.name} type="button" className="swarm-ov-task-row" onClick={() => onInspectMember?.(w.name)}>
                          <div className="swarm-ov-task-row__top">
                            <span className="swarm-ov-spin" aria-hidden="true"><Icon name="spinner" size={14} /></span>
                            <span className="swarm-ov-task-row__title">{headline}</span>
                            <OverviewAssignee worker={w} />
                          </div>
                          {snippet && <p className="swarm-ov-task-row__snippet">{snippet}</p>}
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}

              {threadGroups.length > 0 && (
                <div className="swarm-ov-section">
                  {threadGroupMap.size > 1 && <h4 className="swarm-ov-section-title">Threads</h4>}
                  <div className="swarm-ov-threads">
                    {threadGroups.map(([groupName, gw]) => {
                      const doneInGroup = gw.filter(w => memberInsights.get(w.name)?.done === true).length
                      const workingInGroup = gw.some(w => !w.killed && w.state === 'working')
                      const nonRunning = gw.filter(w => w.killed || w.state !== 'working')
                      const allDone = doneInGroup === gw.length
                      const pct = Math.round((doneInGroup / gw.length) * 100)
                      const singleGroup = threadGroupMap.size === 1 && groupName === 'Tasks'
                      return (
                        <details key={groupName} open={!allDone} className="swarm-ov-card swarm-ov-thread">
                          <summary className="swarm-ov-card__head">
                            <span className={`swarm-ov-dot${workingInGroup ? ' swarm-ov-dot--working' : allDone ? ' swarm-ov-dot--done' : ''}`} aria-hidden="true" />
                            <span className="swarm-ov-card__title">{singleGroup && allDone ? 'Completed tasks' : groupName}</span>
                            {singleGroup ? <span className="swarm-ov-card__count">{nonRunning.length}</span> : (
                              <span className="swarm-ov-thread__progress">
                                <span className="swarm-ov-bar" aria-hidden="true"><span className="swarm-ov-bar__fill" data-working={workingInGroup || undefined} style={{ width: `${pct}%` }} /></span>
                                <span className="swarm-ov-thread__frac">{doneInGroup}/{gw.length}</span>
                              </span>
                            )}
                            <span className="swarm-ov-caret" aria-hidden="true"><Icon name="caretDown" size={12} /></span>
                          </summary>
                          <div className="swarm-ov-card__body">
                            <div className="swarm-ov-list">
                              {nonRunning.map(w => {
                                const insight = memberInsights.get(w.name)
                                const isDone = insight?.done === true
                                const headline = insight?.briefTitle || w.current_activity || insight?.latestSnippet || `@${w.name}`
                                return (
                                  <button key={w.name} type="button" className="swarm-ov-task-row swarm-ov-task-row--compact" title={headline} aria-label={`Inspect @${w.name}, ${isDone ? 'done' : stateLabelOf(w)}. ${headline}`} onClick={() => onInspectMember?.(w.name)}>
                                    <div className="swarm-ov-task-row__top">
                                      {isDone ? <span className="swarm-ov-check" aria-hidden="true"><Icon name="checkCircle" size={14} /></span> : <span className="swarm-ov-idle-ring" aria-hidden="true" />}
                                      <span className="swarm-ov-task-row__title">{headline}</span>
                                      <OverviewAssignee worker={w} {...(isDone ? {} : { status: stateLabelOf(w) })} />
                                    </div>
                                  </button>
                                )
                              })}
                            </div>
                          </div>
                        </details>
                      )
                    })}
                  </div>
                </div>
              )}

              {overview?.markdown.trim() && (
                <div className="swarm-ov-card swarm-ov-card--doc">
                  <article className="artdoc swarm-overview-doc">
                    <header className="artdoc__head swarm-overview-doc__head">
                      <div className="artdoc__chips">
                        {overview.author && <span className="artdoc__chip">@{overview.author}</span>}
                        {overview.updated_at && <span className="artdoc__chip" title={overview.updated_at}>{formatSwarmShortTime(overview.updated_at)}</span>}
                      </div>
                      {summary && summary !== firstHeading && summary !== overview.markdown.trim() && <p className="swarm-board__overview-summary">{summary}</p>}
                    </header>
                    <Markdown text={overview.markdown} className="artdoc__body swarm-board__overview-md" />
                  </article>
                </div>
              )}

              {members.length > 0 && (
                <div className="swarm-ov-section">
                  <h4 className="swarm-ov-section-title">The team</h4>
                  {coordinatorMember && (
                    <button type="button" className="swarm-ov-card swarm-ov-coord" onClick={() => onSelectTab?.('members')}>
                      <SwarmAvatarTile name={coordinatorMember.name} role="coordinator" state={coordinatorMember.error ? 'error' : coordinatorMember.state} size="lg" showDot dotState={stateLabelOf(coordinatorMember)} active={coordinatorMember.state === 'working'} />
                      <div className="swarm-ov-coord__body">
                        <div className="swarm-ov-coord__name">Coordinator</div>
                        <div className="swarm-ov-coord__sub">{coordinatorMember.current_activity || memberInsights.get(coordinatorMember.name)?.latestSnippet || coordinatorMember.model_display_name || coordinatorMember.model}</div>
                      </div>
                    </button>
                  )}
                  {workerMembers.length > 0 && (
                    <div className="swarm-ov-roster" role="list" aria-label="Immortals team tiles">
                      <div role="listitem">
                        <button type="button" className="swarm-ov-tile" title="View all members" onClick={() => onSelectTab?.('members')}>
                          <span className="swarm-avatar-tile swarm-avatar-tile--tile swarm-avatar-tile--all" aria-hidden="true">
                            <span className="swarm-avatar-cluster">
                              {(['coordinator', 'worker', 'verifier', 'narrator'] as const).map(r => <SimurghSprite key={r} role={r} state="waiting" size={11} animate={false} />)}
                            </span>
                          </span>
                          <span className="swarm-ov-tile__label">All</span>
                        </button>
                      </div>
                      {workerMembers.map(w => {
                        const st = stateLabelOf(w)
                        const isWorking = !w.killed && w.state === 'working'
                        return (
                          <div key={w.name} role="listitem">
                            <button type="button" className={`swarm-ov-tile${isWorking ? ' is-working' : ''}`} title={`@${w.name} (${st}) · Click to inspect`} onClick={() => onInspectMember?.(w.name)}>
                              <SwarmAvatarTile name={w.name} role={w.role} state={w.error ? 'error' : w.state} size="tile" showSleep={st === 'waiting'} showDot={isWorking} dotState={st} active={isWorking} />
                              <span className="swarm-ov-tile__label">@{w.name}</span>
                            </button>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}

              {!overview?.markdown.trim() && members.length > 0 && (
                <p className="swarm-board__overview-empty">
                  {hasNarrator ? 'Waiting for @narrator to publish the first overview…' : 'No narrator overview yet. The Board shows team messages. Select a member to inspect their work.'}
                </p>
              )}
            </div>
          )}
        </div>

        {showNarratorFeedback && (
          <form className="swarm-board__feedback-form" aria-label="Feedback to Narrator" onSubmit={onSubmitFeedback}>
            <div className="swarm-pill-composer">
              <input
                type="text" className="swarm-input swarm-pill-composer__input" aria-label="Narrator feedback message" placeholder="Feedback to narrator…" value={feedbackDraft} disabled={!online || busy}
                onChange={e => onChangeFeedbackDraft(e.target.value)}
                onKeyDown={(e: KeyboardEvent<HTMLInputElement>) => {
                  if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); if (feedbackDraft) onChangeFeedbackDraft(''); onCloseFeedback() }
                }}
              />
              <button type="submit" className="swarm-btn swarm-btn--primary swarm-pill-composer__send" aria-label="Send narrator feedback" title="Send feedback to narrator" disabled={!online || busy || !feedbackDraft.trim()}><Icon name="arrowUp" size={13} /></button>
            </div>
          </form>
        )}
      </section>

      <div className="swarm-board__main" hidden={!showBoard && !showMembers}>
        <section className="swarm-board__roster" data-pane="members" aria-label="Member roster" hidden={!showMembers}>
          <header className="swarm-board__section-head">
            <span>Members</span>
            <span className="swarm-muted">{filteredMembers.length !== members.length ? `${filteredMembers.length} / ${members.length}` : members.length}</span>
          </header>

          {showMemberFilter ? (
            <div className="swarm-board__channels swarm-roster__filters" role="search" aria-label="Filter Immortals members">
              <div className="swarm-filter-pills" role="group" aria-label="Member status filter">
                {memberFilterOptions.map(opt => (
                  <button key={opt.id} type="button" aria-pressed={memberFilter === opt.id} className={`swarm-filter-pill${memberFilter === opt.id ? ' is-selected' : ''}`} onClick={() => onChangeMemberFilter?.(opt.id)}>
                    <span>{opt.label}</span>
                    <span className="swarm-tab__count">{opt.count}</span>
                  </button>
                ))}
              </div>
              <label className="swarm-searchbar swarm-searchbar--compact">
                <Icon name="search" size={12} />
                <input type="search" className="swarm-searchbar__input" aria-label="Filter members" placeholder="Filter members…" spellCheck={false} value={memberQuery} onChange={e => onChangeMemberQuery?.(e.target.value)} />
              </label>
            </div>
          ) : members.length > 0 ? (
            <div className="swarm-board__searchrow">
              <label className="swarm-searchbar">
                <Icon name="search" size={13} />
                <input type="search" className="swarm-searchbar__input" aria-label="Search members" placeholder="Search members" spellCheck={false} value={memberQuery} onChange={e => onChangeMemberQuery?.(e.target.value)} />
              </label>
            </div>
          ) : null}

          {members.length === 0 ? (
            <p className="swarm-board__empty">No active Immortals run in this session yet. Run <code>/immortals &lt;task&gt;</code> in the composer to coordinate workers on a shared board.</p>
          ) : filteredMembers.length === 0 ? (
            <div className="swarm-board__empty swarm-board__empty--row">
              <span>No members match the current filter.</span>
              <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs" onClick={() => { onChangeMemberFilter?.('all'); onChangeMemberQuery?.('') }}>Clear filter</button>
            </div>
          ) : (
            <div className="swarm-board__members" role="list">
              {activeCommandMembers.length > 0 && renderMemberList(activeCommandMembers)}
              {standingByMembers.length > 0 && (
                <>
                  <div className="swarm-roster__group-head" role="presentation"><span>Standing by</span><span>{standingByMembers.length}</span></div>
                  {renderMemberList(standingByMembers)}
                </>
              )}
              {retiredMembers.length > 0 && (
                <>
                  <div className="swarm-roster__group-head" role="presentation"><span>RETIRED</span><span>{retiredMembers.length}</span></div>
                  {renderMemberList(retiredMembers)}
                </>
              )}
            </div>
          )}
        </section>

        <section className="swarm-board__feed-col" data-pane="board" aria-label="Message board" hidden={!showBoard}>
          <div className="swarm-board__searchrow">
            <label className="swarm-searchbar">
              <Icon name="search" size={13} />
              <input type="search" className="swarm-searchbar__input" aria-label="Search board posts" placeholder="Search board posts" spellCheck={false} value={boardQuery} onChange={e => onChangeBoardQuery?.(e.target.value)} />
            </label>
            <button type="button" className={`swarm-board__filter-btn${boardFilterOpen || boardFilter !== 'all' ? ' is-active' : ''}`} aria-label="Filter board messages" aria-pressed={boardFilterOpen || boardFilter !== 'all'} title="Filter posts" onClick={() => onToggleBoardFilterOpen?.()}>
              <Icon name="listBullets" size={14} />
            </button>
          </div>

          {(boardFilterOpen || boardFilter !== 'all') && (
            <div className="swarm-board__quickfilters" role="group" aria-label="Board post filter">
              {QUICK_FILTERS.map(opt => (
                <button key={opt.id} type="button" aria-pressed={boardFilter === opt.id} className={`swarm-filter-pill${boardFilter === opt.id ? ' is-selected' : ''}`} onClick={() => onChangeBoardFilter?.(opt.id)}>{opt.label}</button>
              ))}
            </div>
          )}

          {hasCustomChannels && (
            <div className="swarm-board__channels" role="tablist" aria-label="Immortals channels" onKeyDown={moveSwarmTab}>
              <button type="button" role="tab" aria-selected={selectedChannel === '*'} tabIndex={allTabStop ? 0 : -1} className={`swarm-channel${selectedChannel === '*' ? ' is-selected' : ''}`} onClick={() => onSelectChannel('*')}>
                <span className="swarm-channel__name">All</span>
                <span className="swarm-channel__count">{messages.length}</span>
              </button>
              {channels.map(ch => {
                const selected = selectedChannel === ch.name
                return (
                  <button key={ch.name} type="button" role="tab" aria-selected={selected} tabIndex={selected ? 0 : -1} data-archived={ch.archived ? 'true' : undefined} className={`swarm-channel${selected ? ' is-selected' : ''}${ch.archived ? ' is-archived' : ''}`} title={`#${ch.name}${ch.topic ? ` — ${ch.topic}` : ''}${ch.archived ? ' (archived)' : ''}`} onClick={() => onSelectChannel(ch.name)}>
                    <span className="swarm-channel__name">#{ch.name}</span>
                    <span className="swarm-channel__count" title={`${ch.subscriber_count} subscribers`}>{ch.subscriber_count}</span>
                    {ch.archived && <span className="swarm-channel__archived">archived</span>}
                  </button>
                )
              })}
            </div>
          )}

          <div className="swarm-board__feed-stage">
            <div className="swarm-board__feed" ref={feedRef} onScroll={onFeedScroll} role="log" aria-live="polite" aria-relevant="additions">
              {filteredBoardMessages.length === 0 ? (
                <p className="swarm-board__empty">{isBoardFiltering ? 'No board messages match your search.' : selectedChannel === '*' ? 'No board messages posted yet.' : `No messages in #${selectedChannel} yet.`}</p>
              ) : (
                <>
                  {hiddenEarlierCount > 0 && (
                    <div className="swarm-board__earlier">
                      <button type="button" className="swarm-btn swarm-btn--ghost swarm-btn--xs" onClick={onShowEarlierMessages}>Show earlier posts ({hiddenEarlierCount})</button>
                    </div>
                  )}
                  {windowedMessages.map(message => {
                    const authorMember = memberByName.get(message.agent)
                    const rowProps: SwarmBoardPostRowProps = {
                      message, ...(authorMember ? { authorMember } : {}), hasCustomChannels,
                      highlighted: highlightedSeq === message.seq, expanded: Boolean(expandedSeqs?.has(message.seq)),
                      onInsertSeqRef, onInsertMention, onSelectChannel, onJumpToSeq,
                      ...(onToggleExpandMessage ? { onToggleExpandMessage } : {}),
                    }
                    return memoizeRows ? <SwarmBoardPostRow key={message.seq} {...rowProps} /> : renderSwarmBoardPostInline(rowProps)
                  })}
                </>
              )}
            </div>
            {onJumpToLatest && <SwarmJumpLatestButton visible={showJumpLatest} unseenCount={unseenLatestCount} onClick={onJumpToLatest} />}
          </div>

          <form className="swarm-board__composer" aria-label="Post to Immortals Board" onSubmit={onSubmitPost}>
            {mentionCandidates.length > 0 && (
              <div id="swarm-mentions-listbox" className="swarm-mentions-pop" role="listbox" aria-label="Mention an Immortals member">
                {mentionCandidates.map((cand, i) => (
                  <button
                    key={cand.name} id={`swarm-mention-${cand.name}`} type="button" role="option" aria-selected={i === activeMentionIndex}
                    className={`swarm-mentions-pop__row${i === activeMentionIndex ? ' is-on' : ''}`}
                    onMouseDown={e => { e.preventDefault(); if (onPickMentionCandidate) onPickMentionCandidate(cand.name); else onInsertMention(cand.name) }}
                  >
                    <span className="swarm-mentions-pop__name">@{cand.name}</span>
                    <span className="swarm-mentions-pop__meta">{cand.detail}</span>
                  </button>
                ))}
              </div>
            )}
            <div className="swarm-pill-composer swarm-board__composer-row">
              {hasCustomChannels && <span className="swarm-board__target-channel" title={`Posting onto #${postChannel}`}>#{postChannel}</span>}
              <textarea
                ref={composerInputRef} rows={1} className="swarm-board__textarea swarm-pill-composer__input" aria-label={`Post message to #${postChannel}`}
                role={mentionCandidates.length > 0 ? 'combobox' : undefined}
                aria-expanded={mentionCandidates.length > 0 ? true : undefined}
                aria-controls={mentionCandidates.length > 0 ? 'swarm-mentions-listbox' : undefined}
                aria-activedescendant={mentionCandidates[activeMentionIndex] ? `swarm-mention-${mentionCandidates[activeMentionIndex]!.name}` : undefined}
                aria-autocomplete={mentionCandidates.length > 0 ? 'list' : undefined}
                placeholder={postChannelArchived ? `Channel #${postChannel} is archived (read-only)` : `Message #${postChannel} (type @ to mention…)`}
                value={postDraft} disabled={!online || busy || postChannelArchived}
                onChange={e => onChangePostDraft(e.target.value)}
                onKeyDown={(e: KeyboardEvent<HTMLTextAreaElement>) => {
                  if (e.nativeEvent.isComposing || e.keyCode === 229) return
                  if (mentionCandidates.length > 0) {
                    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); onMoveMentionIndex?.(e.key === 'ArrowDown' ? 1 : -1, mentionCandidates.length); return }
                    if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
                      const picked = mentionCandidates[activeMentionIndex]
                      if (picked) { e.preventDefault(); if (onPickMentionCandidate) onPickMentionCandidate(picked.name); else onInsertMention(picked.name); return }
                    }
                    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onDismissMentions?.(); return }
                  }
                  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); onSubmitPost() }
                  else if (e.key === 'Escape' && postDraft) { e.preventDefault(); e.stopPropagation() }
                }}
              />
              <button type="submit" className="swarm-btn swarm-btn--primary swarm-pill-composer__send" aria-label="Post message" title="Post message" disabled={!online || busy || postChannelArchived || !postDraft.trim()}><Icon name="arrowUp" size={13} /></button>
            </div>
          </form>
        </section>
      </div>
    </section>
  )
}

export function resolveSwarmBoardModels(
  snap: Pick<Snapshot, 'acpBinding' | 'models'> | undefined,
  overrideModels?: readonly ModelChoice[],
): readonly ModelChoice[] {
  if (overrideModels !== undefined) return overrideModels
  const binding = snap?.acpBinding
  if (isExternalAcpBinding(binding) && binding.models?.length) {
    const provider = binding.name.trim() || binding.provider
    return binding.models.map(o => ({
      id: o.id,
      provider,
      ...(o.name && o.name !== o.id ? { label: o.name } : {}),
      ...(o.description ? { hint: o.description } : {}),
    }))
  }
  return snap?.models ?? []
}

export function SwarmBoard(props: SwarmBoardProps): ReactElement {
  const { snap } = props
  const status = props.status !== undefined ? props.status : (snap?.swarm ?? null)
  const messages = props.messages !== undefined ? props.messages : (snap?.swarmMessages ?? [])
  const externalInspect = props.inspect !== undefined ? props.inspect : (snap?.swarmInspect ?? null)
  const externalAcp = isExternalAcpBinding(snap?.acpBinding)
  const models = useMemo(() => resolveSwarmBoardModels(snap, props.models), [snap?.acpBinding, snap?.models, props.models])
  const online = props.online !== undefined ? props.online : snap ? snap.connection === 'online' : true
  const loading = props.loading !== undefined ? props.loading : Boolean(snap?.swarmLoading)
  const externalError = props.error !== undefined ? props.error : (snap?.swarmError ?? null)
  const actions = props.actions ?? DEFAULT_STORE_ACTIONS

  const [activeTab, setActiveTab] = useState<SwarmSurfaceTab>(props.initialTab ?? 'overview')
  const [selectedChannel, setSelectedChannel] = useState(props.initialChannel ?? '*')
  const [boardQuery, setBoardQuery] = useState('')
  const [boardFilter, setBoardFilter] = useState<SwarmBoardQuickFilter>('all')
  const [boardFilterOpen, setBoardFilterOpen] = useState(false)
  const [feedbackOpen, setFeedbackOpen] = useState(props.initialFeedbackOpen ?? false)
  const [feedbackDraft, setFeedbackDraft] = useState(props.initialFeedbackDraft ?? '')
  const [postDraft, setPostDraft] = useState(props.initialPostDraft ?? '')
  const [mentionIndex, setMentionIndex] = useState(0)
  const [mentionsDismissedFor, setMentionsDismissedFor] = useState('')
  const [switchingMember, setSwitchingMember] = useState(props.initialModelSwitchMember ?? '')
  const [modelDrafts, setModelDrafts] = useState<Readonly<Record<string, string>>>(props.initialModelDrafts ?? {})
  const [inspectedMember, setInspectedMember] = useState(props.initialInspectMember ?? snap?.swarmInspectTarget ?? '')
  const [localInspect, setLocalInspect] = useState<SwarmMemberInspectResult | null>(null)
  const [inspectLoading, setInspectLoading] = useState(false)
  const [busyAction, setBusyAction] = useState('')
  const [localError, setLocalError] = useState('')
  const [highlightedSeq, setHighlightedSeq] = useState<number | null>(null)
  const [expandedSeqs, setExpandedSeqs] = useState<ReadonlySet<number>>(() => new Set(props.initialExpandedSeqs ?? []))
  const [memberFilter, setMemberFilter] = useState<SwarmMemberFilter>(props.initialMemberFilter ?? 'all')
  const [memberQuery, setMemberQuery] = useState(props.initialMemberQuery ?? '')
  const [visibleMessageLimit, setVisibleMessageLimit] = useState(SWARM_BOARD_TAIL_LIMIT)
  const [armedKillTarget, setArmedKillTarget] = useState<string | null>(props.initialArmedKillTarget ?? null)
  const [isSplitView, setIsSplitView] = useState(Boolean(props.initialSplitView))

  const boardRef = useRef<HTMLElement>(null)
  const feedRef = useRef<HTMLDivElement>(null)
  const composerInputRef = useRef<HTMLTextAreaElement>(null)
  const modelAnchorRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    const node = boardRef.current
    if (!node) return
    const update = (): void => { const w = node.getBoundingClientRect().width; if (w > 0) setIsSplitView(w >= 780) }
    update()
    if (typeof ResizeObserver === 'undefined') return
    const obs = new ResizeObserver(update)
    obs.observe(node)
    return () => obs.disconnect()
  }, [])

  useEffect(() => {
    if (!armedKillTarget) return
    const t = setTimeout(() => setArmedKillTarget(null), 6000)
    return () => clearTimeout(t)
  }, [armedKillTarget])

  useEffect(() => {
    if (!snap || props.actions || !online) return
    void store.refreshSwarm()
  }, [snap?.sessionKey, snap?.currentId, online, Boolean(props.actions)])

  useEffect(() => {
    if (!switchingMember || !snap || props.actions || !online || externalAcp || models.length > 0) return
    store.loadModels()
  }, [switchingMember, snap, Boolean(props.actions), online, externalAcp, models.length])

  useEffect(() => {
    const target = snap?.swarmInspectTarget?.trim()
    if (!target) return
    setInspectedMember(target)
    if (!online || !actions.inspect || externalInspect?.member.name === target) return
    setInspectLoading(true)
    void Promise.resolve(actions.inspect(target)).then(res => { if (res) setLocalInspect(res) }).catch(() => {}).finally(() => setInspectLoading(false))
  }, [snap?.swarmInspectTarget, snap?.swarmOpenRevision])

  const channels = useMemo(() => swarmChannelsOf(status, messages), [status, messages])
  const members = useMemo(() => sortSwarmMembers(status?.members ?? []), [status?.members])
  const counts = useMemo(() => swarmMemberCounts(status?.members ?? []), [status?.members])
  const visibleMessages = useMemo(() => (selectedChannel === '*' ? messages : messages.filter(m => m.channel === selectedChannel)), [messages, selectedChannel])

  const feedScroll = useFollowLatestScroll({
    ref: feedRef,
    itemCount: visibleMessages.length,
    resetKey: `${snap?.currentId ?? ''}:${selectedChannel}`,
    enabled: shouldEnableSwarmFeedScroll(activeTab, isSplitView, Boolean(inspectedMember)),
  })

  useEffect(() => {
    if (visibleMessages.length <= visibleMessageLimit || typeof window === 'undefined') return
    const expandAll = (): void => { setVisibleMessageLimit(c => Math.max(c, visibleMessages.length)) }
    window.addEventListener('xerxes:find', expandAll)
    return () => window.removeEventListener('xerxes:find', expandAll)
  }, [visibleMessages.length, visibleMessageLimit])

  const postChannel = selectedChannel === '*' ? 'main' : selectedChannel
  const postChannelArchived = channels.find(e => e.name === postChannel)?.archived === true

  const runAction = async (label: string, work: () => Promise<boolean | void> | boolean | void): Promise<boolean> => {
    if (busyAction) return false
    setBusyAction(label)
    setLocalError('')
    try { return (await work()) !== false }
    catch (failure) { setLocalError(desktopError(failure)); return false }
    finally { setBusyAction('') }
  }

  const pickChannel = useCallback((nextChannel: string): void => {
    setSelectedChannel(nextChannel)
    setVisibleMessageLimit(SWARM_BOARD_TAIL_LIMIT)
    setActiveTab('board')
    if (nextChannel !== '*' && online) void Promise.resolve(actions.refresh(nextChannel)).catch(() => {})
  }, [online, actions])

  const insertMention = useCallback((name: string): void => {
    const token = `@${name} `
    setPostDraft(c => (!c.trim() ? token : c.includes(`@${name}`) ? c : `${c.replace(/\s*$/, ' ')}${token}`))
    setMentionIndex(0)
    composerInputRef.current?.focus()
  }, [])

  const pickMentionCandidate = useCallback((name: string): void => {
    setPostDraft(c => applySwarmMentionCandidate(c, name))
    setMentionIndex(0)
    setMentionsDismissedFor('')
    composerInputRef.current?.focus()
  }, [])

  const openInspector = useCallback(async (name: string): Promise<void> => {
    setInspectedMember(name)
    if (!online || !actions.inspect) return
    setInspectLoading(true)
    try { const res = await actions.inspect(name); if (res) setLocalInspect(res) }
    catch { /* keep roster summary */ }
    finally { setInspectLoading(false) }
  }, [online, actions])

  const closeInspector = useCallback((): void => {
    setInspectedMember('')
    setLocalInspect(null)
    if (snap && !props.actions) store.closeSwarmInspect()
  }, [snap, props.actions])

  const insertSeqRef = useCallback((seq: number): void => {
    setPostDraft(c => (c ? `${c.replace(/\s*$/, ' ')}#${seq} ` : `#${seq} `))
    composerInputRef.current?.focus()
  }, [])

  const messagesRef = useRef(messages)
  messagesRef.current = messages
  const selectedChannelRef = useRef(selectedChannel)
  selectedChannelRef.current = selectedChannel

  const jumpToSeq = useCallback((seq: number): void => {
    const cur = messagesRef.current
    const idx = cur.findIndex(e => e.seq === seq)
    const msg = idx >= 0 ? cur[idx] : undefined
    if (msg && selectedChannelRef.current !== '*' && msg.channel !== selectedChannelRef.current) setSelectedChannel('*')
    if (idx >= 0) setVisibleMessageLimit(c => Math.max(c, cur.length - idx))
    setActiveTab('board')
    setHighlightedSeq(seq)
    feedScroll.pauseFollow()
    const scrollCard = (): void => {
      const el = feedRef.current?.querySelector<HTMLElement>(`[data-seq="${seq}"]`) ?? (typeof document !== 'undefined' ? document.getElementById(`swarm-msg-${seq}`) : null)
      const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      el?.scrollIntoView?.({ block: 'center', behavior: reduce ? 'auto' : 'smooth' })
    }
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(scrollCard)
    else scrollCard()
  }, [feedScroll.pauseFollow])

  const toggleExpandMessage = useCallback((seq: number): void => {
    setExpandedSeqs(c => { const n = new Set(c); if (n.has(seq)) n.delete(seq); else n.add(seq); return n })
  }, [])

  const showEarlierMessages = useCallback((): void => setVisibleMessageLimit(c => c + SWARM_BOARD_TAIL_LIMIT), [])
  const toggleModelSwitch = useCallback((m: SwarmMemberSnapshot): void => setSwitchingMember(c => (c === m.name ? '' : m.name)), [])
  const cancelModelSwitch = useCallback((): void => setSwitchingMember(''), [])
  const changeModelDraft = useCallback((name: string, value: string): void => setModelDrafts(c => ({ ...c, [name]: value })), [])

  const submitFeedback = async (e?: FormEvent): Promise<void> => {
    e?.preventDefault()
    const clean = feedbackDraft.trim()
    if (!clean || !online) return
    if (await runAction('feedback', () => actions.post({ text: clean, channel: 'main', asFeedback: true }))) {
      setFeedbackDraft('')
      setFeedbackOpen(false)
    }
  }

  const submitBoardPost = async (e?: FormEvent): Promise<void> => {
    e?.preventDefault()
    const clean = postDraft.trim()
    if (!clean || !online || postChannelArchived) return
    if (await runAction('post', () => actions.post({ text: clean, channel: postChannel, asFeedback: false }))) {
      setPostDraft('')
      setMentionIndex(0)
      setMentionsDismissedFor('')
      feedScroll.jumpToLatest('smooth')
    }
  }

  const pickMemberModel = async (m: SwarmMemberSnapshot, modelId: string): Promise<void> => {
    if (!online) return
    if (await runAction(`model:${m.name}`, () => actions.switchModel(m.name, modelId.trim() || undefined))) {
      setSwitchingMember('')
      setModelDrafts(c => ({ ...c, [m.name]: '' }))
    }
  }

  const submitModelSwitch = async (m: SwarmMemberSnapshot, e?: FormEvent): Promise<void> => {
    e?.preventDefault()
    if (online) await pickMemberModel(m, (modelDrafts[m.name] ?? '').trim())
  }

  const refs = useRef({ runAction, actions, openInspector, pickMemberModel, submitModelSwitch })
  refs.current = { runAction, actions, openInspector, pickMemberModel, submitModelSwitch }

  const handleKillMember = useCallback((name: string): void => { setArmedKillTarget(null); void refs.current.runAction(`kill:${name}`, () => refs.current.actions.kill(name)) }, [])
  const handleInspectMember = useCallback((name: string): void => { void refs.current.openInspector(name) }, [])
  const handlePickModel = useCallback((m: SwarmMemberSnapshot, id: string): void => { void refs.current.pickMemberModel(m, id) }, [])
  const handleSubmitModelSwitch = useCallback((m: SwarmMemberSnapshot, e?: FormEvent): void => { void refs.current.submitModelSwitch(m, e) }, [])

  return (
    <SwarmBoardView
      externalAcp={externalAcp} {...(props.onPrepared ? { onPrepared: props.onPrepared } : {})}
      status={status} channels={channels} members={members} counts={counts} messages={messages}
      visibleMessages={visibleMessages} visibleMessageLimit={visibleMessageLimit} onShowEarlierMessages={showEarlierMessages}
      memoizeRows models={models} modelsLoading={externalAcp ? false : Boolean(snap?.modelsLoading)}
      online={online} loading={loading} busyAction={busyAction} error={localError || externalError || ''}
      activeTab={activeTab} isSplitView={isSplitView} boardRef={boardRef} armedKillTarget={armedKillTarget}
      onArmKill={setArmedKillTarget} onCancelArmKill={() => setArmedKillTarget(null)}
      {...(props.initialGraphMode ? { initialGraphMode: props.initialGraphMode } : {})}
      selectedChannel={selectedChannel} highlightedSeq={highlightedSeq} expandedSeqs={expandedSeqs}
      memberFilter={memberFilter} memberQuery={memberQuery} boardQuery={boardQuery} boardFilter={boardFilter} boardFilterOpen={boardFilterOpen}
      feedbackOpen={feedbackOpen} feedbackDraft={feedbackDraft} postDraft={postDraft} mentionIndex={mentionIndex}
      mentionsDismissed={Boolean(mentionsDismissedFor) && mentionsDismissedFor === postDraft}
      switchingMember={switchingMember} modelDrafts={modelDrafts} inspectedMember={inspectedMember}
      inspectResult={externalInspect ?? localInspect} inspectLoading={inspectLoading}
      feedRef={feedRef} showJumpLatest={!feedScroll.atBottom} unseenLatestCount={feedScroll.unseenCount}
      onFeedScroll={feedScroll.handleScroll} onJumpToLatest={() => feedScroll.jumpToLatest('smooth')}
      composerInputRef={composerInputRef} modelAnchorRef={modelAnchorRef} onSelectTab={setActiveTab}
      onRefresh={() => void runAction('refresh', () => actions.refresh(selectedChannel === '*' ? undefined : selectedChannel))}
      onStopAll={() => { setArmedKillTarget(null); void runAction('kill:all', () => actions.kill('all')) }}
      onToggleFeedback={() => setFeedbackOpen(o => !o)} onChangeFeedbackDraft={setFeedbackDraft}
      onSubmitFeedback={e => void submitFeedback(e)} onCloseFeedback={() => setFeedbackOpen(false)}
      onSelectChannel={pickChannel} onInsertMention={insertMention} onPickMentionCandidate={pickMentionCandidate}
      onMoveMentionIndex={(delta, total) => { if (total > 0) setMentionIndex(c => ((c + delta) % total + total) % total) }}
      onDismissMentions={() => setMentionsDismissedFor(postDraft)} onInsertSeqRef={insertSeqRef} onJumpToSeq={jumpToSeq}
      onToggleExpandMessage={toggleExpandMessage} onChangeMemberFilter={setMemberFilter} onChangeMemberQuery={setMemberQuery}
      onChangeBoardQuery={setBoardQuery} onChangeBoardFilter={setBoardFilter} onToggleBoardFilterOpen={() => setBoardFilterOpen(o => !o)}
      onKillMember={handleKillMember} onInspectMember={handleInspectMember} onCloseInspect={closeInspector}
      onToggleModelSwitch={toggleModelSwitch} onPickModel={handlePickModel} onChangeModelDraft={changeModelDraft}
      onSubmitModelSwitch={handleSubmitModelSwitch} onCancelModelSwitch={cancelModelSwitch}
      onChangePostDraft={v => { setPostDraft(v); setMentionIndex(0); if (mentionsDismissedFor) setMentionsDismissedFor('') }}
      onSubmitPost={e => void submitBoardPost(e)}
    />
  )
}
