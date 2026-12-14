// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState, type RefObject } from 'react'

import { focusComposer } from '../app/composerFocus.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $swarmStore, applySwarmBoard, applySwarmEvent, applySwarmStatus, getSwarmSliceForSession, refreshSwarmSession } from '../app/swarmStore.js'
import { $uiSessionId, $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import type {
  GatewayEvent, SwarmChannelSnapshot, SwarmKillResponse, SwarmMemberActivitySnapshot,
  SwarmMemberInspectResponse, SwarmMemberSnapshot, SwarmModelResponse, SwarmPostResponse
} from '../gatewayTypes.js'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, fitHints, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import {
  collectSwarmChannelTabs, filterSwarmMessages, formatSwarmRelativeTime, formatSwarmTime,
  formatSwarmTimeShort, normalizeSwarmInspectResponse, parseSwarmOverview, resolveSwarmOverview,
  summarizeSwarmCounts, summarizeSwarmModels, tokenizeSwarmMessageText
} from '../lib/swarmFormat.js'
import type { Theme } from '../theme.js'
import { TopIdentityBar } from './appChrome.js'
import {
  ImmortalCrestSprite, ImmortalRosterStrip, MiniProgressBar, SectionRuleHeader,
  memberAccentColor, type ImmortalRosterItem, type ImmortalSpriteState
} from './immortalSprites.js'
import { applyTextEditKey, clampIndex, consumeKey, cycleList, decodePasteText, stepIndex, useAliveRef } from './overlayKit.js'
import { solidCanvasBg, StyledMarkdownDoc } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'

export type SwarmTab = 'board' | 'members' | 'overview'
type FocusPane = 'posts' | 'roster' | 'message'
type ComposeMode = 'post' | 'feedback' | 'model' | 'filter' | null
type NavAction = 'up' | 'down' | 'pageUp' | 'pageDown' | 'home' | 'end'

const toSpriteState = (member: SwarmMemberSnapshot): ImmortalSpriteState =>
  member.killed || member.state === 'killed' ? 'failed'
    : member.state === 'working' ? 'working'
    : member.state === 'stopped' ? (member.error ? 'failed' : 'done') : 'waiting'

const clampText = (value: string, max: number): string => {
  const safe = Math.max(1, Math.floor(max))
  return value.length > safe ? `${value.slice(0, Math.max(1, safe - 1))}…` : value
}

function cleanPostOneLinePreview(text: string): string {
  return text
    .replace(/\r\n/g, '\n').split('\n')
    .filter(line => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(line))
    .map(line => line.replace(/^\s*#{1,6}\s+/, '').replace(/^\s*[-*+]\s+/, '• ').trim())
    .filter(Boolean).join(' ')
    .replace(/`([^`]+)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\s*\|\s*/g, ' · ').replace(/^(?:\s*·\s*)+|(?:\s*·\s*)+$/g, '').replace(/\s+/g, ' ').trim()
}

export function extractComposeMentionQuery(draft: string): { prefix: string; query: string } | null {
  const match = draft.match(/^(.*?)(?:^|\s)@([a-z0-9_#-]*)$/i)
  if (!match) return null
  const query = match[2] ?? '', atIndex = draft.lastIndexOf(`@${query}`)
  return atIndex < 0 ? null : { prefix: draft.slice(0, atIndex), query }
}

export function computeSwarmMentionCandidates(
  query: string, members: readonly SwarmMemberSnapshot[], channels: readonly SwarmChannelSnapshot[]
): string[] {
  const unique = [...new Set([
    '@all',
    ...members.filter(m => !m.killed && m.state !== 'killed').map(m => `@${m.name}`),
    ...channels.filter(ch => ch.name !== 'main' && !ch.archived).map(ch => `@#${ch.name}`)
  ])]
  const needle = query.trim().toLowerCase()
  return (needle ? unique.filter(c => c.slice(1).toLowerCase().startsWith(needle)) : unique).slice(0, 6)
}

function renderMessageTokens(text: string, t: Theme, bright: boolean) {
  const base = bright ? t.color.text : t.ds.secondary
  return tokenizeSwarmMessageText(text).map((tok, i) => {
    const color = tok.kind === 'done' ? t.color.ok
      : tok.kind === 'stall' || tok.kind === 'broadcast' ? t.color.warn
      : tok.kind === 'mention' || tok.kind === 'channel_mention' ? t.color.accent
      : tok.kind === 'seq_ref' ? t.color.brandGold : base
    const bold = tok.kind === 'done' || tok.kind === 'stall' || tok.kind === 'broadcast' || ((tok.kind === 'mention' || tok.kind === 'channel_mention') && bright)
    return <Span bold={bold} color={color} key={i}>{tok.value}</Span>
  })
}

function computeRosterLayout(
  rosterItems: readonly ImmortalRosterItem[], cardWidths: readonly number[],
  clampedMemberIdx: number, innerWidth: number, maxRosterGridRows: number
): { items: readonly ImmortalRosterItem[]; gridRows: number; pageStep: number } {
  if (rosterItems.length === 0) return { items: [], gridRows: 0, pageStep: 1 }
  const countWrappedRows = (start: number, end: number): number => {
    let rows = 1, rowUsed = 0
    for (let i = start; i < end; i += 1) {
      const w = cardWidths[i] ?? 20
      if (rowUsed > 0 && rowUsed + 2 + w > innerWidth) { rows += 1; rowUsed = w }
      else rowUsed = rowUsed === 0 ? w : rowUsed + 2 + w
    }
    return rows
  }
  let start = clampIndex(clampedMemberIdx, rosterItems.length), end = start + 1
  while (end < rosterItems.length && countWrappedRows(start, end + 1) <= maxRosterGridRows) end += 1
  while (start > 0 && countWrappedRows(start - 1, end) <= maxRosterGridRows) start -= 1
  const gridRows = countWrappedRows(start, end)
  return { items: rosterItems.slice(start, end), gridRows, pageStep: Math.max(1, Math.ceil((end - start) / Math.max(1, gridRows))) }
}

function MemberInspectorView({ innerWidth, inspectData, inspectLoading, inspectScroll, liveActivity, member, t }: {
  innerWidth: number; inspectData: SwarmMemberInspectResponse | null; inspectLoading: boolean
  inspectScroll: RefObject<ScrollBoxRenderable | null>; liveActivity: SwarmMemberActivitySnapshot | undefined
  member: SwarmMemberSnapshot; t: Theme
}) {
  const activeTools = liveActivity?.active_tools ?? [], recentTools = liveActivity?.recent_tools ?? []
  const inspectMessages = inspectData?.messages ?? [], modelText = member.model_display_name || member.model || 'default'
  const showActivity = Boolean(liveActivity && (liveActivity.phase !== 'idle' || liveActivity.summary || activeTools.length > 0 || recentTools.length > 0))
  return (
    <Box flexDirection="column" flexGrow={1} minHeight={0}>
      <SectionRuleHeader
        label={`@${member.name}`} t={t} width={innerWidth}
        meta={clampText(`${member.state} · ${member.role}${member.added_by ? ` ← @${member.added_by}` : ''} · ${modelText} · ws:${member.workspace}`, Math.max(12, innerWidth - member.name.length - 6))}
      />
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginBottom={1}>
        <Text wrap="truncate-end">
          <Span color={t.ds.secondary}>{'← Roster · '}</Span>
          <Span bold color={memberAccentColor(member.name, t, member.role === 'coordinator')}>{`@${member.name}`}</Span>
          <Span color={t.ds.meta}>{' (Esc / Backspace)'}</Span>
        </Text>
      </Box>
      {showActivity && liveActivity ? (
        <Box flexDirection="column" flexShrink={0} marginBottom={1} paddingLeft={1}>
          <Text wrap="truncate-end"><Span bold color={t.color.accent}>{'ACTIVITY'}</Span><Span color={t.ds.secondary}>{` · ${liveActivity.summary || liveActivity.phase}`}</Span></Text>
          {activeTools.map(tool => <Text color={t.color.accent} key={`active-${tool.id}`} wrap="truncate-end">{`  ● ${tool.name}${tool.summary ? ` · ${tool.summary}` : ''}`}</Text>)}
          {recentTools.slice(-4).map(tool => (
            <Text color={tool.status === 'error' ? t.color.warn : t.ds.meta} key={`recent-${tool.id}`} wrap="truncate-end">
              {`  ${tool.status === 'error' ? '!' : '✓'} ${tool.name}${tool.summary ? ` · ${tool.summary}` : ''}${tool.result_preview ? ` → ${tool.result_preview}` : ''}`}
            </Text>
          ))}
          {liveActivity.live_text_preview ? <Text color={t.color.text} wrap="truncate-end">{`  ▍ ${liveActivity.live_text_preview.replace(/\s+/g, ' ').trim()}`}</Text> : null}
        </Box>
      ) : null}
      <scrollbox contentOptions={{ flexDirection: 'column' }} ref={inspectScroll} stickyScroll stickyStart="bottom" style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
        {inspectLoading && inspectMessages.length === 0 ? <Text color={t.ds.secondary}>{`Loading @${member.name} conversation…`}</Text>
          : inspectMessages.length === 0 ? <Text color={t.ds.meta}>{`No conversation turns recorded yet for @${member.name}.`}</Text>
          : inspectMessages.map(turn => (
            <Box flexDirection="column" flexShrink={0} key={turn.index} marginBottom={1}>
              <Text wrap="truncate-end">
                <Span bold color={turn.role === 'user' ? t.color.brandGold : turn.role === 'tool' ? t.ds.secondary : t.color.accent}>
                  {turn.role === 'tool' ? `tool:${turn.tool_name || 'result'}` : turn.role}
                </Span>
              </Text>
              {turn.text ? <Box paddingLeft={2}><Text color={t.color.text} wrap="wrap">{turn.text}</Text></Box> : null}
              {turn.tool_calls?.map(call => <Box key={call.id} paddingLeft={2}><Text color={t.ds.secondary} wrap="truncate-end">{`→ ${call.name}${call.args_preview ? ` (${call.args_preview})` : ''}`}</Text></Box>)}
            </Box>
          ))}
      </scrollbox>
    </Box>
  )
}

export function SwarmOverlay({ sessionId, t }: { sessionId?: string | null; t: Theme }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const uiSid = useStore($uiSessionId), uiState = useStore($uiState), swarmStore = useStore($swarmStore)
  const sid = sessionId?.trim() || uiSid?.trim() || ''
  const slice = getSwarmSliceForSession(swarmStore, sid), status = slice.status, messages = slice.messages

  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4), bottomPad = fullHeight >= 24 ? 1 : 0
  const bodyHeight = Math.max(8, fullHeight - 1 - bottomPad), canvasBg = solidCanvasBg(t)
  const cwdLabel = shortCwd(uiState.info?.cwd?.trim() || process.cwd(), Math.max(24, Math.min(160, fullWidth - 16)))

  const [selectedChannel, setSelectedChannel] = useState('*'), [filterQuery, setFilterQuery] = useState('')
  const [activePane, setActivePane] = useState<FocusPane>('posts'), [follow, setFollow] = useState(true)
  const [showMessage, setShowMessage] = useState(true), [zoomed, setZoomed] = useState(false)
  const [overviewExpanded, setOverviewExpanded] = useState(false), [selectedPostIdx, setSelectedPostIdx] = useState(0)
  const [postScrollTop, setPostScrollTop] = useState(0), [selectedMemberIdx, setSelectedMemberIdx] = useState(0)
  const [composeMode, setComposeMode] = useState<ComposeMode>(null), [draft, setDraft] = useState('')
  const [confirmKillTarget, setConfirmKillTarget] = useState<string | null>(null), [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(status === null), [boardFetching, setBoardFetching] = useState(false)
  const [error, setError] = useState(''), [note, setNote] = useState(''), [refreshTick, setRefreshTick] = useState(0)
  const [inspectedMemberName, setInspectedMemberName] = useState<string | null>(null)
  const [inspectData, setInspectData] = useState<SwarmMemberInspectResponse | null>(null)
  const [inspectLoading, setInspectLoading] = useState(false), [animFrame, setAnimFrame] = useState(0)

  const alive = useAliveRef(), draftRef = useRef(''), prevSidRef = useRef(sid)
  const messageScroll = useRef<ScrollBoxRenderable | null>(null)
  const overviewScroll = useRef<ScrollBoxRenderable | null>(null)
  const inspectScroll = useRef<ScrollBoxRenderable | null>(null)

  const syncDraft = (next: string, mirrorFilter = false) => {
    draftRef.current = next; setDraft(next)
    if (mirrorFilter) setFilterQuery(next)
  }
  const clearBanners = () => { setError(''); setNote('') }

  useEffect(() => {
    const gw = gateway?.gw as unknown as { on?: (e: string, fn: (ev: GatewayEvent) => void) => void; off?: (e: string, fn: (ev: GatewayEvent) => void) => void } | undefined
    if (!gw?.on || !gw?.off) return
    const onSwarm = (ev: GatewayEvent) => {
      if (ev.type === 'swarm_event') {
        const eventSid = ev.payload?.session_id || ev.session_id || sid
        if (!sid || !eventSid || eventSid === sid) applySwarmEvent(ev.payload, sid)
      }
    }
    const onGw = (ev: GatewayEvent) => { if (ev.type === 'gateway.ready') setRefreshTick(v => v + 1) }
    gw.on('swarm_event', onSwarm); gw.on('event', onGw)
    return () => { gw.off?.('swarm_event', onSwarm); gw.off?.('event', onGw) }
  }, [gateway?.gw, sid])

  useEffect(() => {
    if (prevSidRef.current === sid) return
    prevSidRef.current = sid
    setSelectedChannel('*'); setFilterQuery(''); setInspectedMemberName(null); setInspectData(null)
    setOverviewExpanded(false); setZoomed(false); setConfirmKillTarget(null); setComposeMode(null)
    syncDraft(''); setFollow(true); clearBanners()
  }, [sid])

  useEffect(() => {
    let current = true
    if (!gateway) { setLoading(false); setBoardFetching(false); setError('Connect to a daemon to inspect the Immortals Board.'); return }
    setLoading(status === null); setBoardFetching(true)
    void (async () => {
      try {
        const sp = sid ? { session_id: sid } : {}
        const [rawStatus, rawBoard] = await Promise.all([
          gateway.rpc<Record<string, unknown>>('swarm.status', sp, { reportError: false }),
          gateway.rpc<Record<string, unknown>>('swarm.board', { ...sp, limit: 100 }, { reportError: false })
        ])
        if (!current) return
        if (!rawStatus) { setError('Could not load Immortals status.'); return }
        if (rawStatus.ok === false) { setError(String(rawStatus.error ?? 'Immortals status request was refused.')); return }
        const applied = applySwarmStatus(rawStatus, sid)
        if (rawBoard && rawBoard.ok !== false) applySwarmBoard(applied.session_id || sid, rawBoard, { resetIfEmptyHead: true })
        setError('')
      } catch (cause) { if (current) setError(rpcErrorMessage(cause)) }
      finally { if (current) { setLoading(false); setBoardFetching(false) } }
    })()
    return () => { current = false }
  }, [gateway, sid, refreshTick])

  useEffect(() => {
    let current = true
    if (!inspectedMemberName || !gateway) { setInspectData(null); setInspectLoading(false); return }
    setInspectLoading(prev => (inspectData?.member.name === inspectedMemberName ? prev : true))
    void (async () => {
      try {
        const raw = await gateway.rpc<Record<string, unknown>>('swarm.inspect', { ...(sid ? { session_id: sid } : {}), name: inspectedMemberName, limit: 60 }, { reportError: false })
        if (current && raw && raw.ok !== false) setInspectData(normalizeSwarmInspectResponse(raw, sid, inspectedMemberName))
      } catch { /* Keep last snapshot or member row fallback if daemon predates swarm.inspect. */ }
      finally { if (current) setInspectLoading(false) }
    })()
    return () => { current = false }
  }, [gateway, sid, inspectedMemberName, refreshTick, slice.updatedAt])

  const counts = summarizeSwarmCounts(status), anyWorking = counts.working > 0
  useEffect(() => {
    if (!anyWorking) { setAnimFrame(0); return }
    const timer = setInterval(() => setAnimFrame(prev => (prev + 1) % 2), 450)
    ;(timer as unknown as { unref?: () => void }).unref?.()
    return () => clearInterval(timer)
  }, [anyWorking])

  const channelTabs = useMemo(() => collectSwarmChannelTabs(status, messages), [status, messages])
  const hasCustomChannels = useMemo(() => channelTabs.some(ch => ch.name !== 'main'), [channelTabs])
  const filterOrder = useMemo(() => (hasCustomChannels ? ['*', ...channelTabs.map(ch => ch.name)] : ['*']), [channelTabs, hasCustomChannels])
  useEffect(() => { if (!filterOrder.includes(selectedChannel)) setSelectedChannel('*') }, [filterOrder, selectedChannel])

  const members = status?.members ?? []
  const clampedMemberIdx = clampIndex(selectedMemberIdx, members.length)
  const inspectedMember = inspectedMemberName ? (members.find(m => m.name === inspectedMemberName) ?? inspectData?.member) : undefined
  const selectedMember = inspectedMember ?? members[clampedMemberIdx]
  const canKillSelected = Boolean(selectedMember && selectedMember.role !== 'coordinator' && !selectedMember.killed && selectedMember.state !== 'killed')

  const filteredMessages = useMemo(() => filterSwarmMessages(messages, selectedChannel, filterQuery), [messages, selectedChannel, filterQuery])
  const latestPostSeq = filteredMessages.at(-1)?.seq ?? 0
  useEffect(() => {
    setSelectedPostIdx(prev => (follow ? Math.max(0, filteredMessages.length - 1) : clampIndex(prev, filteredMessages.length)))
  }, [follow, filteredMessages.length, latestPostSeq])
  const clampedPostIdx = clampIndex(selectedPostIdx, filteredMessages.length), selectedPost = filteredMessages[clampedPostIdx]

  const explicitOverview = useMemo(() => parseSwarmOverview(status, messages), [status, messages])
  const overviewModel = useMemo(() => resolveSwarmOverview(status, messages), [status, messages])
  const lastPostTimeByMember = useMemo(() => {
    const map = new Map<string, string>()
    for (const msg of messages) if (msg.time) map.set(msg.agent, msg.time)
    return map
  }, [messages])

  const rosterItems = useMemo<ImmortalRosterItem[]>(() => members.map(member => {
    const isCoord = member.role === 'coordinator', lastTs = member.last_post_time || lastPostTimeByMember.get(member.name)
    const rel = lastTs ? formatSwarmRelativeTime(lastTs) : '', posted = rel ? `posted ${rel}` : ''
    const subtitle = member.killed || member.state === 'killed' ? (posted ? `killed · ${rel}` : 'killed')
      : member.state === 'working' && member.current_activity ? clampText(member.current_activity, 24)
      : member.error ? clampText(member.error, 24) : posted
      || (member.added_by && member.added_by !== 'coordinator' ? `← @${member.added_by}` : '')
      || (member.workspace !== 'inherit' ? `ws:${member.workspace}` : '')
    return { id: member.name, name: member.name, role: member.role, state: toSpriteState(member), isCoordinator: isCoord, color: memberAccentColor(member.name, t, isCoord), ...(subtitle ? { subtitle } : {}) }
  }), [members, lastPostTimeByMember, t])

  const mentionState = useMemo(() => (composeMode === 'post' ? extractComposeMentionQuery(draft) : null), [composeMode, draft])
  const mentionCandidates = useMemo(() => (composeMode === 'post' ? computeSwarmMentionCandidates(mentionState?.query ?? '', members, channelTabs) : []), [composeMode, mentionState?.query, members, channelTabs])

  const visibleChannels = useMemo(() => {
    if (!hasCustomChannels) return []
    const tabs = [{ name: '*', label: 'All', archived: false }, ...channelTabs.map(ch => ({ name: ch.name, label: `#${ch.name}${ch.archived ? ' [archived]' : ''}`, archived: ch.archived }))]
    const sel = Math.max(0, tabs.findIndex(ch => ch.name === selectedChannel))
    let start = sel, end = sel + 1, space = innerWidth - 12 - Bun.stringWidth(tabs[sel]!.label) - 2
    while (start > 0 && Bun.stringWidth(tabs[start - 1]!.label) + 3 <= space) space -= Bun.stringWidth(tabs[--start]!.label) + 3
    while (end < tabs.length && Bun.stringWidth(tabs[end]!.label) + 3 <= space) space -= Bun.stringWidth(tabs[end++]!.label) + 3
    return tabs.slice(start, end)
  }, [hasCustomChannels, channelTabs, selectedChannel, innerWidth])

  // Strict row budgeting for full-screen 4-section responsive canvas.
  const inSubView = Boolean(inspectedMemberName || overviewExpanded || zoomed), ultraShort = fullHeight < 22
  const showCrest = !inSubView && fullHeight >= 22 && fullWidth >= 54, showOverview = !inSubView && fullHeight >= 24
  const showRosterSection = !inSubView && (!ultraShort || activePane === 'roster'), compactRoster = fullHeight < 22 || fullWidth < 58
  const headerTopMargin = fullHeight >= 26 ? 1 : 0, headerBottomMargin = showCrest && fullHeight >= 28 ? 1 : 0
  const headerRows = showCrest ? 6 + headerTopMargin + headerBottomMargin : 1 + headerTopMargin + (hasCustomChannels && !inSubView ? 1 : 0)
  const visibleOverviewThreads = overviewModel.threads.slice(0, fullHeight >= 34 ? 3 : fullHeight >= 28 ? 2 : 1)
  const overviewBottomMargin = showOverview && fullHeight >= 30 ? 1 : 0
  const overviewRows = showOverview ? 2 + visibleOverviewThreads.length + overviewBottomMargin : 0

  const cardWidths = useMemo(() => rosterItems.map(item => {
    const labelLen = Math.max(item.name.length + (item.isCoordinator ? 4 : 2), (item.subtitle ?? '').length, 10)
    return Math.min(innerWidth, (compactRoster ? 0 : 13) + labelLen + 2)
  }), [rosterItems, compactRoster, innerWidth])
  const showFooterStatusLine = fullHeight >= 20, footerRows = showFooterStatusLine ? 2 : 1
  const bannerRows = (composeMode ? 3 : 0) + (confirmKillTarget ? 1 : 0) + (error || note ? 1 : 0)
  const maxRosterGridRows = ultraShort ? Math.max(1, Math.floor((Math.max(3, bodyHeight - headerRows - footerRows - bannerRows - 1) + 2) / 5)) : fullHeight >= 40 ? 2 : 1
  const rosterLayout = useMemo(() => computeRosterLayout(rosterItems, cardWidths, clampedMemberIdx, innerWidth, maxRosterGridRows), [rosterItems, cardWidths, clampedMemberIdx, innerWidth, maxRosterGridRows])
  const cardsPerRow = rosterLayout.pageStep, rosterGridHeight = rosterLayout.gridRows === 0 ? 1 : rosterLayout.gridRows * 3 + Math.max(0, rosterLayout.gridRows - 1) * 2
  const rosterBottomMargin = showRosterSection && fullHeight >= 30 ? 1 : 0
  const rosterRows = showRosterSection ? 1 + rosterGridHeight + rosterBottomMargin : 0

  const remainingForPostsAndMessage = Math.max(4, bodyHeight - headerRows - overviewRows - rosterRows - footerRows - bannerRows)
  const canShowMessageSplit = !inSubView && showMessage && fullHeight >= 22 && remainingForPostsAndMessage >= 7
  const messageSectionRows = canShowMessageSplit ? Math.min(Math.max(7, Math.floor(fullHeight * 0.28)), Math.max(3, remainingForPostsAndMessage - 4)) : 0
  const messageBodyHeight = Math.max(2, messageSectionRows - 1), postsSectionRows = Math.max(2, remainingForPostsAndMessage - messageSectionRows)
  const visiblePostRows = Math.max(1, postsSectionRows - 1), pageStep = Math.max(2, visiblePostRows - 1)

  const maxPostScrollTop = Math.max(0, filteredMessages.length - visiblePostRows)
  const effectivePostScrollTop = Math.max(0, Math.min(maxPostScrollTop, clampedPostIdx < postScrollTop ? clampedPostIdx : clampedPostIdx >= postScrollTop + visiblePostRows ? clampedPostIdx - visiblePostRows + 1 : postScrollTop))
  useEffect(() => { if (effectivePostScrollTop !== postScrollTop) setPostScrollTop(effectivePostScrollTop) }, [effectivePostScrollTop, postScrollTop])
  useEffect(() => { if (activePane === 'message' && !canShowMessageSplit && !zoomed) setActivePane('posts') }, [activePane, canShowMessageSplit, zoomed])

  const postViewStart = effectivePostScrollTop, postViewEnd = Math.min(filteredMessages.length, postViewStart + visiblePostRows)
  const visiblePosts = filteredMessages.slice(postViewStart, postViewEnd)

  const closeOverlay = () => { patchOverlayState({ swarm: false }); focusComposer() }
  const toggleFollow = () => setFollow(prev => { if (!prev) setSelectedPostIdx(Math.max(0, filteredMessages.length - 1)); return !prev })
  const selectPostAt = (index: number) => {
    const clamped = clampIndex(index, filteredMessages.length)
    setActivePane('posts'); setSelectedPostIdx(clamped)
    if (clamped < filteredMessages.length - 1) setFollow(false)
  }
  const cycleChannel = (delta: number) => { if (hasCustomChannels) { setSelectedChannel(cycleList(filterOrder, selectedChannel, delta) ?? '*'); setFollow(true) } }
  const cyclePane = (delta: number) => {
    const order: FocusPane[] = ['posts', ...(members.length > 0 ? ['roster' as const] : []), ...(canShowMessageSplit ? ['message' as const] : [])]
    setActivePane(cycleList(order, activePane, delta) ?? 'posts')
  }

  const runSwarmAction = async <T extends { ok?: boolean; error?: string }>(
    method: string, params: Record<string, unknown>, fallbackErr: string, onSuccess: (res: T) => void
  ) => {
    if (!gateway || busy) return
    setBusy(true); clearBanners()
    try {
      const res = await gateway.rpc<T>(method, { ...(sid ? { session_id: sid } : {}), ...params }, { reportError: false })
      if (!alive.current) return
      if (!res || res.ok === false) { setError(res?.error || fallbackErr); return }
      onSuccess(res)
      await refreshSwarmSession(gateway.rpc, sid, { reportError: false })
    } catch (cause) { if (alive.current) setError(rpcErrorMessage(cause)) }
    finally { if (alive.current) setBusy(false) }
  }

  const executeKill = (targetName: string) => {
    setConfirmKillTarget(null)
    void runSwarmAction<SwarmKillResponse>('swarm.kill', { name: targetName }, `Could not kill @${targetName}.`, res => {
      const killed = Array.isArray(res.killed) && res.killed.length > 0 ? res.killed.map(n => `@${n}`).join(', ') : `@${targetName}`
      setNote(`Stopped ${killed}`)
    })
  }

  const requestKillSelected = () => {
    if (!selectedMember) return
    if (selectedMember.role === 'coordinator') { setNote('Coordinator cannot be killed.'); return }
    if (selectedMember.killed || selectedMember.state === 'killed') { setNote(`@${selectedMember.name} is already stopped.`); return }
    if ((selectedMember.role === 'narrator' || selectedMember.role === 'monitor') && confirmKillTarget !== selectedMember.name) {
      clearBanners(); setConfirmKillTarget(selectedMember.name); return
    }
    executeKill(selectedMember.name)
  }

  const submitCompose = () => {
    if (!composeMode || busy) return
    const text = draftRef.current.trim()
    if (composeMode === 'filter') { setFilterQuery(text); setComposeMode(null); syncDraft(''); return }
    if (!gateway) return
    if (composeMode !== 'model' && !text) { setError(composeMode === 'feedback' ? 'Enter feedback for @narrator.' : 'Enter a message to post.'); return }
    if (composeMode === 'post') {
      const channel = selectedChannel === '*' ? 'main' : selectedChannel
      void runSwarmAction<SwarmPostResponse & { ok?: boolean; error?: string }>('swarm.post', { text, channel }, 'Failed to post message to board.', res => {
        setComposeMode(null); syncDraft(''); setFollow(true); setNote(`Posted #${res.seq} to #${res.channel || channel}`)
      })
    } else if (composeMode === 'feedback') {
      void runSwarmAction<SwarmPostResponse & { ok?: boolean; error?: string }>('swarm.post', { text, as_feedback: true }, 'Failed to send feedback to @narrator.', res => {
        setComposeMode(null); syncDraft(''); setFollow(true); setNote(`Sent feedback to @narrator (#${res.seq})`)
      })
    } else if (composeMode === 'model' && selectedMember) {
      const name = selectedMember.name
      void runSwarmAction<SwarmModelResponse>('swarm.model', { name, ...(text ? { model: text } : {}) }, `Failed to switch model for @${name}.`, res => {
        setComposeMode(null); syncDraft(''); setNote(`Switched @${name}${res.model ? ` → ${res.model}` : ''}`)
      })
    }
  }

  const navigate = (action: NavAction) => {
    const activeScroll = inspectedMemberName ? inspectScroll : overviewExpanded ? overviewScroll : (zoomed || activePane === 'message') ? messageScroll : null
    if (activeScroll) {
      if (action === 'home') activeScroll.current?.scrollTo(0)
      else if (action === 'end') activeScroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      else activeScroll.current?.scrollBy(action === 'up' ? -2 : action === 'down' ? 2 : action === 'pageUp' ? -6 : 6)
      return
    }
    if (activePane === 'roster' && members.length > 0) {
      if (action === 'home') setSelectedMemberIdx(0)
      else if (action === 'end') setSelectedMemberIdx(members.length - 1)
      else setSelectedMemberIdx(prev => stepIndex(prev, action === 'up' ? -1 : action === 'down' ? 1 : action === 'pageUp' ? -cardsPerRow : cardsPerRow, members.length))
      return
    }
    if (filteredMessages.length === 0) return
    if (action === 'home') { setFollow(false); setSelectedPostIdx(0); return }
    if (action === 'end') { setSelectedPostIdx(filteredMessages.length - 1); setFollow(true); return }
    const delta = action === 'up' ? -1 : action === 'down' ? 1 : action === 'pageUp' ? -pageStep : pageStep
    const nextIdx = stepIndex(clampedPostIdx, delta, filteredMessages.length)
    setSelectedPostIdx(nextIdx)
    if (delta < 0) setFollow(false)
    else if (nextIdx === filteredMessages.length - 1) setFollow(true)
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name, seq = event.sequence ?? '', plain = !event.ctrl && !event.meta

    if ((((event.meta || event.option) && key === 's' && !event.ctrl && !event.super) || (!composeMode && seq === 'ß'))) { consumeKey(event); closeOverlay(); return }
    if (key === 'escape') {
      consumeKey(event)
      if (composeMode) { if (composeMode === 'filter') setFilterQuery(''); setComposeMode(null); syncDraft(''); setError(''); return }
      if (confirmKillTarget) { setConfirmKillTarget(null); return }
      if (inspectedMemberName) { setInspectedMemberName(null); setInspectData(null); return }
      if (overviewExpanded) { setOverviewExpanded(false); return }
      if (zoomed) { setZoomed(false); return }
      if (filterQuery) { setFilterQuery(''); return }
      closeOverlay(); return
    }
    if (busy) { consumeKey(event); return }
    if (composeMode) {
      consumeKey(event)
      if (key === 'tab' && composeMode === 'post' && mentionState && mentionCandidates.length > 0) { syncDraft(`${mentionState.prefix}${mentionCandidates[0]} `); return }
      if (isAcceptKey(event)) { submitCompose(); return }
      const edited = applyTextEditKey(draftRef.current, event)
      if (edited !== null) syncDraft(edited, composeMode === 'filter')
      return
    }
    if (confirmKillTarget) {
      consumeKey(event)
      if (key === 'y' || isAcceptKey(event) || key === 'x' || seq === 'K' || (key === 'k' && event.shift)) executeKill(confirmKillTarget)
      else if (key === 'n') setConfirmKillTarget(null)
      return
    }
    if (inspectedMemberName && (key === 'backspace' || key === 'delete')) { consumeKey(event); setInspectedMemberName(null); setInspectData(null); return }
    if (key === 'tab' && !inSubView) { consumeKey(event); cyclePane(event.shift ? -1 : 1); return }
    if (seq === '[' || seq === ']') { consumeKey(event); const d = seq === '[' ? -1 : 1; if (hasCustomChannels) cycleChannel(d); else cyclePane(d); return }
    if (seq === '1' || seq === '2') { consumeKey(event); setInspectedMemberName(null); setOverviewExpanded(false); setZoomed(false); setActivePane(seq === '1' ? 'posts' : 'roster'); return }
    if (seq === '3' || (key === 'o' && plain)) { consumeKey(event); setInspectedMemberName(null); setZoomed(false); setOverviewExpanded(p => !p); return }
    if (key === 'z' && plain && !inspectedMemberName && !overviewExpanded) { consumeKey(event); if (selectedPost) setZoomed(p => !p); return }
    if (key === 'space' && plain && !inspectedMemberName && !overviewExpanded) {
      consumeKey(event)
      if (activePane === 'roster' && selectedMember) { clearBanners(); setInspectedMemberName(selectedMember.name) }
      else if (selectedPost) setZoomed(p => !p)
      return
    }
    if (isAcceptKey(event) && !inspectedMemberName && !overviewExpanded) {
      consumeKey(event)
      if (activePane === 'roster' && selectedMember) { clearBanners(); setInspectedMemberName(selectedMember.name) }
      else if (zoomed) setZoomed(false)
      else setShowMessage(p => !p)
      return
    }
    if (key === 'p' && plain && !inspectedMemberName) { consumeKey(event); clearBanners(); syncDraft(filterQuery); setComposeMode('filter'); return }
    if (key === 'f' && plain && !event.shift && seq !== 'F') { consumeKey(event); toggleFollow(); return }
    if (plain && (key === 'n' || (key === 'f' && event.shift) || seq === 'F')) { consumeKey(event); clearBanners(); syncDraft(''); setComposeMode('feedback'); return }
    if ((key === 'r' && !event.meta) || (event.ctrl && key === 'r')) { consumeKey(event); clearBanners(); setRefreshTick(v => v + 1); return }
    if (key === 'i' && plain) {
      consumeKey(event)
      if (selectedChannel !== '*' && channelTabs.find(ch => ch.name === selectedChannel)?.archived) { setError(`Channel #${selectedChannel} is archived — switch to #main to post.`); return }
      clearBanners(); syncDraft(''); setComposeMode('post'); return
    }
    if (key === 'm' && plain && selectedMember) {
      consumeKey(event)
      if (selectedMember.killed || selectedMember.state === 'killed') { setNote(`@${selectedMember.name} is killed and cannot switch models.`); return }
      if (selectedMember.state === 'working') { setNote(`Wait for @${selectedMember.name} to park before switching models.`); return }
      clearBanners(); syncDraft(''); setComposeMode('model'); return
    }
    if ((key === 'x' && plain) || seq === 'K' || (key === 'k' && event.shift)) { consumeKey(event); requestKillSelected(); return }
    if (isPageUpKey(event)) { consumeKey(event); navigate('pageUp'); return }
    if (isPageDownKey(event)) { consumeKey(event); navigate('pageDown'); return }
    if (key === 'home' || key === 'end') { consumeKey(event); navigate(key); return }
    if ((key === 'left' || key === 'right') && plain && !event.shift) {
      consumeKey(event)
      const d = key === 'left' ? -1 : 1
      if (!inSubView && activePane === 'roster' && members.length > 0) setSelectedMemberIdx(prev => stepIndex(prev, d, members.length))
      else if (!inSubView) cyclePane(d)
      return
    }
    if (key === 'up' || key === 'down' || (key === 'k' && plain && !event.shift) || (key === 'j' && plain)) {
      consumeKey(event); navigate(key === 'up' || key === 'k' ? 'up' : 'down')
    }
  })

  usePaste(event => {
    if (!composeMode || busy) return
    event.preventDefault(); event.stopPropagation()
    const pasted = decodePasteText(event.bytes, true)
    if (pasted) syncDraft(draftRef.current + pasted, composeMode === 'filter')
  })

  const rawTitle = status?.title.trim() || 'Immortals', headSeq = Math.max(status?.head ?? 0, slice.head)
  const postCountLabel = `${headSeq} post${headSeq === 1 ? '' : 's'}`, postChannel = selectedChannel === '*' ? 'main' : selectedChannel
  const modelSummary = summarizeSwarmModels(members)
  const seqColWidth = Math.max(2, `#${Math.max(headSeq, filteredMessages.at(-1)?.seq ?? 1)}`.length)
  const showTimeCol = innerWidth >= 48, authorColWidth = innerWidth >= 96 ? 15 : innerWidth >= 66 ? 12 : 9

  const overviewMetaMax = Math.max(12, innerWidth - 'Overview · '.length - 2)
  const overviewMetaRaw = overviewModel.totalTasks > 0 ? `${overviewModel.doneTasks} of ${overviewModel.totalTasks} tasks done` : members.length > 0 ? `${counts.working} working · ${counts.waiting} waiting` : 'idle'
  const overviewMeta = clampText(overviewMetaRaw, overviewMetaMax)
  const overviewExpandedWithAuthor = explicitOverview?.author ? `${overviewMetaRaw} · @${explicitOverview.author}` : overviewMetaRaw
  const overviewExpandedMeta = overviewExpandedWithAuthor.length <= overviewMetaMax ? overviewExpandedWithAuthor : overviewMeta

  const rosterBaseMeta = members.length === 0 ? '0 members' : `${members.length} member${members.length === 1 ? '' : 's'}${counts.waiting > 0 ? `, ${counts.waiting} waiting` : counts.working > 0 ? `, ${counts.working} working` : ''}`
  const rosterMetaMax = Math.max(12, innerWidth - 'Roster · '.length - 2)
  const rosterMetaFull = [rosterBaseMeta, modelSummary, activePane === 'roster' ? 'focused' : ''].filter(Boolean).join(' · ')
  const rosterMeta = rosterMetaFull.length <= rosterMetaMax ? rosterMetaFull
    : activePane === 'roster' && `${rosterBaseMeta} · focused`.length <= rosterMetaMax ? `${rosterBaseMeta} · focused` : clampText(rosterBaseMeta, rosterMetaMax)

  const postsMeta = clampText([
    `${filteredMessages.length} total`,
    ...(filteredMessages.length > 0 ? [`rows ${postViewStart + 1}-${postViewEnd} of ${filteredMessages.length}`] : []),
    ...(selectedChannel !== '*' ? [`#${selectedChannel}`] : []),
    ...(filterQuery.trim() ? [`filter "${clampText(filterQuery.trim(), 14)}"`] : [])
  ].join(' · '), Math.max(12, innerWidth - 'Posts · '.length - 2))

  const selectedPostTimeFull = selectedPost ? formatSwarmTime(selectedPost.time) : ''
  const selectedPostRel = selectedPost?.time ? formatSwarmRelativeTime(selectedPost.time) : ''
  const messageHeaderMeta = clampText(
    selectedPost
      ? `#${selectedPost.seq} ${selectedPost.agent}${selectedPostTimeFull ? ` · ${selectedPostTimeFull}` : ''}${selectedPost.channel !== 'main' ? ` · #${selectedPost.channel}` : ''}${zoomed ? ' · zoomed' : ''}${activePane === 'message' && !zoomed ? ' · focused' : ''}`
      : 'none selected',
    Math.max(12, innerWidth - 'Message · '.length - 2)
  )

  const footerStatusText = inspectedMemberName && selectedMember
    ? `Member @${selectedMember.name} · ${selectedMember.state} · ${selectedMember.model_display_name || selectedMember.model || 'default'} · ws:${selectedMember.workspace}`
    : activePane === 'roster' && selectedMember
      ? `Member ${clampedMemberIdx + 1}/${members.length} (@${selectedMember.name}${selectedMember.added_by && selectedMember.added_by !== 'coordinator' ? ` ← @${selectedMember.added_by}` : ''} · ${selectedMember.state}${selectedMember.workspace !== 'inherit' ? ` · ws:${selectedMember.workspace}` : ''})`
      : selectedPost
        ? `Post ${clampedPostIdx + 1}/${filteredMessages.length} (seq #${selectedPost.seq} by ${selectedPost.agent}${selectedPostTimeFull ? ` at ${selectedPostTimeFull}${selectedPostRel ? `, ${selectedPostRel}` : ''}` : ''})`
        : filterQuery.trim() ? `0 posts matching "${filterQuery.trim()}"` : 'No posts yet'

  const footerHintsText = (() => {
    if (busy) return 'Applying Immortals action…'
    if (composeMode === 'filter') return fitHints([ESC_BACK_HINT], ['Enter apply filter'], innerWidth)
    if (composeMode) return fitHints([ESC_BACK_HINT], mentionState && mentionCandidates.length > 0 ? ['Tab complete @mention', 'Enter submit'] : ['Enter submit'], innerWidth)
    if (confirmKillTarget) return fitHints([ESC_BACK_HINT], ['Y/Enter confirm'], innerWidth)
    if (inspectedMemberName) return fitHints([ESC_BACK_HINT], [PAGE_KEY_HINT, '↑↓ scroll', 'm model', ...(canKillSelected ? ['x stop'] : [])], innerWidth)
    if (overviewExpanded) return fitHints([ESC_BACK_HINT], [PAGE_KEY_HINT, '↑↓ scroll', 'n feedback'], innerWidth)
    if (zoomed) return fitHints([ESC_BACK_HINT], [PAGE_KEY_HINT, '↑↓ scroll', 'z/space unzoom'], innerWidth)
    const escPin = filterQuery.trim() ? ESC_BACK_HINT : ESC_CLOSE_HINT
    if (innerWidth < 72) return fitHints(['tab pane', escPin], ['z zoom', 'p filter', 'f follow', 'i post', ...(canKillSelected ? ['x stop'] : [])], innerWidth)
    const chosen: string[] = [
      'tab switch pane', activePane === 'roster' ? 'enter inspect' : 'space expand', 'p filter', 'f follow', 'z zoom', 'i post',
      ...(selectedMember && !selectedMember.killed && selectedMember.state !== 'killed' ? ['m model'] : []),
      ...(canKillSelected ? ['x stop'] : [])
    ]
    const extra: string[] = [
      ...(activePane !== 'roster' && canShowMessageSplit ? [showMessage ? 'enter hide msg' : 'enter show msg'] : []),
      'n feedback', ...(hasCustomChannels ? ['[ ] channel'] : []), 'r refresh'
    ]
    for (const hint of extra) if (Bun.stringWidth([...chosen, hint, escPin].join(' · ')) <= innerWidth) chosen.push(hint)
    return fitHints([escPin], chosen, innerWidth)
  })()

  const followBadgeText = `[follow: ${follow ? 'on' : 'off'}]`, compactTitlePrefix = !showCrest && innerWidth < 52 ? 'Immortals "' : 'Immortals board "'
  const showHeaderPostCount = showCrest || innerWidth >= 44
  const headerAvailCols = showCrest ? Math.max(20, innerWidth - 20) : innerWidth
  const headerFixedCols = compactTitlePrefix.length + 1 + (showHeaderPostCount ? 3 + postCountLabel.length : 0) + 3 + followBadgeText.length
  const clampedHeaderTitle = clampText(rawTitle, Math.max(6, headerAvailCols - headerFixedCols))
  const overviewTitleMax = Math.min(34, Math.max(14, Math.floor(innerWidth * 0.28)))

  const headerTitleRow = (
    <Box flexDirection="row" flexShrink={0} overflow="hidden" {...(showCrest ? {} : { width: '100%' })}>
      <Text wrap="truncate-end">
        <Span bold color={t.color.accent}>{`${compactTitlePrefix}${clampedHeaderTitle}"`}</Span>
        {showHeaderPostCount ? <><Span color={t.ds.separator}>{' · '}</Span><Span color={t.ds.secondary}>{postCountLabel}</Span></> : null}
        <Span color={t.ds.separator}>{' · '}</Span>
      </Text>
      <Box flexShrink={0} onMouseDown={toggleFollow}><Text color={follow ? t.color.ok : t.ds.meta} wrap="truncate-end">{followBadgeText}</Text></Box>
    </Box>
  )
  const channelStrip = !inSubView && hasCustomChannels ? (
    <Box flexDirection="row" flexShrink={0} gap={1} {...(showCrest ? { marginTop: 1 } : {})} overflow="hidden">
      {visibleChannels.map(({ name: chKey, label, archived }) => {
        const isSel = selectedChannel === chKey
        return (
          <Box backgroundColor={isSel ? t.ds.selected : undefined} flexShrink={0} key={chKey} onMouseDown={() => { setSelectedChannel(chKey); setFollow(true) }} paddingX={1}>
            <Text bold={isSel} color={isSel ? t.color.accent : archived ? t.color.muted : t.ds.secondary} wrap="truncate-end">{label}</Text>
          </Box>
        )
      })}
    </Box>
  ) : null

  return (
    <box backgroundColor={canvasBg} flexDirection="column" height="100%" left={0} position="absolute" top={0} width="100%" zIndex={180}>
      <TopIdentityBar cwdLabel={cwdLabel} t={t} />
      <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingBottom={bottomPad} paddingX={2} width="100%">
        {showCrest ? (
          <Box alignItems="center" flexDirection="row" flexShrink={0} gap={2} marginBottom={headerBottomMargin} marginTop={headerTopMargin} width="100%">
            <ImmortalCrestSprite active={anyWorking} frame={animFrame} t={t} />
            <Box flexDirection="column" flexGrow={1} minWidth={0}>{headerTitleRow}{channelStrip}</Box>
          </Box>
        ) : (
          <Box flexDirection="column" flexShrink={0} marginTop={headerTopMargin} width="100%">{headerTitleRow}{channelStrip}</Box>
        )}

        {error ? <Text color={t.color.warn} wrap="truncate-end">{error}</Text> : note ? <Text color={t.color.ok} wrap="truncate-end">{note}</Text> : null}
        {confirmKillTarget ? (
          <Box backgroundColor={t.color.completionMetaBg} flexShrink={0} paddingX={1}>
            <Text color={t.color.warn} wrap="truncate-end">{`Confirm killing ${selectedMember?.role ?? 'member'} @${confirmKillTarget}? Y/Enter confirm · Esc back`}</Text>
          </Box>
        ) : null}

        {loading && !status ? (
          <Box alignItems="center" flexGrow={1} justifyContent="center"><Text color={t.ds.secondary}>Loading Immortals Board…</Text></Box>
        ) : inspectedMemberName && selectedMember ? (
          <MemberInspectorView
            innerWidth={innerWidth} inspectData={inspectData} inspectLoading={inspectLoading} inspectScroll={inspectScroll}
            liveActivity={slice.activities[inspectedMemberName] ?? inspectData?.activity} member={selectedMember} t={t}
          />
        ) : overviewExpanded ? (
          <Box flexDirection="column" flexGrow={1} minHeight={0}>
            <SectionRuleHeader label="Overview" meta={overviewExpandedMeta} t={t} width={innerWidth} />
            <scrollbox contentOptions={{ flexDirection: 'column' }} ref={overviewScroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
              {!explicitOverview ? <Text color={t.ds.meta}>No narrator overview published yet. Press n to send instructions to @narrator.</Text> : (
                <>
                  {explicitOverview.subtitle ? <Text color={t.ds.secondary} wrap="wrap">{explicitOverview.subtitle}</Text> : null}
                  {explicitOverview.markdownLines.length > 0 ? <StyledMarkdownDoc content={explicitOverview.markdownLines.join('\n')} marginTop={explicitOverview.subtitle ? 1 : 0} t={t} /> : null}
                </>
              )}
            </scrollbox>
          </Box>
        ) : zoomed && selectedPost ? (
          <Box flexDirection="column" flexGrow={1} minHeight={0}>
            <SectionRuleHeader label="Message" meta={messageHeaderMeta} t={t} width={innerWidth} />
            <scrollbox key={selectedPost.seq} contentOptions={{ flexDirection: 'column' }} ref={messageScroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
              <StyledMarkdownDoc content={selectedPost.text} marginTop={0} t={t} />
            </scrollbox>
          </Box>
        ) : (
          <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" width="100%">
            {showOverview ? (
              <Box flexDirection="column" flexShrink={0} marginBottom={overviewBottomMargin} onMouseDown={() => setOverviewExpanded(true)} width="100%">
                <SectionRuleHeader label="Overview" meta={overviewMeta} t={t} width={innerWidth} />
                <Box paddingLeft={1} width="100%">
                  <Text wrap="truncate-end"><Span bold color={t.color.text}>{overviewModel.goalTitle}</Span>{overviewModel.subtitle ? <Span color={t.ds.secondary}>{`  ${overviewModel.subtitle}`}</Span> : null}</Text>
                </Box>
                {visibleOverviewThreads.map((thread, idx) => (
                  <Box flexDirection="row" flexShrink={0} gap={1} key={idx} paddingLeft={1} width="100%">
                    <Text wrap="truncate-end">
                      <Span color={thread.state === 'done' ? t.color.ok : thread.state === 'working' ? t.color.accent : t.color.warn}>{'● '}</Span>
                      <Span color={t.color.text}>{clampText(thread.title, overviewTitleMax).padEnd(overviewTitleMax)}</Span>
                    </Text>
                    <MiniProgressBar done={thread.done} t={t} total={thread.total} width={5} />
                    <Text wrap="truncate-end">
                      <Span color={t.ds.secondary}>{`${thread.done}/${thread.total}`}</Span>
                      {thread.membersLabel ? <Span color={thread.state === 'done' ? t.color.ok : t.ds.meta}>{`  ${thread.membersLabel}`}</Span> : null}
                    </Text>
                  </Box>
                ))}
              </Box>
            ) : null}

            {showRosterSection ? (
              <Box flexDirection="column" flexShrink={0} marginBottom={rosterBottomMargin} overflow="hidden" width="100%">
                <SectionRuleHeader label="Roster" meta={rosterMeta} t={t} width={innerWidth} />
                {rosterLayout.items.length === 0 ? (
                  <Box paddingLeft={1} width="100%"><Text color={t.ds.meta} wrap="truncate-end">No Immortals members yet — run /immortals &lt;task&gt; in chat to launch workers.</Text></Box>
                ) : (
                  <Box flexDirection="column" flexShrink={0} maxHeight={rosterGridHeight} overflow="hidden" width="100%">
                    <ImmortalRosterStrip
                      compact={compactRoster} frame={animFrame} items={rosterLayout.items}
                      onSelect={id => { const idx = members.findIndex(m => m.name === id); if (idx >= 0) setSelectedMemberIdx(idx); setActivePane('roster'); clearBanners(); setInspectedMemberName(id) }}
                      selectedId={activePane === 'roster' ? (selectedMember?.name ?? null) : null} t={t}
                    />
                  </Box>
                )}
              </Box>
            ) : null}

            {!(ultraShort && activePane === 'roster') ? (
              <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={2} overflow="hidden" width="100%">
                <SectionRuleHeader label="Posts" meta={postsMeta} t={t} width={innerWidth} />
                {visiblePosts.length === 0 ? (
                  <Box paddingLeft={1} width="100%">
                    <Text color={t.ds.meta} wrap="truncate-end">
                      {boardFetching && headSeq > 0 ? 'Loading restored board posts…'
                        : filterQuery.trim() ? `No posts matching "${filterQuery.trim()}". Press Esc to clear filter.`
                        : selectedChannel === '*' ? 'No messages posted to the board yet. Press i to post.'
                        : `No messages in #${selectedChannel} yet.`}
                    </Text>
                  </Box>
                ) : visiblePosts.map((msg, idx) => {
                  const actualIdx = postViewStart + idx, isSelected = actualIdx === clampedPostIdx
                  const seqLabel = `#${msg.seq}`.padStart(seqColWidth), timeShort = formatSwarmTimeShort(msg.time).padEnd(5)
                  const authorLabel = clampText(msg.agent, authorColWidth).padEnd(authorColWidth)
                  const showChannelTag = hasCustomChannels && selectedChannel === '*' && msg.channel !== 'main'
                  const channelTagText = showChannelTag ? ` #${msg.channel}` : ''
                  const prefixWidth = 6 + seqLabel.length + (showTimeCol ? 2 + timeShort.length : 0) + authorLabel.length + channelTagText.length
                  const oneLine = clampText(cleanPostOneLinePreview(msg.text), Math.max(8, innerWidth - prefixWidth))
                  return (
                    <Box backgroundColor={isSelected ? t.ds.selected : undefined} flexShrink={0} height={1} key={msg.seq} onMouseDown={() => selectPostAt(actualIdx)} width="100%">
                      <Text wrap="truncate-end">
                        <Span bold={isSelected} color={isSelected ? t.color.accent : t.ds.meta}>{isSelected ? '> ' : '  '}</Span>
                        <Span bold color={isSelected ? t.color.text : t.ds.title}>{seqLabel}</Span>
                        {showTimeCol ? <Span color={t.ds.meta}>{`  ${timeShort}`}</Span> : null}
                        <Span bold={isSelected} color={memberAccentColor(msg.agent, t, msg.agent === 'coordinator')}>{`  ${authorLabel}`}</Span>
                        {showChannelTag ? <Span color={t.ds.secondary}>{channelTagText}</Span> : null}
                        {'  '}{renderMessageTokens(oneLine, t, isSelected)}
                      </Text>
                    </Box>
                  )
                })}
              </Box>
            ) : null}

            {canShowMessageSplit ? (
              <Box flexDirection="column" flexShrink={0} height={messageSectionRows} minHeight={3} width="100%">
                <SectionRuleHeader label="Message" meta={messageHeaderMeta} t={t} width={innerWidth} />
                {selectedPost ? (
                  <scrollbox key={selectedPost.seq} contentOptions={{ flexDirection: 'column' }} ref={messageScroll} style={{ flexGrow: 1, flexShrink: 1, height: messageBodyHeight, minHeight: 2 }}>
                    <StyledMarkdownDoc content={selectedPost.text} marginTop={0} t={t} />
                  </scrollbox>
                ) : (
                  <Box paddingLeft={1} width="100%"><Text color={t.ds.meta} wrap="truncate-end">No post selected yet. Press i to post to the board.</Text></Box>
                )}
              </Box>
            ) : null}
          </Box>
        )}

        {composeMode ? (
          <Box flexDirection="column" flexShrink={0} marginTop={fullHeight < 22 ? 0 : 1}>
            <Box flexDirection="row" gap={1} justifyContent="space-between">
              <Text color={t.color.accent} wrap="truncate-end">
                {composeMode === 'filter' ? 'Filter posts by author, #seq, or text (Enter apply · Esc clear)'
                  : composeMode === 'feedback' ? 'Feedback to @narrator (Enter send · Esc back)'
                  : composeMode === 'model' ? `Switch model for @${selectedMember?.name ?? 'worker'} (Enter apply · Esc back)`
                  : `Message #${postChannel} (Enter post · Esc back)`}
              </Text>
              {composeMode === 'post' && mentionCandidates.length > 0 ? (
                <Text color={t.ds.meta} wrap="truncate-end">
                  {mentionState ? `Tab complete: ${mentionCandidates.join(' · ')}` : `Mentions: ${mentionCandidates.slice(0, 4).join(' ')}`}
                </Text>
              ) : null}
            </Box>
            <Box backgroundColor={t.color.completionMetaBg} flexShrink={0} paddingX={1} width="100%">
              <Text wrap="truncate-end">
                {draft ? <><Span color={t.color.text}>{draft}</Span>{!busy ? <Span color={t.color.accent}>▎</Span> : null}</> : (
                  <Span color={t.ds.meta}>
                    {composeMode === 'filter' ? 'Type author name, #channel, or keyword…'
                      : composeMode === 'feedback' ? 'Describe how @narrator should adjust the overview…'
                      : composeMode === 'model' ? 'Enter model ID (or leave blank for coordinator model)…'
                      : `Message #${postChannel} — type @ to mention…`}
                  </Span>
                )}
              </Text>
            </Box>
          </Box>
        ) : null}

        <Box flexDirection="column" flexShrink={0} width="100%">
          {showFooterStatusLine && !(loading && !status) ? <Text color={t.ds.secondary} wrap="truncate-end">{footerStatusText}</Text> : null}
          <Text color={t.ds.meta} wrap="truncate-end">{footerHintsText}</Text>
        </Box>
      </Box>
    </box>
  )
}
