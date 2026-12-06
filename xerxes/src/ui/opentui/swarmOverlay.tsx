// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { focusComposer } from '../app/composerFocus.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import {
  $swarmStore,
  applySwarmBoard,
  applySwarmEvent,
  applySwarmStatus,
  getSwarmSliceForSession,
  refreshSwarmSession
} from '../app/swarmStore.js'
import { $uiSessionId, $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import type {
  GatewayEvent,
  SwarmBoardMessage,
  SwarmChannelSnapshot,
  SwarmKillResponse,
  SwarmMemberInspectResponse,
  SwarmMemberSnapshot,
  SwarmModelResponse,
  SwarmPostResponse
} from '../gatewayTypes.js'
import { ESC_BACK_HINT, ESC_CLOSE_HINT, fitHints, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import {
  collectSwarmChannelTabs,
  filterSwarmMessages,
  formatSwarmRelativeTime,
  formatSwarmTime,
  formatSwarmTimeShort,
  normalizeSwarmInspectResponse,
  parseSwarmOverview,
  resolveSwarmOverview,
  summarizeSwarmCounts,
  summarizeSwarmModels,
  tokenizeSwarmMessageText
} from '../lib/swarmFormat.js'
import { NOCTURNE_DARK, NOCTURNE_LIGHT, type Theme } from '../theme.js'

import { TopIdentityBar } from './appChrome.js'
import {
  ImmortalCrestSprite,
  ImmortalRosterStrip,
  MiniProgressBar,
  SectionRuleHeader,
  memberAccentColor,
  type ImmortalRosterItem,
  type ImmortalSpriteState
} from './immortalSprites.js'
import { StyledMarkdownDoc } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'

export type SwarmTab = 'board' | 'members' | 'overview'
type FocusPane = 'posts' | 'roster' | 'message'
type ComposeMode = 'post' | 'feedback' | 'model' | 'filter' | null

const HEX_6_RE = /^#?([0-9a-f]{6})$/i

function isLightPalette(t: Theme): boolean {
  const sample = t.ds.screen && t.ds.screen !== 'transparent' ? t.ds.screen : t.color.overlayBg
  const match = HEX_6_RE.exec(sample.trim())
  if (!match) return false
  const val = Number.parseInt(match[1]!, 16)
  const luma = (0.2126 * ((val >> 16) & 0xff) + 0.7152 * ((val >> 8) & 0xff) + 0.0722 * (val & 0xff)) / 255
  return luma >= 0.6
}

/**
 * Always return a solid opaque canvas background for the full-screen Immortals
 * Board — even when the host TUI appearance is `'transparent'` — so underlying
 * transcript rows never bleed through.
 */
function solidCanvasBg(t: Theme): string {
  if (t.ds.screen && t.ds.screen !== 'transparent') return t.ds.screen
  return isLightPalette(t) ? NOCTURNE_LIGHT.screen : NOCTURNE_DARK.screen
}

function toSpriteState(member: SwarmMemberSnapshot): ImmortalSpriteState {
  if (member.killed || member.state === 'killed') return 'failed'
  if (member.state === 'working') return 'working'
  if (member.state === 'stopped') return member.error ? 'failed' : 'done'
  return 'waiting'
}

function clampText(value: string, max: number): string {
  const safeMax = Math.max(1, Math.floor(max))
  return value.length > safeMax ? `${value.slice(0, Math.max(1, safeMax - 1))}…` : value
}

function cleanPostOneLinePreview(text: string): string {
  const cleaned = text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .filter(line => !/^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(line))
    .map(line => line.replace(/^\s*#{1,6}\s+/, '').replace(/^\s*[-*+]\s+/, '• ').trim())
    .filter(Boolean)
    .join(' ')
  return cleaned
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\s*\|\s*/g, ' · ')
    .replace(/^(?:\s*·\s*)+|(?:\s*·\s*)+$/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

export function extractComposeMentionQuery(draft: string): { prefix: string; query: string } | null {
  const match = draft.match(/^(.*?)(?:^|\s)@([a-z0-9_#-]*)$/i)
  if (!match) return null
  const query = match[2] ?? ''
  const atIndex = draft.lastIndexOf(`@${query}`)
  if (atIndex < 0) return null
  return { prefix: draft.slice(0, atIndex), query }
}

export function computeSwarmMentionCandidates(
  query: string,
  members: readonly SwarmMemberSnapshot[],
  channels: readonly SwarmChannelSnapshot[]
): string[] {
  const living = members
    .filter(member => !member.killed && member.state !== 'killed')
    .map(member => `@${member.name}`)
  const customChannels = channels
    .filter(ch => ch.name !== 'main' && !ch.archived)
    .map(ch => `@#${ch.name}`)
  const allTargets = ['@all', ...living, ...customChannels]
  const unique = [...new Set(allTargets)]
  const needle = query.trim().toLowerCase()
  if (!needle) return unique.slice(0, 6)
  return unique
    .filter(candidate => candidate.slice(1).toLowerCase().startsWith(needle))
    .slice(0, 6)
}

function renderMessageTokens(text: string, t: Theme, brightText: boolean) {
  const tokens = tokenizeSwarmMessageText(text)
  const baseColor = brightText ? t.color.text : t.ds.secondary
  return tokens.map((tok, index) => {
    if (tok.kind === 'done') {
      return (
        <Span bold color={t.color.ok} key={index}>
          {tok.value}
        </Span>
      )
    }
    if (tok.kind === 'stall' || tok.kind === 'broadcast') {
      return (
        <Span bold color={t.color.warn} key={index}>
          {tok.value}
        </Span>
      )
    }
    if (tok.kind === 'mention' || tok.kind === 'channel_mention') {
      return (
        <Span bold={brightText} color={t.color.accent} key={index}>
          {tok.value}
        </Span>
      )
    }
    if (tok.kind === 'seq_ref') {
      return (
        <Span color={t.color.brandGold} key={index}>
          {tok.value}
        </Span>
      )
    }
    return (
      <Span color={baseColor} key={index}>
        {tok.value}
      </Span>
    )
  })
}

export function SwarmOverlay({ sessionId, t }: { sessionId?: string | null; t: Theme }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const uiSid = useStore($uiSessionId)
  const uiState = useStore($uiState)
  const swarmStore = useStore($swarmStore)

  const sid = sessionId?.trim() || uiSid?.trim() || ''
  const slice = getSwarmSliceForSession(swarmStore, sid)
  const status = slice.status
  const messages = slice.messages

  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4) // paddingX={2} left + right
  const bottomPad = fullHeight >= 24 ? 1 : 0
  const bodyHeight = Math.max(8, fullHeight - 1 - bottomPad) // row 0 TopIdentityBar + bottom breathing row
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))

  const [selectedChannel, setSelectedChannel] = useState<string>('*')
  const [filterQuery, setFilterQuery] = useState('')
  const [activePane, setActivePane] = useState<FocusPane>('posts')
  const [follow, setFollow] = useState(true)
  const [showMessage, setShowMessage] = useState(true)
  const [zoomed, setZoomed] = useState(false)
  const [overviewExpanded, setOverviewExpanded] = useState(false)
  const [selectedPostIdx, setSelectedPostIdx] = useState(0)
  const [postScrollTop, setPostScrollTop] = useState(0)
  const [selectedMemberIdx, setSelectedMemberIdx] = useState(0)
  const [composeMode, setComposeMode] = useState<ComposeMode>(null)
  const [draft, setDraft] = useState('')
  const [confirmKillTarget, setConfirmKillTarget] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(status === null)
  const [boardFetching, setBoardFetching] = useState(false)
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [refreshTick, setRefreshTick] = useState(0)
  const [inspectedMemberName, setInspectedMemberName] = useState<string | null>(null)
  const [inspectData, setInspectData] = useState<SwarmMemberInspectResponse | null>(null)
  const [inspectLoading, setInspectLoading] = useState(false)
  const [animFrame, setAnimFrame] = useState(0)

  const alive = useRef(true)
  const messageScroll = useRef<ScrollBoxRenderable | null>(null)
  const overviewScroll = useRef<ScrollBoxRenderable | null>(null)
  const inspectScroll = useRef<ScrollBoxRenderable | null>(null)

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])

  // Subscribe directly when a live GatewayClient emitter is supplied so
  // standalone overlay renders receive 'swarm_event' frames immediately too.
  useEffect(() => {
    const gw = gateway?.gw as unknown as
      | {
          on?: (event: string, fn: (ev: GatewayEvent) => void) => void
          off?: (event: string, fn: (ev: GatewayEvent) => void) => void
        }
      | undefined
    if (!gw?.on || !gw?.off) return
    const onSwarmEvent = (ev: GatewayEvent) => {
      if (ev.type === 'swarm_event') {
        const eventSid = ev.payload?.session_id || ev.session_id || sid
        if (!sid || !eventSid || eventSid === sid) {
          applySwarmEvent(ev.payload, sid)
        }
      }
    }
    const onGatewayEvent = (ev: GatewayEvent) => {
      if (ev.type === 'gateway.ready') {
        setRefreshTick(v => v + 1)
      }
    }
    gw.on('swarm_event', onSwarmEvent)
    gw.on('event', onGatewayEvent)
    return () => {
      gw.off?.('swarm_event', onSwarmEvent)
      gw.off?.('event', onGatewayEvent)
    }
  }, [gateway?.gw, sid])

  // Reset per-session filters and sub-views cleanly when switching or resuming sessions.
  const prevSidRef = useRef(sid)
  useEffect(() => {
    if (prevSidRef.current !== sid) {
      prevSidRef.current = sid
      setSelectedChannel('*')
      setFilterQuery('')
      setInspectedMemberName(null)
      setInspectData(null)
      setOverviewExpanded(false)
      setZoomed(false)
      setConfirmKillTarget(null)
      setComposeMode(null)
      setDraft('')
      setFollow(true)
      setError('')
      setNote('')
    }
  }, [sid])

  useEffect(() => {
    let current = true
    if (!gateway) {
      setLoading(false)
      setBoardFetching(false)
      setError('Connect to a daemon to inspect the Immortals Board.')
      return
    }
    setLoading(status === null)
    setBoardFetching(true)
    void (async () => {
      try {
        const sessionParam = sid ? { session_id: sid } : {}
        const [rawStatus, rawBoard] = await Promise.all([
          gateway.rpc<Record<string, unknown>>('swarm.status', sessionParam, { reportError: false }),
          gateway.rpc<Record<string, unknown>>('swarm.board', { ...sessionParam, limit: 100 }, { reportError: false })
        ])
        if (!current) return
        if (!rawStatus) {
          setError('Could not load Immortals status.')
          return
        }
        if (rawStatus.ok === false) {
          setError(String(rawStatus.error ?? 'Immortals status request was refused.'))
          return
        }
        const appliedStatus = applySwarmStatus(rawStatus, sid)
        if (rawBoard && rawBoard.ok !== false) {
          applySwarmBoard(appliedStatus.session_id || sid, rawBoard, { resetIfEmptyHead: true })
        }
        setError('')
      } catch (cause) {
        if (current) setError(rpcErrorMessage(cause))
      } finally {
        if (current) {
          setLoading(false)
          setBoardFetching(false)
        }
      }
    })()

    return () => {
      current = false
    }
  }, [gateway, sid, refreshTick])

  // Load bounded transcript + live tool activity when inspecting a member.
  useEffect(() => {
    let current = true
    if (!inspectedMemberName || !gateway) {
      setInspectData(null)
      setInspectLoading(false)
      return
    }
    setInspectLoading(prev => (inspectData?.member.name === inspectedMemberName ? prev : true))
    void (async () => {
      try {
        const raw = await gateway.rpc<Record<string, unknown>>(
          'swarm.inspect',
          { ...(sid ? { session_id: sid } : {}), name: inspectedMemberName, limit: 60 },
          { reportError: false }
        )
        if (!current) return
        if (raw && raw.ok !== false) {
          setInspectData(normalizeSwarmInspectResponse(raw, sid, inspectedMemberName))
        }
      } catch {
        // Keep last snapshot or member row fallback if daemon predates swarm.inspect.
      } finally {
        if (current) setInspectLoading(false)
      }
    })()

    return () => {
      current = false
    }
  }, [gateway, sid, inspectedMemberName, refreshTick, slice.updatedAt])

  const counts = summarizeSwarmCounts(status)
  const anyWorking = counts.working > 0

  // Subtle unref'd 450ms sprite shimmer timer only while any member is working.
  useEffect(() => {
    if (!anyWorking) {
      setAnimFrame(0)
      return
    }
    const timer = setInterval(() => {
      setAnimFrame(prev => (prev + 1) % 2)
    }, 450)
    ;(timer as unknown as { unref?: () => void }).unref?.()
    return () => clearInterval(timer)
  }, [anyWorking])

  const channelTabs = useMemo(() => collectSwarmChannelTabs(status, messages), [status, messages])
  // Hide the channel strip completely when only #main exists.
  const hasCustomChannels = useMemo(
    () => channelTabs.some(ch => ch.name !== 'main'),
    [channelTabs]
  )
  const filterOrder = useMemo(
    () => (hasCustomChannels ? ['*', ...channelTabs.map(ch => ch.name)] : ['*']),
    [channelTabs, hasCustomChannels]
  )

  useEffect(() => {
    if (!filterOrder.includes(selectedChannel)) {
      setSelectedChannel('*')
    }
  }, [filterOrder, selectedChannel])

  const members = status?.members ?? []
  const clampedMemberIdx = Math.min(selectedMemberIdx, Math.max(0, members.length - 1))
  const inspectedMember = inspectedMemberName
    ? members.find(m => m.name === inspectedMemberName) ?? inspectData?.member
    : undefined
  const selectedMember = inspectedMember ?? members[clampedMemberIdx]
  const canKillSelected = Boolean(
    selectedMember &&
      selectedMember.role !== 'coordinator' &&
      !selectedMember.killed &&
      selectedMember.state !== 'killed'
  )

  const filteredMessages = useMemo(
    () => filterSwarmMessages(messages, selectedChannel, filterQuery),
    [messages, selectedChannel, filterQuery]
  )

  // Track latest post automatically whenever follow is ON.
  const latestPostSeq = filteredMessages.at(-1)?.seq ?? 0
  useEffect(() => {
    if (follow) {
      setSelectedPostIdx(Math.max(0, filteredMessages.length - 1))
    } else {
      setSelectedPostIdx(prev => Math.min(prev, Math.max(0, filteredMessages.length - 1)))
    }
  }, [follow, filteredMessages.length, latestPostSeq])

  const clampedPostIdx = Math.min(selectedPostIdx, Math.max(0, filteredMessages.length - 1))
  const selectedPost = filteredMessages[clampedPostIdx]

  const explicitOverview = useMemo(
    () => parseSwarmOverview(status, messages),
    [status, messages]
  )
  const overviewModel = useMemo(
    () => resolveSwarmOverview(status, messages),
    [status, messages]
  )

  // Latest message timestamp per member for `posted Xm ago` roster subtitles.
  const lastPostTimeByMember = useMemo(() => {
    const map = new Map<string, string>()
    for (const msg of messages) {
      if (msg.time) map.set(msg.agent, msg.time)
    }
    return map
  }, [messages])

  const rosterItems = useMemo<ImmortalRosterItem[]>(() => {
    return members.map(member => {
      const isCoord = member.role === 'coordinator'
      const lastTs = member.last_post_time || lastPostTimeByMember.get(member.name)
      const rel = lastTs ? formatSwarmRelativeTime(lastTs) : ''
      const postedLabel = rel ? `posted ${rel}` : ''
      let subtitle = ''
      if (member.killed || member.state === 'killed') {
        subtitle = postedLabel ? `killed · ${rel}` : 'killed'
      } else if (member.state === 'working' && member.current_activity) {
        subtitle = clampText(member.current_activity, 24)
      } else if (member.error) {
        subtitle = clampText(member.error, 24)
      } else if (postedLabel) {
        subtitle = postedLabel
      } else if (member.added_by && member.added_by !== 'coordinator') {
        subtitle = `← @${member.added_by}`
      } else if (member.workspace !== 'inherit') {
        subtitle = `ws:${member.workspace}`
      }
      return {
        id: member.name,
        name: member.name,
        role: member.role,
        state: toSpriteState(member),
        isCoordinator: isCoord,
        color: memberAccentColor(member.name, t, isCoord),
        ...(subtitle ? { subtitle } : {})
      }
    })
  }, [members, lastPostTimeByMember, t])

  const mentionState = useMemo(
    () => (composeMode === 'post' ? extractComposeMentionQuery(draft) : null),
    [composeMode, draft]
  )
  const mentionCandidates = useMemo(
    () =>
      composeMode === 'post'
        ? computeSwarmMentionCandidates(mentionState?.query ?? '', members, channelTabs)
        : [],
    [composeMode, mentionState?.query, members, channelTabs]
  )

  const visibleChannels = useMemo(() => {
    if (!hasCustomChannels) return []
    const tabs = [
      { name: '*', label: 'All', archived: false },
      ...channelTabs.map(ch => ({
        name: ch.name,
        label: `#${ch.name}${ch.archived ? ' [archived]' : ''}`,
        archived: ch.archived
      }))
    ]
    const selected = Math.max(0, tabs.findIndex(ch => ch.name === selectedChannel))
    let start = selected
    let end = selected + 1
    let space = innerWidth - 12 - Bun.stringWidth(tabs[selected]!.label) - 2
    while (start > 0 && Bun.stringWidth(tabs[start - 1]!.label) + 3 <= space) {
      space -= Bun.stringWidth(tabs[--start]!.label) + 3
    }
    while (end < tabs.length && Bun.stringWidth(tabs[end]!.label) + 3 <= space) {
      space -= Bun.stringWidth(tabs[end++]!.label) + 3
    }
    return tabs.slice(start, end)
  }, [hasCustomChannels, channelTabs, selectedChannel, innerWidth])

  // ── Full-Screen Responsive Layout & Strict Row Budgeting ─────────────
  const inSubView = Boolean(inspectedMemberName || overviewExpanded || zoomed)
  const ultraShort = fullHeight < 22
  const showCrest = !inSubView && fullHeight >= 22 && fullWidth >= 54
  const showOverview = !inSubView && fullHeight >= 24
  const showRosterSection = !inSubView && (!ultraShort || activePane === 'roster')
  const compactRoster = fullHeight < 22 || fullWidth < 58

  const headerTopMargin = fullHeight >= 26 ? 1 : 0
  const headerBottomMargin = showCrest && fullHeight >= 28 ? 1 : 0
  const headerRows = showCrest
    ? 6 + headerTopMargin + headerBottomMargin
    : 1 + headerTopMargin + (hasCustomChannels && !inSubView ? 1 : 0)

  const maxOverviewThreads = fullHeight >= 34 ? 3 : fullHeight >= 28 ? 2 : 1
  const visibleOverviewThreads = overviewModel.threads.slice(0, maxOverviewThreads)
  const overviewBottomMargin = showOverview && fullHeight >= 30 ? 1 : 0
  const overviewRows = showOverview
    ? 1 + 1 + visibleOverviewThreads.length + overviewBottomMargin
    : 0

  // Pack roster cards using their actual estimated widths so heterogeneous
  // subtitles (e.g. one long activity beside short names) fit all members on
  // 1 row on 120+ col terminals while still preventing wrap overflow on 40x18.
  const cardWidths = useMemo(
    () =>
      rosterItems.map(item => {
        const labelLen = Math.max(
          item.name.length + (item.isCoordinator ? 4 : 2),
          (item.subtitle ?? '').length,
          10
        )
        // 2x2 quadrant-block 24x6 Simurgh sprite is 12 cols + 1 gap + label + 2 selection pad
        return Math.min(innerWidth, (compactRoster ? 0 : 13) + labelLen + 2)
      }),
    [rosterItems, compactRoster, innerWidth]
  )
  const showFooterStatusLine = fullHeight >= 20
  const footerRows = showFooterStatusLine ? 2 : 1
  const bannerRows =
    (composeMode ? 3 : 0) + (confirmKillTarget ? 1 : 0) + (error || note ? 1 : 0)
  const availUltraShortRosterRows = Math.max(3, bodyHeight - headerRows - footerRows - bannerRows - 1)
  const maxRosterGridRows = ultraShort
    ? Math.max(1, Math.floor((availUltraShortRosterRows + 2) / 5))
    : fullHeight >= 40
      ? 2
      : 1

  const rosterLayout = useMemo(() => {
    if (rosterItems.length === 0) {
      return { items: [] as ImmortalRosterItem[], gridRows: 0, pageStep: 1 }
    }
    // Simulate wrapping row counts for a candidate slice [start, end)
    const countWrappedRows = (start: number, end: number): number => {
      let rows = 1
      let rowUsed = 0
      for (let i = start; i < end; i += 1) {
        const w = cardWidths[i] ?? 20
        if (rowUsed > 0 && rowUsed + 2 + w > innerWidth) {
          rows += 1
          rowUsed = w
        } else {
          rowUsed = rowUsed === 0 ? w : rowUsed + 2 + w
        }
      }
      return rows
    }
    // Expand around clampedMemberIdx while staying within maxRosterGridRows
    let start = Math.max(0, Math.min(rosterItems.length - 1, clampedMemberIdx))
    let end = start + 1
    while (end < rosterItems.length && countWrappedRows(start, end + 1) <= maxRosterGridRows) {
      end += 1
    }
    while (start > 0 && countWrappedRows(start - 1, end) <= maxRosterGridRows) {
      start -= 1
    }
    const gridRows = countWrappedRows(start, end)
    const approxPerRow = Math.max(1, Math.ceil((end - start) / Math.max(1, gridRows)))
    return {
      items: rosterItems.slice(start, end),
      gridRows,
      pageStep: approxPerRow
    }
  }, [rosterItems, cardWidths, clampedMemberIdx, innerWidth, maxRosterGridRows])

  const cardsPerRow = rosterLayout.pageStep
  const rosterSlice = { items: rosterLayout.items }
  const actualRosterGridRows = rosterLayout.gridRows
  const rosterGridHeight =
    actualRosterGridRows === 0 ? 1 : actualRosterGridRows * 3 + Math.max(0, actualRosterGridRows - 1) * 2
  const rosterBottomMargin = showRosterSection && fullHeight >= 30 ? 1 : 0
  const rosterRows = showRosterSection ? 1 + rosterGridHeight + rosterBottomMargin : 0

  const remainingForPostsAndMessage = Math.max(
    4,
    bodyHeight - headerRows - overviewRows - rosterRows - footerRows - bannerRows
  )

  const canShowMessageSplit =
    !inSubView &&
    showMessage &&
    fullHeight >= 22 &&
    remainingForPostsAndMessage >= 7

  const desiredMessageRows = Math.max(7, Math.floor(fullHeight * 0.28))
  const messageSectionRows = canShowMessageSplit
    ? Math.min(desiredMessageRows, Math.max(3, remainingForPostsAndMessage - 4))
    : 0
  const messageBodyHeight = Math.max(2, messageSectionRows - 1)
  const postsSectionRows = Math.max(2, remainingForPostsAndMessage - messageSectionRows)
  const visiblePostRows = Math.max(1, postsSectionRows - 1)

  // Keep selectedPostIdx inside [postViewStart, postViewStart + visiblePostRows - 1].
  const maxPostScrollTop = Math.max(0, filteredMessages.length - visiblePostRows)
  const effectivePostScrollTop = Math.max(
    0,
    Math.min(
      maxPostScrollTop,
      clampedPostIdx < postScrollTop
        ? clampedPostIdx
        : clampedPostIdx >= postScrollTop + visiblePostRows
          ? clampedPostIdx - visiblePostRows + 1
          : postScrollTop
    )
  )
  useEffect(() => {
    if (effectivePostScrollTop !== postScrollTop) {
      setPostScrollTop(effectivePostScrollTop)
    }
  }, [effectivePostScrollTop, postScrollTop])

  const postViewStart = effectivePostScrollTop
  const postViewEnd = Math.min(filteredMessages.length, postViewStart + visiblePostRows)
  const visiblePosts = filteredMessages.slice(postViewStart, postViewEnd)
  const pageStep = Math.max(2, visiblePostRows - 1)

  // If message pane gets hidden on resize, don't leave focus trapped on 'message'.
  useEffect(() => {
    if (activePane === 'message' && !canShowMessageSplit && !zoomed) {
      setActivePane('posts')
    }
  }, [activePane, canShowMessageSplit, zoomed])

  const closeOverlay = () => {
    patchOverlayState({ swarm: false })
    focusComposer()
  }

  const toggleFollow = () => {
    setFollow(prev => {
      const next = !prev
      if (next) {
        setSelectedPostIdx(Math.max(0, filteredMessages.length - 1))
      }
      return next
    })
  }

  const selectPostAt = (index: number) => {
    const clamped = Math.max(0, Math.min(Math.max(0, filteredMessages.length - 1), index))
    setActivePane('posts')
    setSelectedPostIdx(clamped)
    if (clamped < filteredMessages.length - 1) {
      setFollow(false)
    }
  }

  const cycleChannel = (delta: number) => {
    if (!hasCustomChannels) return
    const idx = Math.max(0, filterOrder.indexOf(selectedChannel))
    const next = filterOrder[(idx + delta + filterOrder.length) % filterOrder.length] ?? '*'
    setSelectedChannel(next)
    setFollow(true)
  }

  const cyclePane = (delta: number) => {
    const order: FocusPane[] = ['posts']
    if (members.length > 0) order.push('roster')
    if (canShowMessageSplit) order.push('message')
    const idx = Math.max(0, order.indexOf(activePane))
    setActivePane(order[(idx + delta + order.length) % order.length] ?? 'posts')
  }

  const executeKill = async (targetName: string) => {
    if (!gateway || busy) return
    setBusy(true)
    setError('')
    setNote('')
    setConfirmKillTarget(null)
    try {
      const res = await gateway.rpc<SwarmKillResponse>(
        'swarm.kill',
        { ...(sid ? { session_id: sid } : {}), name: targetName },
        { reportError: false }
      )
      if (!alive.current) return
      if (!res || res.ok === false) {
        setError(res?.error || `Could not kill @${targetName}.`)
        return
      }
      const killedList =
        Array.isArray(res.killed) && res.killed.length > 0
          ? res.killed.map(n => `@${n}`).join(', ')
          : `@${targetName}`
      setNote(`Stopped ${killedList}`)
      await refreshSwarmSession(gateway.rpc, sid, { reportError: false })
    } catch (cause) {
      if (alive.current) setError(rpcErrorMessage(cause))
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  const requestKillSelected = () => {
    if (!selectedMember) return
    if (selectedMember.role === 'coordinator') {
      setNote('Coordinator cannot be killed.')
      return
    }
    if (selectedMember.killed || selectedMember.state === 'killed') {
      setNote(`@${selectedMember.name} is already stopped.`)
      return
    }
    if (
      (selectedMember.role === 'narrator' || selectedMember.role === 'monitor') &&
      confirmKillTarget !== selectedMember.name
    ) {
      setError('')
      setNote('')
      setConfirmKillTarget(selectedMember.name)
      return
    }
    void executeKill(selectedMember.name)
  }

  const submitCompose = async () => {
    if (!composeMode || busy) return
    if (composeMode === 'filter') {
      setFilterQuery(draft.trim())
      setComposeMode(null)
      setDraft('')
      return
    }
    if (!gateway) return
    const text = draft.trim()
    if (composeMode !== 'model' && !text) {
      setError(composeMode === 'feedback' ? 'Enter feedback for @narrator.' : 'Enter a message to post.')
      return
    }
    setBusy(true)
    setError('')
    setNote('')
    try {
      if (composeMode === 'post') {
        const channel = selectedChannel === '*' ? 'main' : selectedChannel
        const res = await gateway.rpc<SwarmPostResponse & { ok?: boolean; error?: string }>(
          'swarm.post',
          { ...(sid ? { session_id: sid } : {}), text, channel },
          { reportError: false }
        )
        if (!alive.current) return
        if (!res || res.ok === false) {
          setError(res?.error || 'Failed to post message to board.')
          return
        }
        setComposeMode(null)
        setDraft('')
        setFollow(true)
        setNote(`Posted #${res.seq} to #${res.channel || channel}`)
        await refreshSwarmSession(gateway.rpc, sid, { reportError: false })
        return
      }

      if (composeMode === 'feedback') {
        const res = await gateway.rpc<SwarmPostResponse & { ok?: boolean; error?: string }>(
          'swarm.post',
          { ...(sid ? { session_id: sid } : {}), text, as_feedback: true },
          { reportError: false }
        )
        if (!alive.current) return
        if (!res || res.ok === false) {
          setError(res?.error || 'Failed to send feedback to @narrator.')
          return
        }
        setComposeMode(null)
        setDraft('')
        setFollow(true)
        setNote(`Sent feedback to @narrator (#${res.seq})`)
        await refreshSwarmSession(gateway.rpc, sid, { reportError: false })
        return
      }

      if (composeMode === 'model' && selectedMember) {
        const res = await gateway.rpc<SwarmModelResponse>(
          'swarm.model',
          {
            ...(sid ? { session_id: sid } : {}),
            name: selectedMember.name,
            ...(text ? { model: text } : {})
          },
          { reportError: false }
        )
        if (!alive.current) return
        if (!res || res.ok === false) {
          setError(res?.error || `Failed to switch model for @${selectedMember.name}.`)
          return
        }
        setComposeMode(null)
        setDraft('')
        setNote(`Switched @${selectedMember.name}${res.model ? ` → ${res.model}` : ''}`)
        await refreshSwarmSession(gateway.rpc, sid, { reportError: false })
      }
    } catch (cause) {
      if (alive.current) setError(rpcErrorMessage(cause))
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name
    const seq = event.sequence ?? ''

    // Alt+S (Option+S on macOS) toggles the Immortals Board closed cleanly.
    if (
      (((event.meta || event.option) && key === 's' && !event.ctrl && !event.super) ||
        (!composeMode && seq === 'ß'))
    ) {
      event.preventDefault()
      event.stopPropagation()
      closeOverlay()
      return
    }

    if (key === 'escape') {
      event.preventDefault()
      event.stopPropagation()
      if (composeMode) {
        if (composeMode === 'filter') setFilterQuery('')
        setComposeMode(null)
        setDraft('')
        setError('')
        return
      }
      if (confirmKillTarget) {
        setConfirmKillTarget(null)
        return
      }
      if (inspectedMemberName) {
        setInspectedMemberName(null)
        setInspectData(null)
        return
      }
      if (overviewExpanded) {
        setOverviewExpanded(false)
        return
      }
      if (zoomed) {
        setZoomed(false)
        return
      }
      if (filterQuery) {
        setFilterQuery('')
        return
      }
      closeOverlay()
      return
    }

    if (busy) {
      event.preventDefault()
      event.stopPropagation()
      return
    }

    // Direct placeholder-safe compose editing (zero <input> cursor stomp on placeholder).
    if (composeMode) {
      event.preventDefault()
      event.stopPropagation()
      if (key === 'tab' && composeMode === 'post' && mentionState && mentionCandidates.length > 0) {
        setDraft(`${mentionState.prefix}${mentionCandidates[0]} `)
        return
      }
      if (isAcceptKey(event)) {
        void submitCompose()
        return
      }
      if (key === 'backspace') {
        setDraft(prev => {
          const next = prev.slice(0, -1)
          if (composeMode === 'filter') setFilterQuery(next)
          return next
        })
        return
      }
      if (event.ctrl && key === 'u') {
        setDraft('')
        if (composeMode === 'filter') setFilterQuery('')
        return
      }
      if (!event.ctrl && !event.meta && !event.super && !event.option && seq.length > 0 && !/[\x00-\x1f\x7f]/.test(seq)) {
        setDraft(prev => {
          const next = prev + seq
          if (composeMode === 'filter') setFilterQuery(next)
          return next
        })
      }
      return
    }

    if (confirmKillTarget) {
      event.preventDefault()
      event.stopPropagation()
      if (
        key === 'y' ||
        isAcceptKey(event) ||
        key === 'x' ||
        seq === 'K' ||
        (key === 'k' && event.shift)
      ) {
        void executeKill(confirmKillTarget)
      } else if (key === 'n') {
        setConfirmKillTarget(null)
      }
      return
    }

    if (inspectedMemberName && (key === 'backspace' || key === 'delete')) {
      event.preventDefault()
      event.stopPropagation()
      setInspectedMemberName(null)
      setInspectData(null)
      return
    }

    if (key === 'tab' && !inSubView) {
      event.preventDefault()
      event.stopPropagation()
      cyclePane(event.shift ? -1 : 1)
      return
    }

    if (seq === '[' || seq === ']') {
      event.preventDefault()
      event.stopPropagation()
      if (hasCustomChannels) {
        cycleChannel(seq === '[' ? -1 : 1)
      } else {
        cyclePane(seq === '[' ? -1 : 1)
      }
      return
    }

    if (seq === '1') {
      event.preventDefault()
      event.stopPropagation()
      setInspectedMemberName(null)
      setOverviewExpanded(false)
      setZoomed(false)
      setActivePane('posts')
      return
    }

    if (seq === '2') {
      event.preventDefault()
      event.stopPropagation()
      setInspectedMemberName(null)
      setOverviewExpanded(false)
      setZoomed(false)
      setActivePane('roster')
      return
    }

    if (seq === '3' || (key === 'o' && !event.ctrl && !event.meta)) {
      event.preventDefault()
      event.stopPropagation()
      setInspectedMemberName(null)
      setZoomed(false)
      setOverviewExpanded(prev => !prev)
      return
    }

    if (key === 'z' && !event.ctrl && !event.meta && !inspectedMemberName && !overviewExpanded) {
      event.preventDefault()
      event.stopPropagation()
      if (selectedPost) setZoomed(prev => !prev)
      return
    }

    if (key === 'space' && !event.ctrl && !event.meta && !inspectedMemberName && !overviewExpanded) {
      event.preventDefault()
      event.stopPropagation()
      if (activePane === 'roster' && selectedMember) {
        setError('')
        setNote('')
        setInspectedMemberName(selectedMember.name)
      } else if (selectedPost) {
        setZoomed(prev => !prev)
      }
      return
    }

    if (isAcceptKey(event) && !inspectedMemberName && !overviewExpanded) {
      event.preventDefault()
      event.stopPropagation()
      if (activePane === 'roster' && selectedMember) {
        setError('')
        setNote('')
        setInspectedMemberName(selectedMember.name)
      } else if (zoomed) {
        setZoomed(false)
      } else {
        setShowMessage(prev => !prev)
      }
      return
    }

    if (key === 'p' && !event.ctrl && !event.meta && !inspectedMemberName) {
      event.preventDefault()
      event.stopPropagation()
      setError('')
      setNote('')
      setDraft(filterQuery)
      setComposeMode('filter')
      return
    }

    if (key === 'f' && !event.ctrl && !event.meta && !event.shift && seq !== 'F') {
      event.preventDefault()
      event.stopPropagation()
      toggleFollow()
      return
    }

    if (
      ((key === 'n' && !event.ctrl && !event.meta) || (key === 'f' && event.shift) || seq === 'F') &&
      !event.ctrl &&
      !event.meta
    ) {
      event.preventDefault()
      event.stopPropagation()
      setError('')
      setNote('')
      setDraft('')
      setComposeMode('feedback')
      return
    }

    if ((key === 'r' && !event.meta) || (event.ctrl && key === 'r')) {
      event.preventDefault()
      event.stopPropagation()
      setError('')
      setNote('')
      setRefreshTick(v => v + 1)
      return
    }

    if (key === 'i' && !event.ctrl && !event.meta) {
      event.preventDefault()
      event.stopPropagation()
      const activeChannelObj = channelTabs.find(ch => ch.name === selectedChannel)
      if (selectedChannel !== '*' && activeChannelObj?.archived) {
        setError(`Channel #${selectedChannel} is archived — switch to #main to post.`)
        return
      }
      setError('')
      setNote('')
      setDraft('')
      setComposeMode('post')
      return
    }

    if (key === 'm' && !event.ctrl && !event.meta && selectedMember) {
      event.preventDefault()
      event.stopPropagation()
      if (selectedMember.killed || selectedMember.state === 'killed') {
        setNote(`@${selectedMember.name} is killed and cannot switch models.`)
        return
      }
      if (selectedMember.state === 'working') {
        setNote(`Wait for @${selectedMember.name} to park before switching models.`)
        return
      }
      setError('')
      setNote('')
      setDraft('')
      setComposeMode('model')
      return
    }

    if ((key === 'x' && !event.ctrl && !event.meta) || seq === 'K' || (key === 'k' && event.shift)) {
      event.preventDefault()
      event.stopPropagation()
      requestKillSelected()
      return
    }

    if (isPageUpKey(event)) {
      event.preventDefault()
      event.stopPropagation()
      if (inspectedMemberName) {
        inspectScroll.current?.scrollBy(-6)
      } else if (overviewExpanded) {
        overviewScroll.current?.scrollBy(-6)
      } else if (zoomed || activePane === 'message') {
        messageScroll.current?.scrollBy(-6)
      } else if (activePane === 'roster' && members.length > 0) {
        setSelectedMemberIdx(prev => Math.max(0, prev - cardsPerRow))
      } else if (filteredMessages.length > 0) {
        setFollow(false)
        setSelectedPostIdx(prev => Math.max(0, prev - pageStep))
      }
      return
    }

    if (isPageDownKey(event)) {
      event.preventDefault()
      event.stopPropagation()
      if (inspectedMemberName) {
        inspectScroll.current?.scrollBy(6)
      } else if (overviewExpanded) {
        overviewScroll.current?.scrollBy(6)
      } else if (zoomed || activePane === 'message') {
        messageScroll.current?.scrollBy(6)
      } else if (activePane === 'roster' && members.length > 0) {
        setSelectedMemberIdx(prev => Math.min(members.length - 1, prev + cardsPerRow))
      } else if (filteredMessages.length > 0) {
        const nextIdx = Math.min(filteredMessages.length - 1, clampedPostIdx + pageStep)
        setSelectedPostIdx(nextIdx)
        if (nextIdx === filteredMessages.length - 1) setFollow(true)
      }
      return
    }

    if (key === 'home') {
      event.preventDefault()
      event.stopPropagation()
      if (inspectedMemberName) {
        inspectScroll.current?.scrollTo(0)
      } else if (overviewExpanded) {
        overviewScroll.current?.scrollTo(0)
      } else if (zoomed || activePane === 'message') {
        messageScroll.current?.scrollTo(0)
      } else if (activePane === 'roster' && members.length > 0) {
        setSelectedMemberIdx(0)
      } else if (filteredMessages.length > 0) {
        setFollow(false)
        setSelectedPostIdx(0)
      }
      return
    }

    if (key === 'end') {
      event.preventDefault()
      event.stopPropagation()
      if (inspectedMemberName) {
        inspectScroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      } else if (overviewExpanded) {
        overviewScroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      } else if (zoomed || activePane === 'message') {
        messageScroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      } else if (activePane === 'roster' && members.length > 0) {
        setSelectedMemberIdx(Math.max(0, members.length - 1))
      } else if (filteredMessages.length > 0) {
        setSelectedPostIdx(filteredMessages.length - 1)
        setFollow(true)
      }
      return
    }

    if ((key === 'left' || key === 'right') && !event.ctrl && !event.meta && !event.shift) {
      event.preventDefault()
      event.stopPropagation()
      if (!inSubView && activePane === 'roster' && members.length > 0) {
        const delta = key === 'left' ? -1 : 1
        setSelectedMemberIdx(prev => Math.max(0, Math.min(members.length - 1, prev + delta)))
      } else if (!inSubView) {
        cyclePane(key === 'left' ? -1 : 1)
      }
      return
    }

    if (
      key === 'up' ||
      key === 'down' ||
      (key === 'k' && !event.shift && !event.ctrl && !event.meta) ||
      (key === 'j' && !event.ctrl && !event.meta)
    ) {
      event.preventDefault()
      event.stopPropagation()
      const delta = key === 'up' || key === 'k' ? -1 : 1
      if (inspectedMemberName) {
        inspectScroll.current?.scrollBy(delta * 2)
      } else if (overviewExpanded) {
        overviewScroll.current?.scrollBy(delta * 2)
      } else if (zoomed || activePane === 'message') {
        messageScroll.current?.scrollBy(delta * 2)
      } else if (activePane === 'roster' && members.length > 0) {
        setSelectedMemberIdx(prev => Math.max(0, Math.min(members.length - 1, prev + delta)))
      } else if (filteredMessages.length > 0) {
        const nextIdx = Math.max(0, Math.min(filteredMessages.length - 1, clampedPostIdx + delta))
        setSelectedPostIdx(nextIdx)
        if (delta < 0) setFollow(false)
        else if (nextIdx === filteredMessages.length - 1) setFollow(true)
      }
    }
  })

  usePaste(event => {
    if (!composeMode || busy) return
    event.preventDefault()
    event.stopPropagation()
    const pasted = new TextDecoder().decode(event.bytes).replace(/[\r\n]+/g, ' ')
    if (!pasted) return
    setDraft(prev => {
      const next = prev + pasted
      if (composeMode === 'filter') setFilterQuery(next)
      return next
    })
  })

  const rawTitle = status?.title.trim() || 'Immortals'
  const headSeq = Math.max(status?.head ?? 0, slice.head)
  const postCountLabel = `${headSeq} post${headSeq === 1 ? '' : 's'}`
  const postChannel = selectedChannel === '*' ? 'main' : selectedChannel
  const modelSummary = summarizeSwarmModels(members)

  // Column formatting for Posts table
  const maxVisibleSeq = Math.max(headSeq, filteredMessages.at(-1)?.seq ?? 1)
  const seqColWidth = Math.max(2, `#${maxVisibleSeq}`.length)
  const showTimeCol = innerWidth >= 48
  const authorColWidth = innerWidth >= 96 ? 15 : innerWidth >= 66 ? 12 : 9

  const overviewMetaMax = Math.max(12, innerWidth - 'Overview · '.length - 2)
  const overviewMetaRaw =
    overviewModel.totalTasks > 0
      ? `${overviewModel.doneTasks} of ${overviewModel.totalTasks} tasks done`
      : members.length > 0
        ? `${counts.working} working · ${counts.waiting} waiting`
        : 'idle'
  const overviewMeta = clampText(overviewMetaRaw, overviewMetaMax)
  const overviewExpandedMeta = (() => {
    const withAuthor = explicitOverview?.author
      ? `${overviewMetaRaw} · @${explicitOverview.author}`
      : overviewMetaRaw
    return withAuthor.length <= overviewMetaMax ? withAuthor : overviewMeta
  })()

  const rosterBaseMeta =
    members.length === 0
      ? '0 members'
      : `${members.length} member${members.length === 1 ? '' : 's'}${counts.waiting > 0 ? `, ${counts.waiting} waiting` : counts.working > 0 ? `, ${counts.working} working` : ''}`
  const rosterMetaMax = Math.max(12, innerWidth - 'Roster · '.length - 2)
  const rosterMetaFull = [
    rosterBaseMeta,
    ...(modelSummary ? [modelSummary] : []),
    ...(activePane === 'roster' ? ['focused'] : [])
  ].join(' · ')
  const rosterMeta =
    rosterMetaFull.length <= rosterMetaMax
      ? rosterMetaFull
      : activePane === 'roster' && `${rosterBaseMeta} · focused`.length <= rosterMetaMax
        ? `${rosterBaseMeta} · focused`
        : clampText(rosterBaseMeta, rosterMetaMax)

  const postsMetaMax = Math.max(12, innerWidth - 'Posts · '.length - 2)
  const postsMetaRaw = [
    `${filteredMessages.length} total`,
    ...(filteredMessages.length > 0 ? [`rows ${postViewStart + 1}-${postViewEnd} of ${filteredMessages.length}`] : []),
    ...(selectedChannel !== '*' ? [`#${selectedChannel}`] : []),
    ...(filterQuery.trim() ? [`filter "${clampText(filterQuery.trim(), 14)}"`] : [])
  ].join(' · ')
  const postsMeta = clampText(postsMetaRaw, postsMetaMax)

  const selectedPostTimeFull = selectedPost ? formatSwarmTime(selectedPost.time) : ''
  const selectedPostRel = selectedPost?.time ? formatSwarmRelativeTime(selectedPost.time) : ''
  const messageHeaderMetaMax = Math.max(12, innerWidth - 'Message · '.length - 2)
  const messageHeaderMetaRaw = selectedPost
    ? `#${selectedPost.seq} ${selectedPost.agent}${selectedPostTimeFull ? ` · ${selectedPostTimeFull}` : ''}${selectedPost.channel !== 'main' ? ` · #${selectedPost.channel}` : ''}${zoomed ? ' · zoomed' : ''}${activePane === 'message' && !zoomed ? ' · focused' : ''}`
    : 'none selected'
  const messageHeaderMeta = clampText(messageHeaderMetaRaw, messageHeaderMetaMax)

  // Footer status line
  const footerStatusText = (() => {
    if (inspectedMemberName && selectedMember) {
      const modelText = selectedMember.model_display_name || selectedMember.model || 'default'
      return `Member @${selectedMember.name} · ${selectedMember.state} · ${modelText} · ws:${selectedMember.workspace}`
    }
    if (activePane === 'roster' && selectedMember) {
      const lineage =
        selectedMember.added_by && selectedMember.added_by !== 'coordinator'
          ? ` ← @${selectedMember.added_by}`
          : ''
      const ws = selectedMember.workspace !== 'inherit' ? ` · ws:${selectedMember.workspace}` : ''
      return `Member ${clampedMemberIdx + 1}/${members.length} (@${selectedMember.name}${lineage} · ${selectedMember.state}${ws})`
    }
    if (selectedPost) {
      const timeDetails = selectedPostTimeFull
        ? ` at ${selectedPostTimeFull}${selectedPostRel ? `, ${selectedPostRel}` : ''}`
        : ''
      return `Post ${clampedPostIdx + 1}/${filteredMessages.length} (seq #${selectedPost.seq} by ${selectedPost.agent}${timeDetails})`
    }
    return filterQuery.trim()
      ? `0 posts matching "${filterQuery.trim()}"`
      : 'No posts yet'
  })()

  // Footer key hints (fitted cleanly across full innerWidth with Esc always pinned)
  const footerHintsText = (() => {
    if (busy) return 'Applying Immortals action…'
    if (composeMode === 'filter') {
      return fitHints([ESC_BACK_HINT], ['Enter apply filter'], innerWidth)
    }
    if (composeMode) {
      return mentionState && mentionCandidates.length > 0
        ? fitHints([ESC_BACK_HINT], ['Tab complete @mention', 'Enter submit'], innerWidth)
        : fitHints([ESC_BACK_HINT], ['Enter submit'], innerWidth)
    }
    if (confirmKillTarget) {
      return fitHints([ESC_BACK_HINT], ['Y/Enter confirm'], innerWidth)
    }
    if (inspectedMemberName) {
      return fitHints(
        [ESC_BACK_HINT],
        [PAGE_KEY_HINT, '↑↓ scroll', 'm model', ...(canKillSelected ? ['x stop'] : [])],
        innerWidth
      )
    }
    if (overviewExpanded) {
      return fitHints([ESC_BACK_HINT], [PAGE_KEY_HINT, '↑↓ scroll', 'n feedback'], innerWidth)
    }
    if (zoomed) {
      return fitHints([ESC_BACK_HINT], [PAGE_KEY_HINT, '↑↓ scroll', 'z/space unzoom'], innerWidth)
    }
    const escPin = filterQuery.trim() ? ESC_BACK_HINT : ESC_CLOSE_HINT
    if (innerWidth < 72) {
      return fitHints(
        ['tab pane', escPin],
        ['z zoom', 'p filter', 'f follow', 'i post', ...(canKillSelected ? ['x stop'] : [])],
        innerWidth
      )
    }
    const coreHints: string[] = [
      'tab switch pane',
      activePane === 'roster' ? 'enter inspect' : 'space expand',
      'p filter',
      'f follow',
      'z zoom',
      'i post',
      ...(selectedMember && !selectedMember.killed && selectedMember.state !== 'killed' ? ['m model'] : []),
      ...(canKillSelected ? ['x stop'] : [])
    ]
    const extraHints: string[] = [
      ...(activePane !== 'roster' && canShowMessageSplit ? [showMessage ? 'enter hide msg' : 'enter show msg'] : []),
      'n feedback',
      ...(hasCustomChannels ? ['[ ] channel'] : []),
      'r refresh'
    ]
    // Preserve Screenshot #4's left-to-right reading order while dropping secondary hints first.
    const chosen = [...coreHints]
    for (const hint of extraHints) {
      const candidate = [...chosen, hint, escPin].join(' · ')
      if (Bun.stringWidth(candidate) <= innerWidth) {
        chosen.push(hint)
      }
    }
    return fitHints([escPin], chosen, innerWidth)
  })()

  const followBadgeText = `[follow: ${follow ? 'on' : 'off'}]`
  const compactTitlePrefix = !showCrest && innerWidth < 52 ? 'Immortals "' : 'Immortals board "'
  const showHeaderPostCount = showCrest || innerWidth >= 44
  const headerAvailCols = showCrest ? Math.max(20, innerWidth - 20) : innerWidth
  const headerFixedCols =
    compactTitlePrefix.length +
    1 +
    (showHeaderPostCount ? 3 + postCountLabel.length : 0) +
    3 +
    followBadgeText.length
  const headerTitleMax = Math.max(6, headerAvailCols - headerFixedCols)
  const clampedHeaderTitle = clampText(rawTitle, headerTitleMax)

  const overviewTitleMax = Math.min(34, Math.max(14, Math.floor(innerWidth * 0.28)))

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
      {/* Row 0: Quiet top identity bar matching `agy` Swarm Board */}
      <TopIdentityBar cwdLabel={cwdLabel} t={t} />

      {/* Full-Width Solid Canvas Content */}
      <Box
        flexDirection="column"
        flexGrow={1}
        flexShrink={1}
        minHeight={0}
        overflow="hidden"
        paddingBottom={bottomPad}
        paddingX={2}
        width="100%"
      >
        {/* Top Header: Simurgh Crest + Immortals board "<title>" · <head> posts · [follow: on|off] */}
        {showCrest ? (
          <Box
            alignItems="center"
            flexDirection="row"
            flexShrink={0}
            gap={2}
            marginBottom={headerBottomMargin}
            marginTop={headerTopMargin}
            width="100%"
          >
            <ImmortalCrestSprite active={anyWorking} frame={animFrame} t={t} />
            <Box flexDirection="column" flexGrow={1} minWidth={0}>
              <Box flexDirection="row" flexShrink={0} overflow="hidden">
                <Text wrap="truncate-end">
                  <Span bold color={t.color.accent}>
                    {`${compactTitlePrefix}${clampedHeaderTitle}"`}
                  </Span>
                  <Span color={t.ds.separator}>{' · '}</Span>
                  <Span color={t.ds.secondary}>{postCountLabel}</Span>
                  <Span color={t.ds.separator}>{' · '}</Span>
                </Text>
                <Box flexShrink={0} onMouseDown={toggleFollow}>
                  <Text color={follow ? t.color.ok : t.ds.meta} wrap="truncate-end">
                    {followBadgeText}
                  </Text>
                </Box>
              </Box>
              {hasCustomChannels ? (
                <Box flexDirection="row" flexShrink={0} gap={1} marginTop={1} overflow="hidden">
                  {visibleChannels.map(({ name: chKey, label, archived }) => {
                    const isSelected = selectedChannel === chKey
                    return (
                      <Box
                        backgroundColor={isSelected ? t.ds.selected : undefined}
                        flexShrink={0}
                        key={chKey}
                        onMouseDown={() => {
                          setSelectedChannel(chKey)
                          setFollow(true)
                        }}
                        paddingX={1}
                      >
                        <Text
                          bold={isSelected}
                          color={isSelected ? t.color.accent : archived ? t.color.muted : t.ds.secondary}
                          wrap="truncate-end"
                        >
                          {label}
                        </Text>
                      </Box>
                    )
                  })}
                </Box>
              ) : null}
            </Box>
          </Box>
        ) : (
          <Box flexDirection="column" flexShrink={0} marginTop={headerTopMargin} width="100%">
            <Box flexDirection="row" flexShrink={0} overflow="hidden" width="100%">
              <Text wrap="truncate-end">
                <Span bold color={t.color.accent}>
                  {`${compactTitlePrefix}${clampedHeaderTitle}"`}
                </Span>
                {showHeaderPostCount ? (
                  <>
                    <Span color={t.ds.separator}>{' · '}</Span>
                    <Span color={t.ds.secondary}>{postCountLabel}</Span>
                  </>
                ) : null}
                <Span color={t.ds.separator}>{' · '}</Span>
              </Text>
              <Box flexShrink={0} onMouseDown={toggleFollow}>
                <Text color={follow ? t.color.ok : t.ds.meta} wrap="truncate-end">
                  {followBadgeText}
                </Text>
              </Box>
            </Box>
            {!inSubView && hasCustomChannels ? (
              <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden">
                {visibleChannels.map(({ name: chKey, label, archived }) => {
                  const isSelected = selectedChannel === chKey
                  return (
                    <Box
                      backgroundColor={isSelected ? t.ds.selected : undefined}
                      flexShrink={0}
                      key={chKey}
                      onMouseDown={() => {
                        setSelectedChannel(chKey)
                        setFollow(true)
                      }}
                      paddingX={1}
                    >
                      <Text
                        bold={isSelected}
                        color={isSelected ? t.color.accent : archived ? t.color.muted : t.ds.secondary}
                        wrap="truncate-end"
                      >
                        {label}
                      </Text>
                    </Box>
                  )
                })}
              </Box>
            ) : null}
          </Box>
        )}

        {/* Transient status / error / kill-confirm banners */}
        {error ? (
          <Text color={t.color.warn} wrap="truncate-end">
            {error}
          </Text>
        ) : note ? (
          <Text color={t.color.ok} wrap="truncate-end">
            {note}
          </Text>
        ) : null}

        {confirmKillTarget ? (
          <Box backgroundColor={t.color.completionMetaBg} flexShrink={0} paddingX={1}>
            <Text color={t.color.warn} wrap="truncate-end">
              {`Confirm killing ${selectedMember?.role ?? 'member'} @${confirmKillTarget}? Y/Enter confirm · Esc back`}
            </Text>
          </Box>
        ) : null}

        {/* Main Body */}
        {loading && !status ? (
          <Box alignItems="center" flexGrow={1} justifyContent="center">
            <Text color={t.ds.secondary}>Loading Immortals Board…</Text>
          </Box>
        ) : inspectedMemberName && selectedMember ? (
          /* Live Worker Inspector Detail View (Enter/Space/click on member; Esc/Backspace returns) */
          (() => {
            const liveActivity =
              slice.activities[inspectedMemberName] ?? inspectData?.activity
            const activeTools = liveActivity?.active_tools ?? []
            const recentTools = liveActivity?.recent_tools ?? []
            const inspectMessages = inspectData?.messages ?? []
            const modelText = selectedMember.model_display_name || selectedMember.model || 'default'
            return (
              <Box flexDirection="column" flexGrow={1} minHeight={0}>
                <SectionRuleHeader
                  label={`@${selectedMember.name}`}
                  meta={clampText(
                    `${selectedMember.state} · ${selectedMember.role}${selectedMember.added_by ? ` ← @${selectedMember.added_by}` : ''} · ${modelText} · ws:${selectedMember.workspace}`,
                    Math.max(12, innerWidth - selectedMember.name.length - 6)
                  )}
                  t={t}
                  width={innerWidth}
                />
                <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginBottom={1}>
                  <Text wrap="truncate-end">
                    <Span color={t.ds.secondary}>{'← Roster · '}</Span>
                    <Span bold color={memberAccentColor(selectedMember.name, t, selectedMember.role === 'coordinator')}>
                      {`@${selectedMember.name}`}
                    </Span>
                    <Span color={t.ds.meta}>{' (Esc / Backspace)'}</Span>
                  </Text>
                </Box>

                {liveActivity &&
                (liveActivity.phase !== 'idle' ||
                  liveActivity.summary ||
                  activeTools.length > 0 ||
                  recentTools.length > 0) ? (
                  <Box flexDirection="column" flexShrink={0} marginBottom={1} paddingLeft={1}>
                    <Text wrap="truncate-end">
                      <Span bold color={t.color.accent}>{'ACTIVITY'}</Span>
                      <Span color={t.ds.secondary}>
                        {` · ${liveActivity.summary || liveActivity.phase}`}
                      </Span>
                    </Text>
                    {activeTools.map(tool => (
                      <Text color={t.color.accent} key={`active-${tool.id}`} wrap="truncate-end">
                        {`  ● ${tool.name}${tool.summary ? ` · ${tool.summary}` : ''}`}
                      </Text>
                    ))}
                    {recentTools.slice(-4).map(tool => (
                      <Text
                        color={tool.status === 'error' ? t.color.warn : t.ds.meta}
                        key={`recent-${tool.id}`}
                        wrap="truncate-end"
                      >
                        {`  ${tool.status === 'error' ? '!' : '✓'} ${tool.name}${tool.summary ? ` · ${tool.summary}` : ''}${tool.result_preview ? ` → ${tool.result_preview}` : ''}`}
                      </Text>
                    ))}
                    {liveActivity.live_text_preview ? (
                      <Text color={t.color.text} wrap="truncate-end">
                        {`  ▍ ${liveActivity.live_text_preview.replace(/\s+/g, ' ').trim()}`}
                      </Text>
                    ) : null}
                  </Box>
                ) : null}

                <scrollbox
                  contentOptions={{ flexDirection: 'column' }}
                  ref={inspectScroll}
                  stickyScroll
                  stickyStart="bottom"
                  style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
                >
                  {inspectLoading && inspectMessages.length === 0 ? (
                    <Text color={t.ds.secondary}>{`Loading @${selectedMember.name} conversation…`}</Text>
                  ) : inspectMessages.length === 0 ? (
                    <Text color={t.ds.meta}>
                      {`No conversation turns recorded yet for @${selectedMember.name}.`}
                    </Text>
                  ) : (
                    inspectMessages.map(turn => (
                      <Box flexDirection="column" flexShrink={0} key={turn.index} marginBottom={1}>
                        <Text wrap="truncate-end">
                          <Span
                            bold
                            color={
                              turn.role === 'user'
                                ? t.color.brandGold
                                : turn.role === 'tool'
                                  ? t.ds.secondary
                                  : t.color.accent
                            }
                          >
                            {turn.role === 'tool' ? `tool:${turn.tool_name || 'result'}` : turn.role}
                          </Span>
                        </Text>
                        {turn.text ? (
                          <Box paddingLeft={2}>
                            <Text color={t.color.text} wrap="wrap">
                              {turn.text}
                            </Text>
                          </Box>
                        ) : null}
                        {turn.tool_calls?.map(call => (
                          <Box key={call.id} paddingLeft={2}>
                            <Text color={t.ds.secondary} wrap="truncate-end">
                              {`→ ${call.name}${call.args_preview ? ` (${call.args_preview})` : ''}`}
                            </Text>
                          </Box>
                        ))}
                      </Box>
                    ))
                  )}
                </scrollbox>
              </Box>
            )
          })()
        ) : overviewExpanded ? (
          /* Expanded Full Narrator Overview Reader (press o / 3; Esc back returns to board) */
          <Box flexDirection="column" flexGrow={1} minHeight={0}>
            <SectionRuleHeader
              label="Overview"
              meta={overviewExpandedMeta}
              t={t}
              width={innerWidth}
            />
            <scrollbox
              contentOptions={{ flexDirection: 'column' }}
              ref={overviewScroll}
              style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
            >
              {!explicitOverview ? (
                <Text color={t.ds.meta}>
                  No narrator overview published yet. Press n to send instructions to @narrator.
                </Text>
              ) : (
                <>
                  {explicitOverview.subtitle ? (
                    <Text color={t.ds.secondary} wrap="wrap">
                      {explicitOverview.subtitle}
                    </Text>
                  ) : null}
                  {explicitOverview.markdownLines.length > 0 ? (
                    <StyledMarkdownDoc
                      content={explicitOverview.markdownLines.join('\n')}
                      marginTop={explicitOverview.subtitle ? 1 : 0}
                      t={t}
                    />
                  ) : null}
                </>
              )}
            </scrollbox>
          </Box>
        ) : zoomed && selectedPost ? (
          /* Zoomed / Expanded Full-Height Message View (Space or z; Esc back returns to board) */
          <Box flexDirection="column" flexGrow={1} minHeight={0}>
            <SectionRuleHeader
              label="Message"
              meta={messageHeaderMeta}
              t={t}
              width={innerWidth}
            />
            <scrollbox
              contentOptions={{ flexDirection: 'column' }}
              ref={messageScroll}
              style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
            >
              <StyledMarkdownDoc content={selectedPost.text} marginTop={0} t={t} />
            </scrollbox>
          </Box>
        ) : (
          /* Full-Screen 4-Section Immortals Board matching Screenshot #4: Overview -> Roster -> Posts -> Message */
          <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" width="100%">
            {/* Section 1: Overview (ALWAYS rendered when height >= 24) */}
            {showOverview ? (
              <Box
                flexDirection="column"
                flexShrink={0}
                marginBottom={overviewBottomMargin}
                onMouseDown={() => setOverviewExpanded(true)}
                width="100%"
              >
                <SectionRuleHeader label="Overview" meta={overviewMeta} t={t} width={innerWidth} />
                <Box paddingLeft={1} width="100%">
                  <Text wrap="truncate-end">
                    <Span bold color={t.color.text}>{overviewModel.goalTitle}</Span>
                    {overviewModel.subtitle ? (
                      <Span color={t.ds.secondary}>{`  ${overviewModel.subtitle}`}</Span>
                    ) : null}
                  </Text>
                </Box>
                {visibleOverviewThreads.map((thread, idx) => {
                  const dotColor =
                    thread.state === 'done'
                      ? t.color.ok
                      : thread.state === 'working'
                        ? t.color.accent
                        : t.color.warn
                  const paddedTitle = clampText(thread.title, overviewTitleMax).padEnd(overviewTitleMax)
                  return (
                    <Box flexDirection="row" flexShrink={0} gap={1} key={idx} paddingLeft={1} width="100%">
                      <Text wrap="truncate-end">
                        <Span color={dotColor}>{'● '}</Span>
                        <Span color={t.color.text}>{paddedTitle}</Span>
                      </Text>
                      <MiniProgressBar done={thread.done} t={t} total={thread.total} width={5} />
                      <Text wrap="truncate-end">
                        <Span color={t.ds.secondary}>{`${thread.done}/${thread.total}`}</Span>
                        {thread.membersLabel ? (
                          <Span color={thread.state === 'done' ? t.color.ok : t.ds.meta}>
                            {`  ${thread.membersLabel}`}
                          </Span>
                        ) : null}
                      </Text>
                    </Box>
                  )
                })}
              </Box>
            ) : null}

            {/* Section 2: Roster (Animated Persian Simurgh / Immortal pixel-art sprites) */}
            {showRosterSection ? (
              <Box
                flexDirection="column"
                flexShrink={0}
                marginBottom={rosterBottomMargin}
                overflow="hidden"
                width="100%"
              >
                <SectionRuleHeader
                  label="Roster"
                  meta={rosterMeta}
                  t={t}
                  width={innerWidth}
                />
                {rosterSlice.items.length === 0 ? (
                  <Box paddingLeft={1} width="100%">
                    <Text color={t.ds.meta} wrap="truncate-end">
                      No Immortals members yet — run /immortals &lt;task&gt; in chat to launch workers.
                    </Text>
                  </Box>
                ) : (
                  <Box
                    flexDirection="column"
                    flexShrink={0}
                    maxHeight={rosterGridHeight}
                    overflow="hidden"
                    width="100%"
                  >
                    <ImmortalRosterStrip
                      compact={compactRoster}
                      frame={animFrame}
                      items={rosterSlice.items}
                      onSelect={id => {
                        const idx = members.findIndex(m => m.name === id)
                        if (idx >= 0) setSelectedMemberIdx(idx)
                        setActivePane('roster')
                        setError('')
                        setNote('')
                        setInspectedMemberName(id)
                      }}
                      selectedId={activePane === 'roster' ? selectedMember?.name ?? null : null}
                      t={t}
                    />
                  </Box>
                )}
              </Box>
            ) : null}

            {/* Section 3: Posts (Full-width compact 1-line-per-post scrollable table) */}
            {!(ultraShort && activePane === 'roster') ? (
              <Box
                flexDirection="column"
                flexGrow={1}
                flexShrink={1}
                minHeight={2}
                overflow="hidden"
                width="100%"
              >
                <SectionRuleHeader label="Posts" meta={postsMeta} t={t} width={innerWidth} />
                {visiblePosts.length === 0 ? (
                  <Box paddingLeft={1} width="100%">
                    <Text color={t.ds.meta} wrap="truncate-end">
                      {boardFetching && headSeq > 0
                        ? 'Loading restored board posts…'
                        : filterQuery.trim()
                          ? `No posts matching "${filterQuery.trim()}". Press Esc to clear filter.`
                          : selectedChannel === '*'
                            ? 'No messages posted to the board yet. Press i to post.'
                            : `No messages in #${selectedChannel} yet.`}
                    </Text>
                  </Box>
                ) : (
                  visiblePosts.map((msg, idx) => {
                    const actualIdx = postViewStart + idx
                    const isSelected = actualIdx === clampedPostIdx
                    const seqLabel = `#${msg.seq}`.padStart(seqColWidth)
                    const timeShort = formatSwarmTimeShort(msg.time).padEnd(5)
                    const authorColor = memberAccentColor(msg.agent, t, msg.agent === 'coordinator')
                    const authorLabel = clampText(msg.agent, authorColWidth).padEnd(authorColWidth)
                    const showChannelTag =
                      hasCustomChannels && selectedChannel === '*' && msg.channel !== 'main'
                    const channelTagText = showChannelTag ? ` #${msg.channel}` : ''
                    const prefixWidth =
                      2 +
                      seqLabel.length +
                      (showTimeCol ? 2 + timeShort.length : 0) +
                      2 +
                      authorLabel.length +
                      channelTagText.length +
                      2
                    const bodyBudget = Math.max(8, innerWidth - prefixWidth)
                    const oneLine = clampText(cleanPostOneLinePreview(msg.text), bodyBudget)

                    return (
                      <Box
                        backgroundColor={isSelected ? t.ds.selected : undefined}
                        flexShrink={0}
                        height={1}
                        key={msg.seq}
                        onMouseDown={() => selectPostAt(actualIdx)}
                        width="100%"
                      >
                        <Text wrap="truncate-end">
                          <Span bold={isSelected} color={isSelected ? t.color.accent : t.ds.meta}>
                            {isSelected ? '> ' : '  '}
                          </Span>
                          <Span bold color={isSelected ? t.color.text : t.ds.title}>
                            {seqLabel}
                          </Span>
                          {showTimeCol ? <Span color={t.ds.meta}>{`  ${timeShort}`}</Span> : null}
                          <Span bold={isSelected} color={authorColor}>
                            {`  ${authorLabel}`}
                          </Span>
                          {showChannelTag ? <Span color={t.ds.secondary}>{channelTagText}</Span> : null}
                          {'  '}
                          {renderMessageTokens(oneLine, t, isSelected)}
                        </Text>
                      </Box>
                    )
                  })
                )}
              </Box>
            ) : null}

            {/* Section 4: Message Inspector Pane (pinned bottom when height >= 22 — zero empty void) */}
            {canShowMessageSplit ? (
              <Box
                flexDirection="column"
                flexShrink={0}
                height={messageSectionRows}
                minHeight={3}
                width="100%"
              >
                <SectionRuleHeader
                  label="Message"
                  meta={messageHeaderMeta}
                  t={t}
                  width={innerWidth}
                />
                {selectedPost ? (
                  <scrollbox
                    contentOptions={{ flexDirection: 'column' }}
                    ref={messageScroll}
                    style={{ flexGrow: 1, flexShrink: 1, height: messageBodyHeight, minHeight: 2 }}
                  >
                    <StyledMarkdownDoc content={selectedPost.text} marginTop={0} t={t} />
                  </scrollbox>
                ) : (
                  <Box paddingLeft={1} width="100%">
                    <Text color={t.ds.meta} wrap="truncate-end">
                      No post selected yet. Press i to post to the board.
                    </Text>
                  </Box>
                )}
              </Box>
            ) : null}
          </Box>
        )}

        {/* Inline Composer / Filter Input */}
        {composeMode ? (
          <Box flexDirection="column" flexShrink={0} marginTop={fullHeight < 22 ? 0 : 1}>
            <Box flexDirection="row" gap={1} justifyContent="space-between">
              <Text color={t.color.accent} wrap="truncate-end">
                {composeMode === 'filter'
                  ? 'Filter posts by author, #seq, or text (Enter apply · Esc clear)'
                  : composeMode === 'feedback'
                    ? 'Feedback to @narrator (Enter send · Esc back)'
                    : composeMode === 'model'
                      ? `Switch model for @${selectedMember?.name ?? 'worker'} (Enter apply · Esc back)`
                      : `Message #${postChannel} (Enter post · Esc back)`}
              </Text>
              {composeMode === 'post' && mentionCandidates.length > 0 ? (
                <Text color={t.ds.meta} wrap="truncate-end">
                  {mentionState
                    ? `Tab complete: ${mentionCandidates.join(' · ')}`
                    : `Mentions: ${mentionCandidates.slice(0, 4).join(' ')}`}
                </Text>
              ) : null}
            </Box>
            <Box
              backgroundColor={t.color.completionMetaBg}
              flexShrink={0}
              paddingX={1}
              width="100%"
            >
              <Text wrap="truncate-end">
                {draft ? (
                  <>
                    <Span color={t.color.text}>{draft}</Span>
                    {!busy ? <Span color={t.color.accent}>▎</Span> : null}
                  </>
                ) : (
                  <Span color={t.ds.meta}>
                    {composeMode === 'filter'
                      ? 'Type author name, #channel, or keyword…'
                      : composeMode === 'feedback'
                        ? 'Describe how @narrator should adjust the overview…'
                        : composeMode === 'model'
                          ? 'Enter model ID (or leave blank for coordinator model)…'
                          : `Message #${postChannel} — type @ to mention…`}
                  </Span>
                )}
              </Text>
            </Box>
          </Box>
        ) : null}

        {/* Bottom 2-Line Whisper-Quiet Footer matching Screenshot #4 */}
        <Box flexDirection="column" flexShrink={0} width="100%">
          {showFooterStatusLine && !(loading && !status) ? (
            <Text color={t.ds.secondary} wrap="truncate-end">
              {footerStatusText}
            </Text>
          ) : null}
          <Text color={t.ds.meta} wrap="truncate-end">
            {footerHintsText}
          </Text>
        </Box>
      </Box>
    </box>
  )
}
