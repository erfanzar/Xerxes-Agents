// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { downloadGifBytes, encodeAnimatedGif, type GifFrame } from './gifEncoder.js'
import { tokenizeSwarmMessage, type SwarmBoardMessage, type SwarmMemberRole, type SwarmMemberSnapshot, type SwarmStatusSnapshot } from './swarmState.js'
import { drawSimurghSpriteOnCanvas, resolveSimurghRole, type SimurghSpriteRole, type SimurghSpriteState } from './XerxesSprites.js'

export type SwarmGraphViewMode = 'battlefield' | 'mentions'
export type SwarmGraphModeInput = SwarmGraphViewMode | 'hive'
export const normalizeSwarmGraphMode = (mode?: SwarmGraphModeInput): SwarmGraphViewMode => (mode === 'mentions' ? 'mentions' : 'battlefield')
export type SwarmReplayPacing = 'even' | 'realtime'
export type SwarmReplaySpeed = 0.5 | 1 | 2 | 4
export type SwarmGraphMemberState = 'working' | 'waiting' | 'stopped' | 'killed' | 'done' | 'error'

export interface SwarmGraphMemberNode {
  readonly name: string; readonly role: SwarmMemberRole; readonly spriteRole: SimurghSpriteRole; readonly spriteState: SimurghSpriteState
  readonly state: SwarmGraphMemberState; readonly model: string; readonly isCoordinator: boolean
  readonly postCount: number; readonly allCount: number; readonly postedWithoutMention: boolean; readonly receivedCount: number
  readonly isActiveSender: boolean; readonly isActiveRecipient: boolean; readonly lastSeq: number | null
  readonly error?: string; readonly currentActivity?: string
}
export interface SwarmGraphEdge {
  readonly id: string; readonly from: string; readonly to: string; readonly count: number
  readonly kind: 'mention' | 'broadcast'; readonly lastSeq: number; readonly isActive: boolean
}
export interface SwarmGraphBuckets {
  readonly coordinator: SwarmGraphMemberNode | null
  readonly working: readonly SwarmGraphMemberNode[]; readonly waiting: readonly SwarmGraphMemberNode[]
  readonly done: readonly SwarmGraphMemberNode[]; readonly error: readonly SwarmGraphMemberNode[]
  /** Stopped for good without reporting [done], so never counted as completed. */
  readonly stopped: readonly SwarmGraphMemberNode[]
}
export interface SwarmGraphFrame {
  readonly step: number; readonly totalSteps: number; readonly isLive: boolean; readonly currentMessage: SwarmBoardMessage | null
  readonly activeSender: string | null; readonly activeRecipients: readonly string[]; readonly activeIsBroadcast: boolean; readonly activeIsDone: boolean
  readonly members: readonly SwarmGraphMemberNode[]; readonly edges: readonly SwarmGraphEdge[]; readonly broadcastEdges: readonly SwarmGraphEdge[]
  readonly allCounts: Readonly<Record<string, number>>; readonly postedWithoutMention: ReadonlySet<string>; readonly buckets: SwarmGraphBuckets
  readonly doneCount: number; readonly totalWorkers: number; readonly postCount: number; readonly elapsedLabel: string
}
export interface SwarmTimeline {
  readonly totalPosts: number; readonly durationMs: number; readonly durationLabel: string; readonly timestampsMs: readonly (number | null)[]
  readonly frameAt: (step: number) => SwarmGraphFrame
  readonly stepDelayMs: (step: number, pacing: SwarmReplayPacing, speed: SwarmReplaySpeed) => number
}
export interface MentionsLayoutOptions { readonly hideInactive: boolean; readonly expandAll: boolean; readonly width: number; readonly height: number }
export interface PositionedMentionNode {
  readonly member: SwarmGraphMemberNode; readonly x: number; readonly y: number; readonly width: number; readonly height: number
  readonly rx: number; readonly displayLabel: string
}
export interface PositionedMentionEdge {
  readonly edge: SwarmGraphEdge; readonly path: string
  readonly sx: number; readonly sy: number; readonly cx: number; readonly cy: number; readonly ex: number; readonly ey: number
  readonly labelX: number; readonly labelY: number; readonly strokeWidth: number; readonly dashed: boolean
}
export interface MentionsGraphLayout {
  readonly width: number; readonly height: number; readonly nodes: readonly PositionedMentionNode[]
  readonly edges: readonly PositionedMentionEdge[]; readonly hiddenCount: number
}

export type BattlefieldZoneKind = 'coordinator' | 'working' | 'waiting' | 'done' | 'error' | 'stopped'
export type BattlefieldZoneTone = 'emerald' | 'accent' | 'slate' | 'rose' | 'gold'
export interface BattlefieldMemberSlot {
  readonly member: SwarmGraphMemberNode; readonly x: number; readonly y: number; readonly spriteSize: number
  readonly displayLabel: string; readonly caption?: string
}
export interface BattlefieldZone {
  readonly id: BattlefieldZoneKind; readonly label: string; readonly sublabel: string; readonly statusTag: string; readonly count: number
  readonly cx: number; readonly cy: number; readonly x: number; readonly y: number; readonly width: number; readonly height: number
  readonly chamfer: number; readonly radius: number; readonly points: string; readonly innerPoints: string
  readonly vertices: ReadonlyArray<readonly [number, number]>; readonly innerVertices: ReadonlyArray<readonly [number, number]>
  readonly cornerPips: ReadonlyArray<readonly [number, number]>; readonly tone: BattlefieldZoneTone
  readonly members: readonly SwarmGraphMemberNode[]; readonly slots: readonly BattlefieldMemberSlot[]; readonly overflowCount: number
  readonly progressRatio?: number; readonly activeRatio?: number
}
export type BattlefieldDispatchKind = 'tasks_done' | 'message_sent' | 'waiting_on'
export interface BattlefieldDispatchVector {
  readonly id: string; readonly kind: BattlefieldDispatchKind; readonly from: BattlefieldZoneKind; readonly to: BattlefieldZoneKind
  readonly path: string; readonly sx: number; readonly sy: number; readonly cx: number; readonly cy: number
  readonly ex: number; readonly ey: number; readonly dashed: boolean
}
export interface BattlefieldRangeRing { readonly cx: number; readonly cy: number; readonly r: number; readonly dashed: boolean }
export interface BattlefieldGraphLayout {
  readonly width: number; readonly height: number; readonly mapPadding: number; readonly gridStep: number
  readonly commandCenter: readonly [number, number]; readonly rings: readonly BattlefieldRangeRing[]
  readonly zones: readonly BattlefieldZone[]; readonly dispatches: readonly BattlefieldDispatchVector[]
}

export type HiveCellKind = BattlefieldZoneKind
export type HiveCellTone = BattlefieldZoneTone
export type HiveMemberSlot = BattlefieldMemberSlot
export type HiveCell = BattlefieldZone
export type HiveFlightKind = BattlefieldDispatchKind
export type HiveFlightArc = BattlefieldDispatchVector
export type HiveGraphLayout = BattlefieldGraphLayout

export interface CanvasLike { width: number; height: number; getContext(contextId: '2d'): CanvasRenderingContext2D | null }
export interface ExportSwarmGraphGifOptions {
  readonly timeline: SwarmTimeline; readonly mode: SwarmGraphModeInput; readonly pacing: SwarmReplayPacing; readonly speed: SwarmReplaySpeed
  readonly hideInactive: boolean; readonly expandAll: boolean; readonly title?: string; readonly width?: number; readonly height?: number
  readonly maxFrames?: number; readonly filename?: string
  readonly createCanvas?: (width: number, height: number) => CanvasLike | null
  readonly download?: (bytes: Uint8Array, filename: string) => boolean
}
export interface ExportSwarmGraphGifResult {
  readonly ok: boolean; readonly frames: number; readonly bytes: number; readonly filename: string; readonly error?: string
}

const DAY_MS = 86_400_000
const r1 = (n: number): number => Math.round(n * 10) / 10
const inferRole = (name: string): SwarmMemberRole =>
  name === 'coordinator' ? 'coordinator' : /^narrator(?:-\d+)?$/.test(name) ? 'narrator' : /^monitor(?:-\d+)?$/.test(name) ? 'monitor' : 'worker'

export function parseSwarmTimestampMs(raw: string): number | null {
  const t = raw.trim()
  if (!t) return null
  const clk = /^(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,3}))?)?$/.exec(t)
  if (clk) {
    const h = +clk[1]!, m = +clk[2]!, s = +(clk[3] ?? 0), ms = Number.parseInt((clk[4] ?? '0').padEnd(3, '0'), 10)
    return h < 24 && m < 60 && s < 60 ? ((h * 3600 + m * 60 + s) * 1000) + ms : null
  }
  const parsed = Date.parse(/^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}/.test(t) ? t.replace(/\s+/, 'T') : t)
  return Number.isFinite(parsed) ? parsed : null
}

export function formatSwarmDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0s'
  const sec = Math.max(0, Math.round(ms / 1000))
  if (sec < 60) return `${sec}s`
  const min = Math.floor(sec / 60)
  return min < 60 ? `${min}m ${String(sec % 60).padStart(2, '0')}s` : `${Math.floor(min / 60)}h ${String(min % 60).padStart(2, '0')}m`
}

export const truncateLabel = (label: string, max: number): string =>
  max <= 1 ? label.slice(0, 1) : label.length <= max ? label : `${label.slice(0, max - 1)}…`

function parseMessageSignals(msg: SwarmBoardMessage): { readonly mentions: readonly string[]; readonly isBroadcast: boolean; readonly isDone: boolean } {
  const set = new Set<string>()
  const add = (raw: string): void => { const c = raw.trim(); if (c && c.toLowerCase() !== 'all' && c !== msg.agent) set.add(c) }
  for (const n of msg.mentions) add(n)
  let isBroadcast = msg.broadcast === true, isDone = false
  for (const tok of tokenizeSwarmMessage(msg.text, { allowBold: false, allowItalic: false, allowStrike: false })) {
    if (tok.kind === 'broadcast') isBroadcast = true
    else if (tok.kind === 'done') isDone = true
    else if (tok.kind === 'mention') add(tok.name)
  }
  return { mentions: [...set], isBroadcast, isDone }
}

function buildMonotonicTimestamps(messages: readonly SwarmBoardMessage[]): readonly (number | null)[] {
  let dayOffset = 0, prevClock = false, prevMs: number | null = null
  return messages.map(msg => {
    const isClock = /^\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,3})?)?$/.test(msg.time.trim())
    const parsed = parseSwarmTimestampMs(msg.time)
    if (parsed === null) return null
    let adj = parsed + (isClock ? dayOffset : 0)
    if (isClock && prevClock && prevMs !== null && adj + 60_000 < prevMs) { dayOffset += DAY_MS; adj += DAY_MS }
    prevMs = adj; prevClock = isClock
    return adj
  })
}

const mapSpriteState = (state: SwarmGraphMemberState, isCoord: boolean, hasWorking: boolean, activeSender: boolean): SimurghSpriteState =>
  state === 'error' ? 'error'
    : isCoord ? (state === 'killed' ? 'killed' : hasWorking || activeSender ? 'working' : 'waiting')
      : state === 'working' || state === 'waiting' || state === 'stopped' ? state : 'killed'

export function computeSwarmTimeline(status: SwarmStatusSnapshot | null | undefined, messages: readonly SwarmBoardMessage[]): SwarmTimeline {
  const sorted = [...messages].sort((a, b) => a.seq - b.seq)
  const signals = sorted.map(parseMessageSignals)
  const timestampsMs = buildMonotonicTimestamps(sorted)
  let firstTs: number | null = null, lastTs: number | null = null
  for (const ts of timestampsMs) if (ts !== null) { if (firstTs === null) firstTs = ts; lastTs = ts }
  const durationMs = firstTs !== null && lastTs !== null ? Math.max(0, lastTs - firstTs) : 0
  const durationLabel = formatSwarmDuration(durationMs)
  const roster = new Map((status?.members ?? []).map(m => [m.name, m] as const))
  const allNames = new Set<string>(roster.keys())
  sorted.forEach((m, i) => { if (m.agent) allNames.add(m.agent); for (const t of signals[i]!.mentions) allNames.add(t) })
  const coordName = [...roster.values()].find(m => m.role === 'coordinator')?.name ?? (allNames.has('coordinator') ? 'coordinator' : null)
  const frameCache = new Map<number, SwarmGraphFrame>()

  const frameAt = (rawStep: number): SwarmGraphFrame => {
    const totalSteps = sorted.length, step = Math.max(0, Math.min(totalSteps, Math.trunc(rawStep)))
    const hit = frameCache.get(step)
    if (hit) return hit
    const isLive = step === totalSteps, curMsg = step > 0 ? sorted[step - 1] ?? null : null, curSig = step > 0 ? signals[step - 1] ?? null : null
    const appeared = new Set<string>(isLive ? allNames : [])
    if (coordName) appeared.add(coordName)
    const postCount = new Map<string, number>(), recvCount = new Map<string, number>(), allCounts: Record<string, number> = {}
    const postedNoMention = new Set<string>(), lastSeq = new Map<string, number>(), donePosted = new Set<string>(), endedDone = new Map<string, boolean>()
    const edgeMap = new Map<string, { from: string; to: string; count: number; lastSeq: number }>()
    const replayState = new Map<string, SwarmGraphMemberState>(coordName ? [[coordName, 'waiting']] : [])

    for (let i = 0; i < step; i += 1) {
      const m = sorted[i]!, sig = signals[i]!, sender = m.agent
      if (!sender) continue
      appeared.add(sender); postCount.set(sender, (postCount.get(sender) ?? 0) + 1); lastSeq.set(sender, m.seq)
      endedDone.set(sender, sig.isDone)
      if (sig.isBroadcast) allCounts[sender] = (allCounts[sender] ?? 0) + 1
      if (!sig.mentions.length && !sig.isBroadcast) postedNoMention.add(sender)
      if (sig.isDone && sender !== coordName) { donePosted.add(sender); replayState.set(sender, 'done') }
      else replayState.set(sender, sender === coordName ? 'working' : sig.mentions.length ? 'waiting' : 'working')
      for (const target of sig.mentions) {
        appeared.add(target); recvCount.set(target, (recvCount.get(target) ?? 0) + 1)
        const key = `${sender}->${target}`, prev = edgeMap.get(key)
        if (prev) { prev.count += 1; prev.lastSeq = m.seq } else edgeMap.set(key, { from: sender, to: target, count: 1, lastSeq: m.seq })
        if (target !== coordName) { donePosted.delete(target); replayState.set(target, 'working') }
      }
      if (sig.isBroadcast) {
        for (const n of appeared) if (n !== sender && n !== coordName && replayState.get(n) !== 'done') replayState.set(n, 'working')
      }
    }

    const activeSender = curMsg?.agent ?? null, activeRecipients = curSig?.mentions ?? [], activeRecSet = new Set(activeRecipients)
    const activeIsBroadcast = curSig?.isBroadcast ?? false, activeIsDone = curSig?.isDone ?? false
    const resolved = new Map<string, SwarmGraphMemberState>()
    for (const n of appeared) {
      const live = roster.get(n), isCoord = n === coordName || live?.role === 'coordinator'
      if (isLive && live) {
        resolved.set(n, live.killed || live.state === 'killed' ? (!isCoord && endedDone.get(n) ? 'done' : 'killed')
          : live.error && !isCoord ? 'error'
            : live.state === 'working' ? 'working' : donePosted.has(n) && !isCoord ? 'done' : 'waiting')
      } else resolved.set(n, replayState.get(n) ?? (donePosted.has(n) && !isCoord ? 'done' : 'waiting'))
    }
    const anyWorking = [...appeared].some(n => n !== coordName && resolved.get(n) === 'working')
    const members: SwarmGraphMemberNode[] = [...appeared]
      .sort((a, b) => (a === coordName ? -1 : b === coordName ? 1 : a.localeCompare(b)))
      .map(name => {
        const live = roster.get(name), role = live?.role ?? inferRole(name), isCoord = role === 'coordinator' || name === coordName
        const state = resolved.get(name) ?? 'waiting', isSender = activeSender === name
        return {
          name, role, spriteRole: resolveSimurghRole(name, role), spriteState: mapSpriteState(state, isCoord, anyWorking, isSender),
          state, model: live?.model_display_name || live?.model || '', isCoordinator: isCoord,
          postCount: postCount.get(name) ?? 0, allCount: allCounts[name] ?? 0, postedWithoutMention: postedNoMention.has(name),
          receivedCount: recvCount.get(name) ?? 0, isActiveSender: isSender,
          isActiveRecipient: activeRecSet.has(name) || (activeIsBroadcast && activeSender !== null && name !== activeSender),
          lastSeq: lastSeq.get(name) ?? live?.last_post_seq ?? null,
          ...(live?.error ? { error: live.error } : {}), ...(live?.current_activity ? { currentActivity: live.current_activity } : {}),
        }
      })

    const edges: SwarmGraphEdge[] = [...edgeMap.values()]
      .sort((a, b) => a.from.localeCompare(b.from) || a.to.localeCompare(b.to))
      .map(e => ({ id: `m:${e.from}->${e.to}`, from: e.from, to: e.to, count: e.count, kind: 'mention', lastSeq: e.lastSeq, isActive: curMsg !== null && e.from === curMsg.agent && activeRecSet.has(e.to) }))
    const broadcastEdges: SwarmGraphEdge[] = []
    for (const [author, count] of Object.entries(allCounts)) {
      if (count <= 0) continue
      for (const m of members) if (m.name !== author) {
        broadcastEdges.push({ id: `b:${author}->${m.name}`, from: author, to: m.name, count, kind: 'broadcast', lastSeq: lastSeq.get(author) ?? step, isActive: activeIsBroadcast && activeSender === author })
      }
    }

    let coordinator: SwarmGraphMemberNode | null = null
    const working: SwarmGraphMemberNode[] = [], waiting: SwarmGraphMemberNode[] = [], done: SwarmGraphMemberNode[] = [], error: SwarmGraphMemberNode[] = [], stopped: SwarmGraphMemberNode[] = []
    for (const m of members) {
      if (m.isCoordinator) coordinator = m
      else if (m.state === 'error') error.push(m)
      else if (m.state === 'working') working.push(m)
      else if (m.state === 'done') done.push(m)
      else if (m.state === 'killed') stopped.push(m)
      else waiting.push(m)
    }
    const stepTs = step > 0 ? timestampsMs[step - 1] ?? null : firstTs
    const frame: SwarmGraphFrame = {
      step, totalSteps, isLive, currentMessage: curMsg, activeSender, activeRecipients, activeIsBroadcast, activeIsDone,
      members, edges, broadcastEdges, allCounts, postedWithoutMention: postedNoMention,
      buckets: { coordinator, working, waiting, done, error, stopped }, doneCount: done.length,
      totalWorkers: working.length + waiting.length + done.length + error.length + stopped.length, postCount: step,
      elapsedLabel: step === totalSteps ? durationLabel : formatSwarmDuration(firstTs !== null && stepTs !== null ? Math.max(0, stepTs - firstTs) : 0),
    }
    frameCache.set(step, frame)
    return frame
  }

  const stepDelayMs = (step: number, pacing: SwarmReplayPacing, speed: SwarmReplaySpeed): number => {
    const s = speed > 0 ? speed : 1
    if (pacing === 'even' || step <= 1 || step > sorted.length) return Math.max(90, Math.round(520 / s))
    const p = timestampsMs[step - 2] ?? null, c = timestampsMs[step - 1] ?? null
    if (p === null || c === null) return Math.max(90, Math.round(520 / s))
    const d = Math.max(0, c - p)
    return Math.max(90, Math.min(2600, Math.round((d <= 2000 ? Math.max(180, d * 0.65) : 1300 + Math.log10(d / 2000 + 1) * 750) / s)))
  }

  return { totalPosts: sorted.length, durationMs, durationLabel, timestampsMs, frameAt, stepDelayMs }
}

function pillEdgeAnchor(from: PositionedMentionNode, to: PositionedMentionNode, pad: number): readonly [number, number] {
  const dx = to.x - from.x, dy = to.y - from.y, len = Math.hypot(dx, dy)
  if (len < 0.001) return [from.x, from.y]
  const ux = dx / len, uy = dy / len
  const t = Math.min(Math.abs(ux) > 1e-4 ? (from.width / 2 + pad) / Math.abs(ux) : Infinity, Math.abs(uy) > 1e-4 ? (from.height / 2 + pad) / Math.abs(uy) : Infinity)
  return [from.x + ux * t, from.y + uy * t]
}

export function layoutMentionsGraph(frame: SwarmGraphFrame, options: MentionsLayoutOptions): MentionsGraphLayout {
  const width = Math.max(360, Math.round(options.width)), minHeight = Math.max(280, Math.round(options.height))
  const allEdges = options.expandAll ? [...frame.edges, ...frame.broadcastEdges] : [...frame.edges]
  const connected = new Set<string>()
  for (const e of allEdges) { connected.add(e.from); connected.add(e.to) }
  const visible = frame.members.filter(m => !options.hideInactive || m.isCoordinator || m.state === 'working' || m.state === 'waiting' || m.state === 'error' || connected.has(m.name) || m.postCount > 0)
  const hiddenCount = Math.max(0, frame.members.length - visible.length)
  const coord = visible.find(m => m.isCoordinator) ?? null, workers = visible.filter(m => !m.isCoordinator)
  const nodes: PositionedMentionNode[] = [], nodeByName = new Map<string, PositionedMentionNode>()
  const usableW = Math.max(300, width - 44)
  if (coord) {
    const cn: PositionedMentionNode = { member: coord, x: width / 2, y: 44, width: Math.min(168, Math.max(132, Math.round(coord.name.length * 7.6 + 52))), height: 32, rx: 16, displayLabel: truncateLabel(coord.name, 16) }
    nodes.push(cn); nodeByName.set(coord.name, cn)
  }
  let totalHeight = minHeight
  if (workers.length > 0) {
    const maxCols = Math.max(2, Math.min(5, Math.floor((usableW + 14) / 132)))
    const cols = workers.length <= maxCols ? workers.length : workers.length <= 8 ? Math.min(4, maxCols) : maxCols
    const gapX = cols >= 5 ? 12 : cols === 4 ? 16 : 22, pillW = Math.min(152, Math.max(96, Math.floor((usableW - gapX * (cols - 1)) / cols)))
    const pillH = 28, maxChars = Math.max(8, Math.floor((pillW - 40) / 6.8)), staggerY = cols >= 3 && workers.length >= 6 ? 12 : 0
    const rowGap = Math.max(54, pillH + staggerY + 24), startY = coord ? 116 : 46, rows = Math.ceil(workers.length / cols)
    workers.forEach((w, idx) => {
      const row = Math.floor(idx / cols), col = idx % cols, rowCount = row === rows - 1 ? workers.length - row * cols : cols
      const rowStartX = (width - (rowCount * pillW + (rowCount - 1) * gapX)) / 2 + pillW / 2
      const pos: PositionedMentionNode = { member: w, x: r1(rowStartX + col * (pillW + gapX)), y: r1(startY + row * rowGap + (rowCount >= 3 && col % 2 === 1 ? staggerY : 0)), width: pillW, height: pillH, rx: 14, displayLabel: truncateLabel(w.name, maxChars) }
      nodes.push(pos); nodeByName.set(w.name, pos)
    })
    totalHeight = Math.max(minHeight, Math.ceil(nodes.reduce((m, n) => Math.max(m, n.y + n.height / 2), 0) + 30))
  }
  const visEdges = allEdges.filter(e => nodeByName.has(e.from) && nodeByName.has(e.to) && e.from !== e.to)
  const pairs = new Set(visEdges.map(e => `${e.from}->${e.to}`)), placedLabels: Array<{ x: number; y: number }> = []
  const edges: PositionedMentionEdge[] = visEdges.map((edge, idx) => {
    const f = nodeByName.get(edge.from)!, t = nodeByName.get(edge.to)!
    const [sx, sy] = pillEdgeAnchor(f, t, 1), [ex, ey] = pillEdgeAnchor(t, f, 4)
    const dx = ex - sx, dy = ey - sy, dist = Math.hypot(dx, dy) || 1, nx = -dy / dist, ny = dx / dist
    const offset = pairs.has(`${edge.to}->${edge.from}`) ? Math.min(26, Math.max(14, dist * 0.14))
      : edge.kind === 'broadcast' ? (idx % 2 === 0 ? 1 : -1) * Math.min(22, dist * 0.09)
        : Math.abs(dx) < 28 && dist > 90 ? (idx % 2 === 0 ? 1 : -1) * Math.min(28, dist * 0.12)
          : Math.min(14, dist * 0.06) * (f.x <= t.x ? 1 : -1)
    const cx = (sx + ex) / 2 + nx * offset, cy = (sy + ey) / 2 + ny * offset, u = 0.44, o = 1 - u
    let lx = o * o * sx + 2 * o * u * cx + u * u * ex, ly = o * o * sy + 2 * o * u * cy + u * u * ey
    for (const p of placedLabels) if (Math.hypot(p.x - lx, p.y - ly) < 15) { lx += nx * 11; ly += ny * 11 }
    if (edge.count > 1) placedLabels.push({ x: lx, y: ly })
    const sw = edge.kind === 'broadcast' ? 1.15 : Math.round(Math.min(3.8, 1.15 + Math.log2(edge.count + 1) * 0.85) * 100) / 100
    return { edge, path: `M ${r1(sx)} ${r1(sy)} Q ${r1(cx)} ${r1(cy)} ${r1(ex)} ${r1(ey)}`, sx: r1(sx), sy: r1(sy), cx: r1(cx), cy: r1(cy), ex: r1(ex), ey: r1(ey), labelX: r1(lx), labelY: r1(ly), strokeWidth: sw, dashed: edge.kind === 'broadcast' }
  })
  return { width, height: totalHeight, nodes, edges, hiddenCount }
}

export function chamferedOctagonVertices(x: number, y: number, w: number, h: number, chamfer: number): ReadonlyArray<readonly [number, number]> {
  const c = Math.max(0, Math.min(chamfer, w / 2, h / 2))
  return [[r1(x + c), r1(y)], [r1(x + w - c), r1(y)], [r1(x + w), r1(y + c)], [r1(x + w), r1(y + h - c)], [r1(x + w - c), r1(y + h)], [r1(x + c), r1(y + h)], [r1(x), r1(y + h - c)], [r1(x), r1(y + c)]]
}

export function isPointInsideChamferedRect(px: number, py: number, zone: Pick<BattlefieldZone, 'cx' | 'cy' | 'width' | 'height' | 'chamfer'>, pad = 0): boolean {
  const hx = zone.width / 2, hy = zone.height / 2, dx = Math.abs(px - zone.cx), dy = Math.abs(py - zone.cy)
  return dx <= hx + pad && dy <= hy + pad && dx + dy <= hx + hy - zone.chamfer + pad * Math.SQRT2
}

function chamferedRayDist(w: number, h: number, chamfer: number, ux: number, uy: number): number {
  const hx = w / 2, hy = h / 2, ax = Math.abs(ux), ay = Math.abs(uy)
  return Math.min(ax > 1e-6 ? hx / ax : Infinity, ay > 1e-6 ? hy / ay : Infinity, ax + ay > 1e-6 ? (hx + hy - chamfer) / (ax + ay) : Infinity)
}

const zoneHeight = (n: number): number => 40 + Math.max(1, Math.min(6, n)) * 28 + (n > 6 ? 26 : 10)
const rowCaption = (m: SwarmGraphMemberNode): string => m.error || m.currentActivity || (m.state === 'done' ? 'done' : m.state === 'killed' ? 'stopped' : m.state === 'error' ? 'failed' : m.state === 'working' || m.state === 'waiting' ? m.state : 'idle')

interface RawZone {
  readonly id: BattlefieldZoneKind; readonly label: string; readonly sublabel: string; readonly statusTag: string; readonly count: number
  readonly cx: number; readonly cy: number; readonly width: number; readonly height: number; readonly chamfer: number
  readonly tone: BattlefieldZoneTone; readonly members: readonly SwarmGraphMemberNode[]; readonly progressRatio?: number; readonly activeRatio?: number
}

function makeBattlefieldZone(input: RawZone): BattlefieldZone {
  const x = r1(input.cx - input.width / 2), y = r1(input.cy - input.height / 2)
  const vertices = chamferedOctagonVertices(x, y, input.width, input.height, input.chamfer)
  const points = vertices.map(([vx, vy]) => `${vx},${vy}`).join(' ')
  let slots: BattlefieldMemberSlot[], overflowCount = 0
  if (input.id === 'coordinator') {
    const coord = input.members[0]
    slots = coord ? [{ member: coord, x: r1(x + 23), y: r1(y + 24), spriteSize: 14, displayLabel: coord.name, caption: input.sublabel }] : []
  } else {
    const shown = input.members.slice(0, 6)
    overflowCount = Math.max(0, input.members.length - shown.length)
    const availW = Math.max(100, input.width - 66), maxName = Math.max(12, Math.min(22, Math.floor((availW * 0.62) / 6.8)))
    slots = shown.map((member, i) => {
      const displayLabel = truncateLabel(member.name, maxName), rem = availW - displayLabel.length * 7.2 - 14
      const caption = rem >= 42 ? truncateLabel(rowCaption(member), Math.max(6, Math.floor(rem / 5.8))) : undefined
      return { member, x: r1(x + input.width / 2), y: r1(y + 54 + i * 28), spriteSize: 14, displayLabel, ...(caption ? { caption } : {}) }
    })
  }
  return { ...input, x, y, radius: 10, points, innerPoints: points, vertices, innerVertices: vertices, cornerPips: [], slots, overflowCount }
}

export function layoutBattlefieldGraph(frame: SwarmGraphFrame, options: { readonly width: number; readonly height: number }): BattlefieldGraphLayout {
  const minW = Math.max(660, Math.round(options.width)), minH = Math.max(430, Math.round(options.height)), mapPadding = 12, gridStep = 32
  const { coordinator, working, waiting, done, error, stopped } = frame.buckets
  const specs: Array<{ id: Exclude<BattlefieldZoneKind, 'coordinator'>; label: string; statusTag: string; tone: BattlefieldZoneTone; members: readonly SwarmGraphMemberNode[] }> = [
    ...(done.length ? [{ id: 'done' as const, label: 'Completed', statusTag: `${done.length} done`, tone: 'emerald' as const, members: done }] : []),
    ...(working.length ? [{ id: 'working' as const, label: 'Active', statusTag: `${working.length} active`, tone: 'accent' as const, members: working }] : []),
    ...(waiting.length ? [{ id: 'waiting' as const, label: 'Waiting', statusTag: `${waiting.length} waiting`, tone: 'slate' as const, members: waiting }] : []),
    ...(error.length ? [{ id: 'error' as const, label: 'Errors', statusTag: `${error.length} failed`, tone: 'rose' as const, members: error }] : []),
    ...(stopped.length ? [{ id: 'stopped' as const, label: 'Stopped', statusTag: `${stopped.length} stopped`, tone: 'slate' as const, members: stopped }] : []),
  ]
  const allDone = frame.totalWorkers > 0 && frame.doneCount === frame.totalWorkers
  const coordTone: BattlefieldZoneTone = allDone ? 'emerald' : working.length ? 'accent' : error.length ? 'rose' : 'slate'
  const coordSub = frame.totalWorkers === 0 ? 'Standing by' : `${frame.doneCount} of ${frame.totalWorkers} completed`
  const coordTag = allDone ? 'Completed' : working.length ? `${working.length} active` : error.length ? 'Needs attention' : waiting.length ? 'Waiting' : stopped.length ? `${stopped.length} stopped` : 'Idle'
  const progressRatio = frame.totalWorkers > 0 ? frame.doneCount / frame.totalWorkers : 0
  const activeRatio = frame.totalWorkers > 0 ? working.length / frame.totalWorkers : 0
  const rawZones: RawZone[] = [], usableW = Math.min(760, minW) - mapPadding * 2, cmdH = frame.totalWorkers > 0 ? 88 : 68
  const pushCoord = (cx: number, cy: number, width: number) => coordinator && rawZones.push({
    id: 'coordinator', label: 'Coordinator', sublabel: coordSub, statusTag: coordTag, count: 1, cx, cy, width, height: cmdH, chamfer: 0, tone: coordTone, members: [coordinator], progressRatio, activeRatio,
  })
  const pushBucket = (b: typeof specs[number], cx: number, cy: number, width: number, height: number) =>
    rawZones.push({ id: b.id, label: b.label, sublabel: b.statusTag, statusTag: b.statusTag, count: b.members.length, cx, cy, width, height, chamfer: 0, tone: b.tone, members: b.members })

  if (specs.length === 0) pushCoord(0, 0, 312)
  else if (specs.length === 1) {
    const only = specs[0]!, w = Math.min(344, Math.max(304, Math.floor(usableW * 0.52))), h = zoneHeight(only.members.length), topY = -(h + 44 + cmdH) / 2
    pushBucket(only, 0, topY + h / 2, w, h)
    pushCoord(0, topY + h + 44 + cmdH / 2, w)
  } else {
    const flankW = Math.min(282, Math.max(256, Math.floor(usableW * 0.39))), flankOff = Math.max(flankW / 2 + 56, Math.min(usableW / 2 - 12, 360) - flankW / 2), gap = 48
    const byId = new Map(specs.map(s => [s.id, s] as const))
    let y = 0
    const dB = byId.get('done'), wB = byId.get('working'), waB = byId.get('waiting'), eB = byId.get('error'), sB = byId.get('stopped')
    if (dB) { const h = zoneHeight(dB.members.length); pushBucket(dB, 0, y + h / 2, Math.min(304, Math.max(272, Math.floor(usableW * 0.43))), h); y += h + gap }
    if (wB || waB) {
      const fh = Math.max(wB ? zoneHeight(wB.members.length) : 0, waB ? zoneHeight(waB.members.length) : 0)
      if (wB) pushBucket(wB, -flankOff, y + fh / 2, flankW, fh)
      if (waB) pushBucket(waB, flankOff, y + fh / 2, flankW, fh)
      y += fh + gap
    }
    if (coordinator) { pushCoord(0, y + cmdH / 2, Math.min(316, Math.max(292, Math.floor(usableW * 0.45)))); y += cmdH + (eB || sB ? gap : 0) }
    if (eB && sB) {
      const h = Math.max(zoneHeight(eB.members.length), zoneHeight(sB.members.length))
      pushBucket(eB, -flankOff, y + h / 2, flankW, h); pushBucket(sB, flankOff, y + h / 2, flankW, h)
    } else if (eB || sB) { const b = (eB ?? sB)!, h = zoneHeight(b.members.length); pushBucket(b, 0, y + h / 2, Math.min(276, Math.max(248, Math.floor(usableW * 0.39))), h) }
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (const z of rawZones) { minX = Math.min(minX, z.cx - z.width / 2); maxX = Math.max(maxX, z.cx + z.width / 2); minY = Math.min(minY, z.cy - z.height / 2); maxY = Math.max(maxY, z.cy + z.height / 2) }
  const cW = Number.isFinite(minX) ? maxX - minX : 0, cH = Number.isFinite(minY) ? maxY - minY : 0
  const finalW = Math.max(minW, Math.ceil(cW + 76)), finalH = Math.max(specs.length === 0 ? 152 : minH, Math.ceil(cH + 84))
  const offX = Number.isFinite(minX) ? (finalW - cW) / 2 - minX : finalW / 2, offY = Number.isFinite(minY) ? (finalH - cH) / 2 - minY : finalH / 2
  const zones = rawZones.map(z => makeBattlefieldZone({ ...z, cx: r1(z.cx + offX), cy: r1(z.cy + offY) }))
  const zoneById = new Map(zones.map(z => [z.id, z] as const)), memberZone = new Map<string, BattlefieldZoneKind>()
  for (const z of zones) for (const m of z.members) memberZone.set(m.name, z.id)
  const cmdZ = zoneById.get('coordinator'), commandCenter: readonly [number, number] = cmdZ ? [cmdZ.cx, cmdZ.cy] : [r1(finalW / 2), r1(finalH * 0.72)]
  const dispatches: BattlefieldDispatchVector[] = [], seen = new Set<string>(), pairUsed = new Set<string>()

  const addDispatch = (from: BattlefieldZoneKind, to: BattlefieldZoneKind, kind: BattlefieldDispatchKind): void => {
    const key = `${kind}:${from}->${to}`
    if (from === to || seen.has(key)) return
    const zF = zoneById.get(from), zT = zoneById.get(to)
    if (!zF || !zT) return
    seen.add(key)
    const dx = zT.cx - zF.cx, dy = zT.cy - zF.cy, dist = Math.hypot(dx, dy) || 1, ux = dx / dist, uy = dy / dist, nx = -uy, ny = ux, theta = Math.atan2(dy, dx)
    const others = zones.filter(z => z.id !== from && z.id !== to), pk = [from, to].sort().join('<->'), hasTwin = pairUsed.has(pk)
    pairUsed.add(pk)
    type Vec = { sx: number; sy: number; cx: number; cy: number; ex: number; ey: number }
    const straight = (lat = 0): Vec => {
      const sd = chamferedRayDist(zF.width, zF.height, zF.chamfer, ux, uy) + 3, ed = chamferedRayDist(zT.width, zT.height, zT.chamfer, -ux, -uy) + 6
      const sx = zF.cx + ux * sd + nx * lat, sy = zF.cy + uy * sd + ny * lat, ex = zT.cx - ux * ed + nx * lat, ey = zT.cy - uy * ed + ny * lat
      return { sx, sy, cx: (sx + ex) / 2, cy: (sy + ey) / 2, ex, ey }
    }
    const bowed = (side: 1 | -1, sh: number, bow: number): Vec => {
      const sux = Math.cos(theta + side * sh), suy = Math.sin(theta + side * sh), eux = Math.cos(theta + Math.PI - side * sh), euy = Math.sin(theta + Math.PI - side * sh)
      const sd = chamferedRayDist(zF.width, zF.height, zF.chamfer, sux, suy) + 3, ed = chamferedRayDist(zT.width, zT.height, zT.chamfer, eux, euy) + 6
      const sx = zF.cx + sux * sd, sy = zF.cy + suy * sd, ex = zT.cx + eux * ed, ey = zT.cy + euy * ed
      return { sx, sy, cx: (sx + ex) / 2 + nx * side * bow, cy: (sy + ey) / 2 + ny * side * bow, ex, ey }
    }
    const flank = (side: 1 | -1, clr: number): Vec => {
      const sd = chamferedRayDist(zF.width, zF.height, zF.chamfer, side, 0) + 3, ed = chamferedRayDist(zT.width, zT.height, zT.chamfer, side, 0) + 6
      const sx = zF.cx + side * sd, sy = zF.cy, ex = zT.cx + side * ed, ey = zT.cy
      return { sx, sy, cx: side > 0 ? finalW - clr : clr, cy: (sy + ey) / 2, ex, ey }
    }
    const clear = (v: Vec, pad: number): boolean => {
      if (!others.length) return true
      for (let i = 1; i <= 23; i += 1) {
        const t = i / 24, o = 1 - t, px = o * o * v.sx + 2 * o * t * v.cx + t * t * v.ex, py = o * o * v.sy + 2 * o * t * v.cy + t * t * v.ey
        if (px < mapPadding + 2 || px > finalW - mapPadding - 2 || py < mapPadding + 2 || py > finalH - mapPadding - 2) return false
        if (others.some(oz => isPointInsideChamferedRect(px, py, oz, pad))) return false
      }
      return true
    }
    const pS: 1 | -1 = kind === 'waiting_on' ? 1 : -1, oS: 1 | -1 = pS === 1 ? -1 : 1
    const cands = hasTwin
      ? [bowed(pS, 0.24, 24), bowed(oS, 0.24, 24), straight(pS * 10), bowed(pS, 0.36, 56), bowed(oS, 0.36, 56), flank(pS, 22), flank(oS, 22)]
      : [straight(0), bowed(pS, 0.22, 22), bowed(oS, 0.22, 22), bowed(pS, 0.34, 54), bowed(oS, 0.34, 54), bowed(pS, 0.44, 118), bowed(oS, 0.44, 118), flank(pS, 20), flank(oS, 20)]
    const { sx, sy, cx, cy, ex, ey } = cands.find(v => clear(v, 6)) ?? cands.find(v => clear(v, 2)) ?? straight(0)
    dispatches.push({ id: key, kind, from, to, path: `M ${r1(sx)} ${r1(sy)} Q ${r1(cx)} ${r1(cy)} ${r1(ex)} ${r1(ey)}`, sx: r1(sx), sy: r1(sy), cx: r1(cx), cy: r1(cy), ex: r1(ex), ey: r1(ey), dashed: kind === 'waiting_on' })
  }

  if (frame.activeSender) {
    const fz = memberZone.get(frame.activeSender)
    if (fz) {
      const targets = new Set<BattlefieldZoneKind>()
      for (const r of frame.activeRecipients) { const tz = memberZone.get(r); if (tz && tz !== fz) targets.add(tz) }
      if (frame.activeIsBroadcast) for (const z of zones) if (z.id !== fz) targets.add(z.id)
      for (const tz of targets) addDispatch(fz, tz, frame.activeIsDone ? 'tasks_done' : 'message_sent')
    }
  }
  if (zoneById.has('coordinator') && zoneById.has('working') && !dispatches.some(d => d.kind === 'message_sent') && (frame.isLive || frame.edges.some(e => memberZone.get(e.from) === 'coordinator' && memberZone.get(e.to) === 'working'))) addDispatch('coordinator', 'working', 'message_sent')
  if (zoneById.has('done') && zoneById.has('coordinator') && frame.doneCount > 0 && frame.isLive && !dispatches.some(d => d.kind === 'tasks_done')) addDispatch('done', 'coordinator', 'tasks_done')
  if (zoneById.has('waiting')) addDispatch('waiting', zoneById.has('working') ? 'working' : 'coordinator', 'waiting_on')

  return { width: finalW, height: finalH, mapPadding, gridStep, commandCenter, rings: [], zones, dispatches }
}

export const layoutHiveGraph = layoutBattlefieldGraph

const GIF = { bg: '#0e1015', card: '#151821', chip: '#1d222e', grid: '#1d222c', border: '#343b4c', text: '#e8ecf3', sec: '#a5aec1', muted: '#8892a6', edge: '#717a8c', emerald: '#57ca85', accent: '#6ea8fe', gold: '#d8ae58', rose: '#f47067', slate: '#8892a6' } as const
const toneHex = (t: BattlefieldZoneTone): string => GIF[t] ?? GIF.slate

function drawRoundedRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  const rad = Math.min(r, w / 2, h / 2)
  ctx.beginPath(); ctx.moveTo(x + rad, y); ctx.lineTo(x + w - rad, y); ctx.quadraticCurveTo(x + w, y, x + w, y + rad)
  ctx.lineTo(x + w, y + h - rad); ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h); ctx.lineTo(x + rad, y + h)
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad); ctx.lineTo(x, y + rad); ctx.quadraticCurveTo(x, y, x + rad, y); ctx.closePath()
}
function drawDot(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number, fill: string): void {
  ctx.fillStyle = fill; ctx.beginPath()
  if (typeof ctx.arc === 'function') ctx.arc(cx, cy, r, 0, Math.PI * 2)
  else { ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy); ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r, cy); ctx.closePath() }
  ctx.fill()
}
function drawArrow(ctx: CanvasRenderingContext2D, fx: number, fy: number, tx: number, ty: number, color: string, size = 5.5): void {
  const a = Math.atan2(ty - fy, tx - fx)
  ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(tx, ty)
  ctx.lineTo(tx - size * Math.cos(a - Math.PI / 6), ty - size * Math.sin(a - Math.PI / 6))
  ctx.lineTo(tx - size * Math.cos(a + Math.PI / 6), ty - size * Math.sin(a + Math.PI / 6))
  ctx.closePath(); ctx.fill()
}
function drawText(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, fill: string, font: string, align: CanvasTextAlign = 'left'): void {
  ctx.fillStyle = fill; ctx.font = font; ctx.textAlign = align; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y)
}

function renderFrameToCanvas(
  ctx: CanvasRenderingContext2D, frame: SwarmGraphFrame,
  opt: { readonly width: number; readonly height: number; readonly mode: SwarmGraphViewMode; readonly hideInactive: boolean; readonly expandAll: boolean; readonly title: string; readonly frameIndex: number; readonly durationLabel: string },
): void {
  const { width, height, mode, title, frameIndex } = opt, cleanTitle = title.trim()
  ctx.fillStyle = GIF.bg; ctx.fillRect(0, 0, width, height)
  const header = mode === 'battlefield' ? 'Xerxes Immortals · Map' : cleanTitle && !/^xerxes\s+immortals$/i.test(cleanTitle) ? `Xerxes Immortals · ${cleanTitle}` : 'Xerxes Immortals · Mentions'
  drawText(ctx, truncateLabel(header, 46), 18, 22, GIF.text, '600 12.5px -apple-system, BlinkMacSystemFont, sans-serif')
  drawText(ctx, `#${frame.step}/${frame.totalSteps} · ${frame.elapsedLabel}`, width - 18, 22, GIF.muted, '500 10.5px Menlo, monospace', 'right')
  ctx.strokeStyle = GIF.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, 38); ctx.lineTo(width, 38); ctx.stroke()
  const stageH = height - 76
  ctx.save(); ctx.translate(0, 42)
  if (mode === 'battlefield') {
    const layout = layoutBattlefieldGraph(frame, { width: Math.max(660, width), height: Math.max(430, stageH) })
    const scale = Math.min(1, width / layout.width, stageH / layout.height)
    ctx.translate((width - layout.width * scale) / 2, (stageH - layout.height * scale) / 2); ctx.scale(scale, scale)
    for (const z of layout.zones) {
      const tc = toneHex(z.tone)
      drawRoundedRect(ctx, z.x, z.y, z.width, z.height, z.radius); ctx.fillStyle = GIF.card; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = GIF.border; ctx.stroke()
      if (z.id === 'coordinator') {
        const s = z.slots[0]
        if (s) drawSimurghSpriteOnCanvas(ctx, s.member.spriteRole, s.member.spriteState, z.x + 16, z.y + 17, 14, frameIndex)
        const re = z.x + z.width - 16
        drawText(ctx, z.label, z.x + 38, z.y + 24, GIF.text, '600 12.5px -apple-system, sans-serif')
        drawDot(ctx, re - 3, z.y + 24, 3, tc)
        drawText(ctx, z.statusTag, re - 12, z.y + 24, GIF.muted, '500 10.5px -apple-system, sans-serif', 'right')
        drawText(ctx, z.sublabel, z.x + 38, z.y + 46, GIF.sec, '400 11px -apple-system, sans-serif')
        if (frame.totalWorkers > 0) {
          drawText(ctx, `${Math.round((z.progressRatio ?? 0) * 100)}%`, re, z.y + 46, GIF.muted, '500 10px Menlo, monospace', 'right')
          const bx = z.x + 16, by = z.y + 68, bw = z.width - 32, bh = 3.5
          drawRoundedRect(ctx, bx, by, bw, bh, 1.75); ctx.fillStyle = GIF.chip; ctx.fill()
          const dw = Math.round(bw * Math.max(0, Math.min(1, z.progressRatio ?? 0)))
          if (dw > 0) { drawRoundedRect(ctx, bx, by, Math.max(4, dw), bh, 1.75); ctx.fillStyle = GIF.emerald; ctx.fill() }
          const aw = Math.round(bw * Math.max(0, Math.min(1 - (z.progressRatio ?? 0), z.activeRatio ?? 0)))
          if (aw > 0) { ctx.fillStyle = GIF.accent; ctx.fillRect(bx + dw, by, Math.max(2, aw), bh) }
        }
      } else {
        drawDot(ctx, z.x + 16, z.y + 17, 3, tc)
        drawText(ctx, z.label, z.x + 26, z.y + 17, GIF.muted, '500 11.5px -apple-system, sans-serif')
        drawText(ctx, z.statusTag, z.x + z.width - 14, z.y + 17, GIF.muted, '400 10.5px -apple-system, sans-serif', 'right')
        ctx.strokeStyle = GIF.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(z.x, z.y + 34); ctx.lineTo(z.x + z.width, z.y + 34); ctx.stroke()
        for (const s of z.slots) {
          drawSimurghSpriteOnCanvas(ctx, s.member.spriteRole, s.member.spriteState, z.x + 14, s.y - 7, 14, frameIndex)
          drawText(ctx, s.displayLabel, z.x + 36, s.y, s.member.state === 'done' || s.member.state === 'killed' ? GIF.sec : GIF.text, '500 12px -apple-system, sans-serif')
          drawDot(ctx, z.x + z.width - 16, s.y, 3, s.member.state === 'error' ? GIF.rose : s.member.state === 'done' ? GIF.emerald : s.member.state === 'working' ? GIF.accent : GIF.muted)
          if (s.caption) drawText(ctx, s.caption, z.x + z.width - 26, s.y, GIF.muted, '400 10px -apple-system, sans-serif', 'right')
        }
        if (z.overflowCount > 0) drawText(ctx, `+${z.overflowCount} more`, z.x + 14, z.y + z.height - 14, GIF.muted, '500 10px -apple-system, sans-serif')
      }
    }
    for (const d of layout.dispatches) {
      const col = d.kind === 'tasks_done' ? GIF.emerald : d.kind === 'waiting_on' ? GIF.muted : GIF.accent
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.72
      if (d.dashed) ctx.setLineDash([4, 4])
      ctx.beginPath(); ctx.moveTo(d.sx, d.sy); ctx.quadraticCurveTo(d.cx, d.cy, d.ex, d.ey); ctx.stroke(); ctx.restore()
      drawArrow(ctx, d.cx, d.cy, d.ex, d.ey, col, 5.5)
    }
  } else {
    const layout = layoutMentionsGraph(frame, { hideInactive: opt.hideInactive, expandAll: opt.expandAll, width, height: stageH })
    const scale = Math.min(1, width / layout.width, stageH / layout.height)
    ctx.translate((width - layout.width * scale) / 2, (stageH - layout.height * scale) / 2); ctx.scale(scale, scale)
    for (const pe of layout.edges) {
      const col = pe.edge.isActive ? GIF.accent : pe.dashed ? '#64748b' : GIF.edge
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = pe.edge.isActive ? Math.max(2, pe.strokeWidth) : pe.strokeWidth
      ctx.globalAlpha = pe.edge.isActive ? 0.96 : pe.dashed ? 0.55 : 0.68
      if (pe.dashed) ctx.setLineDash([4, 3])
      ctx.beginPath(); ctx.moveTo(pe.sx, pe.sy); ctx.quadraticCurveTo(pe.cx, pe.cy, pe.ex, pe.ey); ctx.stroke(); ctx.restore()
      drawArrow(ctx, pe.cx, pe.cy, pe.ex, pe.ey, col, pe.edge.isActive ? 7 : 5)
      if (pe.edge.count > 1 && !pe.dashed) {
        ctx.fillStyle = GIF.bg; drawRoundedRect(ctx, pe.labelX - 9, pe.labelY - 6, 18, 12, 4); ctx.fill()
        drawText(ctx, String(pe.edge.count), pe.labelX, pe.labelY, GIF.text, '600 9px Menlo, monospace', 'center')
      }
    }
    for (const n of layout.nodes) {
      const x = n.x - n.width / 2, y = n.y - n.height / 2
      ctx.save(); drawRoundedRect(ctx, x, y, n.width, n.height, n.rx); ctx.fillStyle = n.member.isActiveSender ? GIF.chip : GIF.card; ctx.fill()
      ctx.lineWidth = n.member.isCoordinator || n.member.isActiveSender ? 1.6 : 1.1
      ctx.strokeStyle = n.member.isActiveSender ? GIF.accent : n.member.isCoordinator ? GIF.gold : GIF.border
      if (n.member.postedWithoutMention) ctx.setLineDash([3, 3])
      ctx.stroke(); ctx.restore()
      drawSimurghSpriteOnCanvas(ctx, n.member.spriteRole, n.member.spriteState, x + 8, n.y - 8, 16, frameIndex)
      drawText(ctx, n.displayLabel, x + 28, n.y, n.member.state === 'done' || n.member.state === 'killed' ? GIF.muted : GIF.text, n.member.isCoordinator ? '600 11px Menlo, monospace' : '500 10.5px Menlo, monospace')
      if (n.member.allCount > 0) {
        const bt = `@all ${n.member.allCount}`, bw = Math.max(36, bt.length * 6 + 10), bx = x + n.width - bw + 6, by = y - 10
        drawRoundedRect(ctx, bx, by, bw, 14, 7); ctx.fillStyle = '#232832'; ctx.fill(); ctx.strokeStyle = GIF.border; ctx.lineWidth = 1; ctx.stroke()
        drawText(ctx, bt, bx + bw / 2, by + 7, GIF.muted, '500 9px Menlo, monospace', 'center')
      }
    }
  }
  ctx.restore()
  drawText(ctx, mode === 'battlefield' ? '— Completed   — Dispatch sent   --> Awaiting handoff' : '→ @mention, width = count   ⋯→ via @all   ◌ posted with no mention', 18, height - 16, GIF.muted, '400 10px -apple-system, sans-serif')
}

export function exportSwarmGraphGif(options: ExportSwarmGraphGifOptions): ExportSwarmGraphGifResult {
  const mode = normalizeSwarmGraphMode(options.mode), width = Math.max(240, Math.round(options.width ?? 720)), height = Math.max(180, Math.round(options.height ?? 520))
  const maxFrames = Math.max(2, Math.min(36, Math.round(options.maxFrames ?? 32)))
  const slug = (options.title || '').toLowerCase().replace(/^xerxes[-_\s]+immortals[-_\s]*/i, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 32) || 'session'
  const filename = options.filename || `xerxes-immortals-${slug}-${mode}.gif`
  const canvas = (options.createCanvas ?? ((w, h): CanvasLike | null => typeof document === 'undefined' ? null : Object.assign(document.createElement('canvas'), { width: w, height: h })))(width, height)
  const ctx = canvas?.getContext('2d') ?? null
  if (!canvas || !ctx) return { ok: false, frames: 0, bytes: 0, filename, error: '2D canvas unavailable for GIF export.' }
  const total = options.timeline.totalPosts, steps: number[] = []
  if (total === 0) steps.push(0)
  else if (total + 1 <= maxFrames) for (let s = 0; s <= total; s += 1) steps.push(s)
  else {
    for (let i = 0; i < maxFrames; i += 1) { const s = Math.round((i * total) / (maxFrames - 1)); if (steps.at(-1) !== s) steps.push(s) }
    if (steps.at(-1) !== total) steps.push(total)
  }
  const gifFrames: GifFrame[] = steps.map((step, i) => {
    renderFrameToCanvas(ctx, options.timeline.frameAt(step), { width, height, mode, hideInactive: options.hideInactive, expandAll: options.expandAll, title: options.title ?? 'Xerxes Immortals', frameIndex: i, durationLabel: options.timeline.durationLabel })
    const base = options.timeline.stepDelayMs(step, options.pacing, options.speed)
    return { width, height, rgba: ctx.getImageData(0, 0, width, height).data, delayMs: i === steps.length - 1 ? Math.max(1200, base * 2) : Math.max(120, Math.min(900, base)) }
  })
  const bytes = encodeAnimatedGif(gifFrames, { loop: 0, defaultDelayMs: 360 })
  ;(options.download ?? downloadGifBytes)(bytes, filename)
  return { ok: true, frames: gifFrames.length, bytes: bytes.byteLength, filename }
}
