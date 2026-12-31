// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { SwarmGraph } from '../src/desktop/renderer/SwarmGraph.js'
import { chamferedOctagonVertices, computeSwarmTimeline, exportSwarmGraphGif, formatSwarmDuration, isPointInsideChamferedRect, layoutBattlefieldGraph, layoutHiveGraph, layoutMentionsGraph, normalizeSwarmGraphMode, parseSwarmTimestampMs, type CanvasLike } from '../src/desktop/renderer/swarmGraphModel.js'
import type { SwarmBoardMessage, SwarmMemberSnapshot, SwarmStatusSnapshot } from '../src/desktop/renderer/swarmState.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const expectNone = (html: string, needles: readonly string[]): void => { for (const n of needles) expect(html).not.toContain(n) }
const readCss = (rel: string): Promise<string> => Bun.file(new URL(rel, import.meta.url)).text()

const makeMember = (name: string, overrides: Partial<SwarmMemberSnapshot> = {}): SwarmMemberSnapshot => ({
  name, role: name === 'coordinator' ? 'coordinator' : 'worker', ...(name === 'coordinator' ? {} : { added_by: 'coordinator' }),
  model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share',
  channels: ['main'], state: 'waiting', killed: false, last_read_seq: 1, ...overrides,
})

const msg = (seq: number, agent: string, text: string, mentions: string[], time: string, broadcast = false): SwarmBoardMessage => ({
  seq, agent, channel: 'main', text, mentions, channel_mentions: [], broadcast, time,
})

function makeMockCanvas(width: number, height: number): { readonly canvas: CanvasLike; readonly fillRects: number; readonly strokes: number; readonly texts: string[] } {
  const rgba = new Uint8ClampedArray(width * height * 4)
  let fillRectCount = 0, strokeCount = 0, fillStyle = '#000000', strokeStyle = '#ffffff'
  let pathPoints: Array<readonly [number, number]> = []
  const texts: string[] = []
  const parseColor = (color: string): readonly [number, number, number] => {
    const hex = /^#([0-9a-f]{6})$/i.exec(color)
    if (hex?.[1]) { const n = Number.parseInt(hex[1], 16); return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff] }
    const rgb = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(color)
    return rgb ? [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])] : [24, 28, 36]
  }
  const paintDot = (cx: number, cy: number, color: string): void => {
    const [r, g, b] = parseColor(color), ix = Math.round(cx), iy = Math.round(cy)
    if (ix < 0 || iy < 0 || ix >= width || iy >= height) return
    const idx = (iy * width + ix) * 4
    rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255
  }
  const noop = () => undefined
  const ctx = {
    get fillStyle() { return fillStyle }, set fillStyle(v: string) { fillStyle = String(v) },
    get strokeStyle() { return strokeStyle }, set strokeStyle(v: string) { strokeStyle = String(v) },
    lineWidth: 1, lineCap: 'butt', lineJoin: 'miter', globalAlpha: 1, font: '', textAlign: 'left', textBaseline: 'alphabetic',
    save: noop, restore: noop, translate: noop, scale: noop, closePath: noop, rect: noop, clip: noop, setLineDash: noop,
    beginPath: () => { pathPoints = [] },
    moveTo: (x: number, y: number) => { pathPoints.push([x, y]) },
    lineTo: (x: number, y: number) => { pathPoints.push([x, y]) },
    quadraticCurveTo: (cpx: number, cpy: number, x: number, y: number) => { pathPoints.push([cpx, cpy], [x, y]) },
    arc: (x: number, y: number, r: number) => { pathPoints.push([x + r, y], [x - r, y], [x, y + r], [x, y - r]) },
    stroke: () => { strokeCount += 1; for (const [px, py] of pathPoints) paintDot(px, py, strokeStyle) },
    fill: () => { for (const [px, py] of pathPoints) paintDot(px, py, fillStyle) },
    fillRect: (x: number, y: number, w: number, h: number) => {
      fillRectCount += 1
      const [r, g, b] = parseColor(fillStyle)
      for (let py = Math.max(0, Math.floor(y)); py < Math.min(height, Math.ceil(y + h)); py += 1) {
        for (let px = Math.max(0, Math.floor(x)); px < Math.min(width, Math.ceil(x + w)); px += 1) {
          const idx = (py * width + px) * 4
          rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255
        }
      }
    },
    fillText: (text: string) => { texts.push(String(text)) },
    getImageData: () => ({ width, height, data: new Uint8ClampedArray(rgba) }),
  } as unknown as CanvasRenderingContext2D
  return { canvas: { width, height, getContext: () => ctx }, get fillRects() { return fillRectCount }, get strokes() { return strokeCount }, texts }
}

const activeSwarmStatus: SwarmStatusSnapshot = {
  active: true, session_id: 'sess-graph-1', title: 'Cosmic Simurgh Swarm Graph', board: 'local',
  open_board: '[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)', head: 7, overview: null,
  channels: [{ name: 'main', topic: 'Shared swarm board', created_by: 'coordinator', archived: false, subscriber_count: 6 }],
  members: [
    makeMember('coordinator', { role: 'coordinator', state: 'waiting', model: 'claude-opus-4-6', model_display_name: 'Claude Opus 4.6' }),
    makeMember('brand-sprites', { state: 'working', current_activity: 'Generating Cosmic Simurgh GIFs' }),
    makeMember('swarm-graph', { state: 'working', current_activity: 'Rendering Hive honeycomb' }),
    makeMember('graph-verifier', { state: 'waiting' }),
    makeMember('narrator', { role: 'narrator', state: 'waiting' }),
    makeMember('schema-worker', { state: 'killed', killed: true }),
    makeMember('flaky-worker', { state: 'stopped', error: 'Quota exceeded on provider' }),
    makeMember('idle-retired', { state: 'killed', killed: true }),
  ],
}

const activeSwarmMessages: readonly SwarmBoardMessage[] = [
  msg(1, 'coordinator', '@all Kickoff: @brand-sprites owns sprites, @swarm-graph owns Hive & Mentions.', ['brand-sprites', 'swarm-graph'], '2026-11-22 01:00:00', true),
  msg(2, 'coordinator', '@schema-worker Land the graph types first.', ['schema-worker'], '2026-11-22 01:05:10'),
  msg(3, 'schema-worker', '@swarm-graph [done] Landed graph model schema (#2).', ['swarm-graph'], '2026-11-22 01:14:08'),
  msg(4, 'brand-sprites', '@swarm-graph Exported SimurghSprite and encodeAnimatedGif contracts.', ['swarm-graph'], '2026-11-22 01:22:00'),
  msg(5, 'swarm-graph', '@brand-sprites Thanks! Confirmed pixel grid parity.', ['brand-sprites'], '2026-11-22 01:25:30'),
  msg(6, 'narrator', 'Overview updated with latest progress milestones.', [], '2026-11-22 01:30:00'),
  msg(7, 'brand-sprites', '@swarm-graph @graph-verifier [done] Brand pack complete.', ['swarm-graph', 'graph-verifier'], '2026-11-22 22:02:00'),
]

describe('Swarm Graph model: timestamps, replay timeline, Mentions layout & Battlefield command map', () => {
  test('parses SQL, ISO, and clock-only timestamps and formats durations accurately', () => {
    expect(formatSwarmDuration(0)).toBe('0s')
    expect(formatSwarmDuration(42_000)).toBe('42s')
    expect(formatSwarmDuration((14 * 60 + 8) * 1000)).toBe('14m 08s')
    expect(formatSwarmDuration((21 * 60 + 2) * 60 * 1000)).toBe('21h 02m')
    expect(parseSwarmTimestampMs('2026-11-22 01:00:00')).not.toBeNull()
    expect(parseSwarmTimestampMs('2026-11-22T01:00:00Z')).not.toBeNull()
    expect(parseSwarmTimestampMs('07:10:01')).toBe((7 * 3600 + 10 * 60 + 1) * 1000)
    expect(parseSwarmTimestampMs('')).toBeNull()
    expect(computeSwarmTimeline(null, [msg(1, 'coordinator', '@w1 start', ['w1'], '23:50:00'), msg(2, 'w1', '@coordinator [done]', ['coordinator'], '00:10:00')]).durationLabel).toBe('20m 00s')
  })

  test('computeSwarmTimeline tracks historical replay frames, @all counts, no-mention authors, and live buckets', () => {
    const timeline = computeSwarmTimeline(activeSwarmStatus, activeSwarmMessages)
    expect(timeline.totalPosts).toBe(7)
    expect(timeline.durationLabel).toBe('21h 02m')

    const f0 = timeline.frameAt(0)
    expect(f0.isLive).toBe(false)
    expect(f0.edges).toHaveLength(0)
    expect(f0.buckets.coordinator?.name).toBe('coordinator')

    const f3 = timeline.frameAt(3)
    expect(f3.activeSender).toBe('schema-worker')
    expect(f3.activeIsDone).toBe(true)
    expect(f3.buckets.done.map(m => m.name)).toContain('schema-worker')
    expect(f3.allCounts.coordinator).toBe(1)

    const f6 = timeline.frameAt(6)
    expect(f6.postedWithoutMention.has('narrator')).toBe(true)
    expect(f6.postedWithoutMention.has('coordinator')).toBe(false)

    const live = timeline.frameAt(7)
    expect(live.isLive).toBe(true)
    expect(live.buckets.coordinator?.name).toBe('coordinator')
    expect(live.buckets.working.map(m => m.name).sort()).toEqual(['brand-sprites', 'swarm-graph'])
    expect(live.buckets.waiting.map(m => m.name).sort()).toEqual(['graph-verifier', 'narrator'])
    expect(live.buckets.done.map(m => m.name)).toEqual(['schema-worker'])
    expect(live.buckets.stopped.map(m => m.name)).toEqual(['idle-retired'])
    expect(live.buckets.error.map(m => m.name)).toEqual(['flaky-worker'])
    expect(live.doneCount).toBe(1)
    expect(live.totalWorkers).toBe(7)
    expect(live.edges.find(e => e.from === 'brand-sprites' && e.to === 'swarm-graph')?.count).toBe(2)
    expect(live.edges.find(e => e.from === 'swarm-graph' && e.to === 'brand-sprites')?.count).toBe(1)

    const dEven1x = timeline.stepDelayMs(4, 'even', 1)
    expect(timeline.stepDelayMs(4, 'even', 4)).toBeLessThan(dEven1x)
    expect(timeline.stepDelayMs(7, 'realtime', 1)).toBeGreaterThan(dEven1x)
  })

  test('layoutMentionsGraph places 24+ workers without node overlap, offsets bidirectional curves, and respects Hide inactive / Expand @all', () => {
    const manyStatus: SwarmStatusSnapshot = {
      ...activeSwarmStatus,
      members: [makeMember('coordinator', { role: 'coordinator' }), ...Array.from({ length: 24 }, (_, idx) => makeMember(`worker-service-${String(idx + 1).padStart(2, '0')}`, { state: idx < 4 ? 'working' : 'killed', killed: idx >= 4 }))],
    }
    const timeline = computeSwarmTimeline(manyStatus, activeSwarmMessages)
    const frame = timeline.frameAt(timeline.totalPosts)
    const layout = layoutMentionsGraph(frame, { hideInactive: false, expandAll: false, width: 720, height: 440 })
    const coord = layout.nodes.find(n => n.member.isCoordinator)!
    expect(coord.x).toBe(360)
    expect(coord.y).toBeLessThan(60)
    for (let i = 0; i < layout.nodes.length; i += 1) {
      const a = layout.nodes[i]!
      for (let j = i + 1; j < layout.nodes.length; j += 1) {
        const b = layout.nodes[j]!
        expect(Math.abs(a.x - b.x) < (a.width + b.width) / 2 - 1 && Math.abs(a.y - b.y) < (a.height + b.height) / 2 - 1).toBe(false)
      }
    }
    const e1 = layout.edges.find(e => e.edge.from === 'brand-sprites' && e.edge.to === 'swarm-graph')!
    const e2 = layout.edges.find(e => e.edge.from === 'swarm-graph' && e.edge.to === 'brand-sprites')!
    expect(Math.hypot(e1.cx - e2.cx, e1.cy - e2.cy)).toBeGreaterThan(10)
    expect(layoutMentionsGraph(frame, { hideInactive: false, expandAll: true, width: 720, height: 440 }).edges.filter(e => e.dashed).length).toBeGreaterThan(10)
    const compact = layoutMentionsGraph(frame, { hideInactive: true, expandAll: false, width: 720, height: 440 })
    expect(compact.hiddenCount).toBeGreaterThan(10)
    expect(compact.nodes.length).toBeLessThan(layout.nodes.length)
  })

  test('layoutBattlefieldGraph produces clean rounded 2-tier and multi-state dev-tool topology layouts (zero military labels or radar rings)', () => {
    expect(normalizeSwarmGraphMode('battlefield')).toBe('battlefield')
    expect(normalizeSwarmGraphMode('hive')).toBe('battlefield')
    expect(normalizeSwarmGraphMode('mentions')).toBe('mentions')
    expect(normalizeSwarmGraphMode(undefined)).toBe('battlefield')

    const doneTimeline = computeSwarmTimeline({ ...activeSwarmStatus, members: [makeMember('coordinator', { role: 'coordinator' }), ...Array.from({ length: 27 }, (_, idx) => makeMember(`done-worker-${idx + 1}`, { state: 'killed', killed: true }))] }, Array.from({ length: 27 }, (_, idx) => msg(idx + 1, `done-worker-${idx + 1}`, '@coordinator [done] Finished.', ['coordinator'], '2026-11-22 03:00:00')))
    const doneLayout = layoutBattlefieldGraph(doneTimeline.frameAt(27), { width: 680, height: 440 })
    expect(doneLayout.zones.map(z => z.id)).toEqual(['done', 'coordinator'])
    const completedZone = doneLayout.zones.find(z => z.id === 'done')!
    const coordZone = doneLayout.zones.find(z => z.id === 'coordinator')!
    expect(completedZone.label).toBe('Completed')
    expect(completedZone.cx).toBeCloseTo(coordZone.cx, 1)
    expect(completedZone.cy).toBeLessThan(coordZone.cy)
    expect(completedZone.slots).toHaveLength(6)
    expect(completedZone.overflowCount).toBe(21)
    expect(completedZone.tone).toBe('emerald')
    expect(completedZone.chamfer).toBe(0)
    expect(completedZone.radius).toBe(10)
    expect(coordZone.tone).toBe('emerald')
    expect(coordZone.sublabel).toBe('27 of 27 completed')
    expect(coordZone.statusTag).toBe('Completed')
    expect(coordZone.progressRatio).toBe(1)
    expect(coordZone.chamfer).toBe(0)
    expect(coordZone.radius).toBe(10)
    expect(chamferedOctagonVertices(10, 10, 200, 100, 12)).toHaveLength(8)
    expect(doneLayout.rings).toHaveLength(0)
    expect(layoutHiveGraph(doneTimeline.frameAt(27), { width: 680, height: 440 }).zones.map(z => z.id)).toEqual(['done', 'coordinator'])

    const activeTimeline = computeSwarmTimeline(activeSwarmStatus, activeSwarmMessages)
    const activeLayout = layoutBattlefieldGraph(activeTimeline.frameAt(activeTimeline.totalPosts), { width: 720, height: 460 })
    expect(activeLayout.zones.map(z => z.id).sort()).toEqual(['coordinator', 'done', 'error', 'stopped', 'waiting', 'working'])
    expect(activeLayout.zones.find(z => z.id === 'working')?.label).toBe('Active')
    expect(activeLayout.zones.find(z => z.id === 'waiting')?.label).toBe('Waiting')
    expect(activeLayout.zones.find(z => z.id === 'done')?.label).toBe('Completed')
    expect(activeLayout.zones.find(z => z.id === 'error')?.label).toBe('Errors')
    expect(activeLayout.dispatches.some(d => d.kind === 'waiting_on')).toBe(true)
    expect(activeLayout.dispatches.some(d => d.kind === 'tasks_done')).toBe(true)
    expect(activeLayout.dispatches.some(d => d.kind === 'message_sent')).toBe(true)
    for (let i = 0; i < activeLayout.zones.length; i += 1) {
      const a = activeLayout.zones[i]!
      for (let j = i + 1; j < activeLayout.zones.length; j += 1) {
        const b = activeLayout.zones[j]!
        expect(Math.abs(a.cx - b.cx) < (a.width + b.width) / 2 - 1 && Math.abs(a.cy - b.cy) < (a.height + b.height) / 2 - 1).toBe(false)
      }
    }
  })

  test('Map connector vectors never cross non-endpoint cards and vertical member rows never collide', () => {
    const fourZoneStatus: SwarmStatusSnapshot = {
      ...activeSwarmStatus,
      members: [
        makeMember('coordinator', { role: 'coordinator' }), makeMember('acp-bridge', { state: 'killed', killed: true }),
        makeMember('brand-sprites', { state: 'killed', killed: true }), makeMember('swarm-graph', { state: 'killed', killed: true }),
        makeMember('desktop-wire', { state: 'working' }), makeMember('narrator', { role: 'narrator', state: 'working' }),
        makeMember('tool-ux', { state: 'working' }), makeMember('graph-verifier'), makeMember('monitor', { role: 'monitor' }),
      ],
    }
    const fourZoneMessages: readonly SwarmBoardMessage[] = [
      msg(1, 'coordinator', '@all Kickoff: @brand-sprites, @acp-bridge, @swarm-graph, @tool-ux, @desktop-wire.', ['brand-sprites', 'acp-bridge', 'swarm-graph', 'tool-ux', 'desktop-wire'], '2026-11-22 02:00:00', true),
      msg(2, 'acp-bridge', '@desktop-wire [done] ACP bridge ready.', ['desktop-wire'], '2026-11-22 02:10:00'),
      msg(3, 'brand-sprites', '@swarm-graph [done] Minimal icon pack ready.', ['swarm-graph'], '2026-11-22 02:15:00'),
      msg(4, 'swarm-graph', '@coordinator [done] Map & Mentions ready.', ['coordinator'], '2026-11-22 02:20:00'),
    ]
    const layout = layoutBattlefieldGraph(computeSwarmTimeline(fourZoneStatus, fourZoneMessages).frameAt(fourZoneMessages.length), { width: 700, height: 450 })
    expect(layout.dispatches.length).toBeGreaterThanOrEqual(2)
    for (const d of layout.dispatches) {
      const others = layout.zones.filter(z => z.id !== d.from && z.id !== d.to)
      for (let step = 1; step <= 23; step += 1) {
        const t = step / 24, omt = 1 - t
        const px = omt * omt * d.sx + 2 * omt * t * d.cx + t * t * d.ex
        const py = omt * omt * d.sy + 2 * omt * t * d.cy + t * t * d.ey
        for (const other of others) expect(isPointInsideChamferedRect(px, py, other, 3)).toBe(false)
      }
    }

    const sixPlusStatus: SwarmStatusSnapshot = { ...fourZoneStatus, members: [...fourZoneStatus.members, ...[1, 2, 3, 4].map(n => makeMember(`worker-extra-${n}`, { state: 'killed', killed: true }))] }
    const sixPlusMessages = [...fourZoneMessages, ...[1, 2, 3, 4].map(n => msg(4 + n, `worker-extra-${n}`, '@coordinator [done] Finished.', ['coordinator'], '2026-11-22 02:30:00'))]
    const sixLayout = layoutBattlefieldGraph(computeSwarmTimeline(sixPlusStatus, sixPlusMessages).frameAt(sixPlusMessages.length), { width: 700, height: 460 })
    const sixCompleted = sixLayout.zones.find(z => z.id === 'done')!
    expect(sixCompleted.slots).toHaveLength(6)
    expect(sixCompleted.overflowCount).toBe(1)
    expect(new Set(sixCompleted.slots.map(s => Math.round(s.y))).size).toBe(6)
    for (const zone of [...layout.zones, ...sixLayout.zones]) {
      for (let i = 0; i < zone.slots.length; i += 1) {
        const a = zone.slots[i]!
        expect(a.spriteSize).toBe(14)
        expect(isPointInsideChamferedRect(a.x, a.y, zone, -10)).toBe(true)
        for (let j = i + 1; j < zone.slots.length; j += 1) expect(Math.abs(a.y - zone.slots[j]!.y)).toBeGreaterThanOrEqual(24)
      }
    }
  })

  test('a worker stopped before it reported [done] is never counted as completed', () => {
    const status: SwarmStatusSnapshot = { ...activeSwarmStatus, members: [
      makeMember('coordinator', { role: 'coordinator' }), makeMember('finished', { state: 'killed', killed: true }),
      makeMember('cut-short', { state: 'killed', killed: true }), makeMember('reopened', { state: 'killed', killed: true }),
    ] }
    const posts = [
      msg(1, 'finished', '@coordinator [done] Parser landed.', ['coordinator'], '02:00:00'), msg(2, 'coordinator', '@finished thanks', ['finished'], '02:01:00'),
      msg(3, 'reopened', '@coordinator [done] First pass.', ['coordinator'], '02:02:00'), msg(4, 'reopened', '@coordinator Found a bug, fixing it.', ['coordinator'], '02:03:00'),
    ]
    const frame = computeSwarmTimeline(status, posts).frameAt(posts.length)
    expect(frame.buckets.done.map(m => m.name)).toEqual(['finished'])
    expect(frame.buckets.stopped.map(m => m.name)).toEqual(['cut-short', 'reopened'])
    const layout = layoutBattlefieldGraph(frame, { width: 720, height: 460 }), zone = (id: string) => layout.zones.find(z => z.id === id)!
    expect(zone('coordinator')).toMatchObject({ sublabel: '1 of 3 completed', statusTag: '2 stopped', tone: 'slate' })
    expect(zone('stopped')).toMatchObject({ label: 'Stopped', statusTag: '2 stopped', tone: 'slate' })
    expect(zone('stopped').slots.map(s => s.caption)).toEqual(['stopped', 'stopped'])
  })

  test('exportSwarmGraphGif encodes genuine looping GIF89a binaries for Map (plus hive alias) and Mentions and handles missing canvas gracefully', () => {
    const timeline = computeSwarmTimeline(activeSwarmStatus, activeSwarmMessages)
    for (const mode of ['battlefield', 'mentions'] as const) {
      let downloadedBytes: Uint8Array | null = null, downloadedName = ''
      const mock = makeMockCanvas(320, 240)
      const result = exportSwarmGraphGif({
        timeline, mode, pacing: 'even', speed: 2, hideInactive: false, expandAll: mode === 'mentions',
        title: 'Cosmic Simurgh Swarm', width: 320, height: 240, maxFrames: 6, createCanvas: () => mock.canvas,
        download: (bytes, filename) => { downloadedBytes = bytes; downloadedName = filename; return true },
      })
      expect(result.ok).toBe(true)
      expect(result.frames).toBe(6)
      expect(result.bytes).toBeGreaterThan(800)
      expect(downloadedName).toBe(`xerxes-immortals-cosmic-simurgh-swarm-${mode}.gif`)
      expect(mode === 'battlefield' ? mock.texts.some(l => l === 'XERXES IMMORTALS · MAP') : mock.texts.some(l => l.startsWith('XERXES IMMORTALS'))).toBe(true)
      expect(downloadedBytes).not.toBeNull()
      expect(new TextDecoder('ascii').decode(downloadedBytes!.slice(0, 6))).toBe('GIF89a')
      expect(downloadedBytes![downloadedBytes!.length - 1]).toBe(0x3b)
      expect(mock.strokes).toBeGreaterThan(20)
      expect(mock.fillRects).toBeGreaterThanOrEqual(6)
    }
    const legacyMock = makeMockCanvas(320, 240)
    const legacyResult = exportSwarmGraphGif({ timeline, mode: 'hive', pacing: 'even', speed: 2, hideInactive: false, expandAll: false, title: 'Imperial Campaign', width: 320, height: 240, maxFrames: 4, createCanvas: () => legacyMock.canvas, download: () => true })
    expect(legacyResult.ok).toBe(true)
    expect(legacyResult.filename).toBe('xerxes-immortals-imperial-campaign-battlefield.gif')
    const headlessResult = exportSwarmGraphGif({ timeline, mode: 'battlefield', pacing: 'even', speed: 1, hideInactive: false, expandAll: false, createCanvas: () => null })
    expect(headlessResult.ok).toBe(false)
    expect(headlessResult.error).toContain('2D canvas unavailable')
  })
})

describe('SwarmGraph React component rendering', () => {
  test('renders Mentions mode with replay bar, toggles, Export GIF, @all badge, monochrome role icons, and Mentions legend', () => {
    const html = renderToStaticMarkup(createElement(SwarmGraph, { status: activeSwarmStatus, messages: activeSwarmMessages, initialMode: 'mentions', onInspectMember: () => undefined }))
    expectMarkupContainsAll(html, ['aria-label="Immortals timeline replay"', 'aria-label="Jump to start"', 'aria-label="Play replay"', 'aria-label="Replay timeline"', '7 posts', 'over 21h 02m', 'Export GIF', '>Map<', 'Mentions', 'Hide inactive', 'Expand @all', 'Even pacing', 'Real time', '@all 1', 'data-no-mention="true"', '@mention, width = count', 'via @all', 'posted with no mention', 'xerxes-simurgh-sprite'])
    expectNone(html, ['Battlefield', '>Hive<'])
    expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
  })

  test('renders Map mode with clean rounded rx=10 cards, sentence-case dev-tool labels, zero chamfered polygons, and zero hardcoded hex colors', () => {
    const html = renderToStaticMarkup(createElement(SwarmGraph, { status: activeSwarmStatus, messages: activeSwarmMessages, initialMode: 'battlefield', initialStep: 3 }))
    expectMarkupContainsAll(html, ['data-mode="battlefield"', 'swarm-graph__svg--battlefield', '#3 / 7', '@schema-worker', 'class="swarm-battlefield__zone-outer"', 'rx="10"', 'Coordinator', 'Completed', 'Dispatch sent', 'Awaiting handoff'])
    expectNone(html, ['<polygon', 'swarm-battlefield__emblem-box', 'COMMAND', 'BATTLEFIELD', 'VANGUARD', 'VICTORY', 'READY', '<animateMotion', '<animate', 'xerxes-simurgh-orbit', 'xerxes-astrolabe-ring', 'xerxes-emblem-breath', 'Hide inactive', '>Hive<'])

    const legacyHtml = renderToStaticMarkup(createElement(SwarmGraph, { status: activeSwarmStatus, messages: activeSwarmMessages, initialMode: 'hive' }))
    expectMarkupContainsAll(legacyHtml, ['data-mode="battlefield"', 'Active', 'Waiting', 'Completed', 'Errors'])
    expectNone(legacyHtml, ['Vanguard', 'Reserve', 'Victory', 'Contested', '<polygon'])
    expect(legacyHtml.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])

    const emptyHtml = renderToStaticMarkup(createElement(SwarmGraph, { status: null, messages: [] }))
    expectMarkupContainsAll(emptyHtml, ['Immortals Graph ready', '/immortals &lt;task&gt;'])
    expect(emptyHtml).not.toContain('Battlefield')
  })

  test('declutters dense 57-member Mentions graphs with ambient edges, safe-centering CSS, and click-to-pin tracing', async () => {
    const members = [makeMember('coordinator', { role: 'coordinator' }), ...Array.from({ length: 56 }, (_, i) => makeMember(`slice-${String(i + 1).padStart(2, '0')}`, { state: 'stopped' }))]
    const messages: SwarmBoardMessage[] = [
      ...members.slice(1, 30).map((m, idx) => msg(idx + 1, idx % 2 === 0 ? 'coordinator' : m.name, idx % 2 === 0 ? `@${m.name} own this slice` : `@coordinator [done] finished ${m.name}`, idx % 2 === 0 ? [m.name] : ['coordinator'], `2026-11-22 10:${String(idx).padStart(2, '0')}:00`)),
      msg(31, 'coordinator', '@slice-01 follow up check', ['slice-01'], '2026-11-22 10:31:00'),
      msg(32, 'slice-01', '@slice-02 handoff review', ['slice-02'], '2026-11-22 10:32:00'),
    ]
    const denseStatus: SwarmStatusSnapshot = { active: true, session_id: 'sess-dense-57', title: '57-Member Full Repo Study', board: 'local', open_board: '[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)', head: messages.length, overview: null, channels: [{ name: 'main', topic: 'Study board', created_by: 'coordinator', archived: false, subscriber_count: 57 }], members }

    const ambientHtml = renderToStaticMarkup(createElement(SwarmGraph, { status: denseStatus, messages, initialMode: 'mentions' }))
    expectMarkupContainsAll(ambientHtml, ['data-dense="true"', 'Hover or click a member to trace mentions'])
    expect(ambientHtml).not.toContain('swarm-graph__edge-label')

    expectMarkupContainsAll(renderToStaticMarkup(createElement(SwarmGraph, { status: denseStatus, messages, initialMode: 'mentions', initialPinnedMember: 'slice-01' })), ['Tracing <strong>@slice-01</strong>', '>Clear<', 'data-pinned="true"', 'data-active="true"', 'data-dimmed="true"', 'swarm-graph__edge-label'])
    expectMarkupContainsAll(await readCss('../src/desktop/renderer/atelier.css'), [
      '.swarm-graph__stage{position:relative;flex:1 1 auto;min-height:260px;overflow:auto;display:flex;align-items:flex-start;justify-content:center;padding:8px 12px}',
      '.swarm-graph__svg{display:block;width:100%;height:auto;max-width:860px;margin:auto 0;flex-shrink:0;overflow:visible;user-select:none}',
      ".swarm-graph__edge[data-dense='true']{opacity:.62}",
      '.swarm-graph__edge path{stroke:color-mix(in srgb,var(--x-secondary) 82%,transparent);stroke-linecap:round;',
    ])
  })

  test('empty Immortals Graph stays centered horizontally and vertically at narrow panel widths', async () => {
    const emptyStatus: SwarmStatusSnapshot = { active: false, session_id: 'sess-empty', title: 'Immortals', board: 'local', open_board: '[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)', head: 0, overview: null, channels: [], members: [] }
    const html = renderToStaticMarkup(createElement(SwarmGraph, { status: emptyStatus, messages: [] }))
    expectMarkupContainsAll(html, ['Immortals Graph ready', 'class="swarm-graph__stage"'])
    expect(html).not.toContain('justify-content:flex-start')
    expect(await readCss('../src/desktop/renderer/SwarmGraph.tsx')).toContain('const needsHorizontalScroll = hasContent && svgMinWidth > 0 && stageWidth < svgMinWidth')
    expect(await readCss('../src/desktop/renderer/atelier.css')).toContain('.swarm-graph__empty{margin:auto;width:100%;max-width:360px;')
    expect(await readCss('../src/vscode/ui/vscode.css')).toContain('.studio-sheet>.studio-sheet-content>.swarm-board{flex:1 1 auto;min-height:0;height:100%;max-height:100%;overflow:hidden}')
  })
})
