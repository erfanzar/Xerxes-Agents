// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { createTranscriptWindow, keyedActivityGroups, replyEnds } from '../src/desktop/renderer/activityGroups.js'
import { Stream, TRANSCRIPT_TAIL_GROUPS, attachTranscriptExpandListeners } from '../src/desktop/renderer/App.js'
import { isBackdropTrackingActive, trackBackdropImage } from '../src/desktop/renderer/backdropLayers.js'
import { BlockBuilder, MAX_TOOL_DETAIL_CHARS, capToolDetail } from '../src/desktop/renderer/blocks.js'
import { createListPoll } from '../src/desktop/renderer/listPoll.js'
import { MARKDOWN_CACHE_LIMIT, clearMarkdownCache, markdownBlocks, markdownCacheSize } from '../src/desktop/renderer/markdown.js'
import { installPerfPauseListeners, isPerfPaused, pageIsInactive, syncPerfPaused } from '../src/desktop/renderer/pageVisibility.js'
import { LOG_CAP, Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { SWARM_BOARD_TAIL_LIMIT, SwarmBoardView } from '../src/desktop/renderer/SwarmBoard.js'
import { SwarmGraph } from '../src/desktop/renderer/SwarmGraph.js'
import { SWARM_MESSAGE_MEMORY_CAP, applySwarmStatusDelta, mergeSwarmMessages, parseSwarmEvent, type SwarmBoardMessage, type SwarmMemberSnapshot, type SwarmStatusSnapshot } from '../src/desktop/renderer/swarmState.js'
import { JUMP_LATEST_SHOW_THRESHOLD_PX, nextTranscriptFollowState, shouldShowJumpToLatest } from '../src/desktop/renderer/transcriptScroll.js'
import type { Block } from '../src/desktop/renderer/types.js'
import { XERXES_3D_RUNTIME_SCRIPT } from '../src/desktop/renderer/xerxes3dRuntime.js'
import { FakeDesktopBridge, expectMarkupContainsAll, withDesktopWindow } from './support/desktopHarness.js'

const RENDERER_DIR = join(import.meta.dir, '../src/desktop/renderer')
const noop = (): void => {}
const tick = async (n = 16): Promise<void> => { for (let i = 0; i < n; i += 1) await Promise.resolve() }
const readCss = (name: string): string => readFileSync(join(RENDERER_DIR, name), 'utf8')

const makeSnapshot = (overrides: Partial<Snapshot> = {}): Snapshot => ({
  ...new Store().getSnapshot(),
  connection: 'online', cwd: '/repo', model: 'claude-sonnet-4-6', currentAgentPreset: 'default',
  currentId: 'sess-perf', sessionOpenRevision: 1, currentTitle: 'Perf Audit', sessionKey: 'perf-key',
  branch: 'main', mcpStatus: {}, tab: 'activity', streamThinking: true, permissionMode: 'auto', snippets: {},
  ...overrides,
} as unknown as Snapshot)

const makeMember = (name: string, overrides: Partial<SwarmMemberSnapshot> = {}): SwarmMemberSnapshot => ({
  name, role: name === 'coordinator' ? 'coordinator' : 'worker', ...(name === 'coordinator' ? {} : { added_by: 'coordinator' }),
  model: 'claude-sonnet-4-6', model_display_name: 'Claude Sonnet 4.6', workspace: 'share',
  channels: ['main'], state: 'waiting', killed: false, last_read_seq: 1, ...overrides,
})

const makeMessages = (count: number): SwarmBoardMessage[] => Array.from({ length: count }, (_, idx) => ({
  seq: idx + 1, agent: idx === 0 ? 'coordinator' : `worker-${(idx % 5) + 1}`, channel: 'main',
  text: `Update #${idx + 1} completed cleanly.`, mentions: [], channel_mentions: [], broadcast: false,
  time: `2026-11-22T01:${String(idx % 60).padStart(2, '0')}:00.000Z`,
}))

function createListenerHub() {
  const map = new Map<string, Set<(...args: unknown[]) => void>>()
  return {
    map,
    addEventListener: (type: string, fn: (...args: unknown[]) => void) => {
      const set = map.get(type) ?? new Set()
      set.add(fn)
      map.set(type, set)
    },
    removeEventListener: (type: string, fn: (...args: unknown[]) => void) => { map.get(type)?.delete(fn) },
    fire: (type: string, ...args: unknown[]) => { for (const fn of map.get(type) ?? []) fn(...args) },
  }
}

describe('Renderer Performance — Store Coalescing, Bounds & Structural Sharing', () => {
  const g = globalThis as { window?: unknown; requestAnimationFrame?: unknown; cancelAnimationFrame?: unknown }
  const origWindow = g.window, origRaf = g.requestAnimationFrame, origCancelRaf = g.cancelAnimationFrame
  afterEach(() => { g.window = origWindow; g.requestAnimationFrame = origRaf; g.cancelAnimationFrame = origCancelRaf })

  test('rAF-coalesces rapid streaming text_part, think_part, btw_event, and member_activity deltas while flushing synchronously on turn_end', async () => {
    const rafQueue: Array<{ id: number; cb: FrameRequestCallback }> = []
    let nextRafId = 1
    g.requestAnimationFrame = (cb: FrameRequestCallback) => { const id = nextRafId++; rafQueue.push({ id, cb }); return id }
    g.cancelAnimationFrame = (id: number) => { const idx = rafQueue.findIndex(item => item.id === id); if (idx >= 0) rafQueue.splice(idx, 1) }

    const bridge = new FakeDesktopBridge(method => method === 'initialize'
      ? { ok: true, session_id: 's-perf', session_key: 'k-perf', cwd: '/repo', model: 'claude-sonnet-4-6' }
      : { ok: true, sessions: [] })
    const restoreWin = withDesktopWindow(bridge)
    const testStore = new Store()
    testStore.start(bridge)
    await tick()

    bridge.push('swarm_event', {
      session_id: 's-perf', kind: 'activated', head: 5,
      status: { active: true, session_id: 's-perf', title: '57-Member Run', head: 5, channels: [], members: [makeMember('coordinator'), ...Array.from({ length: 56 }, (_, i) => makeMember(`worker-${i + 1}`, { state: i === 0 ? 'working' : 'waiting' }))] },
    })
    bridge.push('turn_begin', { text: 'benchmark streaming' })
    expect(typeof testStore.getSnapshot().turnStartedAt).toBe('number')

    await Bun.sleep(60)
    const beforeCalls = bridge.calls.filter(c => c.method === 'swarm.status').length
    const originalWorker2 = testStore.getSnapshot().swarm!.members.find(m => m.name === 'worker-2')
    let notifyCount = 0
    const unsub = testStore.subscribe(() => { notifyCount += 1 })

    for (let i = 0; i < 60; i += 1) bridge.push('text_part', { text: 'a' })
    for (let i = 0; i < 10; i += 1) bridge.push('swarm_event', { session_id: 's-perf', kind: 'member_activity', head: 5, member_name: 'worker-1', activity: { phase: 'tool', summary: `Reading file ${i}`, active_tools: [], recent_tools: [] } })

    expect(notifyCount).toBe(0)
    expect(rafQueue.length).toBe(1)
    const midSnap = testStore.getSnapshot()
    expect(midSnap.blocks.some(b => b.kind === 'agent' && b.text === 'a'.repeat(60))).toBe(true)
    expect(midSnap.swarm!.members.find(m => m.name === 'worker-1')?.current_activity).toBe('Reading file 9')
    expect(midSnap.swarm!.members.find(m => m.name === 'worker-2')).toBe(originalWorker2)
    expect(bridge.calls.filter(c => c.method === 'swarm.status').length).toBe(beforeCalls)

    rafQueue.shift()!.cb(16)
    expect(notifyCount).toBe(1)
    bridge.push('text_part', { text: '!' })
    bridge.push('turn_end', {})
    expect(notifyCount).toBe(2)
    expect(testStore.getSnapshot().turnActive).toBe(false)
    expect(testStore.getSnapshot().turnStartedAt).toBeNull()
    expect(testStore.getSnapshot().blocks.some(b => b.kind === 'agent' && b.text === `${'a'.repeat(60)}!` && !b.streaming)).toBe(true)
    unsub()
    restoreWin()
  })

  test('caps Store log ring at LOG_CAP (300) and caps oversized tool input/output payloads cleanly', async () => {
    const bridge = new FakeDesktopBridge(method => method === 'initialize'
      ? { ok: true, session_id: 's-cap', session_key: 'k-cap', cwd: '/repo', model: 'm' }
      : { ok: true, sessions: [] })
    const restoreWin = withDesktopWindow(bridge)
    g.requestAnimationFrame = undefined
    const testStore = new Store()
    testStore.start(bridge)
    await tick()

    for (let i = 0; i < LOG_CAP + 120; i += 1) bridge.push('text_part', { text: 'x' })
    restoreWin()
    const snap = testStore.getSnapshot()
    expect(snap.log.length).toBe(LOG_CAP)
    expect(snap.log[snap.log.length - 1]!.type).toBe('text_part')

    const builder = new BlockBuilder()
    builder.push('tool_call', { id: 'big-1', name: 'ReadFile', arguments: JSON.stringify({ content: 'Y'.repeat(150_000) }) })
    builder.push('tool_result', { tool_call_id: 'big-1', name: 'ReadFile', result: 'Z'.repeat(200_000) })
    builder.finalize()
    const toolsBlock = builder.all()[0]!
    expect(toolsBlock.kind).toBe('tools')
    if (toolsBlock.kind === 'tools') {
      const item = toolsBlock.items[0]!
      expect(item.input!.length).toBeLessThan(MAX_TOOL_DETAIL_CHARS + 64)
      expect(item.input!).toContain('truncated,')
      expect(item.output!.length).toBeLessThan(MAX_TOOL_DETAIL_CHARS + 64)
      expect(item.output!).toContain('truncated, 195 KB total')
    }
    expect(capToolDetail('short')).toBe('short')
  })

  test('BlockBuilder preserves structural sharing (=== identity) for committed blocks and settled runs during streaming', () => {
    const builder = new BlockBuilder()
    builder.pushUser('first prompt')
    builder.push('think_part', { think: 'initial reasoning' })
    builder.push('tool_call', { id: 't1', name: 'ReadFile', arguments: '{"path":"a.ts"}' })
    builder.push('tool_result', { tool_call_id: 't1', name: 'ReadFile', result: 'ok' })
    builder.push('text_part', { text: 'Hello' })
    const snap1 = builder.snapshot(true)
    expect(snap1.map(b => b.kind)).toEqual(['user', 'thinking', 'tools', 'agent'])
    expect(builder.snapshot(true)).toBe(snap1)
    builder.push('text_part', { text: ' world' })
    const snap2 = builder.snapshot(true)
    expect(snap2).not.toBe(snap1)
    expect(snap2[0]).toBe(snap1[0])
    expect(snap2[1]).toBe(snap1[1])
    expect(snap2[2]).toBe(snap1[2])
    expect(snap2[3]).not.toBe(snap1[3])
  })

  test('swarmState lightweight delta parser and bounded message cap', () => {
    const parsed = parseSwarmEvent({ session_id: 's1', kind: 'member_activity', head: 12, member_name: 'worker-4', member_state: 'working', activity: { phase: 'tool', summary: 'Running tests', active_tools: [], recent_tools: [] } })
    expect(parsed?.status).toBeUndefined()
    expect(parsed?.member_name).toBe('worker-4')
    expect(parsed?.current_activity).toBe('Running tests')

    const status: SwarmStatusSnapshot = { active: true, session_id: 's1', title: 'Test', board: 'local', open_board: '', head: 10, overview: null, channels: [], members: [makeMember('coordinator'), makeMember('worker-4'), makeMember('worker-5')] }
    const next = applySwarmStatusDelta(status, parsed!)
    expect(next.head).toBe(12)
    expect(next.members[0]).toBe(status.members[0])
    expect(next.members[2]).toBe(status.members[2])
    expect(next.members[1]?.state).toBe('working')
    expect(next.members[1]?.current_activity).toBe('Running tests')

    const merged = mergeSwarmMessages([], makeMessages(SWARM_MESSAGE_MEMORY_CAP + 40))
    expect(merged.length).toBe(SWARM_MESSAGE_MEMORY_CAP)
    expect(merged[0]!.seq).toBe(41)
    expect(merged[merged.length - 1]!.seq).toBe(SWARM_MESSAGE_MEMORY_CAP + 40)
  })
})

describe('Renderer Performance — Windowed DOM, LRU Markdown Cache & Idle SMIL Suppression', () => {
  test('Stream tail-windows long transcripts with Show earlier messages (N) and zero #RRGGBB hex literals', () => {
    const blocks: Block[] = Array.from({ length: TRANSCRIPT_TAIL_GROUPS + 20 }, (_, i) => ({ kind: 'user', id: i + 1, text: `Prompt number ${i + 1}` }))
    const html = renderToStaticMarkup(createElement(Stream, { snap: makeSnapshot({ blocks }) }))
    expectMarkupContainsAll(html, ['Show earlier messages (20)', `Prompt number ${TRANSCRIPT_TAIL_GROUPS + 20}`])
    expect(html).not.toContain('Prompt number 1<')
    expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
  })

  test('attachTranscriptExpandListeners expands tail-windowed Stream on native macOS xerxes:find, Cmd/Ctrl+F, and top scroll', () => {
    const elHub = createListenerHub(), winHub = createListenerHub()
    const fakeEl = { scrollTop: 500, addEventListener: elHub.addEventListener, removeEventListener: elHub.removeEventListener }
    let expandMoreCount = 0, expandAllCount = 0
    const detach = attachTranscriptExpandListeners(fakeEl as unknown as HTMLElement, winHub as unknown as Window, () => { expandMoreCount += 1 }, () => { expandAllCount += 1 })

    elHub.fire('scroll', new Event('scroll'))
    expect(expandMoreCount).toBe(0)
    fakeEl.scrollTop = 80
    elHub.fire('scroll', new Event('scroll'))
    expect(expandMoreCount).toBe(1)
    winHub.fire('xerxes:find', new CustomEvent('xerxes:find'))
    expect(expandAllCount).toBe(1)
    winHub.fire('keydown', { metaKey: true, ctrlKey: false, key: 'f' })
    expect(expandAllCount).toBe(2)
    winHub.fire('keydown', { metaKey: false, ctrlKey: false, key: 'f' })
    expect(expandAllCount).toBe(2)

    detach()
    expect(elHub.map.get('scroll')?.size ?? 0).toBe(0)
    expect(winHub.map.get('keydown')?.size ?? 0).toBe(0)
    expect(winHub.map.get('xerxes:find')?.size ?? 0).toBe(0)

    const appSrc = readCss('App.tsx'), boardSrc = readCss('SwarmBoard.tsx')
    expectMarkupContainsAll(appSrc, ['attachTranscriptExpandListeners(', "addEventListener('xerxes:find'"])
    expect(boardSrc).toContain("addEventListener('xerxes:find'")
  })

  test('SwarmBoardView tail-windows 203-post feeds with Show earlier posts (N) and renders latest 50 posts', () => {
    const messages = makeMessages(203)
    const status: SwarmStatusSnapshot = { active: false, session_id: 's-eyvan', title: 'Eyvan Study', board: 'local', open_board: '', head: 203, overview: null, channels: [{ name: 'main', topic: 'Board', created_by: 'coordinator', archived: false, subscriber_count: 57 }], members: [makeMember('coordinator')] }
    const html = renderToStaticMarkup(createElement(SwarmBoardView, {
      status, channels: status.channels, members: status.members, counts: { total: 1, working: 0, waiting: 1, stopped: 0, killed: 0, livingWorkers: 0 },
      messages, visibleMessages: messages, memoizeRows: true, models: [], online: true, loading: false, busyAction: '', error: '', activeTab: 'board',
      selectedChannel: '*', highlightedSeq: null, feedbackOpen: false, feedbackDraft: '', postDraft: '', switchingMember: '', modelDrafts: {},
      onRefresh: noop, onStopAll: noop, onToggleFeedback: noop, onChangeFeedbackDraft: noop, onSubmitFeedback: noop, onCloseFeedback: noop,
      onSelectChannel: noop, onInsertMention: noop, onInsertSeqRef: noop, onJumpToSeq: noop, onKillMember: noop, onToggleModelSwitch: noop,
      onChangeModelDraft: noop, onSubmitModelSwitch: noop, onCancelModelSwitch: noop, onChangePostDraft: noop, onSubmitPost: noop,
    }))
    expectMarkupContainsAll(html, [`Show earlier posts (${203 - SWARM_BOARD_TAIL_LIMIT})`, 'id="swarm-msg-203"', `id="swarm-msg-${203 - SWARM_BOARD_TAIL_LIMIT + 1}"`])
    expect(html).not.toContain('id="swarm-msg-1"')
    expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
  })

  test('markdownBlocks caches finalized parse trees and enforces MARKDOWN_CACHE_LIMIT (256) LRU bound', () => {
    clearMarkdownCache()
    const first = markdownBlocks('Hello **world** with `code.ts`')
    expect(markdownBlocks('Hello **world** with `code.ts`')).toBe(first)
    expect(markdownCacheSize()).toBe(1)
    for (let i = 0; i < MARKDOWN_CACHE_LIMIT + 60; i += 1) markdownBlocks(`Paragraph entry #${i} with **bold** text.`)
    expect(markdownCacheSize()).toBe(MARKDOWN_CACHE_LIMIT)
    clearMarkdownCache()
  })

  test('SwarmGraph skips idle <animateMotion> SMIL loops when no workers are active and not replaying', () => {
    const messages: SwarmBoardMessage[] = [{ seq: 1, agent: 'worker-1', channel: 'main', text: '@coordinator Completed analysis.', mentions: ['coordinator'], channel_mentions: [], broadcast: false, time: '2026-11-22 01:00:00' }]
    const settled: SwarmStatusSnapshot = { active: false, session_id: 's-idle', title: 'Settled Run', board: 'local', open_board: '', head: 1, overview: null, channels: [], members: [makeMember('coordinator'), makeMember('worker-1')] }
    expect(renderToStaticMarkup(createElement(SwarmGraph, { status: settled, messages, initialMode: 'battlefield' }))).not.toContain('<animateMotion')
    expect(renderToStaticMarkup(createElement(SwarmGraph, { status: { ...settled, active: true, members: [makeMember('coordinator'), makeMember('worker-1', { state: 'working' })] }, messages, initialMode: 'battlefield' }))).not.toContain('<animateMotion')
  })
})

describe('Renderer Performance — Visibility Pausing, Pollers, Backdrop & Widget Cleanup', () => {
  test('installPerfPauseListeners toggles data-perf-paused="true" and pauses/unpauses SVG SMIL timelines on blur/focus/visibility/occlusion', () => {
    const attrs = new Map<string, string>(), docHub = createListenerHub(), winHub = createListenerHub()
    let hidden = false, focused = true, pausedCount = 0, unpausedCount = 0
    const fakeDoc = {
      get visibilityState() { return hidden ? 'hidden' : 'visible' }, get hidden() { return hidden }, hasFocus: () => focused,
      documentElement: { getAttribute: (n: string) => attrs.get(n) ?? null, setAttribute: (n: string, v: string) => { attrs.set(n, v) }, removeAttribute: (n: string) => { attrs.delete(n) }, hasAttribute: (n: string) => attrs.has(n) },
      querySelectorAll: (sel: string) => (sel === 'svg' ? [{ pauseAnimations: () => { pausedCount += 1 }, unpauseAnimations: () => { unpausedCount += 1 } }] : []),
      addEventListener: docHub.addEventListener, removeEventListener: docHub.removeEventListener,
    } as unknown as Document

    const teardown = installPerfPauseListeners(winHub as unknown as Window, fakeDoc)
    try {
      expect(isPerfPaused(fakeDoc)).toBe(false)
      expect(attrs.has('data-perf-paused')).toBe(false)
      expect(unpausedCount).toBe(1)
      focused = false; winHub.fire('blur')
      expect(attrs.get('data-perf-paused')).toBe('true')
      expect(pageIsInactive(fakeDoc)).toBe(true)
      expect(pausedCount).toBe(1)
      focused = true; winHub.fire('focus')
      expect(attrs.has('data-perf-paused')).toBe(false)
      expect(unpausedCount).toBe(2)
      ;(fakeDoc as unknown as { activeElement: { tagName: string } | null }).activeElement = { tagName: 'IFRAME' }
      winHub.fire('blur')
      expect(attrs.has('data-perf-paused')).toBe(false)
      expect(attrs.has('data-window-unfocused')).toBe(false)
      ;(fakeDoc as unknown as { activeElement: { tagName: string } | null }).activeElement = null
      hidden = true; docHub.fire('visibilitychange')
      expect(attrs.get('data-perf-paused')).toBe('true')
      expect(pausedCount).toBe(2)
      hidden = false; attrs.set('data-occluded', '')
      expect(syncPerfPaused(fakeDoc)).toBe(true)
      expect(attrs.get('data-perf-paused')).toBe('true')
    } finally { teardown() }
  })

  test('VS Code host stays unpaused when unfocused alongside the editor, pausing only when hidden and resuming immediately on reveal', () => {
    const attrs = new Map<string, string>([['data-host', 'vscode']]), docHub = createListenerHub(), winHub = createListenerHub()
    let hidden = false
    const fakeDoc = {
      get visibilityState() { return hidden ? 'hidden' : 'visible' }, get hidden() { return hidden }, hasFocus: () => false,
      documentElement: { dataset: { host: 'vscode' }, getAttribute: (n: string) => attrs.get(n) ?? null, setAttribute: (n: string, v: string) => { attrs.set(n, v) }, removeAttribute: (n: string) => { attrs.delete(n) }, hasAttribute: (n: string) => attrs.has(n) },
      querySelectorAll: () => [], addEventListener: docHub.addEventListener, removeEventListener: docHub.removeEventListener,
    } as unknown as Document

    const teardown = installPerfPauseListeners(winHub as unknown as Window, fakeDoc)
    try {
      expect(isPerfPaused(fakeDoc)).toBe(false)
      expect(pageIsInactive(fakeDoc)).toBe(false)
      expect(attrs.has('data-perf-paused')).toBe(false)
      expect(attrs.has('data-window-unfocused')).toBe(false)
      expect(winHub.map.has('blur')).toBe(false)
      hidden = true; docHub.fire('visibilitychange')
      expect(isPerfPaused(fakeDoc)).toBe(true)
      expect(attrs.get('data-perf-paused')).toBe('true')
      hidden = false; docHub.fire('visibilitychange')
      expect(isPerfPaused(fakeDoc)).toBe(false)
      expect(attrs.has('data-perf-paused')).toBe(false)
    } finally { teardown() }
  })

  test('listPoll skips polls while hidden/unfocused and catches up cleanly on resume()', async () => {
    let paused = true, calls = 0
    const applied: string[] = []
    const poll = createListPoll<string>(async key => { calls += 1; return `loaded:${key}` }, v => applied.push(v), noop, { pauseWhenInactive: true, isPaused: () => paused })
    expect(poll.request('sess-1')).toBe(false)
    expect(calls).toBe(0)
    paused = false
    expect(poll.resume()).toBe(true)
    await tick(4)
    expect(calls).toBe(1)
    expect(applied).toEqual(['loaded:sess-1'])
    paused = true
    expect(poll.request('sess-2', true)).toBe(true)
    await tick(4)
    expect(calls).toBe(2)
    expect(applied).toEqual(['loaded:sess-1', 'loaded:sess-2'])
  })

  test('backdropLayers tears down observers when no backdrop is active and CSS pauses animations & contains offscreen rows', () => {
    trackBackdropImage(undefined)
    expect(isBackdropTrackingActive()).toBe(false)
    expectMarkupContainsAll(readCss('app.css'), ['[data-perf-paused="true"]', 'animation-play-state: paused !important'])
    expectMarkupContainsAll(readCss('atelier.css'), [":root[data-perf-paused='true']", 'content-visibility:auto', ':root:not([data-backdrop]) .atelier :is(.top,.side,.desktop-rail.studio-sheet){-webkit-backdrop-filter:none;backdrop-filter:none}'])
    expect(readCss('layout.css')).toContain('content-visibility:auto')
  })

  test('WidgetFrame revokes blob URLs on unmount/source toggle and Xerxes3D pauses rAF on xerxes-widget-pause', () => {
    expectMarkupContainsAll(readCss('WidgetFrame.tsx'), ['URL.createObjectURL', 'URL.revokeObjectURL', 'if (showSource)', "type: 'xerxes-widget-pause'", 'subscribeDocumentTheme'])
    const hub = createListenerHub(), rafCallbacks: Array<() => void> = []
    let canceled = 0
    const mockWin: Record<string, unknown> = { devicePixelRatio: 1, addEventListener: hub.addEventListener, removeEventListener: noop, requestAnimationFrame: (cb: () => void) => { rafCallbacks.push(cb); return rafCallbacks.length }, cancelAnimationFrame: () => { canceled += 1 } }
    const mockCtx = { save: noop, restore: noop, setTransform: noop, clearRect: noop, fillRect: noop, beginPath: noop, moveTo: noop, lineTo: noop, closePath: noop, fill: noop, stroke: noop, arc: noop, fillText: noop, measureText: () => ({ width: 10 }), createLinearGradient: () => ({ addColorStop: noop }), rect: noop }
    const mockCanvas = { width: 200, height: 200, clientWidth: 200, clientHeight: 200, style: {}, getContext: () => mockCtx, addEventListener: noop, removeEventListener: noop }
    new Function('window', 'document', XERXES_3D_RUNTIME_SCRIPT)(mockWin, { hidden: false, documentElement: { getAttribute: () => 'dark' }, addEventListener: noop, removeEventListener: noop })
    const scene = (mockWin.Xerxes3D as { createScene: (c: unknown, o?: unknown) => { animate: (cb: () => void) => void; dispose: () => void } }).createScene(mockCanvas, { interactive: false })
    scene.animate(noop)
    expect(rafCallbacks.length).toBe(1)
    hub.fire('message', { data: { type: 'xerxes-widget-pause', paused: true } })
    expect(canceled).toBe(1)
    hub.fire('message', { data: { type: 'xerxes-widget-pause', paused: false } })
    expect(rafCallbacks.length).toBe(2)
    scene.dispose()
    expect(canceled).toBe(2)
  })

  test('nextTranscriptFollowState unpins immediately on subtle upward scroll and variable-height stream/swarm rows omit content-visibility:auto', () => {
    const nudgedUp = nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 1000, scrollTop: 988, clientHeight: 600, scrollHeight: 1600, lastFollowTop: 1000 })
    expect(nudgedUp.following).toBe(false)
    expect(nudgedUp.nextLastFollowTop).toBeNull()
    expect(nextTranscriptFollowState({ wasFollowing: false, prevScrollTop: 982, scrollTop: 982, clientHeight: 600, scrollHeight: 1600, lastFollowTop: null }).following).toBe(false)
    expect(nextTranscriptFollowState({ wasFollowing: false, prevScrollTop: 960, scrollTop: 990, clientHeight: 600, scrollHeight: 1600, lastFollowTop: null }).following).toBe(true)
    expect(nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 950, scrollTop: 1000, clientHeight: 600, scrollHeight: 1700, lastFollowTop: 1000 }).following).toBe(true)
    expect(nextTranscriptFollowState({ wasFollowing: false, prevScrollTop: 0, scrollTop: 0, clientHeight: 600, scrollHeight: 500, lastFollowTop: null }).following).toBe(true)
    expect(nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 1035, scrollTop: 1020, clientHeight: 600, scrollHeight: 1600, lastFollowTop: 1035 }).following).toBe(true)
    expect(nextTranscriptFollowState({ wasFollowing: true, prevScrollTop: 1020, scrollTop: 1000, clientHeight: 600, scrollHeight: 1600, lastFollowTop: 1000 }).following).toBe(true)

    expect(shouldShowJumpToLatest({ following: false, scrollTop: 1000, clientHeight: 600, scrollHeight: 1600 })).toBe(false)
    expect(shouldShowJumpToLatest({ following: false, scrollTop: 1000 - JUMP_LATEST_SHOW_THRESHOLD_PX, clientHeight: 600, scrollHeight: 1600 })).toBe(false)
    expect(shouldShowJumpToLatest({ following: false, scrollTop: 1000 - JUMP_LATEST_SHOW_THRESHOLD_PX - 1, clientHeight: 600, scrollHeight: 1600 })).toBe(true)
    expect(shouldShowJumpToLatest({ following: true, scrollTop: 100, clientHeight: 600, scrollHeight: 1600 })).toBe(false)

    expectMarkupContainsAll(readCss('app.css'), ['.jump-latest-dock', 'height: 0'])
    const atelierCss = readCss('atelier.css')
    expect(atelierCss).not.toMatch(/\.stream__group[^{]*\{[^}]*content-visibility:\s*auto/)
    expect(atelierCss).not.toMatch(/\.swarm-msg[^{]*\{[^}]*content-visibility:\s*auto/)
  })
})

test('streaming reuses settled replies and groups and invalidates on paging, edits and turn changes', () => {
  const select = createTranscriptWindow()
  const history: Block[] = [
    { id: 1, kind: 'user', text: 'first' }, { id: 2, kind: 'agent', text: 'first answer', streaming: false },
    { id: 3, kind: 'user', text: 'second' }, { id: 4, kind: 'agent', text: 'working', streaming: false },
    { id: 5, kind: 'user', text: 'summary', contextSummary: true },
  ]
  const live: Block = { id: 6, kind: 'agent', text: 'more', streaming: true }
  const first = select([...history, live], true, 6)
  const second = select([...history, { ...live, text: 'more text' }], true, 6)
  expect(second.ends).toBe(first.ends)
  expect(second.shownGroups[1]).toBe(first.shownGroups[1])
  expect(second.shownGroups[3]).toBe(first.shownGroups[3])
  expect(second.shownGroups.at(-1)).not.toBe(first.shownGroups.at(-1))
  const edited: Block[] = [history[0]!, { id: 2, kind: 'agent', text: 'edited', streaming: false }, ...history.slice(2)]
  expect(select(edited, true, 4).ends.get(2)?.text).toBe('edited')
  const complete = [...edited, { ...live, streaming: false }]
  for (const blocks of [history.slice(1, 2), history, complete, complete.slice(2), []]) {
    for (const active of [true, false]) {
      for (const limit of [1, 3, 10]) {
        const view = select(blocks, active, limit)
        const all = keyedActivityGroups(blocks)
        expect(view.ends).toEqual(replyEnds(blocks, active))
        expect(view.shownGroups).toEqual(all.slice(-limit))
        expect(view.hiddenGroupCount).toBe(Math.max(0, all.length - limit))
      }
    }
  }
})
