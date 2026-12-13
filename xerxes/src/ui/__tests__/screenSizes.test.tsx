// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { homedir } from 'node:os'
import { act } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import type { AppLayoutProps } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { applySwarmBoard, applySwarmStatus, resetSwarmStore } from '../app/swarmStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { fitHints, fitSegments, isAcceptKey } from '../lib/keyHints.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { composerModeDisplay, planComposerStatusBar, planWorkspaceFooter, TopIdentityBar } from '../opentui/appChrome.js'
import { AppLayout, createTranscriptScrollAcceleration, openTuiScrollAdapter, StreamingAssistant, summarizeLiveDockDetail } from '../opentui/appLayout.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, makeLayoutFixtures, pressKey, settle, withScreen } from './support/overlayRenderHarness.js'

const previous = $uiState.get()
const props = (cols: number) => makeLayoutFixtures(cols).props
const withRows = (p: AppLayoutProps, extra: Record<string, unknown> = {}) => {
  const rows = makeLayoutFixtures(p.composer.cols).sessionRows()
  return { ...p, composer: { ...p.composer, empty: false }, ...extra, transcript: { ...p.transcript, virtualRows: rows, virtualHistory: { ...p.transcript.virtualHistory, end: rows.length, totalHeight: 8 } } } as unknown as AppLayoutProps
}
const setState = (over: Record<string, unknown> = {}) => {
  resetOverlayState()
  $uiTheme.set(DEFAULT_THEME)
  $uiState.set({ ...previous, busy: false, notice: null, info: { cwd: '/repo', mode: 'code', model: 'claude-sonnet-4.6', version: '0.8.70' } as never, sessionTitle: 'scheduler drops tasks', sid: 'sess-4a91', usage: { context_max: 200000, context_used: 18200 } as never, sessionTabs: [], ...over })
}
const renderLayout = (label: string, p: AppLayoutProps, width: number, height: number) =>
  withScreen(<AppLayout {...p} />, async ({ screen }) => {
    const frame = screen.captureCharFrame()
    if (process.env.XERXES_SCREEN_DUMP) console.log(`\n── ${label} ${width}x${height} ──\n${frame}`)
    return frame
  }, { width, height })
const swarmMember = (name: string, role: 'coordinator' | 'worker', state: 'waiting' | 'working', head: number, extra: Record<string, unknown> = {}) =>
  ({ name, role, model: 'sonnet', workspace: 'inherit', channels: ['*'], state, killed: false, last_read_seq: head, ...extra })

afterEach(() => { $uiState.set(previous); resetOverlayState(); resetSwarmStore(); resetTurnState() })

describe('assembled screen at real terminal sizes', () => {
  it.each([[40, 18], [80, 24], [120, 36], [220, 60]])('draws no empty bordered box and renders quiet top identity bar at %ix%i', async (width, height) => {
    setState()
    const frame = await renderLayout('session', withRows(props(width)), width, height)
    expectFrame(frame, [], ['┌', '└──'])
    expectFrame(frame.split('\n')[0] ?? '', ['✦ Xerxes', 'xerxes'], ['claude-sonnet-4.6'])
  })

  it.each([[40, 18], [80, 24], [120, 36], [220, 60]])('renders text-only flush top-left welcome and edge-to-edge composer at %ix%i', async (width, height) => {
    setState()
    const frame = await renderLayout('home', props(width), width, height)
    const lines = frame.split('\n')
    expect(lines[0] ?? '').toContain('✦ Xerxes')
    expectFrame(frame, ['Many agents, one terminal.', 'claude-sonnet-4.6'], ['╭─', 'START WITH', 'What are we working on?'])
    expect(lines.filter(l => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(l)).length).toBe(0)
    const headerLine = lines.find(l => /Xerxes v\d+\.\d+/.test(l))
    expect(headerLine).toBeDefined()
    expect(headerLine!.indexOf('Xerxes v')).toBeLessThan(6)
    expect(lines.filter(l => l === '─'.repeat(width)).length).toBeGreaterThanOrEqual(2)
  })

  it('leaves transcript rows on a busy 40x18 screen with a queue', async () => {
    setState({ busy: true })
    const p = props(40)
    const frame = await renderLayout('busy', withRows(p, { progress: { showProgressArea: true }, composer: { ...p.composer, empty: false, input: 'also check retries', queuedDisplay: ['run the tests', 'update changelog'] } }), 40, 18)
    expectFrame(frame, ['2 queued'], ['send now'])
    const lines = frame.split('\n'), rule = lines.findIndex(l => l.trim().startsWith('────'))
    expect(lines.slice(0, Math.max(0, rule)).join('\n')).toMatch(/Three suspects|● Read|● Edit|the scheduler drops tasks/)
  })

  it.each([[40, 18], [80, 24], [120, 36]])('never starts or ends a wrapped identity line with a separator at %ix%i', async (width, height) => {
    setState()
    for (const line of (await renderLayout('identity', props(width), width, height)).split('\n')) {
      expect(line.trimStart().startsWith('· ')).toBe(false)
      expect(line.trimEnd().endsWith(' ·')).toBe(false)
    }
  })

  it('puts a notice above the input, not under the key hints', async () => {
    setState({ notice: { level: 'error', text: 'Provider profile removed-provider cannot serve gpt-4o.' } })
    const lines = (await renderLayout('notice', props(80), 80, 24)).split('\n')
    const notice = lines.findIndex(l => l.includes('removed-provider')), input = lines.findIndex(l => l.includes('Ask anything, or / for commands'))
    expect(notice).toBeGreaterThanOrEqual(0)
    expect(input).toBeGreaterThan(notice)
  })

  it('keeps transcript, live working line, and composer clean on narrow tall panes (44x32)', async () => {
    setState({ busy: true, sessionTitle: 'scheduler drops tasks' })
    const frame = await renderLayout('narrow-tall', withRows(props(44)), 44, 32)
    expectFrame(frame, ['the scheduler drops tasks', 'esc to cancel'])
    expect(BRAILLE_SPINNER_FRAMES.some(g => frame.includes(g))).toBe(true)
  })

  it('keeps Esc visible on a narrow busy footer with queued follow-ups', async () => {
    setState({ busy: true })
    const p = props(40)
    expectFrame(await renderLayout('busy-footer', withRows(p, { composer: { ...p.composer, empty: false, queuedDisplay: ['run tests'] } }), 40, 24), ['esc to cancel'])
  })

  it('renders live Swarm and subagent rows inside the composer dock with overflow count', async () => {
    setState({ busy: true, sid: 'sess-4a91' })
    applySwarmStatus({
      active: true, session_id: 'sess-4a91', title: 'TUI Polish', board: 'local', open_board: '', head: 24,
      overview: { markdown: '', summary: 'Auditing layout & gateway', author: 'narrator', updated_at: '' }, channels: [],
      members: [swarmMember('coordinator', 'coordinator', 'waiting', 24), swarmMember('daemon-fix', 'worker', 'working', 24, { channels: ['main'] })]
    }, 'sess-4a91')
    patchTurnState({
      subagents: Array.from({ length: 6 }, (_, i) => ({
        id: `a${i}`, index: i, name: `worker-${i + 1}`, title: `Worker ${i + 1}`, agentType: 'researcher', goal: `Task ${i + 1}`,
        status: 'running', depth: 0, parentId: null, taskCount: 1, thinking: [], tools: [], toolCount: 1, startedAt: Date.now() - 9000,
        notes: [i === 0 ? '✓ exec_command - {"command":["sleep","5"],"cwd":".","exitCode":0,"stdout":"","stderr":"","timedOut":false,"truncated":false}' : `Inspecting slice ${i + 1}`]
      }))
    })
    const frame = await renderLayout('live-dock', withRows(props(120)), 120, 36)
    expectFrame(frame, ['● Swarm(TUI Polish)', '24 posts · alt+s board', '● Agent(worker: daemon-fix)', '● Agent(researcher: Worker 1)', '✓ exec_command sleep 5', '↓ 3 more', '7 subagent(s)', 'esc to cancel'], ['"exitCode":0', 'AGENTS ·', 'Ctrl+F6 hide'])
    expect(frame.split('\n').filter(l => l === '─'.repeat(120)).length).toBeGreaterThanOrEqual(2)
  })

  it('shows latest Swarm board post preview, working swarm workers, and bottom-right subagent count', async () => {
    setState({ busy: true, sid: 'sess-swarm-live' })
    applySwarmStatus({
      active: true, session_id: 'sess-swarm-live', title: '1:1 agy TUI replica', board: 'local', open_board: '', head: 141, channels: [],
      members: [
        swarmMember('coordinator', 'coordinator', 'waiting', 141, { model: 'opus' }),
        swarmMember('monitor', 'worker', 'working', 141, { model: 'opus', current_activity: 'Generating' }),
        swarmMember('verifier', 'worker', 'working', 141, { model: 'opus' }),
        swarmMember('layout-chrome', 'worker', 'working', 141, { model: 'opus' })
      ]
    }, 'sess-swarm-live')
    applySwarmBoard('sess-swarm-live', { head: 141, messages: [{ seq: 141, agent: 'coordinator', channel: 'general', text: '# Update\n## Scope\n@layout-chrome **Quick** crisp tweak in `ComposerLiveDock`', mentions: ['layout-chrome'], channel_mentions: [], broadcast: false, time: '2026-12-06 15:10:26' }] })
    expectFrame(await renderLayout('live-swarm-dock', withRows(props(180)), 180, 36), [
      '● Swarm(1:1 agy TUI replica)', 'coordinator: Update Scope @layout-chrome Quick crisp tweak in ComposerLiveDock',
      '141 posts · alt+s board', '● Agent(worker: monitor)  Generating', '● Agent(worker: verifier)  Working', '● Agent(worker: layout-chrome)  Working', '3 subagent(s)'
    ], ['## Scope', '`ComposerLiveDock`', '**Quick**'])
  })

  it('toggles Immortals Swarm Board with Alt+S and dismisses finished Swarm dock row with Alt+X', async () => {
    setState({ busy: false, sid: 'sess-4a91' })
    const setHead = (head: number) => applySwarmStatus({ active: true, session_id: 'sess-4a91', title: 'Finished Swarm', board: 'local', open_board: '', head, channels: [], members: [swarmMember('coordinator', 'coordinator', 'waiting', head)] }, 'sess-4a91')
    setHead(20)
    patchTurnState({ subagents: [{ id: 'done-1', index: 0, name: 'finished-worker', title: 'Finished Worker', agentType: 'coder', goal: 'Done task', status: 'completed', depth: 0, parentId: null, taskCount: 1, notes: ['completed'], thinking: [], tools: [], toolCount: 1, startedAt: Date.now() - 5000 }] })
    await withScreen(<AppLayout {...withRows(props(120))} />, async ({ screen }) => {
      expectFrame(screen, ['● Swarm(Finished Swarm)  Done · 20 posts · alt+s board · alt+x dismiss'], ['Finished Worker', 'subagent(s)'])
      await pressKey(screen, 's', { meta: true })
      expect(getOverlayState().swarm).toBe(true)
      await pressKey(screen, 's', { meta: true })
      expect(getOverlayState().swarm).toBe(false)
      await pressKey(screen, 'x', { meta: true })
      expectFrame(screen, [], ['Swarm(Finished Swarm)'])
      act(() => setHead(21))
      await settle(screen)
      expectFrame(screen, ['21 posts · alt+s board · alt+x dismiss'])
    }, { width: 120, height: 30 })
  })

  it('shortens $HOME paths to ~/ in TopIdentityBar', async () => {
    const home = homedir()
    await withScreen(<TopIdentityBar cwdLabel={`${home}/Documents/Projects/Xerxes-Agents`} t={DEFAULT_THEME} />, async ({ screen }) => {
      expectFrame(screen, ['✦ Xerxes ~/Documents/Projects/Xerxes-Agents'], [home])
    }, { width: 100, height: 4 })
  })

  it('mounts compact inline drawers below the bottom composer hairline and caps their height', async () => {
    setState(); patchOverlayState({ skillsHub: true })
    const frame = await renderLayout('inline-drawer', withRows(props(120)), 120, 32)
    const lines = frame.split('\n'), transcriptRow = lines.findIndex(l => l.includes('the scheduler drops tasks'))
    const ruleRows = lines.map((l, i) => (l === '─'.repeat(120) ? i : -1)).filter(i => i >= 0)
    const composerRules = ruleRows.filter(i => i > transcriptRow)
    const drawerRow = lines.findIndex(l => l.includes('Native skills')), statusRow = lines.findIndex(l => l.includes('claude-sonnet-4.6'))
    expectFrame(frame, [], ['╭', '╰'])
    expect(ruleRows[0]).toBe(1)
    expect(composerRules.length).toBeGreaterThanOrEqual(3)
    expect(transcriptRow).toBeGreaterThan(1)
    expect(composerRules[0]!).toBeGreaterThan(transcriptRow)
    expect(drawerRow).toBeGreaterThan(composerRules[1]!)
    expect(composerRules[2]!).toBeGreaterThan(drawerRow)
    expect(statusRow).toBe(composerRules[2]! + 1)
    expect(statusRow - composerRules[1]!).toBeLessThanOrEqual(16)
  })

  it('never renders a floating mid-screen scrollbar on wide home screens (180x45)', async () => {
    setState(); patchOverlayState({ skillsHub: true })
    const frame = await renderLayout('wide-home-no-scrollbar', props(180), 180, 45)
    const lines = frame.split('\n'), ruleRow = lines.findIndex((l, i) => i > 2 && l === '─'.repeat(180))
    expect(lines[1]).toBe('─'.repeat(180))
    expect(ruleRow).toBeGreaterThan(10)
    for (const row of lines.slice(2, ruleRow)) expect(row.slice(120)).not.toMatch(/[█▓▒░┃│]/)
    expect(frame).toContain('Native skills')
  })

  it('mounts PagerOverlay as a full-screen 100% borderless Slot 2 canvas', async () => {
    setState(); patchOverlayState({ pager: { title: 'Keyboard Help', lines: ['Use /model to switch models', 'Use /resume to open conversations'], offset: 0 } })
    const frame = await renderLayout('fullscreen-pager', withRows(props(120)), 120, 32)
    expect(frame.split('\n')[0] ?? '').toContain('✦ Xerxes')
    expectFrame(frame, ['Keyboard Help', 'Use /model to switch models', 'Keyboard:'], ['╭', '╰', 'the scheduler drops tasks'])
  })

  it('adds 1-row vertical breathing room around TopIdentityBar, LiveProgressPill, Goal strip, and bottom status bar at 120x36', async () => {
    setState({ busy: true, info: { cwd: '/workspace/xerxes', goal: 'Scan every harness primitive and verify resilience', mode: 'code', model: 'claude-sonnet-4.6', permission_mode: 'accept-all', version: '0.9.4' } as never })
    patchTurnState({ providerWaiting: true })
    const lines = (await renderLayout('breathing-room', withRows(props(120)), 120, 36)).split('\n')
    const topBarRow = lines.findIndex(l => l.includes('✦ Xerxes')), firstTranscriptRow = lines.findIndex(l => l.includes('the scheduler drops tasks'))
    const liveRow = lines.findIndex(l => /Generating|Thinking|Working|Waiting/.test(l)), goalRow = lines.findIndex(l => l.includes('F10 · View plan'))
    const ruleRows = lines.map((l, i) => (l === '─'.repeat(120) ? i : -1)).filter(i => i >= 0)
    const composerRules = ruleRows.filter(i => i > firstTranscriptRow), statusRow = lines.findIndex(l => l.includes('esc to cancel'))
    expect([topBarRow, ruleRows[0], lines[2]?.trim()]).toEqual([0, 1, ''])
    expect(firstTranscriptRow).toBeGreaterThanOrEqual(3)
    expect(liveRow).toBeGreaterThan(firstTranscriptRow)
    expect([lines[liveRow + 1]?.trim(), goalRow]).toEqual(['', liveRow + 2])
    expectFrame(lines[goalRow] ?? '', ['● Goal', 'Scan every harness primitive'])
    expect(BRAILLE_SPINNER_FRAMES.some(g => (lines[goalRow] ?? '').includes(g))).toBe(false)
    expect(composerRules.length).toBeGreaterThanOrEqual(2)
    expect([lines[composerRules[0]! - 1]?.trim(), composerRules[0]!, statusRow]).toEqual(['', goalRow + 2, composerRules[1]! + 1])
    for (const row of lines.slice(2, composerRules[0]!)) expect(row.slice(-2)).not.toMatch(/[█▓▒░]/)
  })

  it('gives the review alert banner clean breathing room above the transcript', async () => {
    setState({ pendingProposals: 10, pendingLessons: 4 })
    const lines = (await renderLayout('review-alert-spacing', withRows(props(120)), 120, 32)).split('\n')
    const alertRow = lines.findIndex(l => l.includes('14 to review')), firstTranscriptRow = lines.findIndex(l => l.includes('the scheduler drops tasks'))
    expect([lines.findIndex(l => l.includes('✦ Xerxes')), lines[1]]).toEqual([0, '─'.repeat(120)])
    expect(alertRow).toBeGreaterThan(2)
    expect(lines[alertRow]).toContain('● 14 to review · /xerxes')
    expect(lines[alertRow + 1]?.trim()).toBe('')
    expect(firstTranscriptRow).toBeGreaterThan(alertRow + 1)
  })
})

describe('summarizeLiveDockDetail', () => {
  it('strips raw JSON tool payloads into concise readable summaries', () => {
    expect(summarizeLiveDockDetail('✓ exec_command - {"command":["sleep","5"],"cwd":".","exitCode":0,"stdout":"","stderr":"","timedOut":false,"truncated":false}')).toBe('✓ exec_command sleep 5')
    expect(summarizeLiveDockDetail('Read - {"path":"src/app.ts","limit":200}')).toBe('Read src/app.ts')
    expect(summarizeLiveDockDetail('grep {"pattern":"todo"}')).toBe('grep todo')
    expect(summarizeLiveDockDetail('bash - {"truncated":')).toBe('bash')
    expect(summarizeLiveDockDetail('  awake  ')).toBe('awake')
  })
})

describe('workspace row priority', () => {
  const left = { brandAndCwd: 22, branch: 8, tree: 4 }
  it('drops hotkeys and model before the cwd on a narrow terminal', () => {
    expect(planWorkspaceFooter({ width: 40, left, canShowPanelLabels: false, rightLabel: 'F6 · F7 · F8 · F9 · F10', model: 19 })).toMatchObject({ hints: '', showModel: false })
  })
  it('keeps everything when it fits', () => {
    expect(planWorkspaceFooter({ width: 220, left, canShowPanelLabels: true, rightLabel: 'x', model: 19 })).toMatchObject({ panelLabels: true, showModel: true, showBranch: true, showTree: true })
  })
  it('never drops the no-model warning', () => {
    expect(planWorkspaceFooter({ width: 40, left, canShowPanelLabels: false, rightLabel: 'F6 · F7', model: 14, modelPinned: true })).toMatchObject({ showModel: true, hints: '' })
  })
})

describe('quiet bottom status bar planning', () => {
  it('formats concise mode tags for bypass, auto, plan, and code modes', () => {
    expect(composerModeDisplay('code', 'accept-all')).toEqual({ label: 'bypass', tone: 'warn' })
    expect(composerModeDisplay('code', 'auto')).toEqual({ label: 'auto', tone: 'warn' })
    expect(composerModeDisplay('plan', 'default')).toEqual({ label: 'plan', tone: 'accent' })
    expect(composerModeDisplay('code', 'default')).toEqual({ label: 'code', tone: 'accent' })
  })

  it('sheds secondary metadata gracefully from wide to narrow without clipping Esc', () => {
    const mode = composerModeDisplay('code', 'auto')
    expect(planComposerStatusBar({ width: 118, mode, model: 'claude-sonnet-4.6', reasoning: 'high', subagentLabel: '3 subagent(s)', ctxLabel: '9% ctx', busy: false, busyLeftFull: 'esc to cancel', busyLeftShort: 'esc to cancel' }))
      .toMatchObject({ leftText: '', showMode: true, showModel: true, showReasoning: true, showSubagents: true, showCtx: true })
    expect(planComposerStatusBar({ width: 38, mode, model: 'claude-sonnet-4.6', reasoning: 'high', subagentLabel: '3 subagent(s)', ctxLabel: '9% ctx', busy: true, busyLeftFull: 'esc to cancel + clear queue · ↑ edit', busyLeftShort: 'esc to cancel + clear queue' }))
      .toMatchObject({ leftText: 'esc to cancel + clear queue', showCtx: false, showSubagents: false, showReasoning: false })
  })
})

describe('key hint helpers', () => {
  it('drops whole segments instead of cutting a number', () => { expect(fitSegments(['Preparing the turn… 00:42', '0 tools', '(esc interrupt)'], 30)).toBe('Preparing the turn… 00:42') })
  it('measures terminal cells, not string length', () => { expect(fitHints(['Esc'], ['漢字漢字'], 6)).toBe('Esc') })
  it('keeps the pinned Esc hint when the footer is narrow', () => { expect(fitHints(['Esc close'], ['PgUp/PgDn page', 'Enter open', '↑↓ select'], 24)).toBe('↑↓ select · Esc close') })
  it('accepts every name terminals use for Enter', () => {
    for (const name of ['return', 'enter', 'kpenter']) expect(isAcceptKey({ name })).toBe(true)
    expect(isAcceptKey({ name: 'return', shift: true })).toBe(false)
  })
})

describe('smooth transcript scrolling (openTuiScrollAdapter & MacOSScrollAccel)', () => {
  const createFakeScrollBox = (initial: { scrollHeight: number; scrollTop: number; viewportHeight: number }) => {
    const scrollListeners = new Set<() => void>(), layoutListeners = new Set<() => void>()
    const move = (y: number) => { box.scrollTop = Math.max(0, Math.min(Math.max(0, box.scrollHeight - box.viewport.height), y)); for (const fn of scrollListeners) fn() }
    const box = {
      scrollHeight: initial.scrollHeight, scrollTop: initial.scrollTop, stickyScroll: true, viewport: { height: initial.viewportHeight },
      verticalScrollBar: { on: (_: string, fn: () => void) => scrollListeners.add(fn), off: (_: string, fn: () => void) => scrollListeners.delete(fn) },
      on: (_: string, fn: () => void) => layoutListeners.add(fn), off: (_: string, fn: () => void) => layoutListeners.delete(fn),
      scrollTo: move, scrollChildIntoView: () => undefined, emitWheelTo: move
    }
    return box
  }

  it('immediately disengages stickyScroll on even a 1-row upward trackpad scroll and never snaps back', () => {
    const box = createFakeScrollBox({ scrollHeight: 240, scrollTop: 200, viewportHeight: 40 })
    const adapter = openTuiScrollAdapter(box as never), unsub = adapter.subscribe(() => undefined)
    try {
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([true, true])
      box.emitWheelTo(199)
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([false, false])
      expect(adapter.getLastManualScrollAt()).toBeGreaterThan(0)
      box.scrollHeight = 260
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([false, false])
      box.emitWheelTo(220)
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([true, true])
    } finally { unsub() }
  })

  it('does not falsely disengage stickyScroll when transcript shrinks at the bottom', () => {
    const box = createFakeScrollBox({ scrollHeight: 240, scrollTop: 200, viewportHeight: 40 })
    const adapter = openTuiScrollAdapter(box as never), unsub = adapter.subscribe(() => undefined)
    try {
      box.scrollHeight = 190; box.emitWheelTo(150)
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([true, true])
      adapter.scrollBy(-10)
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([false, false])
      adapter.scrollToBottom()
      expect([adapter.isSticky(), box.stickyScroll]).toEqual([true, true])
    } finally { unsub() }
  })

  it('uses smooth macOS scroll acceleration (1x slow precision, smooth ramp on fast glides)', () => {
    const accel = createTranscriptScrollAcceleration()
    const [slow, fast1, fast2, fast3] = [1000, 1025, 1050, 1075].map(t => accel.tick(t))
    expect(slow).toBe(1)
    expect(fast3!).toBeGreaterThan(slow!)
    expect(fast3!).toBeLessThanOrEqual(5)
    expect(fast2!).toBeGreaterThanOrEqual(fast1!)
  })

  it('marks only the active trailing thinking segment as Thinking… and settled segments as static ○ Thought', async () => {
    setState({ busy: true })
    patchTurnState({ reasoningStreaming: true, streamSegments: [{ role: 'assistant', text: '', thinking: 'First step reasoning finished', tools: ['Read File("a.ts") ✓'] }, { role: 'assistant', text: '', thinking: 'Currently reasoning on step two' }], streaming: '', tools: [] })
    await withScreen(<StreamingAssistant cols={120} />, async ({ screen }) => {
      expectFrame(screen, ['○ Thought', 'Thinking…'])
      act(() => patchTurnState({ reasoningStreaming: false, streaming: 'Here is the final answer.' }))
      await settle(screen)
      expectFrame(screen, ['○ Thought'], ['Thinking…'])
    }, { width: 120, height: 24 })
  })

  it('renders Compacting context… once in LiveProgressPill without duplicating it in CompactLiveProgress', async () => {
    setState({ busy: true }); patchTurnState({ compacting: true })
    const frame = await renderLayout('compacting-single', withRows(props(120), { progress: { showProgressArea: true } }), 120, 36)
    expect(frame.split('\n').filter(l => l.includes('Compacting context…'))).toHaveLength(1)
  })
})
