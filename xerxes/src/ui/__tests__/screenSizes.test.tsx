// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
//
// The assembled screen at the sizes users actually run: a split pane
// (40x18), the classic terminal (80x24) and an ultra-wide window (220x60).
// screenLayout.test.tsx renders at 150 columns only, which is why an empty
// bordered header, a header that cut the brand before the hotkeys, and a busy
// screen with zero transcript rows all shipped green.
//
// Set XERXES_SCREEN_DUMP=1 to print the frames.
import { homedir } from 'node:os'
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import type { AppLayoutProps } from '../app/interfaces.js'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { applySwarmBoard, applySwarmStatus, resetSwarmStore } from '../app/swarmStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { AppLayout, createTranscriptScrollAcceleration, openTuiScrollAdapter, StreamingAssistant, summarizeLiveDockDetail } from '../opentui/appLayout.js'
import { composerModeDisplay, planComposerStatusBar, planWorkspaceFooter, TopIdentityBar } from '../opentui/appChrome.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { fitHints, fitSegments, isAcceptKey } from '../lib/keyHints.js'
import { buildToolTrailLine } from '../lib/text.js'
import { DEFAULT_THEME } from '../theme.js'

const noop = () => undefined

const props = (cols: number): AppLayoutProps =>
  ({
    actions: new Proxy({}, { get: () => noop }),
    composer: {
      cols, compIdx: 0, compReplace: 0, completions: [], empty: true,
      handleTextPaste: async () => null, input: '', inputBuf: [], pagerPageSize: 20,
      queueEditIdx: null, queuedDisplay: [], submit: noop, updateInput: noop,
      voiceRecordKey: { ctrl: true, name: 'r' }
    },
    mouseTracking: 'off',
    progress: { showProgressArea: false },
    status: {
      cwdLabel: '~/src/xerxes', goodVibesTick: 0, lastTurnDurationMs: null, lastTurnEndedAt: null,
      sessionStartedAt: null, showStickyPrompt: false, statusColor: DEFAULT_THEME.color.muted,
      stickyPrompt: '', turnStartedAt: null, voiceLabel: ''
    },
    transcript: {
      historyItems: [], scrollRef: { current: null },
      virtualHistory: { start: 0, end: 0, topSpacer: 0, bottomSpacer: 0, totalHeight: 0, measureRef: () => noop, setScrollHandle: noop },
      virtualRows: []
    }
  }) as unknown as AppLayoutProps

const row = (msg: Record<string, unknown>, over: Record<string, unknown> = {}) =>
  ({ index: 0, key: String(Math.random()), leadGap: false, msg, rail: 'none', turnSeconds: 0, turnTools: 0, ...over }) as never

const sessionRows = () => [
  row({ role: 'user', text: 'the scheduler drops tasks when a worker dies mid-flight. find out why.' }),
  row({ role: 'assistant', text: 'Three suspects: the requeue path, the heartbeat timeout, and the in-flight lease.' }, { rail: 'mid' }),
  row({ kind: 'trail', role: 'system', text: '', tools: [
    buildToolTrailLine('read_file', 'packages/runtime/scheduler.ts', false, '', 0.2),
    buildToolTrailLine('edit', 'packages/runtime/scheduler.ts', false, '+21 −6', 0.4)
  ] }, { rail: 'end', turnSeconds: 11.4, turnTools: 6 })
]

const previous = $uiState.get()

const setState = (over: Record<string, unknown>) => {
  resetOverlayState()
  $uiTheme.set(DEFAULT_THEME)
  $uiState.set({
    ...previous,
    busy: false, notice: null,
    info: { cwd: '/repo', mode: 'code', model: 'claude-sonnet-4.6', version: '0.8.70' } as never,
    sessionTitle: 'scheduler drops tasks', sid: 'sess-4a91',
    usage: { context_max: 200000, context_used: 18200 } as never,
    sessionTabs: [],
    ...over
  })
}

const render = async (label: string, p: AppLayoutProps, width: number, height: number) => {
  const s = await testRender(<AppLayout {...p} />, { width, height })
  try {
    for (let i = 0; i < 4; i += 1) { await act(async () => { await Bun.sleep(20) }); await s.flush() }
    const frame = s.captureCharFrame()
    if (process.env.XERXES_SCREEN_DUMP) console.log(`\n── ${label} ${width}x${height} ──\n${frame}`)
    return frame
  } finally { act(() => s.renderer.destroy()) }
}

const withRows = (p: AppLayoutProps, extra: Record<string, unknown> = {}) => {
  const rows = sessionRows()
  return { ...p, composer: { ...p.composer, empty: false }, ...extra,
    transcript: { ...p.transcript, virtualRows: rows, virtualHistory: { ...p.transcript.virtualHistory, end: rows.length, totalHeight: 8 } } } as never
}

afterEach(() => { $uiState.set(previous); resetOverlayState(); resetSwarmStore(); resetTurnState() })

describe('assembled screen at real terminal sizes', () => {
  it.each([[40, 18], [80, 24], [120, 36], [220, 60]])('draws no empty bordered box and renders quiet top identity bar at %ix%i', async (width, height) => {
    setState({})
    const frame = await render('session', withRows(props(width)), width, height)
    expect(frame).not.toContain('┌')
    expect(frame).not.toContain('└──')
    const first = frame.split('\n')[0] ?? ''
    expect(first).toContain('✦ Xerxes')
    expect(first).toContain('xerxes')
    expect(first).not.toContain('claude-sonnet-4.6')
  })

  it.each([[40, 18], [80, 24], [120, 36], [220, 60]])('renders text-only flush top-left welcome and edge-to-edge composer at %ix%i', async (width, height) => {
    setState({})
    const frame = await render('home', props(width), width, height)
    const lines = frame.split('\n')
    expect(lines[0] ?? '').toContain('✦ Xerxes')
    expect(frame).not.toContain('╭─')
    expect(frame).toContain('Many agents, one terminal.')
    expect(frame).toContain('claude-sonnet-4.6')
    expect(frame).not.toContain('START WITH')
    expect(frame).not.toContain('What are we working on?')
    const quadrantRows = lines.filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length
    expect(quadrantRows).toBe(0)
    // Flush top-left text header: Xerxes version line sits at the left margin, never centered mid-screen.
    const headerLine = lines.find(line => /Xerxes v\d+\.\d+/.test(line))
    expect(headerLine).toBeDefined()
    expect(headerLine!.indexOf('Xerxes v')).toBeLessThan(6)
    // Edge-to-edge top & bottom hairlines spanning the entire terminal width.
    const rules = lines.filter(line => line === '─'.repeat(width))
    expect(rules.length).toBeGreaterThanOrEqual(2)
  })

  it('leaves transcript rows on a busy 40x18 screen with a queue', async () => {
    setState({ busy: true })
    const p = props(40)
    const frame = await render('busy', withRows(p, {
      progress: { showProgressArea: true },
      composer: { ...p.composer, empty: false, input: 'also check retries', queuedDisplay: ['run the tests', 'update changelog'] }
    }), 40, 18)
    // The queue collapses to one line and the conversation keeps its tail.
    expect(frame).toContain('2 queued')
    // A transcript-only marker above the composer rule, not text from the composer.
    const lines = frame.split('\n')
    const rule = lines.findIndex(line => line.trim().startsWith('────'))
    const transcript = lines.slice(0, Math.max(0, rule)).join('\n')
    expect(transcript).toMatch(/Three suspects|● Read|● Edit|the scheduler drops tasks/)
    // One statement of what Enter and Esc do, not two that disagree.
    expect(frame).not.toContain('send now')
  })

  it.each([[40, 18], [80, 24], [120, 36]])('never starts or ends a wrapped identity line with a separator at %ix%i', async (width, height) => {
    setState({})
    const frame = await render('identity', props(width), width, height)
    for (const line of frame.split('\n')) {
      expect(line.trimStart().startsWith('· ')).toBe(false)
      expect(line.trimEnd().endsWith(' ·')).toBe(false)
    }
  })

  it('puts a notice above the input, not under the key hints', async () => {
    setState({ notice: { level: 'error', text: 'Provider profile removed-provider cannot serve gpt-4o.' } })
    const frame = await render('notice', props(80), 80, 24)
    const lines = frame.split('\n')
    const notice = lines.findIndex(line => line.includes('removed-provider'))
    const input = lines.findIndex(line => line.includes('Ask anything, or / for commands'))
    expect(notice).toBeGreaterThanOrEqual(0)
    expect(input).toBeGreaterThan(notice)
  })

  it('keeps transcript, live working line, and composer clean on narrow tall panes (44x32)', async () => {
    setState({ busy: true, sessionTitle: 'scheduler drops tasks' })
    const frame = await render('narrow-tall', withRows(props(44)), 44, 32)
    expect(frame).toContain('the scheduler drops tasks')
    expect(BRAILLE_SPINNER_FRAMES.some(glyph => frame.includes(glyph))).toBe(true)
    expect(frame).toContain('esc to cancel')
  })

  it('keeps Esc visible on a narrow busy footer with queued follow-ups', async () => {
    setState({ busy: true })
    const p = props(40)
    const frame = await render('busy-footer', withRows(p, {
      composer: { ...p.composer, empty: false, queuedDisplay: ['run tests'] }
    }), 40, 24)
    expect(frame).toContain('esc to cancel')
  })

  it('renders live Swarm and subagent rows inside the composer dock with overflow count', async () => {
    setState({ busy: true, sid: 'sess-4a91' })
    applySwarmStatus({
      active: true,
      session_id: 'sess-4a91',
      title: 'TUI Polish',
      board: 'local',
      open_board: '',
      head: 24,
      overview: { markdown: '', summary: 'Auditing layout & gateway', author: 'narrator', updated_at: '' },
      channels: [],
      members: [
        { name: 'coordinator', role: 'coordinator', model: 'sonnet', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 24 },
        { name: 'daemon-fix', role: 'worker', model: 'sonnet', workspace: 'inherit', channels: ['main'], state: 'working', killed: false, last_read_seq: 24 }
      ]
    }, 'sess-4a91')
    patchTurnState({
      subagents: Array.from({ length: 6 }, (_, i) => ({
        id: `a${i}`, index: i, name: `worker-${i + 1}`, title: `Worker ${i + 1}`, agentType: 'researcher',
        goal: `Task ${i + 1}`, status: 'running', depth: 0, parentId: null, taskCount: 1,
        notes: [
          i === 0
            ? '✓ exec_command - {"command":["sleep","5"],"cwd":".","exitCode":0,"stdout":"","stderr":"","timedOut":false,"truncated":false}'
            : `Inspecting slice ${i + 1}`
        ],
        thinking: [], tools: [], toolCount: 1, startedAt: Date.now() - 9000
      }))
    })
    const frame = await render('live-dock', withRows(props(120)), 120, 36)
    expect(frame).toContain('● Swarm(TUI Polish)')
    expect(frame).toContain('24 posts · alt+s board')
    expect(frame).toContain('● Agent(worker: daemon-fix)')
    expect(frame).toContain('● Agent(researcher: Worker 1)')
    expect(frame).toContain('✓ exec_command sleep 5')
    expect(frame).not.toContain('"exitCode":0')
    expect(frame).toContain('↓ 3 more')
    expect(frame).toContain('7 subagent(s)')
    expect(frame).toContain('esc to cancel')
    // Right-hand AGENTS sidebar is gone: composer spans the full 120-col width.
    expect(frame).not.toContain('AGENTS ·')
    expect(frame).not.toContain('Ctrl+F6 hide')
    expect(frame.split('\n').filter(line => line === '─'.repeat(120)).length).toBeGreaterThanOrEqual(2)
  })

  it('shows latest Swarm board post preview, working swarm workers, and bottom-right subagent count', async () => {
    setState({ busy: true, sid: 'sess-swarm-live' })
    applySwarmStatus({
      active: true,
      session_id: 'sess-swarm-live',
      title: '1:1 agy TUI replica',
      board: 'local',
      open_board: '',
      head: 141,
      channels: [],
      members: [
        { name: 'coordinator', role: 'coordinator', model: 'opus', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 141 },
        { name: 'monitor', role: 'worker', model: 'opus', workspace: 'inherit', channels: ['*'], state: 'working', killed: false, current_activity: 'Generating', last_read_seq: 141 },
        { name: 'verifier', role: 'worker', model: 'opus', workspace: 'inherit', channels: ['*'], state: 'working', killed: false, last_read_seq: 141 },
        { name: 'layout-chrome', role: 'worker', model: 'opus', workspace: 'inherit', channels: ['*'], state: 'working', killed: false, last_read_seq: 141 }
      ]
    }, 'sess-swarm-live')
    applySwarmBoard('sess-swarm-live', {
      head: 141,
      messages: [
        {
          seq: 141,
          agent: 'coordinator',
          channel: 'general',
          text: '# Update\n## Scope\n@layout-chrome **Quick** crisp tweak in `ComposerLiveDock`',
          mentions: ['layout-chrome'],
          channel_mentions: [],
          broadcast: false,
          time: '2026-12-06 15:10:26'
        }
      ]
    })
    const frame = await render('live-swarm-dock', withRows(props(180)), 180, 36)
    expect(frame).toContain('● Swarm(1:1 agy TUI replica)')
    expect(frame).toContain('coordinator: Update Scope @layout-chrome Quick crisp tweak in ComposerLiveDock')
    expect(frame).not.toContain('## Scope')
    expect(frame).not.toContain('`ComposerLiveDock`')
    expect(frame).not.toContain('**Quick**')
    expect(frame).toContain('141 posts · alt+s board')
    expect(frame).toContain('● Agent(worker: monitor)  Generating')
    expect(frame).toContain('● Agent(worker: verifier)  Working')
    expect(frame).toContain('● Agent(worker: layout-chrome)  Working')
    expect(frame).toContain('3 subagent(s)')
  })

  it('toggles Immortals Swarm Board with Alt+S and dismisses finished Swarm dock row with Alt+X', async () => {
    setState({ busy: false, sid: 'sess-4a91' })
    applySwarmStatus({
      active: true,
      session_id: 'sess-4a91',
      title: 'Finished Swarm',
      board: 'local',
      open_board: '',
      head: 20,
      channels: [],
      members: [
        { name: 'coordinator', role: 'coordinator', model: 'sonnet', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 20 }
      ]
    }, 'sess-4a91')
    // Settled subagents stay out of the live dock when idle.
    patchTurnState({
      subagents: [{
        id: 'done-1', index: 0, name: 'finished-worker', title: 'Finished Worker', agentType: 'coder',
        goal: 'Done task', status: 'completed', depth: 0, parentId: null, taskCount: 1,
        notes: ['completed'], thinking: [], tools: [], toolCount: 1, startedAt: Date.now() - 5000
      }]
    })
    const s = await testRender(<AppLayout {...withRows(props(120))} />, { width: 120, height: 30 })
    try {
      await s.flush()
      const initial = s.captureCharFrame()
      expect(initial).toContain('● Swarm(Finished Swarm)  Done · 20 posts · alt+s board · alt+x dismiss')
      expect(initial).not.toContain('Finished Worker')
      expect(initial).not.toContain('subagent(s)')

      act(() => s.mockInput.pressKey('s', { meta: true }))
      await s.flush()
      expect(getOverlayState().swarm).toBe(true)

      act(() => s.mockInput.pressKey('s', { meta: true }))
      await s.flush()
      expect(getOverlayState().swarm).toBe(false)

      act(() => s.mockInput.pressKey('x', { meta: true }))
      await s.flush()
      expect(s.captureCharFrame()).not.toContain('Swarm(Finished Swarm)')

      // A new swarm post automatically restores the dock row.
      act(() => {
        applySwarmStatus({
          active: true,
          session_id: 'sess-4a91',
          title: 'Finished Swarm',
          board: 'local',
          open_board: '',
          head: 21,
          channels: [],
          members: [
            { name: 'coordinator', role: 'coordinator', model: 'sonnet', workspace: 'inherit', channels: ['*'], state: 'waiting', killed: false, last_read_seq: 21 }
          ]
        }, 'sess-4a91')
      })
      await s.flush()
      expect(s.captureCharFrame()).toContain('21 posts · alt+s board · alt+x dismiss')
    } finally {
      act(() => s.renderer.destroy())
    }
  })

  it('shortens $HOME paths to ~/ in TopIdentityBar', async () => {
    const home = homedir()
    const s = await testRender(<TopIdentityBar cwdLabel={`${home}/Documents/Projects/Xerxes-Agents`} t={DEFAULT_THEME} />, { width: 100, height: 4 })
    try {
      await s.flush()
      const out = s.captureCharFrame()
      expect(out).toContain('✦ Xerxes ~/Documents/Projects/Xerxes-Agents')
      expect(out).not.toContain(home)
    } finally {
      act(() => s.renderer.destroy())
    }
  })

  it('mounts compact inline drawers below the bottom composer hairline and caps their height', async () => {
    setState({})
    patchOverlayState({ skillsHub: true })
    const frame = await render('inline-drawer', withRows(props(120)), 120, 32)
    const lines = frame.split('\n')
    const transcriptRow = lines.findIndex(line => line.includes('the scheduler drops tasks'))
    const ruleRows = lines.map((line, i) => (line === '─'.repeat(120) ? i : -1)).filter(i => i >= 0)
    const composerRules = ruleRows.filter(i => i > transcriptRow)
    const drawerRow = lines.findIndex(line => line.includes('Native skills'))
    const statusRow = lines.findIndex(line => line.includes('claude-sonnet-4.6'))
    expect(frame).not.toContain('╭')
    expect(frame).not.toContain('╰')
    // Top hairline directly below TopIdentityBar + 2 composer hairlines + bottom status hairline.
    expect(ruleRows[0]).toBe(1)
    expect(composerRules.length).toBeGreaterThanOrEqual(3)
    expect(transcriptRow).toBeGreaterThan(1)
    expect(composerRules[0]!).toBeGreaterThan(transcriptRow)
    expect(drawerRow).toBeGreaterThan(composerRules[1]!)
    expect(composerRules[2]!).toBeGreaterThan(drawerRow)
    // Status bar sits directly below the subtle bottom status hairline.
    expect(statusRow).toBe(composerRules[2]! + 1)
    // Slot 1 inline drawer height is strictly bounded <= Math.min(18, floor(32 * 0.44)) = 14 rows.
    expect(statusRow - composerRules[1]!).toBeLessThanOrEqual(16)
  })

  it('never renders a floating mid-screen scrollbar on wide home screens (180x45)', async () => {
    setState({})
    patchOverlayState({ skillsHub: true })
    const frame = await render('wide-home-no-scrollbar', props(180), 180, 45)
    const lines = frame.split('\n')
    // No vertical scrollbar track/thumb glyph (`█`, `▓`, `░`, `│`) floating in the right half of the welcome area.
    expect(lines[1]).toBe('─'.repeat(180))
    const ruleRow = lines.findIndex((line, i) => i > 2 && line === '─'.repeat(180))
    expect(ruleRow).toBeGreaterThan(10)
    const welcomeLines = lines.slice(2, ruleRow)
    for (const row of welcomeLines) {
      expect(row.slice(120)).not.toMatch(/[█▓▒░┃│]/)
    }
    expect(frame).toContain('Native skills')
  })

  it('mounts PagerOverlay as a full-screen 100% borderless Slot 2 canvas', async () => {
    setState({})
    patchOverlayState({
      pager: {
        title: 'Keyboard Help',
        lines: ['Use /model to switch models', 'Use /resume to open conversations'],
        offset: 0
      }
    })
    const frame = await render('fullscreen-pager', withRows(props(120)), 120, 32)
    const lines = frame.split('\n')
    expect(frame).not.toContain('╭')
    expect(frame).not.toContain('╰')
    expect(lines[0] ?? '').toContain('✦ Xerxes')
    expect(frame).toContain('Keyboard Help')
    expect(frame).toContain('Use /model to switch models')
    expect(frame).toContain('Keyboard:')
    // Full-screen canvas covers the composer & underlying transcript cleanly.
    expect(frame).not.toContain('the scheduler drops tasks')
  })

  it('adds 1-row vertical breathing room around TopIdentityBar, LiveProgressPill, Goal strip, and bottom status bar at 120x36', async () => {
    setState({
      busy: true,
      info: {
        cwd: '/Users/alice/src/xerxes',
        goal: 'Scan every harness primitive and verify resilience',
        mode: 'code',
        model: 'claude-sonnet-4.6',
        permission_mode: 'accept-all',
        version: '0.9.4'
      } as never
    })
    patchTurnState({ providerWaiting: true })
    const frame = await render('breathing-room', withRows(props(120)), 120, 36)
    const lines = frame.split('\n')
    const topBarRow = lines.findIndex(line => line.includes('✦ Xerxes'))
    const firstTranscriptRow = lines.findIndex(line => line.includes('the scheduler drops tasks'))
    const liveRow = lines.findIndex(line => /Generating|Thinking|Working|Waiting/.test(line))
    const goalRow = lines.findIndex(line => line.includes('F10 · View plan'))
    const ruleRows = lines.map((line, i) => (line === '─'.repeat(120) ? i : -1)).filter(i => i >= 0)
    const composerRules = ruleRows.filter(i => i > firstTranscriptRow)
    const statusRow = lines.findIndex(line => line.includes('esc to cancel'))

    expect(topBarRow).toBe(0)
    expect(ruleRows[0]).toBe(1)
    expect(lines[2]?.trim()).toBe('')
    expect(firstTranscriptRow).toBeGreaterThanOrEqual(3)
    expect(liveRow).toBeGreaterThan(firstTranscriptRow)
    expect(lines[liveRow + 1]?.trim()).toBe('')
    // Slim single-line Goal strip with static `●` dot (no spinner) and 1 blank row above & below.
    expect(goalRow).toBe(liveRow + 2)
    expect(lines[goalRow]).toContain('● Goal')
    expect(BRAILLE_SPINNER_FRAMES.some(glyph => (lines[goalRow] ?? '').includes(glyph))).toBe(false)
    expect(lines[goalRow]).toContain('Scan every harness primitive')
    expect(composerRules.length).toBeGreaterThanOrEqual(2)
    expect(lines[composerRules[0]! - 1]?.trim()).toBe('')
    expect(composerRules[0]!).toBe(goalRow + 2)
    // Bottom status bar sits directly beneath the bottom hairline (matching agy).
    expect(statusRow).toBe(composerRules[1]! + 1)
    // Main session scrollbox hides the vertical scrollbar on the right edge.
    for (const row of lines.slice(2, composerRules[0]!)) {
      expect(row.slice(-2)).not.toMatch(/[█▓▒░]/)
    }
  })

  it('gives the review alert banner clean breathing room above the transcript', async () => {
    setState({ pendingProposals: 10, pendingLessons: 4 })
    const frame = await render('review-alert-spacing', withRows(props(120)), 120, 32)
    const lines = frame.split('\n')
    const topBarRow = lines.findIndex(line => line.includes('✦ Xerxes'))
    const alertRow = lines.findIndex(line => line.includes('14 to review'))
    const firstTranscriptRow = lines.findIndex(line => line.includes('the scheduler drops tasks'))
    expect(topBarRow).toBe(0)
    expect(lines[1]).toBe('─'.repeat(120))
    expect(alertRow).toBeGreaterThan(2)
    expect(lines[alertRow]).toContain('● 14 to review · /xerxes')
    expect(lines[alertRow + 1]?.trim()).toBe('')
    expect(firstTranscriptRow).toBeGreaterThan(alertRow + 1)
  })
})

describe('summarizeLiveDockDetail', () => {
  it('strips raw JSON tool payloads into concise readable summaries', () => {
    expect(
      summarizeLiveDockDetail(
        '✓ exec_command - {"command":["sleep","5"],"cwd":".","exitCode":0,"stdout":"","stderr":"","timedOut":false,"truncated":false}'
      )
    ).toBe('✓ exec_command sleep 5')
    expect(summarizeLiveDockDetail('Read - {"path":"src/app.ts","limit":200}')).toBe('Read src/app.ts')
    expect(summarizeLiveDockDetail('grep {"pattern":"todo"}')).toBe('grep todo')
    expect(summarizeLiveDockDetail('bash - {"truncated":')).toBe('bash')
    expect(summarizeLiveDockDetail('  awake  ')).toBe('awake')
  })
})

describe('workspace row priority', () => {
  const left = { brandAndCwd: 22, branch: 8, tree: 4 }

  it('drops hotkeys and model before the cwd on a narrow terminal', () => {
    const plan = planWorkspaceFooter({ width: 40, left, canShowPanelLabels: false, rightLabel: 'F6 · F7 · F8 · F9 · F10', model: 19 })
    expect(plan.hints).toBe('')
    expect(plan.showModel).toBe(false)
  })

  it('keeps everything when it fits', () => {
    const plan = planWorkspaceFooter({ width: 220, left, canShowPanelLabels: true, rightLabel: 'x', model: 19 })
    expect(plan).toMatchObject({ panelLabels: true, showModel: true, showBranch: true, showTree: true })
  })

  it('never drops the no-model warning', () => {
    const plan = planWorkspaceFooter({ width: 40, left, canShowPanelLabels: false, rightLabel: 'F6 · F7', model: 14, modelPinned: true })
    expect(plan.showModel).toBe(true)
    expect(plan.hints).toBe('')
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
    const wide = planComposerStatusBar({
      width: 118, mode, model: 'claude-sonnet-4.6', reasoning: 'high',
      subagentLabel: '3 subagent(s)', ctxLabel: '9% ctx', busy: false,
      busyLeftFull: 'esc to cancel', busyLeftShort: 'esc to cancel'
    })
    expect(wide.leftText).toBe('')
    expect(wide.showMode).toBe(true)
    expect(wide.showModel).toBe(true)
    expect(wide.showReasoning).toBe(true)
    expect(wide.showSubagents).toBe(true)
    expect(wide.showCtx).toBe(true)

    const narrowBusy = planComposerStatusBar({
      width: 38, mode, model: 'claude-sonnet-4.6', reasoning: 'high',
      subagentLabel: '3 subagent(s)', ctxLabel: '9% ctx', busy: true,
      busyLeftFull: 'esc to cancel + clear queue · ↑ edit', busyLeftShort: 'esc to cancel + clear queue'
    })
    expect(narrowBusy.leftText).toBe('esc to cancel + clear queue')
    expect(narrowBusy.showCtx).toBe(false)
    expect(narrowBusy.showSubagents).toBe(false)
    expect(narrowBusy.showReasoning).toBe(false)
  })
})

describe('key hint helpers', () => {
  it('drops whole segments instead of cutting a number', () => {
    expect(fitSegments(['Preparing the turn… 00:42', '0 tools', '(esc interrupt)'], 30)).toBe('Preparing the turn… 00:42')
  })

  it('measures terminal cells, not string length', () => {
    // Each CJK glyph is two cells: 4 glyphs = 8 cells, which exceeds a 6-cell budget.
    expect(fitHints(['Esc'], ['漢字漢字'], 6)).toBe('Esc')
  })

  it('keeps the pinned Esc hint when the footer is narrow', () => {
    // `optional` is ordered least important first: it is dropped from the front.
    expect(fitHints(['Esc close'], ['PgUp/PgDn page', 'Enter open', '↑↓ select'], 24)).toBe('↑↓ select · Esc close')
  })

  it('accepts every name terminals use for Enter', () => {
    for (const name of ['return', 'enter', 'kpenter']) expect(isAcceptKey({ name })).toBe(true)
    expect(isAcceptKey({ name: 'return', shift: true })).toBe(false)
  })
})

describe('smooth transcript scrolling (openTuiScrollAdapter & MacOSScrollAccel)', () => {
  const createFakeScrollBox = (initial: { scrollHeight: number; scrollTop: number; viewportHeight: number }) => {
    const scrollListeners = new Set<() => void>()
    const layoutListeners = new Set<() => void>()
    const box = {
      scrollHeight: initial.scrollHeight,
      scrollTop: initial.scrollTop,
      stickyScroll: true,
      viewport: { height: initial.viewportHeight },
      verticalScrollBar: {
        on: (_event: string, fn: () => void) => scrollListeners.add(fn),
        off: (_event: string, fn: () => void) => scrollListeners.delete(fn)
      },
      on: (_event: string, fn: () => void) => layoutListeners.add(fn),
      off: (_event: string, fn: () => void) => layoutListeners.delete(fn),
      scrollTo: (y: number) => {
        const max = Math.max(0, box.scrollHeight - box.viewport.height)
        box.scrollTop = Math.max(0, Math.min(max, y))
        for (const fn of scrollListeners) fn()
      },
      scrollChildIntoView: () => undefined,
      emitWheelTo: (y: number) => {
        const max = Math.max(0, box.scrollHeight - box.viewport.height)
        box.scrollTop = Math.max(0, Math.min(max, y))
        for (const fn of scrollListeners) fn()
      }
    }
    return box
  }

  it('immediately disengages stickyScroll on even a 1-row upward trackpad scroll and never snaps back', () => {
    const box = createFakeScrollBox({ scrollHeight: 240, scrollTop: 200, viewportHeight: 40 })
    const adapter = openTuiScrollAdapter(box as never)
    const unsub = adapter.subscribe(() => undefined)
    try {
      expect(adapter.isSticky()).toBe(true)
      expect(box.stickyScroll).toBe(true)

      // Gentle 1-line upward trackpad flick from bottom (200 -> 199).
      box.emitWheelTo(199)
      expect(adapter.isSticky()).toBe(false)
      expect(box.stickyScroll).toBe(false)
      expect(adapter.getLastManualScrollAt()).toBeGreaterThan(0)

      // Streaming content grows while scrolled up: stays disengaged, never yanks back.
      box.scrollHeight = 260
      expect(adapter.isSticky()).toBe(false)
      expect(box.stickyScroll).toBe(false)

      // Scrolling back down to the true bottom cleanly re-engages sticky follow.
      box.emitWheelTo(220)
      expect(adapter.isSticky()).toBe(true)
      expect(box.stickyScroll).toBe(true)
    } finally {
      unsub()
    }
  })

  it('does not falsely disengage stickyScroll when transcript shrinks at the bottom', () => {
    const box = createFakeScrollBox({ scrollHeight: 240, scrollTop: 200, viewportHeight: 40 })
    const adapter = openTuiScrollAdapter(box as never)
    const unsub = adapter.subscribe(() => undefined)
    try {
      // Tool-run collapse / compaction shrinks content while pinned to bottom.
      box.scrollHeight = 190
      box.emitWheelTo(150)
      expect(adapter.isSticky()).toBe(true)
      expect(box.stickyScroll).toBe(true)

      // Keyboard scrollBy up disengages; scrollToBottom re-engages.
      adapter.scrollBy(-10)
      expect(adapter.isSticky()).toBe(false)
      expect(box.stickyScroll).toBe(false)
      adapter.scrollToBottom()
      expect(adapter.isSticky()).toBe(true)
      expect(box.stickyScroll).toBe(true)
    } finally {
      unsub()
    }
  })

  it('uses smooth macOS scroll acceleration (1x slow precision, smooth ramp on fast glides)', () => {
    const accel = createTranscriptScrollAcceleration()
    const slow = accel.tick(1000)
    const fast1 = accel.tick(1025)
    const fast2 = accel.tick(1050)
    const fast3 = accel.tick(1075)
    expect(slow).toBe(1)
    expect(fast3).toBeGreaterThan(slow)
    expect(fast3).toBeLessThanOrEqual(5)
    expect(fast2).toBeGreaterThanOrEqual(fast1)
  })

  it('marks only the active trailing thinking segment as Thinking… and settled segments as static ○ Thought', async () => {
    setState({ busy: true })
    patchTurnState({
      reasoningStreaming: true,
      streamSegments: [
        { role: 'assistant', text: '', thinking: 'First step reasoning finished', tools: ['Read File("a.ts") ✓'] },
        { role: 'assistant', text: '', thinking: 'Currently reasoning on step two' }
      ],
      streaming: '',
      tools: []
    })
    const s = await testRender(<StreamingAssistant cols={120} />, { height: 24, width: 120 })
    try {
      await s.flush()
      const whileThinking = s.captureCharFrame()
      expect(whileThinking).toContain('○ Thought')
      expect(whileThinking).toContain('Thinking…')

      // Once prose begins streaming, neither segment is actively thinking anymore.
      act(() => {
        patchTurnState({ reasoningStreaming: false, streaming: 'Here is the final answer.' })
      })
      await s.flush()
      const onceStreaming = s.captureCharFrame()
      expect(onceStreaming).toContain('○ Thought')
      expect(onceStreaming).not.toContain('Thinking…')
    } finally {
      act(() => s.renderer.destroy())
    }
  })

  it('renders Compacting context… once in LiveProgressPill without duplicating it in CompactLiveProgress', async () => {
    setState({ busy: true })
    patchTurnState({ compacting: true })
    const p = withRows(props(120), { progress: { showProgressArea: true } })
    const frame = await render('compacting-single', p, 120, 36)
    const compactLines = frame.split('\n').filter(line => line.includes('Compacting context…'))
    expect(compactLines).toHaveLength(1)
  })
})
