// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { EventEmitter } from 'node:events'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'

import { act, createElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import type { GatewayServices } from '../app/interfaces.js'
import {
  getOverlayState,
  OVERLAY_BLOCKS_BACKGROUND_HOTKEYS,
  overlayBlocksBackgroundHotkeys,
  patchOverlayState,
  resetFlowOverlays,
  resetOverlayState,
} from '../app/overlayStore.js'
import { getActiveSideQuestionSlice, resetSideQuestionStore } from '../app/sideQuestionStore.js'
import { applySwarmStatus, getActiveSwarmSlice, resetSwarmStore } from '../app/swarmStore.js'
import { turnController } from '../app/turnController.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import type { GatewayEvent, SwarmBoardMessage, SwarmStatusSnapshot } from '../gatewayTypes.js'
import { completionRequestForInput, tuiSlashCompletions } from '../hooks/useCompletion.js'
import {
  filterSwarmMessages,
  formatSwarmMarkdownHint,
  formatSwarmRelativeTime,
  formatSwarmTimeShort,
  parseSwarmOverview,
  resolveSwarmOverview,
  summarizeSwarmModels,
  SWARM_BOARD_TUI_HINT,
  tokenizeSwarmMessageText,
} from '../lib/swarmFormat.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import { SessionHeader } from '../opentui/appChrome.js'
import { MessageLine } from '../opentui/messageLine.js'
import { SideQuestionOverlay } from '../opentui/sideQuestionOverlay.js'
import { SwarmOverlay } from '../opentui/swarmOverlay.js'
import { DARK_THEME, DEFAULT_THEME, themeForAppearance } from '../theme.js'
import {
  attachFakeSocket,
  flushMicrotasks,
  makeFakeSocket,
  makeGatewayEventHarness,
  makeRawClient,
  makeSlashFixture,
} from './support/opentuiHarness.js'
import {
  expectFrame,
  pressEscape,
  pressKey,
  pressKeys,
  settle,
  typeText,
  waitForFrame,
  withGateway,
  withScreen,
} from './support/overlayRenderHarness.js'

function collectUiSourceFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) out.push(...collectUiSourceFiles(full))
    else if (/\.(?:ts|tsx)$/.test(entry)) out.push(full)
  }
  return out
}

const m = (
  name: string,
  role: SwarmStatusSnapshot['members'][number]['role'],
  state: SwarmStatusSnapshot['members'][number]['state'],
  extra: Partial<SwarmStatusSnapshot['members'][number]> = {},
): SwarmStatusSnapshot['members'][number] => ({
  name, role, model: 'claude-sonnet-4-5', model_display_name: 'Claude Sonnet 4.5',
  workspace: 'inherit', channels: ['*'], state, killed: false, last_read_seq: 4, ...extra,
})

function makeSwarmStatus(overrides: Partial<SwarmStatusSnapshot> = {}): SwarmStatusSnapshot {
  return {
    active: true, session_id: 's1', title: 'Auth Audit Swarm', board: 'local', head: 4,
    open_board: '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)',
    overview: {
      markdown: '### Live Progress\n- `@worker-1` auditing token validation\n- `@helper-1` checking session store',
      summary: '2 active slices on track', author: 'narrator', updated_at: '2026-11-21T07:05:00Z',
    },
    channels: [
      { name: 'main', topic: 'Main coordination board', created_by: 'coordinator', archived: false, subscriber_count: 5 },
      { name: 'security', topic: 'Auth findings', created_by: 'coordinator', archived: false, subscriber_count: 2 },
      { name: 'legacy', topic: 'Old notes', created_by: 'coordinator', archived: true, subscriber_count: 1 },
    ],
    members: [
      m('coordinator', 'coordinator', 'waiting', { last_post_seq: 1 }),
      m('worker-1', 'worker', 'working', {
        added_by: 'coordinator', workspace: 'share', channels: ['main', 'security'],
        current_activity: 'Reading src/auth/token.ts', last_read_seq: 3, last_post_seq: 3,
      }),
      m('helper-1', 'worker', 'waiting', {
        added_by: 'worker-1', model: 'gpt-5-mini', model_display_name: 'GPT-5 Mini',
        workspace: 'branch', channels: ['main', 'security'], last_post_seq: 4,
      }),
      m('narrator', 'narrator', 'waiting', { added_by: 'coordinator' }),
      m('monitor', 'monitor', 'stopped', { added_by: 'coordinator', last_read_seq: 2 }),
    ],
    ...overrides,
  }
}

const msg = (
  seq: number, agent: string, channel: string, text: string, time: string,
  mentions: string[] = [], channel_mentions: string[] = [],
): SwarmBoardMessage => ({ seq, agent, channel, text, mentions, channel_mentions, broadcast: false, time })

const makeBoardMessages = (): SwarmBoardMessage[] => [
  msg(1, 'coordinator', 'main', '@worker-1 Audit token verification and report back.', '2026-11-21 07:01:10', ['worker-1']),
  msg(2, 'monitor', 'main', '@worker-1 [stall] Waiting on #1 status check.', '2026-11-21 07:02:15', ['worker-1']),
  msg(3, 'worker-1', 'security', '@#security Found unsigned refresh fallback; spawned @helper-1.', '2026-11-21 07:03:20', ['helper-1'], ['security']),
  msg(4, 'helper-1', 'main', '@worker-1 [done] Verified fix for #3 across all session stores.', '2026-11-21 07:04:45', ['worker-1']),
]

const emitJsonEvent = (sock: EventEmitter, type: string, payload: Record<string, unknown>) =>
  sock.emit('data', `${JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, payload } })}\n`)

const makeSwarmRpc = (
  status: SwarmStatusSnapshot = makeSwarmStatus(),
  messages: SwarmBoardMessage[] = makeBoardMessages(),
) => vi.fn(async (method: string) => {
  if (method === 'swarm.status') return status
  if (method === 'swarm.board') return { head: messages.at(-1)?.seq ?? 0, messages }
  return { ok: true }
})

describe('Native Swarm TUI', () => {
  afterEach(() => {
    turnController.fullReset()
    resetOverlayState()
    resetSideQuestionStore()
    resetSwarmStore()
    resetUiState()
  })

  it('keeps xerxes/src/ui strictly protocol-independent with zero imports from src/swarm', () => {
    const uiRoot = resolve(import.meta.dirname, '..')
    const offenders = collectUiSourceFiles(uiRoot)
      .filter(f => !f.endsWith('nativeSwarmUi.test.ts'))
      .filter(f => /(?:from|import)\s+['"][^'"]*\/swarm(?:\/|['"])/.test(readFileSync(f, 'utf8')))
    expect(offenders).toEqual([])
  })

  it('preserves OverlayState.swarm and OverlayState.sideQuestion across turn completion, error, and resetFlowOverlays while blocking background hotkeys', () => {
    patchOverlayState({
      swarm: true, sideQuestion: true,
      approval: { command: 'ExecCommand', description: 'Run check', requestId: 'perm-1' },
      clarify: { choices: ['yes'], question: 'Continue?', requestId: 'clarify-1', source: 'agent' },
      confirm: { title: 'Confirm', detail: 'Proceed?', onConfirm: () => undefined },
    })
    expect(OVERLAY_BLOCKS_BACKGROUND_HOTKEYS.swarm).toBe(true)
    expect(OVERLAY_BLOCKS_BACKGROUND_HOTKEYS.sideQuestion).toBe(true)
    expect(overlayBlocksBackgroundHotkeys(getOverlayState())).toBe(true)

    resetFlowOverlays()
    expect(getOverlayState()).toMatchObject({ swarm: true, sideQuestion: true, approval: null, clarify: null, confirm: null })

    turnController.startMessage(); turnController.recordMessageComplete({})
    expect(getOverlayState()).toMatchObject({ swarm: true, sideQuestion: true })

    turnController.startMessage(); turnController.recordError()
    expect(getOverlayState()).toMatchObject({ swarm: true, sideQuestion: true })
  })

  it('wires GatewayClient v35 swarm.* RPC helpers and live swarm_event stream updates per session', async () => {
    const { client, calls, priv } = makeRawClient('tui:tab-1', (method, params) => {
      if (method === 'swarm.status') return makeSwarmStatus()
      if (method === 'swarm.board') return { head: 4, messages: makeBoardMessages() }
      if (method === 'swarm.post') return { status: 'posted', seq: 5, channel: String(params.channel ?? 'main') }
      if (method === 'swarm.kill') return { status: 'killed', killed: ['worker-1'] }
      if (method === 'swarm.model') return { status: 'switched', name: 'helper-1', model: 'claude-opus-4-1' }
      if (method === 'swarm.activate') return { ok: true, active: true, prompt_overlay: '<swarm>' }
      return { ok: true }
    }, '/fixture/gateway-project')
    priv.rememberSessionKey('s1', 'daemon:s1')

    const status = await client.swarmStatus({ session_id: 's1' })
    expect(status.title).toBe('Auth Audit Swarm'); expect(status.members).toHaveLength(5)
    const board = await client.swarmBoard({ session_id: 's1', since: 1, limit: 20, channel: 'security' })
    expect(board.head).toBe(4); expect(board.messages).toHaveLength(4)
    expect(await client.swarmPost({ session_id: 's1', text: ' focus on refresh tokens ', as_feedback: true }))
      .toEqual({ status: 'posted', seq: 5, channel: 'main' })
    expect((await client.swarmKill({ session_id: 's1', name: 'worker-1' })).killed).toEqual(['worker-1'])
    expect(await client.swarmModel({ session_id: 's1', name: 'helper-1', model: 'claude-opus-4-1' }))
      .toMatchObject({ status: 'switched', name: 'helper-1', model: 'claude-opus-4-1' })
    expect(await client.swarmActivate({ session_id: 's1', enabled: true })).toMatchObject({ ok: true, active: true })

    expect(calls.map(c => c.method)).toEqual(['swarm.status', 'swarm.board', 'swarm.post', 'swarm.kill', 'swarm.model', 'swarm.activate'])
    expect(calls[1]?.params).toEqual({ session_id: 's1', session_key: 'daemon:s1', since: 1, limit: 20, channel: 'security' })
    expect(calls[2]?.params).toEqual({ session_id: 's1', session_key: 'daemon:s1', text: ' focus on refresh tokens ', as_feedback: true })

    patchUiState({ sid: 's1' })
    const fakeSock = makeFakeSocket()
    attachFakeSocket(client, fakeSock)
    const { handler } = makeGatewayEventHarness({ gw: client })
    client.on('event', (ev: GatewayEvent) => handler(ev))

    emitJsonEvent(fakeSock, 'swarm_event', {
      session_id: 's1', kind: 'message_posted', head: 6,
      status: makeSwarmStatus({ head: 6, title: 'Live Updated Swarm' }),
      message: msg(6, 'worker-1', 'main', '@coordinator [done] Completed audit.', '2026-11-21 07:06:00', ['coordinator']),
    })
    expect(getActiveSwarmSlice().status?.title).toBe('Live Updated Swarm')
    expect(getActiveSwarmSlice().head).toBe(6)
    expect(getActiveSwarmSlice().messages.map(m => m.seq)).toEqual([6])

    emitJsonEvent(fakeSock, 'swarm_event', {
      session_id: 'other-session', kind: 'titled', head: 99,
      status: makeSwarmStatus({ session_id: 'other-session', head: 99, title: 'Foreign Swarm' }),
    })
    expect(getActiveSwarmSlice().status?.title).toBe('Live Updated Swarm')
    expect(getActiveSwarmSlice().head).toBe(6)
  })

  it('handles /immortals (and /swarm alias) board, status, channels, stop, kill, and <task> without erasing transcript', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn(async (method: string) => {
      if (method === 'swarm.status') return makeSwarmStatus()
      if (method === 'swarm.board') return { head: 4, messages: makeBoardMessages() }
      if (method === 'swarm.kill') return { status: 'killed', killed: ['worker-1', 'helper-1'] }
      if (method === 'swarm.activate') return { ok: true, active: true }
      return { ok: true }
    })
    const { context, getHistoryItems, pages, resetVisibleHistory, send, setHistoryItems, sys } =
      makeSlashFixture(request, null, [{ role: 'user', text: 'Existing user message' }])
    const runSlash = createSlashHandler(context)

    runSlash('/immortals'); await flushMicrotasks()
    expect(getOverlayState().swarm).toBe(true)
    expect(request).toHaveBeenCalledWith('swarm.status', { session_id: 's1' }, { reportError: false })
    expect(request).toHaveBeenCalledWith('swarm.board', { session_id: 's1', limit: 100 }, { reportError: false })
    expect(resetVisibleHistory).not.toHaveBeenCalled()
    expect(setHistoryItems).not.toHaveBeenCalled()
    expect(getHistoryItems()).toEqual([{ role: 'user', text: 'Existing user message' }])

    patchOverlayState({ swarm: false })
    runSlash('/swarm board'); await flushMicrotasks()
    expect(getOverlayState().swarm).toBe(true)

    runSlash('/immortals status'); await flushMicrotasks()
    expect(pages.at(-1)?.title).toBe('Immortals')
    expect(pages.at(-1)?.text).toContain('Auth Audit Swarm')
    expect(pages.at(-1)?.text).toContain('@helper-1 [waiting] (worker · by @worker-1)')

    runSlash('/immortals channels'); await flushMicrotasks()
    expect(pages.at(-1)?.title).toBe('Immortals Channels')
    expect(pages.at(-1)?.text).toContain('#legacy [archived]')

    runSlash('/immortals stop'); await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'all' })
    expect(sys.at(-1)).toContain('Killed Immortals members: @worker-1, @helper-1')

    runSlash('/immortals kill')
    expect(sys.at(-1)).toBe('usage: /immortals kill <name|all>')

    runSlash('/swarm kill worker-1'); await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'worker-1' })

    runSlash('/immortals Audit the authentication layer in parallel'); await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.activate', { session_id: 's1', enabled: true })
    expect(send).toEqual(['/immortals Audit the authentication layer in parallel'])
    expect(resetVisibleHistory).not.toHaveBeenCalled()

    patchUiState({ sid: 's1', busy: true, busyInputMode: 'steer' })
    setHistoryItems(prev => [...prev, { kind: 'slash', role: 'system', text: '/immortals do it parallel' }])
    runSlash('/immortals do it parallel'); await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('session.steer', { session_id: 's1', text: '/immortals do it parallel' })
    expect(getHistoryItems().at(-1)).toEqual({ role: 'user', text: '/immortals do it parallel' })
    expect(send).toEqual(['/immortals Audit the authentication layer in parallel'])
    patchUiState({ busy: false })
  })

  it('completes /immortals (and legacy /swarm) subcommands and live workers without hijacking multi-word task prompts', () => {
    patchUiState({ sid: 's1' })
    applySwarmStatus(makeSwarmStatus(), 's1')
    expect(completionRequestForInput('/immortals bo')).toEqual({ method: 'complete.slash', params: { text: '/immortals bo' }, replaceFrom: 1 })
    expect(tuiSlashCompletions('/immortals bo', null).map(c => c.text)).toEqual(['/immortals board'])
    expect(tuiSlashCompletions('/immortals kill ', null).map(c => c.text)).toContain('/immortals kill worker-1')
    expect(tuiSlashCompletions('/swarm bo', null).map(c => c.text)).toEqual(['/swarm board'])
    expect(tuiSlashCompletions('/swarm kill ', null).map(c => c.text)).toContain('/swarm kill worker-1')
    expect(completionRequestForInput('/immortals Refactor all auth handlers across packages')).toBeNull()
    expect(completionRequestForInput('/swarm Refactor all auth handlers across packages')).toBeNull()
  })

  it('formats sidecar://immortals/board and legacy sidecar://swarm/swarm_board Markdown links, tool start summaries, and live SessionHeader badge', async () => {
    const rawMd = 'Immortals launched.\n\n[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'
    expect(formatSwarmMarkdownHint(rawMd)).toEqual({ hasSwarmBoardLink: true, content: 'Immortals launched.' })
    expect(formatSwarmMarkdownHint('Swarm launched.\n\n[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)'))
      .toEqual({ hasSwarmBoardLink: true, content: 'Swarm launched.' })

    expect(tokenizeSwarmMessageText('@worker-1 [done] Fixed #3 on @#security @all')).toEqual([
      { kind: 'mention', value: '@worker-1' }, { kind: 'text', value: ' ' }, { kind: 'done', value: '[done]' },
      { kind: 'text', value: ' Fixed ' }, { kind: 'seq_ref', value: '#3' }, { kind: 'text', value: ' on ' },
      { kind: 'channel_mention', value: '@#security' }, { kind: 'text', value: ' ' }, { kind: 'broadcast', value: '@all' },
    ])
    expect(tokenizeSwarmMessageText('✓ done all checks')).toEqual([{ kind: 'done', value: '✓ done' }, { kind: 'text', value: ' all checks' }])
    expect(formatSwarmTimeShort('2026-11-21 07:04:45')).toBe('07:04')
    expect(formatSwarmRelativeTime('2026-12-06T01:52:00Z', Date.parse('2026-12-06T01:54:00Z'))).toBe('2m ago')
    expect(summarizeSwarmModels(makeSwarmStatus().members)).toBe('Claude Sonnet 4.5 · GPT-5 Mini')
    expect(summarizeSwarmModels(makeSwarmStatus().members.map(mb => ({ ...mb, model_display_name: 'Claude Sonnet 4.5' })))).toBe('all on Claude Sonnet 4.5')
    expect(parseSwarmOverview(makeSwarmStatus(), makeBoardMessages())).toMatchObject({
      goalTitle: 'Live Progress', subtitle: '2 active slices on track', doneTasks: 1, totalTasks: 2,
    })
    const synthOverview = resolveSwarmOverview(makeSwarmStatus({ overview: null }), makeBoardMessages())
    expect(synthOverview.goalTitle).toBe('Auth Audit Swarm')
    expect(synthOverview.threads[0]?.title).toBe('Workers')
    expect(resolveSwarmOverview(makeSwarmStatus({ active: false, head: 0, members: [], overview: null }), []).subtitle).toContain('Run /immortals')
    expect(filterSwarmMessages(makeBoardMessages(), '*', 'unsigned').map(x => x.seq)).toEqual([3])

    expect(summarizeToolStartDisplay('swarm', '', JSON.stringify({ action: 'add', name: 'auditor', n: 3 }))).toEqual({ context: 'add @auditor-1..3' })
    expect(summarizeToolStartDisplay('read_board', '', JSON.stringify({ since: 12 }))).toEqual({ context: 'since #12' })
    expect(summarizeToolStartDisplay('swarm_wait', '', JSON.stringify({ since: 4, mentions_only: false }))).toEqual({ context: 'since #4 · all posts' })

    patchUiState({ sid: 's1' })
    await withScreen(
      createElement(
        'box', { flexDirection: 'column', width: '100%' },
        createElement(SessionHeader, { sessionId: 's1', sessionTitle: 'Audit Chat', t: DEFAULT_THEME }),
        createElement(MessageLine, { cols: 100, msg: { role: 'assistant', text: rawMd }, t: DEFAULT_THEME }),
      ),
      async ({ screen }) => {
        expectFrame(screen, [SWARM_BOARD_TUI_HINT], ['sidecar://', 'Auth Audit Swarm'])
        act(() => { applySwarmStatus(makeSwarmStatus(), 's1') })
        await settle(screen)
        expectFrame(screen, ['Auth Audit Swarm', '1 working · 3 waiting · #4 · /immortals'])
      },
      { width: 110, height: 20 },
    )
  })

  it.each([[130, 38], [80, 24], [40, 18]])('renders Screenshot #4 Immortals board sections cleanly with graceful degradation at %ix%i', async (width, height) => {
    patchUiState({ sid: 's1' }); patchOverlayState({ swarm: true })
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        expectFrame(screen, ['✦ Xerxes', '[follow: on]', 'Posts · 4 total', '#4', 'Esc close'], ['╭'])
        if (width >= 120 && height >= 30) {
          expectFrame(screen, [
            'Immortals board "Auth Audit Swarm" · 4 posts · [follow: on]', 'Overview · 1 of 2 tasks done',
            'Live Progress', '2 active slices on track', '▓▓▓▓▓',
            'Roster · 5 members, 3 waiting · Claude Sonnet 4.5 · GPT-5 Mini', 'coordinator ♛', 'worker-1',
            'Reading src/auth/token.', '#main', '#legacy [archived]', 'Posts · 4 total · rows 1-4 of 4',
            'Message · #4 helper-1 · 07:04:45', '[done]', 'Post 4/4 (seq #4 by helper-1 at 07:04:45', 'tab switch pane',
          ], ['x stop'])
        } else if (width >= 80 && height >= 24) {
          expectFrame(screen, [
            'Immortals board "Auth Audit', 'Overview · 1 of 2 tasks done', 'Roster · 5 members, 3 waiting',
            'Message · #4 helper-1 · 07:04:45', 'Post 4/4 (seq #4 by helper-1',
          ])
        } else {
          expectFrame(screen, ['tab pane · Esc close'])
          await pressKey(screen, '2')
          expectFrame(screen, ['Roster · 5 members', 'worker-1'])
          await pressKey(screen, '3')
          await waitForFrame(screen, f => f.includes('Overview · 1 of 2 tasks done') && f.includes('Live Progress'))
        }
      },
      { width, height, rpc: makeSwarmRpc(), services: { gw: new EventEmitter() as never } },
    )
  })

  it('renders full-screen 4-section empty SwarmOverlay on solid opaque canvas (even under transparent theme) with zero empty void or clipped footer', async () => {
    patchUiState({ sid: 's1' }); patchOverlayState({ swarm: true })
    const rpc = makeSwarmRpc(makeSwarmStatus({ active: false, head: 0, members: [], overview: null, channels: [] }), [])
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's1', t: themeForAppearance(DARK_THEME, 'transparent') }),
      async ({ screen }) => {
        await settle(screen, 5)
        const frame = expectFrame(screen, [
          '✦ Xerxes', 'Overview · idle', 'Roster · 0 members', 'Posts · 0 total',
          'Message · none selected', 'No post selected yet. Press i to post to the board.', 'Esc close',
        ], ['╭', '...'])
        const lines = frame.replace(/\n$/, '').split('\n')
        expect(lines).toHaveLength(38)
        expect(lines[35]).toContain('No posts yet')
        expect(lines[36]).toContain('Esc close')
        expect(lines[37]?.trim()).toBe('')
      },
      { width: 130, height: 38, rpc, services: { gw: new EventEmitter() as never } },
    )
  })

  it('shortens home cwd to ~/ in TopIdentityBar, closes on Alt+S, and rehydrates resumed sessions cleanly without stale 0 posts', async () => {
    const repoUnderHome = join(homedir(), 'Documents', 'Projects', 'Xerxes-Agents')
    patchUiState({ sid: 's-resumed', info: { cwd: repoUnderHome } as never })
    patchOverlayState({ swarm: true })
    applySwarmStatus(makeSwarmStatus({ session_id: 's-resumed', title: 'Stale', head: 0, members: [], overview: null }), 's-resumed')
    const rpc = makeSwarmRpc(makeSwarmStatus({ session_id: 's-resumed', title: 'Resumed Immortals Run', head: 4 }))
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's-resumed', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        expectFrame(screen, [
          '✦ Xerxes ~/Documents/Projects/Xerxes-Agents',
          'Immortals board "Resumed Immortals Run" · 4 posts · [follow: on]',
          'Posts · 4 total · rows 1-4 of 4', 'Message · #4 helper-1 · 07:04:45',
        ], [homedir()])
        expect(rpc).toHaveBeenCalledWith('swarm.status', { session_id: 's-resumed' }, { reportError: false })
        expect(rpc).toHaveBeenCalledWith('swarm.board', { session_id: 's-resumed', limit: 100 }, { reportError: false })
        await pressKey(screen, 's', { meta: true })
        expect(getOverlayState().swarm).toBe(false)
      },
      { width: 130, height: 38, rpc, services: { gw: new EventEmitter() as never } },
    )
  })

  it('hides the channel strip when only #main exists', async () => {
    patchUiState({ sid: 's1' }); patchOverlayState({ swarm: true })
    const rpc = makeSwarmRpc(
      makeSwarmStatus({ channels: [{ name: 'main', topic: 'Main board', created_by: 'coordinator', archived: false, subscriber_count: 5 }] }),
      makeBoardMessages().filter(x => x.channel === 'main'),
    )
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        expectFrame(screen, ['Posts · 3 total · rows 1-3 of 3'], ['#main', '[archived]', '[ ] channel'])
      },
      { width: 110, height: 28, rpc, services: { gw: new EventEmitter() as never } },
    )
  })

  it('supports follow mode, filter, zoom, channel tabs, @mention completion, narrator feedback, Roster Enter inspector, model switch, kill guard, and Esc restoration', async () => {
    patchUiState({ sid: 's1' }); patchOverlayState({ swarm: true })
    let currentStatus = makeSwarmStatus()
    const messages = makeBoardMessages()
    const gwEmitter = new EventEmitter()
    const rpc = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      if (method === 'swarm.status') return currentStatus
      if (method === 'swarm.board') return { head: messages.at(-1)?.seq ?? 0, messages }
      if (method === 'swarm.inspect') {
        return {
          ok: true, session_id: 's1', member: currentStatus.members.find(x => x.name === params.name) ?? currentStatus.members[1],
          conversation_id: `s1:swarm:${String(params.name)}`, total_messages: 2,
          activity: {
            phase: 'tool', summary: 'Running ReadFile on src/auth/token.ts', recent_tools: [],
            active_tools: [{ id: 't1', name: 'ReadFile', summary: 'src/auth/token.ts', status: 'running', started_at: '2026-11-21T07:05:00Z' }],
            live_text_preview: 'Checking JWT signature verification path',
          },
          messages: [
            { index: 0, role: 'user', text: 'Audit token verification and report back.' },
            { index: 1, role: 'assistant', text: 'Inspecting token verifier now.' },
          ],
        }
      }
      if (method === 'swarm.post') {
        const nextSeq = messages.length + 1
        messages.push(msg(nextSeq, 'user', String(params.channel ?? 'main'),
          params.as_feedback ? `@narrator user feedback: ${String(params.text)}` : String(params.text ?? ''),
          '2026-11-21 07:08:00', params.as_feedback ? ['narrator'] : []))
        currentStatus = { ...currentStatus, head: nextSeq }
        return { status: 'posted', seq: nextSeq, channel: String(params.channel ?? 'main') }
      }
      if (method === 'swarm.kill') {
        const target = String(params.name ?? '')
        currentStatus = { ...currentStatus, members: currentStatus.members.map(x => x.name === target ? { ...x, state: 'killed', killed: true } : x) }
        return { status: 'killed', killed: [target] }
      }
      if (method === 'swarm.model') return { status: 'switched', name: params.name, model: params.model }
      return { ok: true }
    })

    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        expectFrame(screen, ['Auth Audit Swarm', '[follow: on]'])

        await pressKey(screen, 'f'); expectFrame(screen, ['[follow: off]'])
        await pressKey(screen, 'f'); expectFrame(screen, ['[follow: on]'])

        act(() => {
          gwEmitter.emit('swarm_event', {
            type: 'swarm_event',
            payload: { session_id: 's1', kind: 'message_posted', head: 5, message: msg(5, 'worker-1', 'main', '@coordinator ✓ done live follow check', '2026-11-21 07:05:10', ['coordinator']) },
          })
        })
        await settle(screen)
        expectFrame(screen, ['Message · #5 worker-1 · 07:05:10', 'Post 5/5 (seq #5 by worker-1'])

        await pressKey(screen, 'z')
        expectFrame(screen, ['Message · #5 worker-1 · 07:05:10 · zoomed', 'Esc back'])
        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(true)
        expectFrame(screen, ['Posts · 5 total'])

        await pressKeys(screen, ['p', { type: 'unsigned' }, 'RETURN'])
        expectFrame(screen, ['Posts · 1 total · rows 1-1 of 1 · filter "unsigned"'])
        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(true); expectFrame(screen, ['Posts · 5 total'])

        await pressKey(screen, ']')
        expectFrame(screen, ['#main', 'Message · #5 worker-1', 'done live follow check'], ['Found unsigned refresh fallback'])
        await pressKey(screen, ']'); expectFrame(screen, ['No messages in #legacy yet.'])
        await pressKey(screen, 'i'); expectFrame(screen, ['Channel #legacy is archived'])
        await pressKey(screen, '['); expectFrame(screen, ['Posts · 4 total · rows 1-4 of 4 · #main'])

        await pressKey(screen, 'i')
        const composeFrame = expectFrame(screen, ['Message #main', 'Mentions: @all', 'Message #main — type @ to mention…'], ['█essage'])
        expect(composeFrame.replace(/\n$/, '').split('\n').at(-1)?.trim()).toBe('')
        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(true); expectFrame(screen, [], ['Message #main (Enter post'])

        await pressKeys(screen, ['i', { type: '@wor' }])
        expectFrame(screen, ['Tab complete: @worker-1'])
        await pressKeys(screen, ['TAB', { type: 'check session expiry' }, 'RETURN'])
        await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.post', { session_id: 's1', text: '@worker-1 check session expiry', channel: 'main' }, { reportError: false })

        await pressKey(screen, 'n'); expectFrame(screen, ['Feedback to @narrator'])
        await pressKeys(screen, [{ type: 'group findings by severity' }, 'RETURN'])
        await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.post', { session_id: 's1', text: 'group findings by severity', as_feedback: true }, { reportError: false })

        await pressKey(screen, 'TAB'); expectFrame(screen, ['focused'])
        await pressKeys(screen, [{ arrow: 'right' }]); expectFrame(screen, ['x stop'])
        await pressKey(screen, 'RETURN'); await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.inspect', { session_id: 's1', name: 'worker-1', limit: 60 }, { reportError: false })
        expectFrame(screen, ['← Roster · @worker-1', 'Running ReadFile on src/auth/token.ts', 'Inspecting token verifier now.'])

        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(true); expectFrame(screen, [], ['← Roster · @worker-1'])

        await pressKey(screen, 'x'); await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'worker-1' }, { reportError: false })

        await pressKeys(screen, [{ arrow: 'right' }, 'm'])
        expectFrame(screen, ['Switch model for @helper-1'])
        await pressKeys(screen, [{ type: 'claude-opus-4-1' }, 'RETURN']); await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.model', { session_id: 's1', name: 'helper-1', model: 'claude-opus-4-1' }, { reportError: false })

        await pressKeys(screen, [{ arrow: 'right' }])
        const killCallsBeforeGuard = rpc.mock.calls.filter(([method]) => method === 'swarm.kill').length
        await pressKey(screen, 'x')
        expectFrame(screen, ['Confirm killing narrator @narrator?'])
        expect(rpc.mock.calls.filter(([method]) => method === 'swarm.kill')).toHaveLength(killCallsBeforeGuard)

        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(true); expectFrame(screen, [], ['Confirm killing narrator @narrator?'])

        await pressKeys(screen, ['x', 'y']); await settle(screen, 5)
        expect(rpc).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'narrator' }, { reportError: false })

        await pressEscape(screen)
        expect(getOverlayState().swarm).toBe(false)
      },
      { width: 132, height: 38, rpc, services: { gw: gwEmitter as never } },
    )
  })

  it('scrolls long chronological message boards smoothly with Up/Down, Ctrl+B/Ctrl+F paging, Home, and End', async () => {
    patchUiState({ sid: 's1' }); patchOverlayState({ swarm: true })
    const manyMessages = Array.from({ length: 24 }, (_, idx) =>
      msg(idx + 1, idx % 2 === 0 ? 'worker-1' : 'helper-1', 'main', `@coordinator Progress update item-${idx + 1}`, '2026-11-21 07:10:00', ['coordinator']),
    )
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        expectFrame(screen, ['Progress update item-24', '[follow: on]'])
        await pressKey(screen, 'b', { ctrl: true })
        expectFrame(screen, ['[follow: off]', /Post \d+\/24/], ['Post 24/24'])
        await pressKey(screen, 'HOME')
        expectFrame(screen, ['Progress update item-1', 'Post 1/24'])
        await pressKey(screen, 'END')
        expectFrame(screen, ['Progress update item-24', '[follow: on]', 'Post 24/24'])
      },
      { width: 120, height: 26, rpc: makeSwarmRpc(makeSwarmStatus({ head: 24, overview: null }), manyMessages), services: { gw: new EventEmitter() as never } },
    )
  })

  it('wires GatewayClient.sideQuestion, GatewayClient.swarmInspect, live btw_event streaming, and /btw + /side slash commands without touching main transcript', async () => {
    const { client, calls, priv } = makeRawClient('tui:tab-1', (method, params) => {
      if (method === 'session.side_question') {
        return {
          ok: true, request_id: String(params.request_id ?? 'req-1'), session_id: 's1',
          question: String(params.question ?? ''), answer: 'normalizeEventType converts PascalCase bridge aliases to snake_case.',
          model: 'claude-sonnet-4-5',
        }
      }
      if (method === 'swarm.inspect') {
        return {
          ok: true, session_id: 's1', member: makeSwarmStatus().members[1], conversation_id: 's1:swarm:worker-1',
          activity: { phase: 'thinking', summary: 'Thinking…', active_tools: [], recent_tools: [] },
          messages: [{ index: 0, role: 'user', text: 'Audit auth' }], total_messages: 1,
        }
      }
      return { ok: true }
    }, '/fixture/gateway-project')
    priv.rememberSessionKey('s1', 'daemon:s1')

    expect(await client.sideQuestion({
      session_id: 's1', request_id: 'req-42', question: 'What does normalizeEventType do?',
      history: [{ role: 'user', content: 'Earlier q' }, { role: 'assistant', content: 'Earlier a' }],
    })).toEqual({
      ok: true, request_id: 'req-42', session_id: 's1', question: 'What does normalizeEventType do?',
      answer: 'normalizeEventType converts PascalCase bridge aliases to snake_case.', model: 'claude-sonnet-4-5',
    })

    const inspected = await client.swarmInspect({ session_id: 's1', name: 'worker-1', limit: 40 })
    expect(inspected).toMatchObject({ member: { name: 'worker-1' }, activity: { phase: 'thinking' }, total_messages: 1 })
    expect(calls).toEqual([
      {
        method: 'session.side_question',
        params: {
          session_id: 's1', session_key: 'daemon:s1', request_id: 'req-42', question: 'What does normalizeEventType do?',
          history: [{ role: 'user', content: 'Earlier q' }, { role: 'assistant', content: 'Earlier a' }],
        },
      },
      { method: 'swarm.inspect', params: { session_id: 's1', session_key: 'daemon:s1', name: 'worker-1', limit: 40 } },
    ])

    patchUiState({ sid: 's1', busy: true })
    const fakeSock = makeFakeSocket()
    attachFakeSocket(client, fakeSock)
    const { appended, handler, setHistoryItems } = makeGatewayEventHarness({ gw: client })
    client.on('event', (ev: GatewayEvent) => handler(ev))

    for (const payload of [
      { session_id: 's1', request_id: 'live-1', kind: 'begin', question: 'Why is turnActive unchanged?', model: 'claude-sonnet-4-5' },
      { session_id: 's1', request_id: 'live-1', kind: 'delta', delta: 'Because side questions ' },
      { session_id: 's1', request_id: 'live-1', kind: 'delta', delta: 'fork a read-only snapshot.' },
      { session_id: 's1', request_id: 'live-1', kind: 'end', answer: 'Because side questions fork a read-only snapshot.', model: 'claude-sonnet-4-5' },
    ]) emitJsonEvent(fakeSock, 'btw_event', payload)

    expect(getActiveSideQuestionSlice().entries).toEqual([
      expect.objectContaining({
        requestId: 'live-1', question: 'Why is turnActive unchanged?',
        answer: 'Because side questions fork a read-only snapshot.', model: 'claude-sonnet-4-5', status: 'done',
      }),
    ])
    expect(appended).toEqual([]); expect(setHistoryItems).not.toHaveBeenCalled()

    resetSideQuestionStore(); resetOverlayState()
    const slashCalls: Array<{ method: string; params: Record<string, unknown> }> = []
    const slashRpc = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      slashCalls.push({ method, params })
      return {
        ok: true, request_id: String(params.request_id ?? 'r1'), session_id: 's1',
        question: String(params.question ?? ''), answer: `Answered: ${String(params.question ?? '')}`, model: 'gpt-5-mini',
      }
    })
    const slashFixture = makeSlashFixture(slashRpc, null, [{ role: 'user', text: 'Existing user message' }])
    const runSlash = createSlashHandler(slashFixture.context)

    runSlash('/btw')
    expect(getOverlayState().sideQuestion).toBe(true); expect(slashCalls).toHaveLength(0)
    expect(slashFixture.resetVisibleHistory).not.toHaveBeenCalled(); expect(slashFixture.setHistoryItems).not.toHaveBeenCalled()

    runSlash('/btw What is QUEUE_BYPASS_METHODS?'); await flushMicrotasks()
    expect(slashCalls).toHaveLength(1)
    expect(slashCalls[0]).toMatchObject({ method: 'session.side_question', params: { session_id: 's1', question: 'What is QUEUE_BYPASS_METHODS?' } })

    runSlash('/side Is it read-only?'); await flushMicrotasks()
    expect(slashCalls).toHaveLength(2)
    expect(slashCalls[1]?.params).toMatchObject({
      session_id: 's1', question: 'Is it read-only?',
      history: [
        { role: 'user', content: 'What is QUEUE_BYPASS_METHODS?' },
        { role: 'assistant', content: 'Answered: What is QUEUE_BYPASS_METHODS?' },
      ],
    })
    expect(slashFixture.getHistoryItems()).toEqual([{ role: 'user', text: 'Existing user message' }])
  })

  it('renders SideQuestionOverlay with live btw_event deltas, interactive follow-ups, c to clear, and non-destructive Esc while busy', async () => {
    patchUiState({ sid: 's1', busy: true }); patchOverlayState({ sideQuestion: true })
    const gwEmitter = new EventEmitter()
    let resolveRpc: ((value: Record<string, unknown>) => void) | null = null
    const rpc = vi.fn((method: string, params: Record<string, unknown> = {}) => {
      if (method === 'session.side_question') {
        const reqId = String(params.request_id ?? 'req-stream')
        queueMicrotask(() => {
          gwEmitter.emit('btw_event', { type: 'btw_event', payload: { session_id: 's1', request_id: reqId, kind: 'begin', question: String(params.question ?? '') } })
          gwEmitter.emit('btw_event', { type: 'btw_event', payload: { session_id: 's1', request_id: reqId, kind: 'delta', delta: 'Streaming live aside delta…' } })
        })
        return new Promise<Record<string, unknown>>(res => { resolveRpc = res })
      }
      return Promise.resolve({ ok: true })
    })

    await withGateway(
      createElement(SideQuestionOverlay, { sessionId: 's1', t: DARK_THEME }),
      async ({ screen }) => {
        expectFrame(screen, ['Side Question', 'main turn running'])
        await typeText(screen, 'Where are slash commands defined?')
        await pressKey(screen, 'RETURN')
        await waitForFrame(screen, f => f.includes('Where are slash commands defined?') && f.includes('Streaming live aside delta…'))

        await act(async () => {
          resolveRpc?.({
            ok: true, request_id: String(rpc.mock.calls[0]?.[1]?.request_id ?? ''), session_id: 's1',
            question: 'Where are slash commands defined?', answer: 'In xerxes/src/bridge/commands.ts.', model: 'claude-sonnet-4-5',
          })
          await flushMicrotasks()
        })
        await waitForFrame(screen, 'In xerxes/src/bridge/commands.ts.')

        await pressKeys(screen, ['i', { type: 'Unsent follow-up' }])
        expectFrame(screen, ['Esc back'])
        await pressEscape(screen)
        await waitForFrame(screen, 'Esc close')
        await pressKey(screen, 'i'); expectFrame(screen, ['Unsent follow-up'])
        await pressEscape(screen)
        await waitForFrame(screen, 'Esc close')

        await pressKey(screen, 'c')
        expect(getActiveSideQuestionSlice().entries).toEqual([])
        expectFrame(screen, ['Ephemeral side thread'])

        await pressEscape(screen)
        expect(getOverlayState().sideQuestion).toBe(false)
        expect(rpc.mock.calls.some(([method]) => method === 'turn.cancel' || method === 'cancel')).toBe(false)
      },
      { width: 100, height: 28, rpc, services: { gw: gwEmitter as never } },
    )
  })

  it('renders Markdown headings, bullets, and tables cleanly in the SwarmOverlay Message pane', async () => {
    patchUiState({ sid: 's-md' }); patchOverlayState({ swarm: true })
    const mdMessages = [msg(1, 'worker-1', 'main', '## Audit Findings\n- Fixed `token.ts`\n\n| Check | Status |\n|---|---|\n| JWT | Pass |', '2026-11-21 07:06:00')]
    await withGateway(
      createElement(SwarmOverlay, { sessionId: 's-md', t: DARK_THEME }),
      async ({ screen }) => {
        await settle(screen, 5)
        await waitForFrame(screen, frame => frame.includes('Audit Findings') && frame.includes('╭─'))
        expectFrame(screen, ['Audit Findings', '• Fixed token.ts', 'JWT', '╭─'], ['## Audit Findings', '|---|---|'])
      },
      { width: 132, height: 38, rpc: makeSwarmRpc(makeSwarmStatus({ session_id: 's-md', head: 1 }), mdMessages), services: { gw: {} as never } },
    )
  })
})
