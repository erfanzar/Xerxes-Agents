// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { EventEmitter } from 'node:events'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import type { Socket } from 'node:net'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'

import { testRender } from '@opentui/react/test-utils'
import { act, createElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { createSlashHandler } from '../app/createSlashHandler.js'
import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayEventHandlerContext, GatewayServices } from '../app/interfaces.js'
import {
  getOverlayState,
  OVERLAY_BLOCKS_BACKGROUND_HOTKEYS,
  overlayBlocksBackgroundHotkeys,
  patchOverlayState,
  resetFlowOverlays,
  resetOverlayState
} from '../app/overlayStore.js'
import {
  getActiveSideQuestionSlice,
  resetSideQuestionStore
} from '../app/sideQuestionStore.js'
import {
  applySwarmStatus,
  getActiveSwarmSlice,
  resetSwarmStore
} from '../app/swarmStore.js'
import { turnController } from '../app/turnController.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { GatewayClient } from '../gatewayClient.js'
import type {
  GatewayEvent,
  SwarmBoardMessage,
  SwarmStatusSnapshot
} from '../gatewayTypes.js'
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
  tokenizeSwarmMessageText
} from '../lib/swarmFormat.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import { SessionHeader } from '../opentui/appChrome.js'
import { MessageLine } from '../opentui/messageLine.js'
import { SideQuestionOverlay } from '../opentui/sideQuestionOverlay.js'
import { SwarmOverlay } from '../opentui/swarmOverlay.js'
import { DARK_THEME, DEFAULT_THEME, themeForAppearance } from '../theme.js'
import type { Msg, SlashCatalog } from '../types.js'

const flushMicrotasks = async (): Promise<void> => {
  for (let i = 0; i < 5; i += 1) {
    await Promise.resolve()
  }
}

function collectUiSourceFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    const st = statSync(full)
    if (st.isDirectory()) {
      out.push(...collectUiSourceFiles(full))
    } else if (/\.(?:ts|tsx)$/.test(entry)) {
      out.push(full)
    }
  }
  return out
}

function makeSwarmStatus(overrides: Partial<SwarmStatusSnapshot> = {}): SwarmStatusSnapshot {
  return {
    active: true,
    session_id: 's1',
    title: 'Auth Audit Swarm',
    board: 'local',
    open_board: '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)',
    head: 4,
    overview: {
      markdown: '### Live Progress\n- `@worker-1` auditing token validation\n- `@helper-1` checking session store',
      summary: '2 active slices on track',
      author: 'narrator',
      updated_at: '2026-11-21T07:05:00Z'
    },
    channels: [
      { name: 'main', topic: 'Main coordination board', created_by: 'coordinator', archived: false, subscriber_count: 5 },
      { name: 'security', topic: 'Auth findings', created_by: 'coordinator', archived: false, subscriber_count: 2 },
      { name: 'legacy', topic: 'Old notes', created_by: 'coordinator', archived: true, subscriber_count: 1 }
    ],
    members: [
      {
        name: 'coordinator',
        role: 'coordinator',
        model: 'claude-sonnet-4-5',
        model_display_name: 'Claude Sonnet 4.5',
        workspace: 'inherit',
        channels: ['*'],
        state: 'waiting',
        killed: false,
        last_read_seq: 4,
        last_post_seq: 1
      },
      {
        name: 'worker-1',
        role: 'worker',
        added_by: 'coordinator',
        model: 'claude-sonnet-4-5',
        model_display_name: 'Claude Sonnet 4.5',
        workspace: 'share',
        channels: ['main', 'security'],
        state: 'working',
        killed: false,
        current_activity: 'Reading src/auth/token.ts',
        last_read_seq: 3,
        last_post_seq: 3
      },
      {
        name: 'helper-1',
        role: 'worker',
        added_by: 'worker-1',
        model: 'gpt-5-mini',
        model_display_name: 'GPT-5 Mini',
        workspace: 'branch',
        channels: ['main', 'security'],
        state: 'waiting',
        killed: false,
        last_read_seq: 4,
        last_post_seq: 4
      },
      {
        name: 'narrator',
        role: 'narrator',
        added_by: 'coordinator',
        model: 'claude-sonnet-4-5',
        model_display_name: 'Claude Sonnet 4.5',
        workspace: 'inherit',
        channels: ['*'],
        state: 'waiting',
        killed: false,
        last_read_seq: 4
      },
      {
        name: 'monitor',
        role: 'monitor',
        added_by: 'coordinator',
        model: 'claude-sonnet-4-5',
        model_display_name: 'Claude Sonnet 4.5',
        workspace: 'inherit',
        channels: ['*'],
        state: 'stopped',
        killed: false,
        last_read_seq: 2
      }
    ],
    ...overrides
  }
}

function makeBoardMessages(): SwarmBoardMessage[] {
  return [
    {
      seq: 1,
      agent: 'coordinator',
      channel: 'main',
      text: '@worker-1 Audit token verification and report back.',
      mentions: ['worker-1'],
      channel_mentions: [],
      broadcast: false,
      time: '2026-11-21 07:01:10'
    },
    {
      seq: 2,
      agent: 'monitor',
      channel: 'main',
      text: '@worker-1 [stall] Waiting on #1 status check.',
      mentions: ['worker-1'],
      channel_mentions: [],
      broadcast: false,
      time: '2026-11-21 07:02:15'
    },
    {
      seq: 3,
      agent: 'worker-1',
      channel: 'security',
      text: '@#security Found unsigned refresh fallback; spawned @helper-1.',
      mentions: ['helper-1'],
      channel_mentions: ['security'],
      broadcast: false,
      time: '2026-11-21 07:03:20'
    },
    {
      seq: 4,
      agent: 'helper-1',
      channel: 'main',
      text: '@worker-1 [done] Verified fix for #3 across all session stores.',
      mentions: ['worker-1'],
      channel_mentions: [],
      broadcast: false,
      time: '2026-11-21 07:04:45'
    }
  ]
}

function makeSlashFixture(request: ReturnType<typeof vi.fn>, catalog: null | SlashCatalog = null) {
  const sys: string[] = []
  const page: Array<{ text: string; title?: string }> = []
  const send: string[] = []
  let historyItems: Msg[] = [{ role: 'user', text: 'Existing user message' }]
  const setHistoryItems = vi.fn((update: Msg[] | ((items: Msg[]) => Msg[])) => {
    historyItems = typeof update === 'function' ? update(historyItems) : update
  })
  const resetVisibleHistory = vi.fn()

  return {
    context: {
      composer: {
        enqueue: vi.fn(),
        hasSelection: false,
        paste: vi.fn(),
        queueRef: { current: [] },
        selection: {
          captureScrolledRows: vi.fn(),
          clearSelection: vi.fn(),
          copySelection: vi.fn(),
          copySelectionNoClear: vi.fn(),
          getState: vi.fn(),
          shiftAnchor: vi.fn(),
          shiftSelection: vi.fn(),
          version: vi.fn()
        },
        setInput: vi.fn()
      },
      gateway: {
        gw: { request },
        rpc: request
      },
      local: {
        catalog,
        getHistoryItems: vi.fn(() => historyItems),
        getLastUserMsg: vi.fn(() => ''),
        maybeWarn: vi.fn(),
        setCatalog: vi.fn()
      },
      session: {
        closeSession: vi.fn(),
        die: vi.fn(),
        dieWithCode: vi.fn(),
        guardBusySessionSwitch: vi.fn(),
        newLiveSession: vi.fn(),
        newSession: vi.fn(),
        resetVisibleHistory,
        resumeById: vi.fn(),
        setSessionStartedAt: vi.fn()
      },
      slashFlightRef: { current: 0 },
      transcript: {
        dispatch: vi.fn(),
        page: (text: string, title?: string) => page.push({ text, ...(title ? { title } : {}) }),
        panel: vi.fn(),
        send: (text: string) => send.push(text),
        setHistoryItems,
        sys: (text: string) => sys.push(text),
        trimLastExchange: vi.fn((items: Msg[]) => items)
      },
      voice: {
        setVoiceEnabled: vi.fn(),
        setVoiceRecordKey: vi.fn(),
        setVoiceTts: vi.fn()
      }
    } as never,
    getHistoryItems: () => historyItems,
    page,
    resetVisibleHistory,
    send,
    setHistoryItems,
    sys
  }
}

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
    const files = collectUiSourceFiles(uiRoot).filter(f => !f.endsWith('nativeSwarmUi.test.ts'))
    const offenders: string[] = []
    for (const file of files) {
      const content = readFileSync(file, 'utf8')
      if (/(?:from|import)\s+['"][^'"]*\/swarm(?:\/|['"])/.test(content)) {
        offenders.push(file)
      }
    }
    expect(offenders).toEqual([])
  })

  it('preserves OverlayState.swarm and OverlayState.sideQuestion across turn completion, error, and resetFlowOverlays while blocking background hotkeys', () => {
    patchOverlayState({
      swarm: true,
      sideQuestion: true,
      approval: { command: 'ExecCommand', description: 'Run check', requestId: 'perm-1' },
      clarify: { choices: ['yes'], question: 'Continue?', requestId: 'clarify-1', source: 'agent' },
      confirm: { title: 'Confirm', detail: 'Proceed?', onConfirm: () => undefined }
    })

    expect(OVERLAY_BLOCKS_BACKGROUND_HOTKEYS.swarm).toBe(true)
    expect(OVERLAY_BLOCKS_BACKGROUND_HOTKEYS.sideQuestion).toBe(true)
    expect(overlayBlocksBackgroundHotkeys(getOverlayState())).toBe(true)

    resetFlowOverlays()
    expect(getOverlayState().swarm).toBe(true)
    expect(getOverlayState().sideQuestion).toBe(true)
    expect(getOverlayState().approval).toBeNull()
    expect(getOverlayState().clarify).toBeNull()
    expect(getOverlayState().confirm).toBeNull()

    turnController.startMessage()
    turnController.recordMessageComplete({})
    expect(getOverlayState().swarm).toBe(true)
    expect(getOverlayState().sideQuestion).toBe(true)

    turnController.startMessage()
    turnController.recordError()
    expect(getOverlayState().swarm).toBe(true)
    expect(getOverlayState().sideQuestion).toBe(true)
  })

  it('wires GatewayClient v35 swarm.* RPC helpers and live swarm_event stream updates per session', async () => {
    const client = new GatewayClient({ projectDir: process.cwd(), sessionKey: 'tui:tab-1' })
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const internals = client as unknown as {
      rememberSessionKey: (id: string, key: string) => void
      rawRequest: (method: string, params?: Record<string, unknown>) => Promise<Record<string, unknown>>
      attachSocket: (s: Socket) => void
    }
    internals.rememberSessionKey('s1', 'daemon:s1')
    internals.rawRequest = async (method, params = {}) => {
      calls.push({ method, params })
      if (method === 'swarm.status') return makeSwarmStatus() as unknown as Record<string, unknown>
      if (method === 'swarm.board') return { head: 4, messages: makeBoardMessages() }
      if (method === 'swarm.post') return { status: 'posted', seq: 5, channel: String(params.channel ?? 'main') }
      if (method === 'swarm.kill') return { status: 'killed', killed: ['worker-1'] }
      if (method === 'swarm.model') return { status: 'switched', name: 'helper-1', model: 'claude-opus-4-1' }
      if (method === 'swarm.activate') return { ok: true, active: true, prompt_overlay: '<swarm>' }
      return { ok: true }
    }

    const status = await client.swarmStatus({ session_id: 's1' })
    expect(status.title).toBe('Auth Audit Swarm')
    expect(status.members).toHaveLength(5)

    const board = await client.swarmBoard({ session_id: 's1', since: 1, limit: 20, channel: 'security' })
    expect(board.head).toBe(4)
    expect(board.messages).toHaveLength(4)

    const posted = await client.swarmPost({ session_id: 's1', text: ' focus on refresh tokens ', as_feedback: true })
    expect(posted).toEqual({ status: 'posted', seq: 5, channel: 'main' })

    const killed = await client.swarmKill({ session_id: 's1', name: 'worker-1' })
    expect(killed.killed).toEqual(['worker-1'])

    const switched = await client.swarmModel({ session_id: 's1', name: 'helper-1', model: 'claude-opus-4-1' })
    expect(switched).toMatchObject({ status: 'switched', name: 'helper-1', model: 'claude-opus-4-1' })

    const activated = await client.swarmActivate({ session_id: 's1', enabled: true })
    expect(activated).toMatchObject({ ok: true, active: true })

    expect(calls.map(c => c.method)).toEqual([
      'swarm.status',
      'swarm.board',
      'swarm.post',
      'swarm.kill',
      'swarm.model',
      'swarm.activate'
    ])
    expect(calls[1]?.params).toEqual({
      session_id: 's1',
      session_key: 'daemon:s1',
      since: 1,
      limit: 20,
      channel: 'security'
    })
    expect(calls[2]?.params).toEqual({
      session_id: 's1',
      session_key: 'daemon:s1',
      text: ' focus on refresh tokens ',
      as_feedback: true
    })

    // Verify socket event demux -> createGatewayEventHandler -> $swarmStore live update + session isolation.
    patchUiState({ sid: 's1' })
    const emitter = new EventEmitter()
    const fakeSock = Object.assign(emitter, {
      destroy: vi.fn(),
      end: vi.fn(),
      setEncoding: vi.fn(),
      write: vi.fn()
    }) as unknown as Socket
    internals.attachSocket(fakeSock)

    const handler = createGatewayEventHandler({
      composer: { setInput: vi.fn() },
      gateway: { gw: client, rpc: vi.fn().mockResolvedValue(null) },
      session: {
        STARTUP_RESUME_ID: null,
        newSession: vi.fn(),
        recoverSidRef: { current: null },
        resumeById: vi.fn(),
        setCatalog: vi.fn()
      },
      submission: { submitRef: { current: vi.fn() } },
      system: { bellOnComplete: false, stdout: null, sys: vi.fn() },
      transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
      voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
    } as unknown as GatewayEventHandlerContext)
    client.on('event', (ev: GatewayEvent) => handler(ev))

    emitter.emit(
      'data',
      `${JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: {
          type: 'swarm_event',
          payload: {
            session_id: 's1',
            kind: 'message_posted',
            head: 6,
            status: makeSwarmStatus({ head: 6, title: 'Live Updated Swarm' }),
            message: {
              seq: 6,
              agent: 'worker-1',
              channel: 'main',
              text: '@coordinator [done] Completed audit.',
              mentions: ['coordinator'],
              channel_mentions: [],
              broadcast: false,
              time: '2026-11-21 07:06:00'
            }
          }
        }
      })}\n`
    )

    expect(getActiveSwarmSlice().status?.title).toBe('Live Updated Swarm')
    expect(getActiveSwarmSlice().head).toBe(6)
    expect(getActiveSwarmSlice().messages.map(m => m.seq)).toEqual([6])

    // Foreign session event must not clobber s1's active slice.
    emitter.emit(
      'data',
      `${JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: {
          type: 'swarm_event',
          payload: {
            session_id: 'other-session',
            kind: 'titled',
            head: 99,
            status: makeSwarmStatus({ session_id: 'other-session', head: 99, title: 'Foreign Swarm' })
          }
        }
      })}\n`
    )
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

    const { context, getHistoryItems, page, resetVisibleHistory, send, setHistoryItems, sys } = makeSlashFixture(request)
    const runSlash = createSlashHandler(context)

    // 1. Bare /immortals opens overlay and fetches status + board without touching transcript.
    runSlash('/immortals')
    await flushMicrotasks()
    expect(getOverlayState().swarm).toBe(true)
    expect(request).toHaveBeenCalledWith('swarm.status', { session_id: 's1' }, { reportError: false })
    expect(request).toHaveBeenCalledWith('swarm.board', { session_id: 's1', limit: 100 }, { reportError: false })
    expect(resetVisibleHistory).not.toHaveBeenCalled()
    expect(setHistoryItems).not.toHaveBeenCalled()
    expect(getHistoryItems()).toEqual([{ role: 'user', text: 'Existing user message' }])

    // 2. Legacy /swarm board alias also opens overlay cleanly.
    patchOverlayState({ swarm: false })
    runSlash('/swarm board')
    await flushMicrotasks()
    expect(getOverlayState().swarm).toBe(true)

    // 3. /immortals status renders formatted status page.
    runSlash('/immortals status')
    await flushMicrotasks()
    expect(page.at(-1)?.title).toBe('Immortals')
    expect(page.at(-1)?.text).toContain('Auth Audit Swarm')
    expect(page.at(-1)?.text).toContain('@helper-1 [waiting] (worker · by @worker-1)')

    // 4. /immortals channels lists channels including [archived].
    runSlash('/immortals channels')
    await flushMicrotasks()
    expect(page.at(-1)?.title).toBe('Immortals Channels')
    expect(page.at(-1)?.text).toContain('#legacy [archived]')

    // 5. /immortals stop kills 'all'; /swarm kill worker-1 kills 'worker-1'.
    runSlash('/immortals stop')
    await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'all' })
    expect(sys.at(-1)).toContain('Killed Immortals members: @worker-1, @helper-1')

    runSlash('/immortals kill')
    expect(sys.at(-1)).toBe('usage: /immortals kill <name|all>')

    runSlash('/swarm kill worker-1')
    await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.kill', { session_id: 's1', name: 'worker-1' })

    // 6. /immortals <task prompt> calls swarm.activate and preserves the full `/immortals <task>` prompt.
    runSlash('/immortals Audit the authentication layer in parallel')
    await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('swarm.activate', { session_id: 's1', enabled: true })
    expect(send).toEqual(['/immortals Audit the authentication layer in parallel'])
    expect(resetVisibleHistory).not.toHaveBeenCalled()

    // 7. When a turn is busy in steer mode, `/immortals <task>` activates Immortals and steers
    //    with the full `/immortals <task>` text while promoting the slash row to a user row.
    patchUiState({ sid: 's1', busy: true, busyInputMode: 'steer' })
    setHistoryItems(prev => [...prev, { kind: 'slash', role: 'system', text: '/immortals do it parallel' }])
    runSlash('/immortals do it parallel')
    await flushMicrotasks()
    expect(request).toHaveBeenCalledWith('session.steer', { session_id: 's1', text: '/immortals do it parallel' })
    expect(getHistoryItems().at(-1)).toEqual({ role: 'user', text: '/immortals do it parallel' })
    // Did not double-submit via send when steer succeeded.
    expect(send).toEqual(['/immortals Audit the authentication layer in parallel'])
    patchUiState({ busy: false })
  })

  it('completes /immortals (and legacy /swarm) subcommands and live workers without hijacking multi-word task prompts', () => {
    patchUiState({ sid: 's1' })
    applySwarmStatus(makeSwarmStatus(), 's1')

    expect(completionRequestForInput('/immortals bo')).toEqual({
      method: 'complete.slash',
      params: { text: '/immortals bo' },
      replaceFrom: 1
    })
    expect(tuiSlashCompletions('/immortals bo', null).map(c => c.text)).toEqual(['/immortals board'])
    expect(tuiSlashCompletions('/immortals kill ', null).map(c => c.text)).toContain('/immortals kill worker-1')
    expect(tuiSlashCompletions('/swarm bo', null).map(c => c.text)).toEqual(['/swarm board'])
    expect(tuiSlashCompletions('/swarm kill ', null).map(c => c.text)).toContain('/swarm kill worker-1')
    expect(completionRequestForInput('/immortals Refactor all auth handlers across packages')).toBeNull()
    expect(completionRequestForInput('/swarm Refactor all auth handlers across packages')).toBeNull()
  })

  it('formats sidecar://immortals/board and legacy sidecar://swarm/swarm_board Markdown links, tool start summaries, and live SessionHeader badge', async () => {
    const rawMd = 'Immortals launched.\n\n[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'
    const formatted = formatSwarmMarkdownHint(rawMd)
    expect(formatted.hasSwarmBoardLink).toBe(true)
    expect(formatted.content).toBe('Immortals launched.')

    const legacyFormatted = formatSwarmMarkdownHint('Swarm launched.\n\n[Open the Swarm UI](sidecar://swarm/swarm_board/?auto_open=false)')
    expect(legacyFormatted.hasSwarmBoardLink).toBe(true)
    expect(legacyFormatted.content).toBe('Swarm launched.')

    expect(tokenizeSwarmMessageText('@worker-1 [done] Fixed #3 on @#security @all')).toEqual([
      { kind: 'mention', value: '@worker-1' },
      { kind: 'text', value: ' ' },
      { kind: 'done', value: '[done]' },
      { kind: 'text', value: ' Fixed ' },
      { kind: 'seq_ref', value: '#3' },
      { kind: 'text', value: ' on ' },
      { kind: 'channel_mention', value: '@#security' },
      { kind: 'text', value: ' ' },
      { kind: 'broadcast', value: '@all' }
    ])
    expect(tokenizeSwarmMessageText('✓ done all checks')).toEqual([
      { kind: 'done', value: '✓ done' },
      { kind: 'text', value: ' all checks' }
    ])
    expect(formatSwarmTimeShort('2026-11-21 07:04:45')).toBe('07:04')
    expect(formatSwarmRelativeTime('2026-12-06T01:52:00Z', Date.parse('2026-12-06T01:54:00Z'))).toBe('2m ago')
    expect(summarizeSwarmModels(makeSwarmStatus().members)).toBe('Claude Sonnet 4.5 · GPT-5 Mini')
    expect(
      summarizeSwarmModels(makeSwarmStatus().members.map(m => ({ ...m, model_display_name: 'Claude Sonnet 4.5' })))
    ).toBe('all on Claude Sonnet 4.5')
    const parsedOverview = parseSwarmOverview(makeSwarmStatus(), makeBoardMessages())
    expect(parsedOverview).toMatchObject({
      goalTitle: 'Live Progress',
      subtitle: '2 active slices on track',
      doneTasks: 1,
      totalTasks: 2
    })
    const synthOverview = resolveSwarmOverview(makeSwarmStatus({ overview: null }), makeBoardMessages())
    expect(synthOverview.goalTitle).toBe('Auth Audit Swarm')
    expect(synthOverview.threads[0]?.title).toBe('Workers')
    const idleOverview = resolveSwarmOverview(makeSwarmStatus({ active: false, head: 0, members: [], overview: null }), [])
    expect(idleOverview.subtitle).toContain('Run /immortals')
    expect(filterSwarmMessages(makeBoardMessages(), '*', 'unsigned').map(m => m.seq)).toEqual([3])

    expect(summarizeToolStartDisplay('swarm', '', JSON.stringify({ action: 'add', name: 'auditor', n: 3 }))).toEqual({
      context: 'add @auditor-1..3'
    })
    expect(summarizeToolStartDisplay('read_board', '', JSON.stringify({ since: 12 }))).toEqual({
      context: 'since #12'
    })
    expect(summarizeToolStartDisplay('swarm_wait', '', JSON.stringify({ since: 4, mentions_only: false }))).toEqual({
      context: 'since #4 · all posts'
    })

    patchUiState({ sid: 's1' })
    const screen = await testRender(
      createElement(
        'box',
        { flexDirection: 'column', width: '100%' },
        createElement(SessionHeader, { sessionId: 's1', sessionTitle: 'Audit Chat', t: DEFAULT_THEME }),
        createElement(MessageLine, {
          cols: 100,
          msg: { role: 'assistant', text: rawMd },
          t: DEFAULT_THEME
        })
      ),
      { width: 110, height: 20 }
    )
    try {
      await screen.flush()
      const initialFrame = screen.captureCharFrame()
      expect(initialFrame).toContain(SWARM_BOARD_TUI_HINT)
      expect(initialFrame).not.toContain('sidecar://')
      expect(initialFrame).not.toContain('Auth Audit Swarm')

      act(() => {
        applySwarmStatus(makeSwarmStatus(), 's1')
      })
      await screen.flush()
      const activeFrame = screen.captureCharFrame()
      expect(activeFrame).toContain('Auth Audit Swarm')
      expect(activeFrame).toContain('1 working · 3 waiting · #4 · /immortals')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it.each([
    [130, 38],
    [80, 24],
    [40, 18]
  ])('renders Screenshot #4 Immortals board sections cleanly with graceful degradation at %ix%i', async (width, height) => {
    patchUiState({ sid: 's1' })
    patchOverlayState({ swarm: true })
    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') return makeSwarmStatus()
      if (method === 'swarm.board') return { head: 4, messages: makeBoardMessages() }
      return { ok: true }
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: new EventEmitter() } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME })
      ),
      { width, height }
    )
    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      const frame = screen.captureCharFrame()
      expect(frame).toContain('✦ Xerxes')
      expect(frame).not.toContain('╭')
      expect(frame).toContain('[follow: on]')
      expect(frame).toContain('Posts · 4 total')
      expect(frame).toContain('#4')
      expect(frame).toContain('Esc close')

      if (width >= 120 && height >= 30) {
        // Full Screenshot #4 layout: Simurgh crest + Overview + Roster sprites + Posts + Message + Footer
        expect(frame).toContain('Immortals board "Auth Audit Swarm" · 4 posts · [follow: on]')
        expect(frame).toContain('Overview · 1 of 2 tasks done')
        expect(frame).toContain('Live Progress')
        expect(frame).toContain('2 active slices on track')
        expect(frame).toContain('▓▓▓▓▓')
        expect(frame).toContain('Roster · 5 members, 3 waiting · Claude Sonnet 4.5 · GPT-5 Mini')
        expect(frame).toContain('coordinator ♛')
        expect(frame).toContain('worker-1')
        expect(frame).toContain('Reading src/auth/token.')
        expect(frame).toContain('#main')
        expect(frame).toContain('#legacy [archived]')
        expect(frame).toContain('Posts · 4 total · rows 1-4 of 4')
        expect(frame).toContain('Message · #4 helper-1 · 07:04:45')
        expect(frame).toContain('[done]')
        expect(frame).toContain('Post 4/4 (seq #4 by helper-1 at 07:04:45')
        expect(frame).toContain('tab switch pane')
        // Selected member idx 0 is coordinator -> x stop is hidden!
        expect(frame).not.toContain('x stop')
      } else if (width >= 80 && height >= 24) {
        // Full-screen 80x24 shows TopIdentityBar + crest + Overview + Roster + Posts + Message + Footer cleanly
        expect(frame).toContain('Immortals board "Auth Audit')
        expect(frame).toContain('Overview · 1 of 2 tasks done')
        expect(frame).toContain('Roster · 5 members, 3 waiting')
        expect(frame).toContain('Message · #4 helper-1 · 07:04:45')
        expect(frame).toContain('Post 4/4 (seq #4 by helper-1')
      } else {
        // Ultra-compact 40x18 hides crest & overview & message split, preserving Posts + Roster via '2' + Overview via '3'
        expect(frame).toContain('tab pane · Esc close')
        act(() => screen.mockInput.pressKey('2'))
        await screen.flush()
        expect(screen.captureCharFrame()).toContain('Roster · 5 members')
        expect(screen.captureCharFrame()).toContain('worker-1')

        act(() => screen.mockInput.pressKey('3'))
        await vi.waitFor(async () => {
          await screen.flush()
          const ovFrame = screen.captureCharFrame()
          expect(ovFrame).toContain('Overview · 1 of 2 tasks done')
          expect(ovFrame).toContain('Live Progress')
        })
      }
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('renders full-screen 4-section empty SwarmOverlay on solid opaque canvas (even under transparent theme) with zero empty void or clipped footer', async () => {
    patchUiState({ sid: 's1' })
    patchOverlayState({ swarm: true })
    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') {
        return makeSwarmStatus({ active: false, head: 0, members: [], overview: null, channels: [] })
      }
      if (method === 'swarm.board') return { head: 0, messages: [] }
      return { ok: true }
    })

    const transparentDark = themeForAppearance(DARK_THEME, 'transparent')
    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: new EventEmitter() } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's1', t: transparentDark })
      ),
      { width: 130, height: 38 }
    )
    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      const frame = screen.captureCharFrame()
      const lines = frame.replace(/\n$/, '').split('\n')
      expect(lines).toHaveLength(38)
      expect(frame).toContain('✦ Xerxes')
      expect(frame).not.toContain('╭')
      expect(frame).toContain('Overview · idle')
      expect(frame).toContain('Roster · 0 members')
      expect(frame).toContain('Posts · 0 total')
      expect(frame).toContain('Message · none selected')
      expect(frame).toContain('No post selected yet. Press i to post to the board.')
      expect(frame).toContain('Esc close')
      expect(frame).not.toContain('...')
      // Bottom 2-line footer must sit completely inside the viewport with 1 clean breathing row below it
      expect(lines[35]).toContain('No posts yet')
      expect(lines[36]).toContain('Esc close')
      expect(lines[37]?.trim()).toBe('')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('shortens home cwd to ~/ in TopIdentityBar, closes on Alt+S, and rehydrates resumed sessions cleanly without stale 0 posts', async () => {
    const repoUnderHome = join(homedir(), 'Documents', 'Projects', 'Xerxes-Agents')
    patchUiState({
      sid: 's-resumed',
      info: { cwd: repoUnderHome } as never
    })
    patchOverlayState({ swarm: true })
    // Seed stale pre-resume status with head > 0 and empty messages to verify fresh hydration.
    applySwarmStatus(makeSwarmStatus({ session_id: 's-resumed', title: 'Stale', head: 0, members: [], overview: null }), 's-resumed')

    const restoredStatus = makeSwarmStatus({
      session_id: 's-resumed',
      title: 'Resumed Immortals Run',
      head: 4
    })
    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') return restoredStatus
      if (method === 'swarm.board') return { head: 4, messages: makeBoardMessages() }
      return { ok: true }
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: new EventEmitter() } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's-resumed', t: DARK_THEME })
      ),
      { width: 130, height: 38 }
    )
    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      const frame = screen.captureCharFrame()
      expect(frame).toContain('✦ Xerxes ~/Documents/Projects/Xerxes-Agents')
      expect(frame).not.toContain(homedir())
      expect(frame).toContain('Immortals board "Resumed Immortals Run" · 4 posts · [follow: on]')
      expect(frame).toContain('Posts · 4 total · rows 1-4 of 4')
      expect(frame).toContain('Message · #4 helper-1 · 07:04:45')
      expect(rpc).toHaveBeenCalledWith('swarm.status', { session_id: 's-resumed' }, { reportError: false })
      expect(rpc).toHaveBeenCalledWith('swarm.board', { session_id: 's-resumed', limit: 100 }, { reportError: false })

      // Alt+S (meta+s) toggles the Immortals Board closed cleanly
      act(() => screen.mockInput.pressKey('s', { meta: true }))
      await screen.flush()
      expect(getOverlayState().swarm).toBe(false)
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('hides the channel strip when only #main exists', async () => {
    patchUiState({ sid: 's1' })
    patchOverlayState({ swarm: true })
    const mainOnlyMessages = makeBoardMessages().filter(m => m.channel === 'main')
    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') {
        return makeSwarmStatus({
          channels: [{ name: 'main', topic: 'Main board', created_by: 'coordinator', archived: false, subscriber_count: 5 }]
        })
      }
      if (method === 'swarm.board') return { head: 4, messages: mainOnlyMessages }
      return { ok: true }
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: new EventEmitter() } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME })
      ),
      { width: 110, height: 28 }
    )
    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      const frame = screen.captureCharFrame()
      expect(frame).toContain('Posts · 3 total · rows 1-3 of 3')
      expect(frame).not.toContain('#main')
      expect(frame).not.toContain('[archived]')
      expect(frame).not.toContain('[ ] channel')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('supports follow mode, filter, zoom, channel tabs, @mention completion, narrator feedback, Roster Enter inspector, model switch, kill guard, and Esc restoration', async () => {
    patchUiState({ sid: 's1' })
    patchOverlayState({ swarm: true })
    let currentStatus = makeSwarmStatus()
    const messages = makeBoardMessages()
    const gwEmitter = new EventEmitter()

    const rpc = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      if (method === 'swarm.status') return currentStatus
      if (method === 'swarm.board') return { head: messages.at(-1)?.seq ?? 0, messages }
      if (method === 'swarm.inspect') {
        return {
          ok: true,
          session_id: 's1',
          member: currentStatus.members.find(m => m.name === params.name) ?? currentStatus.members[1],
          conversation_id: `s1:swarm:${String(params.name)}`,
          activity: {
            phase: 'tool',
            summary: 'Running ReadFile on src/auth/token.ts',
            active_tools: [
              { id: 't1', name: 'ReadFile', summary: 'src/auth/token.ts', status: 'running', started_at: '2026-11-21T07:05:00Z' }
            ],
            recent_tools: [],
            live_text_preview: 'Checking JWT signature verification path'
          },
          messages: [
            { index: 0, role: 'user', text: 'Audit token verification and report back.' },
            { index: 1, role: 'assistant', text: 'Inspecting token verifier now.' }
          ],
          total_messages: 2
        }
      }
      if (method === 'swarm.post') {
        const nextSeq = messages.length + 1
        messages.push({
          seq: nextSeq,
          agent: 'user',
          channel: String(params.channel ?? 'main'),
          text: params.as_feedback ? `@narrator user feedback: ${String(params.text)}` : String(params.text ?? ''),
          mentions: params.as_feedback ? ['narrator'] : [],
          channel_mentions: [],
          broadcast: false,
          time: '2026-11-21 07:08:00'
        })
        currentStatus = { ...currentStatus, head: nextSeq }
        return { status: 'posted', seq: nextSeq, channel: String(params.channel ?? 'main') }
      }
      if (method === 'swarm.kill') {
        const target = String(params.name ?? '')
        currentStatus = {
          ...currentStatus,
          members: currentStatus.members.map(m =>
            m.name === target ? { ...m, state: 'killed', killed: true } : m
          )
        }
        return { status: 'killed', killed: [target] }
      }
      if (method === 'swarm.model') {
        return { status: 'switched', name: params.name, model: params.model }
      }
      return { ok: true }
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: gwEmitter } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME })
      ),
      { width: 132, height: 38 }
    )

    const pressEscape = async () => {
      await act(async () => {
        screen.mockInput.pressKey('ESCAPE')
        await new Promise(resolve => setTimeout(resolve, 30))
      })
      await screen.flush()
    }

    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Auth Audit Swarm')
      expect(screen.captureCharFrame()).toContain('[follow: on]')

      // 0a. Toggle follow with 'f' and verify live swarm_event auto-tracking when follow is on
      act(() => screen.mockInput.pressKey('f'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('[follow: off]')
      act(() => screen.mockInput.pressKey('f'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('[follow: on]')

      act(() => {
        gwEmitter.emit('swarm_event', {
          type: 'swarm_event',
          payload: {
            session_id: 's1',
            kind: 'message_posted',
            head: 5,
            message: {
              seq: 5,
              agent: 'worker-1',
              channel: 'main',
              text: '@coordinator ✓ done live follow check',
              mentions: ['coordinator'],
              channel_mentions: [],
              broadcast: false,
              time: '2026-11-21 07:05:10'
            }
          }
        })
      })
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Message · #5 worker-1 · 07:05:10')
      expect(screen.captureCharFrame()).toContain('Post 5/5 (seq #5 by worker-1')

      // 0b. Zoom selected message with 'z' and restore with Esc
      act(() => screen.mockInput.pressKey('z'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Message · #5 worker-1 · 07:05:10 · zoomed')
      expect(screen.captureCharFrame()).toContain('Esc back')
      await pressEscape()
      expect(getOverlayState().swarm).toBe(true)
      expect(screen.captureCharFrame()).toContain('Posts · 5 total')

      // 0c. Filter posts with 'p', apply, and clear with Esc
      act(() => screen.mockInput.pressKey('p'))
      await screen.flush()
      await act(async () => {
        await screen.mockInput.typeText('unsigned')
      })
      await screen.flush()
      act(() => screen.mockInput.pressKey('RETURN'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Posts · 1 total · rows 1-1 of 1 · filter "unsigned"')
      await pressEscape()
      expect(getOverlayState().swarm).toBe(true)
      expect(screen.captureCharFrame()).toContain('Posts · 5 total')

      // 1. Cycle channel tabs via ']' / '[': All (*) -> #main -> #legacy (archived)
      act(() => screen.mockInput.pressKey(']')) // -> main
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('#main')
      expect(screen.captureCharFrame()).not.toContain('Found unsigned refresh fallback')

      act(() => screen.mockInput.pressKey(']')) // -> legacy [archived]
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('No messages in #legacy yet.')

      // Attempting to post in archived channel warns instead of opening composer
      act(() => screen.mockInput.pressKey('i'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Channel #legacy is archived')

      act(() => screen.mockInput.pressKey('[')) // -> back to #main
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Posts · 4 total · rows 1-4 of 4 · #main')

      // 2. Inline board compose ('i') with @mention completion hint + Tab completion (zero █ placeholder stomp)
      act(() => screen.mockInput.pressKey('i'))
      await screen.flush()
      const composeFrame = screen.captureCharFrame()
      expect(composeFrame).toContain('Message #main')
      expect(composeFrame).toContain('Mentions: @all')
      expect(composeFrame).toContain('Message #main — type @ to mention…')
      expect(composeFrame).not.toContain('█essage')
      expect(composeFrame.replace(/\n$/, '').split('\n').at(-1)?.trim()).toBe('')
      await pressEscape()
      expect(getOverlayState().swarm).toBe(true)
      expect(screen.captureCharFrame()).not.toContain('Message #main (Enter post')

      act(() => screen.mockInput.pressKey('i'))
      await screen.flush()
      await act(async () => {
        await screen.mockInput.typeText('@wor')
      })
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Tab complete: @worker-1')
      act(() => screen.mockInput.pressKey('TAB'))
      await screen.flush()
      await act(async () => {
        await screen.mockInput.typeText('check session expiry')
      })
      await screen.flush()
      await act(async () => {
        screen.mockInput.pressKey('RETURN')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.post',
        { session_id: 's1', text: '@worker-1 check session expiry', channel: 'main' },
        { reportError: false }
      )

      // 3. Narrator feedback ('n') sends as_feedback: true
      act(() => screen.mockInput.pressKey('n'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Feedback to @narrator')
      await act(async () => {
        await screen.mockInput.typeText('group findings by severity')
      })
      await screen.flush()
      await act(async () => {
        screen.mockInput.pressKey('RETURN')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.post',
        { session_id: 's1', text: 'group findings by severity', as_feedback: true },
        { reportError: false }
      )

      // 4. Switch to Roster pane ('Tab'), move to worker-1 (idx 1), press Enter to inspect live worker!
      act(() => screen.mockInput.pressKey('TAB'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('focused')

      act(() => screen.mockInput.pressArrow('right')) // worker-1 (idx 1)
      await screen.flush()
      // x stop is now visible because selected member is worker-1 (not coordinator)
      expect(screen.captureCharFrame()).toContain('x stop')

      await act(async () => {
        screen.mockInput.pressKey('RETURN')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.inspect',
        { session_id: 's1', name: 'worker-1', limit: 60 },
        { reportError: false }
      )
      expect(screen.captureCharFrame()).toContain('← Roster · @worker-1')
      expect(screen.captureCharFrame()).toContain('Running ReadFile on src/auth/token.ts')
      expect(screen.captureCharFrame()).toContain('Inspecting token verifier now.')

      // Esc from inspector returns to Roster without closing SwarmOverlay!
      await pressEscape()
      expect(getOverlayState().swarm).toBe(true)
      expect(screen.captureCharFrame()).not.toContain('← Roster · @worker-1')

      // 5. Kill worker-1 directly with 'x'
      await act(async () => {
        screen.mockInput.pressKey('x')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.kill',
        { session_id: 's1', name: 'worker-1' },
        { reportError: false }
      )

      // 6. Move to helper-1 (idx 2, waiting) and switch model via 'm'
      act(() => screen.mockInput.pressArrow('right')) // helper-1 (idx 2)
      await screen.flush()
      act(() => screen.mockInput.pressKey('m'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Switch model for @helper-1')
      await act(async () => {
        await screen.mockInput.typeText('claude-opus-4-1')
      })
      await screen.flush()
      await act(async () => {
        screen.mockInput.pressKey('RETURN')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.model',
        { session_id: 's1', name: 'helper-1', model: 'claude-opus-4-1' },
        { reportError: false }
      )

      // 7. Move to narrator (idx 3): pressing 'x' triggers confirmation guard first!
      act(() => screen.mockInput.pressArrow('right')) // narrator (idx 3)
      await screen.flush()

      const killCallsBeforeGuard = rpc.mock.calls.filter(([m]) => m === 'swarm.kill').length
      act(() => screen.mockInput.pressKey('x'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Confirm killing narrator @narrator?')
      expect(rpc.mock.calls.filter(([m]) => m === 'swarm.kill')).toHaveLength(killCallsBeforeGuard)

      // Esc cancels guard without closing SwarmOverlay
      await pressEscape()
      expect(getOverlayState().swarm).toBe(true)
      expect(screen.captureCharFrame()).not.toContain('Confirm killing narrator @narrator?')

      // Trigger guard again and confirm with 'y'
      act(() => screen.mockInput.pressKey('x'))
      await screen.flush()
      await act(async () => {
        screen.mockInput.pressKey('y')
        await flushMicrotasks()
      })
      await screen.flush()
      expect(rpc).toHaveBeenCalledWith(
        'swarm.kill',
        { session_id: 's1', name: 'narrator' },
        { reportError: false }
      )

      // 8. Final Esc closes SwarmOverlay cleanly restoring transcript view
      await pressEscape()
      expect(getOverlayState().swarm).toBe(false)
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('scrolls long chronological message boards smoothly with Up/Down, Ctrl+B/Ctrl+F paging, Home, and End', async () => {
    patchUiState({ sid: 's1' })
    patchOverlayState({ swarm: true })
    const manyMessages: SwarmBoardMessage[] = Array.from({ length: 24 }, (_, idx) => ({
      seq: idx + 1,
      agent: idx % 2 === 0 ? 'worker-1' : 'helper-1',
      channel: 'main',
      text: `@coordinator Progress update item-${idx + 1}`,
      mentions: ['coordinator'],
      channel_mentions: [],
      broadcast: false,
      time: '2026-11-21 07:10:00'
    }))

    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') return makeSwarmStatus({ head: 24, overview: null })
      if (method === 'swarm.board') return { head: 24, messages: manyMessages }
      return { ok: true }
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: new EventEmitter() } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's1', t: DARK_THEME })
      ),
      { width: 120, height: 26 }
    )

    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await screen.flush()
      // Initially pinned to newest message #24 with follow: on
      expect(screen.captureCharFrame()).toContain('Progress update item-24')
      expect(screen.captureCharFrame()).toContain('[follow: on]')

      // Page up via Ctrl+B (laptop PgUp equivalent) turns follow off and moves cursor up
      act(() => screen.mockInput.pressKey('b', { ctrl: true }))
      await screen.flush()
      const pagedFrame = screen.captureCharFrame()
      expect(pagedFrame).toContain('[follow: off]')
      expect(pagedFrame).not.toContain('Post 24/24')
      expect(pagedFrame).toMatch(/Post \d+\/24/)

      // Jump to oldest via Home, then back to tail via End (restoring follow: on)
      act(() => screen.mockInput.pressKey('HOME'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Progress update item-1')
      expect(screen.captureCharFrame()).toContain('Post 1/24')

      act(() => screen.mockInput.pressKey('END'))
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Progress update item-24')
      expect(screen.captureCharFrame()).toContain('[follow: on]')
      expect(screen.captureCharFrame()).toContain('Post 24/24')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('wires GatewayClient.sideQuestion, GatewayClient.swarmInspect, live btw_event streaming, and /btw + /side slash commands without touching main transcript', async () => {
    const client = new GatewayClient({ projectDir: process.cwd(), sessionKey: 'tui:tab-1' })
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const internals = client as unknown as {
      rememberSessionKey: (id: string, key: string) => void
      rawRequest: (method: string, params?: Record<string, unknown>) => Promise<Record<string, unknown>>
      attachSocket: (s: Socket) => void
    }
    internals.rememberSessionKey('s1', 'daemon:s1')
    internals.rawRequest = async (method, params = {}) => {
      calls.push({ method, params })
      if (method === 'session.side_question') {
        return {
          ok: true,
          request_id: String(params.request_id ?? 'req-1'),
          session_id: 's1',
          question: String(params.question ?? ''),
          answer: 'normalizeEventType converts PascalCase bridge aliases to snake_case.',
          model: 'claude-sonnet-4-5'
        }
      }
      if (method === 'swarm.inspect') {
        return {
          ok: true,
          session_id: 's1',
          member: makeSwarmStatus().members[1],
          conversation_id: 's1:swarm:worker-1',
          activity: { phase: 'thinking', summary: 'Thinking…', active_tools: [], recent_tools: [] },
          messages: [{ index: 0, role: 'user', text: 'Audit auth' }],
          total_messages: 1
        }
      }
      return { ok: true }
    }

    const sideRes = await client.sideQuestion({
      session_id: 's1',
      request_id: 'req-42',
      question: 'What does normalizeEventType do?',
      history: [{ role: 'user', content: 'Earlier q' }, { role: 'assistant', content: 'Earlier a' }]
    })
    expect(sideRes).toEqual({
      ok: true,
      request_id: 'req-42',
      session_id: 's1',
      question: 'What does normalizeEventType do?',
      answer: 'normalizeEventType converts PascalCase bridge aliases to snake_case.',
      model: 'claude-sonnet-4-5'
    })

    const inspected = await client.swarmInspect({ session_id: 's1', name: 'worker-1', limit: 40 })
    expect(inspected.member.name).toBe('worker-1')
    expect(inspected.activity.phase).toBe('thinking')
    expect(inspected.total_messages).toBe(1)

    expect(calls[0]).toEqual({
      method: 'session.side_question',
      params: {
        session_id: 's1',
        session_key: 'daemon:s1',
        request_id: 'req-42',
        question: 'What does normalizeEventType do?',
        history: [{ role: 'user', content: 'Earlier q' }, { role: 'assistant', content: 'Earlier a' }]
      }
    })
    expect(calls[1]).toEqual({
      method: 'swarm.inspect',
      params: {
        session_id: 's1',
        session_key: 'daemon:s1',
        name: 'worker-1',
        limit: 40
      }
    })

    // Socket btw_event stream updates $sideQuestionStore without touching transcript!
    patchUiState({ sid: 's1', busy: true })
    const emitter = new EventEmitter()
    const fakeSock = Object.assign(emitter, {
      destroy: vi.fn(),
      end: vi.fn(),
      setEncoding: vi.fn(),
      write: vi.fn()
    }) as unknown as Socket
    internals.attachSocket(fakeSock)

    const appendMessage = vi.fn()
    const setHistoryItems = vi.fn()
    const handler = createGatewayEventHandler({
      composer: { setInput: vi.fn() },
      gateway: { gw: client, rpc: vi.fn().mockResolvedValue(null) },
      session: {
        STARTUP_RESUME_ID: null,
        newSession: vi.fn(),
        recoverSidRef: { current: null },
        resumeById: vi.fn(),
        setCatalog: vi.fn()
      },
      submission: { submitRef: { current: vi.fn() } },
      system: { bellOnComplete: false, stdout: null, sys: vi.fn() },
      transcript: { appendMessage, panel: vi.fn(), setHistoryItems },
      voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
    } as unknown as GatewayEventHandlerContext)
    client.on('event', (ev: GatewayEvent) => handler(ev))

    for (const payload of [
      { session_id: 's1', request_id: 'live-1', kind: 'begin', question: 'Why is turnActive unchanged?', model: 'claude-sonnet-4-5' },
      { session_id: 's1', request_id: 'live-1', kind: 'delta', delta: 'Because side questions ' },
      { session_id: 's1', request_id: 'live-1', kind: 'delta', delta: 'fork a read-only snapshot.' },
      { session_id: 's1', request_id: 'live-1', kind: 'end', answer: 'Because side questions fork a read-only snapshot.', model: 'claude-sonnet-4-5' }
    ]) {
      emitter.emit('data', `${JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'btw_event', payload } })}\n`)
    }

    expect(getActiveSideQuestionSlice().entries).toEqual([
      expect.objectContaining({
        requestId: 'live-1',
        question: 'Why is turnActive unchanged?',
        answer: 'Because side questions fork a read-only snapshot.',
        model: 'claude-sonnet-4-5',
        status: 'done'
      })
    ])
    expect(appendMessage).not.toHaveBeenCalled()
    expect(setHistoryItems).not.toHaveBeenCalled()

    // Slash commands: bare /btw opens overlay; /btw <q> and /side <q> call session.side_question with history!
    resetSideQuestionStore()
    resetOverlayState()
    const slashCalls: Array<{ method: string; params: Record<string, unknown> }> = []
    const slashRpc = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      slashCalls.push({ method, params })
      return {
        ok: true,
        request_id: String(params.request_id ?? 'r1'),
        session_id: 's1',
        question: String(params.question ?? ''),
        answer: `Answered: ${String(params.question ?? '')}`,
        model: 'gpt-5-mini'
      }
    })
    const slashFixture = makeSlashFixture(slashRpc)
    const runSlash = createSlashHandler(slashFixture.context)

    runSlash('/btw')
    expect(getOverlayState().sideQuestion).toBe(true)
    expect(slashCalls).toHaveLength(0)
    expect(slashFixture.resetVisibleHistory).not.toHaveBeenCalled()
    expect(slashFixture.setHistoryItems).not.toHaveBeenCalled()

    runSlash('/btw What is QUEUE_BYPASS_METHODS?')
    await flushMicrotasks()
    expect(slashCalls).toHaveLength(1)
    expect(slashCalls[0]?.method).toBe('session.side_question')
    expect(slashCalls[0]?.params).toMatchObject({
      session_id: 's1',
      question: 'What is QUEUE_BYPASS_METHODS?'
    })

    // Follow-up via /side alias automatically includes prior Q&A in history!
    runSlash('/side Is it read-only?')
    await flushMicrotasks()
    expect(slashCalls).toHaveLength(2)
    expect(slashCalls[1]?.params).toMatchObject({
      session_id: 's1',
      question: 'Is it read-only?',
      history: [
        { role: 'user', content: 'What is QUEUE_BYPASS_METHODS?' },
        { role: 'assistant', content: 'Answered: What is QUEUE_BYPASS_METHODS?' }
      ]
    })
    expect(slashFixture.getHistoryItems()).toEqual([{ role: 'user', text: 'Existing user message' }])
  })

  it('renders SideQuestionOverlay with live btw_event deltas, interactive follow-ups, c to clear, and non-destructive Esc while busy', async () => {
    patchUiState({ sid: 's1', busy: true })
    patchOverlayState({ sideQuestion: true })

    const gwEmitter = new EventEmitter()
    let resolveRpc: ((value: Record<string, unknown>) => void) | null = null
    const rpc = vi.fn((method: string, params: Record<string, unknown> = {}) => {
      if (method === 'session.side_question') {
        const reqId = String(params.request_id ?? 'req-stream')
        queueMicrotask(() => {
          gwEmitter.emit('btw_event', {
            type: 'btw_event',
            payload: {
              session_id: 's1',
              request_id: reqId,
              kind: 'begin',
              question: String(params.question ?? '')
            }
          })
          gwEmitter.emit('btw_event', {
            type: 'btw_event',
            payload: {
              session_id: 's1',
              request_id: reqId,
              kind: 'delta',
              delta: 'Streaming live aside delta…'
            }
          })
        })
        return new Promise<Record<string, unknown>>(resolve => {
          resolveRpc = resolve
        })
      }
      return Promise.resolve({ ok: true })
    })

    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: gwEmitter } as unknown as GatewayServices },
        createElement(SideQuestionOverlay, { sessionId: 's1', t: DARK_THEME })
      ),
      { width: 100, height: 28 }
    )

    try {
      await screen.flush()
      expect(screen.captureCharFrame()).toContain('Side Question')
      expect(screen.captureCharFrame()).toContain('main turn running')

      // Type initial question in bare /btw overlay and submit with Enter
      await act(async () => {
        await screen.mockInput.typeText('Where are slash commands defined?')
      })
      await screen.flush()
      await act(async () => {
        screen.mockInput.pressKey('RETURN')
        await flushMicrotasks()
      })
      await screen.flush()

      const waitForText = async (needle: string): Promise<string> => {
        for (let pass = 0; pass < 40; pass += 1) {
          await screen.flush()
          const frame = screen.captureCharFrame()
          if (frame.includes(needle)) return frame
          await new Promise(resolve => setTimeout(resolve, 15))
        }
        return screen.captureCharFrame()
      }

      expect(await waitForText('Where are slash commands defined?')).toContain('Where are slash commands defined?')
      expect(await waitForText('Streaming live aside delta…')).toContain('Streaming live aside delta…')

      // Settle RPC response
      await act(async () => {
        resolveRpc?.({
          ok: true,
          request_id: String(rpc.mock.calls[0]?.[1]?.request_id ?? ''),
          session_id: 's1',
          question: 'Where are slash commands defined?',
          answer: 'In xerxes/src/bridge/commands.ts.',
          model: 'claude-sonnet-4-5'
        })
        await flushMicrotasks()
      })
      expect(await waitForText('In xerxes/src/bridge/commands.ts.')).toContain('In xerxes/src/bridge/commands.ts.')

      act(() => screen.mockInput.pressKey('i')); await screen.flush()
      await act(async () => screen.mockInput.typeText('Unsent follow-up')); await screen.flush()
      expect(screen.captureCharFrame()).toContain('Esc back')
      act(() => screen.mockInput.pressEscape())
      expect(await waitForText('Esc close')).toContain('Esc close')
      act(() => screen.mockInput.pressKey('i')); await screen.flush()
      expect(screen.captureCharFrame()).toContain('Unsent follow-up')
      act(() => screen.mockInput.pressEscape())
      expect(await waitForText('Esc close')).toContain('Esc close')

      // Press 'c' to clear the ephemeral thread
      act(() => screen.mockInput.pressKey('c'))
      await screen.flush()
      expect(getActiveSideQuestionSlice().entries).toEqual([])
      expect(screen.captureCharFrame()).toContain('Ephemeral side thread')

      // Press Esc: closes SideQuestionOverlay ONLY without calling turn.cancel or mutating busy state!
      await act(async () => {
        screen.mockInput.pressKey('ESCAPE')
        await new Promise(resolve => setTimeout(resolve, 30))
      })
      await screen.flush()
      expect(getOverlayState().sideQuestion).toBe(false)
      expect(rpc.mock.calls.some(([method]) => method === 'turn.cancel' || method === 'cancel')).toBe(false)
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('renders Markdown headings, bullets, and tables cleanly in the SwarmOverlay Message pane', async () => {
    patchUiState({ sid: 's-md' })
    patchOverlayState({ swarm: true })
    const mdMessages: SwarmBoardMessage[] = [
      {
        seq: 1,
        agent: 'worker-1',
        channel: 'main',
        text: '## Audit Findings\n- Fixed `token.ts`\n\n| Check | Status |\n|---|---|\n| JWT | Pass |',
        mentions: [],
        channel_mentions: [],
        broadcast: false,
        time: '2026-11-21 07:06:00'
      }
    ]
    const rpc = vi.fn(async (method: string) => {
      if (method === 'swarm.status') return makeSwarmStatus({ session_id: 's-md', head: 1 })
      if (method === 'swarm.board') return { head: 1, messages: mdMessages }
      return { ok: true }
    })
    const screen = await testRender(
      createElement(
        GatewayProvider,
        { value: { rpc, gw: {} } as unknown as GatewayServices },
        createElement(SwarmOverlay, { sessionId: 's-md', t: DARK_THEME })
      ),
      { width: 132, height: 38 }
    )
    try {
      await act(async () => {
        await flushMicrotasks()
      })
      await vi.waitFor(async () => {
        await screen.flush()
        const frame = screen.captureCharFrame()
        expect(frame).toContain('Audit Findings')
        expect(frame).not.toContain('## Audit Findings')
        expect(frame).toContain('• Fixed token.ts')
        expect(frame).toContain('JWT')
        expect(frame).toContain('╭─')
        expect(frame).not.toContain('|---|---|')
      })
    } finally {
      act(() => screen.renderer.destroy())
    }
  })
})
