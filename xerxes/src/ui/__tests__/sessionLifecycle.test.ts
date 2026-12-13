// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { testRender } from '@opentui/react/test-utils'
import { act, createElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ComposerActions, GatewayRpc } from '../app/interfaces.js'
import { clearSpawnHistory, getSpawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import { $swarmStore, getSwarmSliceForSession, resetSwarmStore } from '../app/swarmStore.js'
import { turnController } from '../app/turnController.js'
import { getTurnState, patchTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { hydrateLiveSessionInflight, liveSessionInflightMessages, trimLastExchange, useSessionLifecycle } from '../app/useSessionLifecycle.js'
import { subagentProgressFromSnapshot } from '../domain/subagentProgress.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { SessionActivateResponse, SessionCreateResponse, SessionResumeResponse, SetupStatusResponse } from '../gatewayTypes.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import type { Msg } from '../types.js'
import { settle } from './support/overlayRenderHarness.js'

const deferred = <T,>() => Promise.withResolvers<T>()

interface MountOpts {
  cols?: number
  gw?: GatewayClient
  height?: number
  rpc?: GatewayRpc
  scroll?: ScrollBoxHandle | null
  setHistoryItems?: (...args: unknown[]) => void
  width?: number
}

async function withLifecycle<T>(
  opts: MountOpts,
  fn: (ctx: {
    composerActions: { activateSessionQueue: ReturnType<typeof vi.fn>; releaseSwitchHold: ReturnType<typeof vi.fn>; setPasteSnips: ReturnType<typeof vi.fn> }
    lifecycle: ReturnType<typeof useSessionLifecycle>
    setHistoryItems: ReturnType<typeof vi.fn>
    setTurnStartedAt: ReturnType<typeof vi.fn>
    setup: Awaited<ReturnType<typeof testRender>>
    sys: ReturnType<typeof vi.fn>
  }) => Promise<T>,
): Promise<T> {
  const composerActions = { activateSessionQueue: vi.fn(), releaseSwitchHold: vi.fn(), setPasteSnips: vi.fn() }
  const setHistoryItems = vi.fn(opts.setHistoryItems)
  const setTurnStartedAt = vi.fn()
  const sys = vi.fn()
  const gw = opts.gw ?? ({ request: vi.fn() } as unknown as GatewayClient)
  const rpc = opts.rpc ?? (vi.fn(async () => ({ provider_configured: true })) as GatewayRpc)
  let lifecycle!: ReturnType<typeof useSessionLifecycle>
  const Probe = () => {
    lifecycle = useSessionLifecycle({
      colsRef: { current: opts.cols ?? 80 },
      composerActions: composerActions as unknown as ComposerActions,
      gw, panel: vi.fn(), rpc, scrollRef: { current: opts.scroll ?? null },
      setHistoryItems, setLastUserMsg: vi.fn(), setSessionStartedAt: vi.fn(), setStickyPrompt: vi.fn(),
      setTurnStartedAt, setVoiceProcessing: vi.fn(), setVoiceRecording: vi.fn(), sys,
    })
    return null
  }
  const setup = await testRender(createElement(Probe), { height: opts.height ?? 6, width: opts.width ?? 40 })
  try {
    await settle(setup)
    return await fn({ composerActions, lifecycle, setHistoryItems, setTurnStartedAt, setup, sys })
  } finally {
    act(() => setup.renderer.destroy())
  }
}

afterEach(() => {
  turnController.fullReset()
  clearSpawnHistory()
  resetSwarmStore()
  resetUiState()
})

it('retains live buffers and manual transcript position before applying a reclaimed journal', async () => {
  patchUiState({ disconnected: true, sid: null, info: { session_id: 'kept' } as never })
  patchTurnState({
    streaming: 'before ', todos: [{ id: 'one', content: 'Keep task context', status: 'in_progress' }],
    activity: [{ id: 1, tone: 'warn', text: 'gateway connection lost · recovering session…' }],
  })
  const scroll = { getScrollTop: () => 17, isSticky: () => false, scrollTo: vi.fn(), scrollToBottom: vi.fn() }
  const finishSessionRecovery = vi.fn(() => {
    expect(getUiState()).toMatchObject({ sid: 'kept', disconnected: false })
    expect(getTurnState().streaming).toBe('before ')
    patchTurnState({ streaming: 'before offline ' })
  })
  const gw = {
    request: vi.fn(async () => ({ session_id: 'kept', messages: [], reconnected: true, recovery_pending: true, running: true, info: { session_id: 'kept' } })),
    finishSessionRecovery,
  } as unknown as GatewayClient

  await withLifecycle({ cols: 120, gw, height: 24, scroll: scroll as unknown as ScrollBoxHandle, width: 80 }, async ({ lifecycle, setHistoryItems, sys }) => {
    act(() => lifecycle.resumeById('kept', { preserveView: true, keepCurrent: true }))
    await vi.waitFor(() => expect(finishSessionRecovery).toHaveBeenCalledWith('kept'), { interval: 2 })
    expect(setHistoryItems).not.toHaveBeenCalled()
    expect(getTurnState()).toMatchObject({ streaming: 'before offline ', activity: [] })
    expect(getTurnState().todos).toHaveLength(1)
    await vi.waitFor(() => expect(scroll.scrollTo).toHaveBeenCalledWith(17), { interval: 2 })
    expect(scroll.scrollToBottom).not.toHaveBeenCalled()
    expect(sys).not.toHaveBeenCalled()
  })
})

describe('useSessionLifecycle', () => {
  it('returns from Agent View to the attached chat without resetting its live turn', async () => {
    patchUiState({ busy: true, sid: 'live-main' })
    const liveAgent = subagentProgressFromSnapshot({ id: 'agent-1', name: 'structure', status: 'running', title: 'Analyze project structure' }, 0)
    patchTurnState({ streaming: 'still working', subagents: [liveAgent] })
    const gw = { request: vi.fn() } as unknown as GatewayClient

    await withLifecycle({ cols: 120, gw, rpc: vi.fn() as GatewayRpc }, async ({ lifecycle, setHistoryItems, setTurnStartedAt, setup }) => {
      lifecycle.activateLiveSession('live-main')
      await settle(setup)
      expect(gw.request).not.toHaveBeenCalled()
      expect(setHistoryItems).not.toHaveBeenCalled()
      expect(setTurnStartedAt).not.toHaveBeenCalled()
      expect(getTurnState().streaming).toBe('still working')
      expect(getTurnState().subagents.map(a => a.id)).toEqual(['agent-1'])
      expect(getUiState()).toMatchObject({ busy: true, sid: 'live-main' })
    })
  })

  it('attaches saved history from Agent View while the current chat keeps working', async () => {
    patchUiState({ busy: true, sid: 'live-main' })
    const gw = {
      request: vi.fn(async (method: string) => {
        if (method !== 'session.resume') throw new Error(`unexpected gateway request: ${method}`)
        return { messages: [], resumed: 'saved-main', session_id: 'saved-main', status: 'idle' }
      }),
    } as unknown as GatewayClient
    const rpc = vi.fn(async (m: string) => (m === 'setup.status' ? { provider_configured: true } : null)) as GatewayRpc

    await withLifecycle({ cols: 120, gw, rpc }, async ({ lifecycle, setup, sys }) => {
      lifecycle.attachSavedSession('saved-main')
      await settle(setup, 5)
      expect(gw.request).toHaveBeenCalledWith('session.resume', { cols: 120, session_id: 'saved-main' })
      expect(sys).not.toHaveBeenCalledWith('interrupt the current turn before trying to switch sessions')
      expect(getUiState().sid).toBe('saved-main')
    })
  })

  it('lets only the newest overlapping new-session request replace visible state', async () => {
    const firstSetup = deferred<null | SetupStatusResponse>(), secondSetup = deferred<null | SetupStatusResponse>()
    const calls: string[] = []
    const rpc = vi.fn(async (method: string) => {
      calls.push(method)
      if (method === 'setup.status') return calls.filter(c => c === 'setup.status').length === 1 ? firstSetup.promise : secondSetup.promise
      if (method === 'session.create') return { session_id: 'newest' } satisfies SessionCreateResponse
      return null
    }) as GatewayRpc

    await withLifecycle({ gw: {} as GatewayClient, rpc }, async ({ composerActions, lifecycle }) => {
      const first = lifecycle.newSession(), second = lifecycle.newSession()
      secondSetup.resolve({ provider_configured: true }); await second
      firstSetup.resolve({ provider_configured: true }); await first
      expect(calls.filter(c => c === 'session.create')).toHaveLength(1)
      expect(getUiState().sid).toBe('newest')
      expect(composerActions.activateSessionQueue).toHaveBeenCalledWith('newest')
    })
  })

  it('serializes create with a newer activation without deadlocking', async () => {
    const create = deferred<SessionCreateResponse>(), activate = deferred<SessionActivateResponse>()
    const mutations: string[] = []
    const rpc = vi.fn((method: string) => {
      if (method === 'setup.status') return Promise.resolve({ provider_configured: true })
      if (method === 'session.create') { mutations.push(method); return create.promise }
      return Promise.resolve(null)
    }) as GatewayRpc
    const gw = {
      request: vi.fn((method: string) => {
        mutations.push(method)
        if (method === 'session.activate') return activate.promise
        throw new Error(`unexpected gateway request: ${method}`)
      }),
    } as unknown as GatewayClient

    await withLifecycle({ gw, rpc }, async ({ composerActions, lifecycle, setup }) => {
      const creating = lifecycle.newSession()
      await settle(setup)
      expect(mutations).toEqual(['session.create'])
      lifecycle.activateLiveSession('newest')
      expect(mutations).toEqual(['session.create'])
      create.resolve({ session_id: 'older' }); await creating; await settle(setup)
      expect(mutations).toEqual(['session.create', 'session.activate'])
      activate.resolve({ messages: [], session_id: 'newest', session_key: 'key:newest' }); await settle(setup)
      expect(getUiState().sid).toBe('newest')
      expect(composerActions.activateSessionQueue).toHaveBeenCalledTimes(1)
      expect(composerActions.activateSessionQueue).toHaveBeenCalledWith('newest')
    })
  })

  it('serializes overlapping resume and activate client commits and keeps the newest selection visible', async () => {
    const resume = deferred<SessionResumeResponse>(), activate = deferred<SessionActivateResponse>()
    const requests: string[] = [], committedKeys: string[] = []
    const gw = {
      request: vi.fn((method: string) => {
        requests.push(method)
        if (method === 'session.resume') return resume.promise.then(r => { committedKeys.push(r.session_id); return r })
        if (method === 'session.activate') return activate.promise.then(r => { committedKeys.push(r.session_id); return r })
        throw new Error(`unexpected gateway request: ${method}`)
      }),
    } as unknown as GatewayClient
    const rpc = vi.fn(async (m: string) => (m === 'setup.status' ? { provider_configured: true } : null)) as GatewayRpc

    await withLifecycle({ gw, rpc }, async ({ composerActions, lifecycle, setup }) => {
      lifecycle.resumeById('older'); await settle(setup)
      expect(requests).toEqual(['session.resume'])
      lifecycle.activateLiveSession('newest')
      expect(requests).toEqual(['session.resume'])
      resume.resolve({ messages: [], resumed: 'older', session_id: 'older' }); await settle(setup)
      expect(requests).toEqual(['session.resume', 'session.activate'])
      activate.resolve({ messages: [], session_id: 'newest', session_key: 'key:newest' }); await settle(setup)
      expect(getUiState().sid).toBe('newest')
      expect(committedKeys).toEqual(['older', 'newest'])
      expect(composerActions.activateSessionQueue).toHaveBeenCalledTimes(1)
      expect(composerActions.activateSessionQueue).toHaveBeenCalledWith('newest')
    })
  })

  it('filters internal prompts from the inflight user row on reattach', () => {
    expect(liveSessionInflightMessages({ user: "[Skill 'deepscan' activated]\n\n## Skill: deepscan\nprivate" })).toEqual([])
    expect(liveSessionInflightMessages({ user: 'Please compact this conversation: now' })).toEqual([])
    expect(liveSessionInflightMessages({ user: 'visible prompt' })).toEqual([{ role: 'user', text: 'visible prompt' }])
  })

  it('hydrates the mid-turn inflight trail as live tool state', () => {
    hydrateLiveSessionInflight({
      assistant: 'partial reply that keeps streaming past the filter tail boundary',
      started_at: 1_700_000_000, streaming: true, thinking: 'trace so far', user: 'go',
      tools: [
        { arguments: '{"agents":[{"title":"Analyze structure","prompt":"truncated…', context: '2 agents: Analyze structure, Audit security', duration_ms: 184_300, id: 'call-spawn', name: 'SpawnAgents', ok: true },
        { arguments: '{"path":"a.ts"}', duration_ms: 200, id: 'call-1', name: 'ReadFile', ok: true },
        { arguments: '{"path":"b.ts"}', id: 'call-2', name: 'WriteFile' },
      ],
    })
    const turn = getTurnState()
    expect(turn.streamPendingTools.some(line => line.includes('a.ts'))).toBe(true)
    const spawn = turn.streamPendingTools.find(line => line.includes('Spawn Agents'))
    expect(spawn).toContain('2 agents: Analyze structure, Audit security')
    expect(spawn).not.toContain('{"agents"')
    expect(turn.streamPendingTools).toHaveLength(2)
    expect(turn.tools.map(t => t.name)).toEqual(['WriteFile'])
    expect(turn.streaming).toContain('partial reply that keeps')
  })

  it('rehydrates persisted subagent snapshots as trail progress rows', () => {
    const row = subagentProgressFromSnapshot({
      agent_id: 'explorer', api_calls: 3, created_at: '2026-07-16T10:00:00.000Z', id: 'sa-1', model: 'gpt-4o',
      name: 'scan', parent_id: null, status: 'completed', summary: 'scanned the repo', title: 'Scan repo', tool_count: 5,
    }, 0)
    expect(row).toMatchObject({
      agentType: 'explorer', apiCalls: 3, goal: 'Scan repo', id: 'sa-1', index: 0, model: 'gpt-4o',
      name: 'scan', parentId: null, status: 'completed', summary: 'scanned the repo', toolCount: 5,
      startedAt: Date.parse('2026-07-16T10:00:00.000Z'),
    })
    expect(subagentProgressFromSnapshot({ id: 'sa-2', status: 'cancelled' }, 1).status).toBe('interrupted')
    expect(subagentProgressFromSnapshot({ id: 'sa-3', status: 'mystery' }, 2).status).toBe('interrupted')
    expect(subagentProgressFromSnapshot({ closed: true, id: 'sa-4', status: 'mystery' }, 3).status).toBe('completed')
    expect(subagentProgressFromSnapshot({ id: 'sa-5', status: 'idle' }, 4).status).toBe('queued')
    expect(subagentProgressFromSnapshot({ closed: true, id: 'sa-6', status: 'idle' }, 5).status).toBe('completed')
  })

  it('reattaches a mid-turn session with its unfinished subagents still live', async () => {
    const historyItems: Msg[][] = []
    const gw = {
      request: vi.fn(async (method: string) => {
        if (method !== 'session.activate') throw new Error(`unexpected gateway request: ${method}`)
        return {
          messages: [], running: true, session_id: 'busy-session', session_key: 'key:busy', status: 'working',
          subagent_snapshots: [
            { id: 'sa-done', name: 'scout', status: 'completed', summary: 'found it', title: 'Scout repo' },
            { id: 'sa-live', name: 'auditor', status: 'running', title: 'Audit runtime' },
            { id: 'sa-queued', name: 'waiter', status: 'idle', title: 'Queued work' },
          ],
        } satisfies SessionActivateResponse
      }),
    } as unknown as GatewayClient

    await withLifecycle({
      gw, rpc: vi.fn() as GatewayRpc,
      setHistoryItems: (next: unknown) => { historyItems.push(typeof next === 'function' ? (next as (p: Msg[]) => Msg[])([]) : (next as Msg[])) },
    }, async ({ lifecycle, setup }) => {
      lifecycle.activateLiveSession('busy-session'); await settle(setup)
      expect(getTurnState().subagents.map(a => a.id)).toEqual(['sa-live', 'sa-queued'])
      expect(getTurnState().subagents.map(a => a.status)).toEqual(['running', 'queued'])
      expect(historyItems.at(-1)?.find(i => i.kind === 'trail')?.subagents?.map(a => a.id)).toEqual(['sa-done'])
      expect(getSpawnHistory().flatMap(s => s.subagents.map(a => a.id))).toEqual(['sa-done'])
    })
  })

  it('archives every persisted subagent when the reattached session is idle', async () => {
    const gw = {
      request: vi.fn(async () => ({
        messages: [], running: false, session_id: 'idle-session', session_key: 'key:idle', status: 'idle',
        subagent_snapshots: [{ id: 'orphan', name: 'ghost', status: 'running', title: 'Orphaned child' }],
      } satisfies SessionActivateResponse)),
    } as unknown as GatewayClient

    await withLifecycle({ gw, rpc: vi.fn() as GatewayRpc }, async ({ lifecycle, setup }) => {
      lifecycle.activateLiveSession('idle-session'); await settle(setup)
      expect(getTurnState().subagents).toEqual([])
      expect(getSpawnHistory().flatMap(s => s.subagents.map(a => a.id))).toEqual(['orphan'])
    })
  })
})

it.each([false, true])('restores todos and messages after visiting another chat (running=%s)', async running => {
  const todos = Array.from({ length: 5 }, (_, i) => ({ id: String(i), content: `Task ${i}`, status: i < 3 ? 'completed' : 'pending' }))
  const messages = Array.from({ length: 24 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', text: `Message ${i}` }))
  const gw = {
    request: vi.fn(async (_m: string, p: { session_id: string }) => ({
      session_id: p.session_id, messages: p.session_id === 'original' ? messages : [],
      todos: p.session_id === 'original' ? todos : [], running: p.session_id === 'original' && running,
    })),
  } as unknown as GatewayClient

  await withLifecycle({ cols: 120, gw, height: 30, rpc: vi.fn() as GatewayRpc, width: 120 }, async ({ lifecycle, setHistoryItems }) => {
    for (const id of ['original', 'other', 'original']) {
      act(() => lifecycle.activateLiveSession(id))
      await vi.waitFor(() => expect(getUiState().sid).toBe(id), { interval: 2 })
      expect(getTurnState().todos).toHaveLength(id === 'original' ? 5 : 0)
    }
    expect(getTurnState().todos.filter(t => t.status === 'completed')).toHaveLength(3)
    expect(setHistoryItems.mock.lastCall?.[0]).toHaveLength(24)
    turnController.startMessage(); expect(getTurnState().todos).toHaveLength(5)
    turnController.recordTodos([]); expect(getTurnState().todos).toHaveLength(0)
  })
})

describe('session switch delivery', () => {
  it('marks the composer as switching until a tab switch or /new commits or fails', async () => {
    patchUiState({ sid: 'old' })
    const activate = deferred<SessionActivateResponse>(), create = deferred<null | SessionCreateResponse>()
    const gw = { request: vi.fn(() => activate.promise) } as unknown as GatewayClient
    const rpc = vi.fn((m: string) => (m === 'session.create' ? create.promise : Promise.resolve({ provider_configured: true }))) as GatewayRpc

    await withLifecycle({ gw, rpc }, async ({ lifecycle, setup }) => {
      lifecycle.activateLiveSession('next')
      expect(getUiState()).toMatchObject({ sid: 'old', switching: true })
      activate.resolve({ messages: [], session_id: 'next' })
      await vi.waitFor(() => expect(getUiState()).toMatchObject({ sid: 'next', switching: false }), { interval: 2 })

      const creating = lifecycle.newSession(); await settle(setup)
      expect(getUiState()).toMatchObject({ sid: 'next', switching: true })
      create.resolve(null); await creating
      expect(getUiState()).toMatchObject({ sid: 'next', switching: false })
    })
  })

  it('releases the stream held during activation only after resetting onto the new session', async () => {
    patchUiState({ sid: 'old' }); turnController.bufRef = 'old view text'
    const finishSessionRecovery = vi.fn(() => {
      expect(getUiState().sid).toBe('next'); expect(turnController.bufRef).toBe('one ')
      turnController.recordMessageDelta({ text: 'two' })
    })
    const gw = {
      request: vi.fn(async () => ({ messages: [], session_id: 'next', recovery_pending: true, running: true, status: 'working', inflight: { assistant: 'one ', streaming: true } })),
      finishSessionRecovery,
    } as unknown as GatewayClient

    await withLifecycle({ gw }, async ({ lifecycle }) => {
      lifecycle.activateLiveSession('next')
      await vi.waitFor(() => expect(finishSessionRecovery).toHaveBeenCalledWith('next'), { interval: 2 })
      expect(turnController.bufRef).toBe('one two')
    })
  })

  it('discards the held stream of an activation superseded before it could be shown', async () => {
    patchUiState({ sid: 'old' })
    const first = deferred<SessionActivateResponse>()
    const finishSessionRecovery = vi.fn(), discardSessionRecovery = vi.fn()
    const gw = {
      request: vi.fn((_m: string, p: { session_id: string }) => p.session_id === 'first' ? first.promise : Promise.resolve({ messages: [], session_id: 'second', recovery_pending: true })),
      finishSessionRecovery, discardSessionRecovery,
    } as unknown as GatewayClient

    await withLifecycle({ gw }, async ({ lifecycle }) => {
      lifecycle.activateLiveSession('first')
      await vi.waitFor(() => expect(gw.request).toHaveBeenCalledTimes(1), { interval: 2 })
      lifecycle.activateLiveSession('second')
      first.resolve({ messages: [], session_id: 'first', recovery_pending: true })
      await vi.waitFor(() => expect(finishSessionRecovery).toHaveBeenCalledWith('second'), { interval: 2 })
      expect(discardSessionRecovery).toHaveBeenCalledWith('first')
      expect(finishSessionRecovery).not.toHaveBeenCalledWith('first')
      expect(getUiState()).toMatchObject({ sid: 'second', switching: false })
    })
  })

  it.each(['activate', 'resume'] as const)('disarms the transport hold when committing a %s fails', async kind => {
    patchUiState({ sid: 'old' })
    const finishSessionRecovery = vi.fn(), discardSessionRecovery = vi.fn()
    const gw = { request: vi.fn(async () => ({ messages: [], session_id: 'next', recovery_pending: true })), finishSessionRecovery, discardSessionRecovery } as unknown as GatewayClient

    await withLifecycle({ gw, setHistoryItems: () => { throw new Error('render failed') } }, async ({ lifecycle, sys }) => {
      if (kind === 'activate') lifecycle.activateLiveSession('next')
      else lifecycle.resumeById('next')
      await vi.waitFor(() => expect(sys).toHaveBeenCalledWith('error: render failed'), { interval: 2 })
      expect(discardSessionRecovery).toHaveBeenCalledWith('next')
      expect(finishSessionRecovery).not.toHaveBeenCalled()
      expect(getUiState().switching).toBe(false)
    })
  })

  it('disarms the transport hold when the switch answer is not a session', async () => {
    patchUiState({ sid: 'old' })
    const discardSessionRecovery = vi.fn()
    const gw = { request: vi.fn(async () => 'garbage'), discardSessionRecovery } as unknown as GatewayClient

    await withLifecycle({ gw }, async ({ lifecycle, sys }) => {
      lifecycle.activateLiveSession('next')
      await vi.waitFor(() => expect(sys).toHaveBeenCalledWith('error: invalid response: session.activate'), { interval: 2 })
      expect(discardSessionRecovery).toHaveBeenCalledWith()
      expect(getUiState()).toMatchObject({ sid: 'old', switching: false })
    })
  })

  it('releases prompts held for a switch that never commits', async () => {
    patchUiState({ sid: 'old' })
    const rpc = vi.fn(async (m: string) => (m === 'session.create' ? null : { provider_configured: true })) as GatewayRpc
    await withLifecycle({ rpc }, async ({ composerActions, lifecycle }) => {
      await lifecycle.newSession()
      expect(composerActions.activateSessionQueue).not.toHaveBeenCalled()
      expect(composerActions.releaseSwitchHold).toHaveBeenCalledTimes(1)
      expect(getUiState()).toMatchObject({ sid: 'old', switching: false })
    })
  })
})

describe('trimLastExchange', () => {
  it('removes the undone exchange even behind the /undo echo and a tool trail', () => {
    const items: Msg[] = [
      { role: 'user', text: 'earlier' }, { role: 'assistant', text: 'earlier reply' },
      { role: 'user', text: 'run the tests' }, { kind: 'trail', role: 'system', text: '', tools: ['bash'] },
      { role: 'assistant', text: 'all green' }, { kind: 'outcome', role: 'assistant', text: 'done' },
      { kind: 'slash', role: 'system', text: '/undo' },
    ]
    expect(trimLastExchange(items)).toEqual([
      { role: 'user', text: 'earlier' }, { role: 'assistant', text: 'earlier reply' }, { kind: 'slash', role: 'system', text: '/undo' },
    ])
  })

  it('leaves a transcript with no user prompt untouched', () => {
    const items: Msg[] = [{ kind: 'intro', role: 'system', text: '' }, { kind: 'slash', role: 'system', text: '/undo' }]
    expect(trimLastExchange(items)).toEqual(items)
  })
})

describe('resume state and swarm hydration', () => {
  it('hydrates title, goal, usage, todos, deduplicated spawn history, and full Immortals board on resume', async () => {
    const gw = {
      request: vi.fn(async (method: string) => {
        if (method === 'session.resume') {
          return {
            session_id: 'resumed-1', resumed: 'resumed-1', title: 'Immortals Resume Test', running: false, status: 'idle',
            messages: [{ role: 'user', text: 'hello' }, { role: 'assistant', text: 'world' }],
            todos: [{ id: 't1', content: 'Verify restored board', status: 'in_progress' }],
            subagent_snapshots: [{ id: 'sa-1', name: 'reviewer', title: 'Review diff', status: 'completed' }],
            info: {
              session_id: 'resumed-1', model: 'gpt-4o', mode: 'plan', reasoning_effort: 'high',
              goal: 'Ship resume fix', goal_phase: 'active', skills: {}, tools: {},
              usage: { input: 300, output: 120, total: 420, turns: 2, calls: 2, cost_usd: 0.04 },
            },
          } as SessionResumeResponse
        }
        if (method === 'swarm.status') {
          return {
            active: true, session_id: 'resumed-1', title: 'Restored Swarm', head: 2,
            overview: { summary: '2 posts restored', markdown: 'Restored overview' },
            channels: [{ name: 'main', topic: '', created_by: 'coordinator', archived: false, subscriber_count: 2 }],
            members: [
              { name: 'coordinator', role: 'coordinator', model: 'gpt-4o', model_display_name: 'gpt-4o', workspace: 'inherit', state: 'waiting', killed: false, channels: ['main'], last_read_seq: 2 },
              { name: 'auditor', role: 'worker', model: 'gpt-4o', model_display_name: 'gpt-4o', workspace: 'inherit', state: 'stopped', killed: false, channels: ['main'], last_read_seq: 2, last_post_seq: 2 },
            ],
          }
        }
        if (method === 'swarm.board') {
          return {
            head: 2,
            messages: [
              { seq: 1, agent: 'coordinator', channel: 'main', text: '@auditor check resume', mentions: ['auditor'], channel_mentions: [], broadcast: false, time: '04:00:00' },
              { seq: 2, agent: 'auditor', channel: 'main', text: '@coordinator [done] all restored', mentions: ['coordinator'], channel_mentions: [], broadcast: false, time: '04:01:00' },
            ],
          }
        }
        return {}
      }),
    } as unknown as GatewayClient

    await withLifecycle({ cols: 120, gw, height: 24, width: 80 }, async ({ lifecycle }) => {
      act(() => lifecycle.resumeById('resumed-1'))
      await vi.waitFor(() => expect(getSwarmSliceForSession($swarmStore.get(), 'resumed-1').messages).toHaveLength(2), { interval: 2 })

      expect(getUiState()).toMatchObject({
        sid: 'resumed-1', sessionTitle: 'Immortals Resume Test',
        info: expect.objectContaining({ model: 'gpt-4o', mode: 'plan', reasoning_effort: 'high', goal: 'Ship resume fix', goal_phase: 'active' }),
        usage: expect.objectContaining({ input: 300, output: 120, turns: 2, cost_usd: 0.04 }),
      })
      expect(getTurnState().todos).toEqual([{ id: 't1', content: 'Verify restored board', status: 'in_progress' }])
      expect(spawnHistoryForSession(getSpawnHistory(), 'resumed-1')).toHaveLength(1)

      const slice = getSwarmSliceForSession($swarmStore.get(), 'resumed-1')
      expect(slice.status?.title).toBe('Restored Swarm')
      expect(slice.status?.overview?.summary).toBe('2 posts restored')
      expect(slice.messages[1]?.text).toContain('all restored')

      act(() => lifecycle.resumeById('resumed-1'))
      await vi.waitFor(() => expect(gw.request).toHaveBeenCalledWith('session.resume', expect.objectContaining({ session_id: 'resumed-1' })), { interval: 2 })
      expect(spawnHistoryForSession(getSpawnHistory(), 'resumed-1')).toHaveLength(1)
    })
  })
})
