// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { GoalOverlay } from '../opentui/goalOverlay.js'
import { SessionFollowups } from '../opentui/sessionFollowups.js'
import { DARK_THEME } from '../theme.js'
import {
  expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn,
  settle, typeText, waitForCond, waitForFrame, withGateway, withScreen,
} from './support/overlayRenderHarness.js'

const job = {
  id: 'check', target_session_id: 'owner', prompt: 'Check deployment health', paused: false, schedule: '',
  execution_state: 'idle', runs_started: 3, max_runs: 10, expires_at: '2099-02-01T00:00:00Z',
  next_run_at: '2099-01-01T00:00:00Z', last_run_at: null,
}
const response = (jobs: unknown[], owner = 'owner') => ({ ok: true, owner_session_id: owner, jobs })
const inspectedGoal = {
  ok: true, session_id: 'owner',
  goal: {
    id: 'goal-1', revision: 3, objective: 'Deploy safely', phase: 'blocked', roundsStarted: 2, maxGoalRounds: 5,
    blockedReason: { code: 'missing-check', message: 'Health check is unavailable.' },
    criteria: [
      { id: 'tests', description: 'All deployment tests pass', evidence: { toolCallId: 'call-7', summary: 'bun test passed', recordedAt: 1_000 } },
      { id: 'health', description: 'The health endpoint responds' },
    ],
  },
}
const decisionGoal = (over: Record<string, unknown> = {}) => ({
  ok: true, session_id: 'owner',
  goal: {
    id: 'goal-1', revision: 3, objective: 'Deploy safely', phase: 'active', roundsStarted: 1, maxGoalRounds: 5,
    criteria: [{ id: 'tests', description: 'All deployment tests pass' }], ...over,
  },
})

const withGoal = <T,>(
  goalOrRpc: RpcFn | Record<string, unknown>,
  fn: (ctx: { rpc: ReturnType<typeof vi.fn>; screen: RenderScreen }) => Promise<T>,
  { goal = 'Deploy safely', height = 30, width = 120 }: { goal?: string | null; height?: number; width?: number } = {},
) => {
  if (goal === null) patchUiState({ sid: 'owner' })
  else patchUiState({ sid: 'owner', info: { model: 'test', skills: {}, tools: {}, goal, goal_phase: 'active' } })
  const rpc: RpcFn = typeof goalOrRpc === 'function' ? goalOrRpc : async m => (m === 'goal.inspect' ? goalOrRpc : response([job]))
  return withGateway(<GoalOverlay t={DARK_THEME} />, async ctx => { await settle(ctx.screen, 5); return fn({ rpc: ctx.rpc, screen: ctx.screen }) }, { height, rpc, width })
}

const withSwitchableFollowups = (
  rpc: ReturnType<typeof vi.fn>,
  fn: (ctx: { screen: RenderScreen; switchOwner: (owner: string) => void }) => Promise<void>,
  { expanded = false, height = 20, width = 150 }: { expanded?: boolean; height?: number; width?: number } = {},
) => {
  let switchOwner!: (owner: string) => void
  function Harness() {
    const [owner, setOwner] = useState('owner')
    switchOwner = setOwner
    return <GatewayProvider value={{ rpc } as unknown as GatewayServices}><SessionFollowups t={DARK_THEME} sessionId={owner} expanded={expanded} /></GatewayProvider>
  }
  return withScreen(<Harness />, ({ screen }) => fn({ screen, switchOwner }), { height, width })
}

afterEach(() => { resetOverlayState(); resetUiState() })

it.each([[220, 65], [40, 18]])('renders populated follow-ups beside a goal and opens controls at %ix%i', async (width, height) => {
  patchOverlayState({ goal: true })
  await withGoal(async () => response([{ ...job, latest_attempt: { state: 'failed' } }]), async ({ rpc, screen }) => {
    const frame = await waitForFrame(screen, '3/10 attempts')
    expectFrame(frame, width >= 100 ? ['Deploy safely', 'Next', 'Latest: failed'] : ['Deploy safely', 'Next'])
    expect(rpc).toHaveBeenCalledWith('schedule.list', { scope: 'session', owner_session_id: 'owner', summary: true }, { reportError: false })
    await pressKey(screen, 'l')
    expect(getOverlayState()).toMatchObject({ goal: false, loops: true })
  }, { height, width })
})

it.each([[220, 65], [40, 18]])('renders inspected criteria, evidence, rounds, and blockers at %ix%i', (width, height) =>
  withGoal(inspectedGoal, async ({ rpc, screen }) => {
    if (width < 60) await pressKey(screen, 'end')
    expectFrame(
      screen,
      width >= 60
        ? ['rounds 2/5', 'Health check is unavailable.', 'ACCEPTANCE CRITERIA', 'All deployment tests pass', 'bun test passed', 'tool call-7', 'The health endpoint responds', 'Pending evidence', 'model-assessed relevance']
        : ['rounds 2/5', 'Health check is unavailable.', 'ACCEPTANCE CRITERIA'],
      ['TIME LIMIT'],
    )
    expect(rpc).toHaveBeenCalledWith('goal.inspect', {})
  }, { goal: 'fallback', height, width }))

it.each([
  ['configured wall-clock goal limit with elapsed and remaining time', () => ({ ...inspectedGoal, goal: { ...inspectedGoal.goal, maxDurationMs: 120_000, createdAt: Date.now() - 30_000 } }), ['TIME LIMIT', 'elapsed', 'remaining'], ['token'], { goal: 'fallback', width: 120, height: 30 }],
  ['expired wall-clock goal limit explicitly', () => ({ ...inspectedGoal, goal: { ...inspectedGoal.goal, maxDurationMs: 1_000, createdAt: Date.now() - 2_000 } }), ['TIME LIMIT', 'remaining 0s', 'EXPIRED'], [], { goal: 'fallback', width: 120, height: 30 }],
  ['counted goal tokens against the configured cap and pending calls', () => ({ ...inspectedGoal, goal: { ...inspectedGoal.goal, maxTotalTokens: 500 }, token_usage: { inputTokens: 120, outputTokens: 30, measuredCalls: 2, settledCalls: 1, pendingCalls: 1, complete: false } }), ['TOKEN BUDGET', '150 / 500 tokens', '1 pending calls', 'usage unknown'], [], { goal: 'fallback', width: 140, height: 30 }],
  ['fully measured goal token ledger complete', () => ({ ...inspectedGoal, goal: { ...inspectedGoal.goal, maxTotalTokens: 100 }, token_usage: { inputTokens: 12, outputTokens: 8, measuredCalls: 1, settledCalls: 1, pendingCalls: 0, complete: true } }), ['20 / 100 tokens', '0 pending calls', 'usage complete'], ['usage unknown'], { goal: 'fallback', width: 140, height: 30 }],
  ['absent goal ledger without inferring zero tokens', () => ({ ...inspectedGoal, goal: { ...inspectedGoal.goal, maxTotalTokens: 500 } }), ['TOKEN BUDGET · No usage recorded · cap 500'], ['0 / 500 tokens'], { goal: 'fallback', width: 140, height: 30 }],
  ['resume required when a queued continuation is disarmed', () => ({ ...decisionGoal(), goal: { ...decisionGoal().goal, activation: 'disarmed' }, continuation: { version: 1, id: 'wake-1', sessionId: 'owner', goalId: 'goal-1', revision: 3, state: 'queued', queuedAt: 1_000 } }), ['/goal resume required'], [], { width: 120, height: 30 }],
  ['malformed current milestone projection rejection', () => ({ ...decisionGoal(), goal: { ...decisionGoal().goal, currentMilestone: '' } }), ['Goal details unavailable: Invalid goal inspection milestone'], [], { width: 100, height: 26 }],
] as const)('renders %s', (_label, makePayload, has, not, opts) =>
  withGoal(makePayload(), async ({ screen }) => { expectFrame(screen, has, not) }, opts))

it('keeps the last valid inspection visible when refresh fails', () => {
  let inspections = 0
  return withGoal(
    async m => m === 'goal.inspect' ? (++inspections === 1 ? inspectedGoal : { ok: false, error: 'temporary goal service failure' }) : response([job]),
    async ({ rpc, screen }) => {
      await pressKeys(screen, ['r', 'end'])
      await settle(screen, 4)
      expectFrame(screen, ['All deployment tests pass', 'Goal details unavailable: temporary goal service failure'])
      expect(rpc).toHaveBeenCalledTimes(3)
      expect(rpc).toHaveBeenCalledWith('goal.inspect', {})
      expect(rpc.mock.calls.filter(c => c[0] === 'goal.inspect')).toHaveLength(2)
    },
    { goal: 'fallback' },
  )
})

it('ignores an inspection response from a previous session after switching sessions', () => {
  const [first, second] = [makeDeferred<unknown>(), makeDeferred<unknown>()]
  let reqs = 0
  return withGoal(
    m => m === 'goal.inspect' ? (reqs++ === 0 ? first.promise : second.promise) : Promise.resolve(response([job])),
    async ({ screen }) => {
      act(() => patchUiState({ sid: 'new-owner', info: { model: 'test', skills: {}, tools: {}, goal: 'new fallback', goal_phase: 'active' } }))
      await settle(screen, 5)
      act(() => second.resolve({ ok: true, session_id: 'new-owner', goal: { ...inspectedGoal.goal, objective: 'New session objective', criteria: [] } }))
      await settle(screen, 4)
      act(() => first.resolve({ ...inspectedGoal, goal: { ...inspectedGoal.goal, currentMilestone: 'Old session milestone' } }))
      await settle(screen, 4)
      expectFrame(screen, ['New session objective'], ['Deploy safely', 'All deployment tests pass', 'Old session milestone'])
    },
    { goal: 'old fallback' },
  )
})

it('accepts a selected criterion with an explicit human note', () => {
  const accepted = decisionGoal({ revision: 4, criteria: [{ id: 'tests', description: 'All deployment tests pass', evidence: { kind: 'user-decision', decisionId: 'decision-1', summary: 'Verified the deployment checks.', recordedAt: 2_000 } }] })
  let current = decisionGoal()
  return withGoal(
    async m => m === 'goal.decision' ? (current = accepted) : m === 'goal.inspect' ? current : response([job]),
    async ({ rpc, screen }) => {
      await pressKeys(screen, ['a', { type: 'Verified the deployment checks.' }, 'RETURN'])
      expect(rpc).toHaveBeenCalledWith('goal.decision', { session_id: 'owner', goal_id: 'goal-1', revision: 3, criterion_id: 'tests', summary: 'Verified the deployment checks.' })
      await waitForFrame(screen, 'Human decision (user confirmed)')
    },
  )
})

it('cancels decision editing without changing the inspector', () =>
  withGoal(decisionGoal(), async ({ rpc, screen }) => {
    await pressKeys(screen, ['a', { type: 'draft note' }])
    await pressEscape(screen)
    expectFrame(screen, ['All deployment tests pass'], ['ACCEPT CRITERION · HUMAN DECISION'])
    expect(rpc.mock.calls.some(c => c[0] === 'goal.decision')).toBe(false)
  }, { height: 26, width: 100 }))

it('keeps a draft after a stale revision error and offers refresh review', () => {
  let [revision, attempts] = [3, 0]
  return withGoal(
    async m => {
      if (m === 'goal.decision') {
        if (++attempts === 1) { revision = 4; return { ok: false, error: 'stale goal revision' } }
        revision = 5
      }
      return m === 'goal.inspect' || m === 'goal.decision' ? decisionGoal({ revision }) : response([job])
    },
    async ({ rpc, screen }) => {
      await pressKeys(screen, ['a', { type: 'keep this explanation' }, 'RETURN'])
      await waitForFrame(screen, 'Draft kept')
      await pressKeys(screen, ['CTRL+r'])
      await waitForFrame(screen, f => !f.includes('ACCEPT CRITERION · HUMAN DECISION'))
      await pressKey(screen, 'a')
      await waitForFrame(screen, 'keep this explanation')
      await pressKey(screen, 'RETURN')
      await waitForCond(() => expect(rpc).toHaveBeenCalledWith('goal.decision', { session_id: 'owner', goal_id: 'goal-1', revision: 4, criterion_id: 'tests', summary: 'keep this explanation' }))
    },
  )
})

it('typing shortcuts and pasting multiline notes never accepts a criterion', () =>
  withGoal(decisionGoal(), async ({ rpc, screen }) => {
    await pressKey(screen, 'a')
    await act(async () => { await screen.mockInput.pasteBracketedText('review layout\nsecond line') })
    await settle(screen)
    expectFrame(await waitForFrame(screen, 'review layout'), ['second line', 'Enter accept'])
    expect(rpc.mock.calls.some(c => c[0] === 'goal.decision')).toBe(false)
  }, { goal: null, height: 20, width: 48 }))

it('ignores a late decision response after the user switches sessions', () => {
  const pending = makeDeferred<unknown>()
  let switched = false
  return withGoal(
    m => m === 'goal.decision' ? pending.promise : Promise.resolve(m === 'goal.inspect'
      ? switched ? { ...decisionGoal({ id: 'goal-2', objective: 'New session objective', criteria: [] }), session_id: 'new-owner' } : decisionGoal()
      : response([job])),
    async ({ rpc, screen }) => {
      await pressKey(screen, 'a')
      await typeText(screen, 'I accept')
      await pressKey(screen, 'RETURN')
      await waitForCond(() => expect(rpc.mock.calls.some(c => c[0] === 'goal.decision')).toBe(true))
      switched = true
      act(() => patchUiState({ sid: 'new-owner' }))
      await waitForFrame(screen, 'New session objective')
      act(() => pending.resolve(decisionGoal({ revision: 4 })))
      await settle(screen, 4)
      expectFrame(screen, ['New session objective'], ['Deploy safely', 'Draft kept'])
    },
    { goal: null, height: 28, width: 100 },
  )
})

it('accepts an uncapped goal carrying createdAt and renders human and model evidence separately', () =>
  withGoal(decisionGoal({
    createdAt: 123,
    criteria: [
      { id: 'tests', description: 'All deployment tests pass', evidence: { kind: 'tool-result', toolCallId: 'call-7', summary: 'bun test passed', recordedAt: 1_000 } },
      { id: 'review', description: 'Human review completed', evidence: { kind: 'user-decision', decisionId: 'decision-2', summary: 'Reviewed manually.', recordedAt: 2_000 } },
    ],
  }), async ({ screen }) => {
    await pressKey(screen, 'end')
    expectFrame(screen, ['model-assessed relevance', 'Human decision (user confirmed)'], ['TIME LIMIT'])
  }))

it.each([
  [{ state: 'queued', round: 1 }, 'CONTINUATION · queued · waiting'],
  [{ state: 'running', round: 2 }, 'CONTINUATION · running round 2'],
  [{ state: 'settled', round: 2 }, 'CONTINUATION · settled'],
  [{ state: 'interrupted', round: 2, reason: 'provider stopped' }, 'last round not rerun automatically'],
  [{ state: 'cancelled', reason: 'user cancelled' }, 'CONTINUATION · cancelled · user cancelled'],
] as const)('renders continuation metadata (%j)', (continuation, expected) =>
  withGoal({ ...decisionGoal(), continuation: { version: 1, id: 'wake-1', sessionId: 'owner', goalId: 'goal-1', revision: 3, queuedAt: 1_000, ...continuation } },
    async ({ screen }) => { expectFrame(screen, [expected]) }))

it.each([[120, 30], [40, 16]])('renders a multiline current milestone at %ix%i', (width, height) =>
  withGoal({ ...decisionGoal(), goal: { ...decisionGoal().goal, currentMilestone: 'Validate the health endpoint\nthen review the rollout evidence.' } },
    async ({ screen }) => { expectFrame(screen, ['CURRENT MILESTONE', 'Validate the health endpoint']) }, { height, width }))

it('labels a completed goal milestone as the last milestone and leaves legacy goals blank', () => {
  let current: Record<string, unknown> = { ...decisionGoal(), goal: { ...decisionGoal().goal, phase: 'complete', currentMilestone: 'Release verified' } }
  return withGoal(async m => (m === 'goal.inspect' ? current : response([job])), async ({ screen }) => {
    expectFrame(screen, ['LAST MILESTONE', 'Release verified'])
    current = { ...decisionGoal(), goal: { ...decisionGoal().goal } }
    await pressKey(screen, 'r')
    await settle(screen, 4)
    expectFrame(screen, [], ['Release verified'])
  }, { height: 26, width: 100 })
})

it('polls goal inspection every three seconds without overlapping requests', async () => {
  let [active, maxActive, calls] = [0, 0, 0]
  let intervalCallback: (() => void) | undefined
  let intervalDelay: number | undefined
  const spy = vi.spyOn(globalThis, 'setInterval').mockImplementation(((cb: TimerHandler, delay?: number) => {
    intervalCallback = cb as () => void
    intervalDelay = delay
    return 1 as ReturnType<typeof setInterval>
  }) as typeof setInterval)
  const finishers: Array<() => void> = []
  try {
    await withGoal(
      m => {
        if (m !== 'goal.inspect') return Promise.resolve(response([job]))
        calls++; active++; maxActive = Math.max(maxActive, active)
        return new Promise(resolve => { finishers.push(() => { active--; resolve(inspectedGoal) }) })
      },
      async ({ screen }) => {
        expect(calls).toBe(1)
        expect(intervalDelay).toBe(3_000)
        expect(intervalCallback).toBeDefined()
        await act(async () => { intervalCallback?.(); await Promise.resolve() }); await settle(screen)
        expect(calls).toBe(1)
        await act(async () => { finishers.shift()?.(); await Promise.resolve() }); await settle(screen)
        await act(async () => { intervalCallback?.(); await Promise.resolve() }); await settle(screen)
        expect(calls).toBe(2)
        expect(maxActive).toBe(1)
      },
      { goal: 'fallback' },
    )
  } finally { spy.mockRestore() }
})

it.each([
  [{ expires_at: '2000-01-01T00:00:00Z' }, 'Expired'],
  [{ runs_started: 10 }, 'Attempt limit reached'],
  [{ paused: true }, 'Paused'],
  [{ paused: true, metadata: { followup_completion: { source: 'model_reported' } } }, 'Condition met · model reported'],
  [{ metadata: { execution_recovery_required: true } }, 'Needs review'],
  [{ execution_state: 'cancelling', runs_started: 10 }, 'Cancelling'],
  [{ execution_state: 'running', runs_started: 10 }, 'Running or queued'],
])('renders the actual eligibility without promising another wake: %j', (changes, expected) =>
  withGateway(<SessionFollowups t={DARK_THEME} sessionId="owner" />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, expected), [], ['Next'])
  }, { height: 20, rpc: async () => response([{ ...job, ...changes }]), width: 150 }))

it('discards an old conversation response after switching and shows errors instead of stale wake promises', async () => {
  const old = makeDeferred<unknown>()
  const rpc = vi.fn(async (_m: string, p: { owner_session_id: string }) => p.owner_session_id === 'owner' ? old.promise : { ok: false, error: 'Disconnected' })
  await withSwitchableFollowups(rpc, async ({ screen, switchOwner }) => {
    act(() => switchOwner('second'))
    await settle(screen, 4)
    old.resolve(response([job]))
    expectFrame(await waitForFrame(screen, 'Follow-ups unavailable'), [], ['3/10 attempts'])
  })
})

it('refuses a mismatched owner returned by the daemon', () =>
  withGateway(<SessionFollowups t={DARK_THEME} sessionId="owner" />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Follow-ups unavailable'), [], ['3/10 attempts'])
  }, { height: 20, rpc: async () => response([job], 'other'), width: 80 }))

it.each([true, false])('shows blocked lifetime tokens instead of promising a wake (complete=%s)', complete =>
  withGateway(<SessionFollowups t={DARK_THEME} sessionId="owner" expanded />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, complete ? 'Token threshold reached' : 'Token usage incomplete'), [`Lifetime tokens: ${complete ? 20 : 5} / 20`], ['Next 2099'])
  }, { height: 20, rpc: async () => response([{ ...job, token_budget: { used: complete ? 20 : 5, maximum: 20, complete, blocked: true } }]), width: 100 }))

it('ignores a rejected refresh after changing conversations without reporting it globally', async () => {
  const old = makeDeferred<unknown>()
  const rpc = vi.fn(async (_m: string, p: { owner_session_id: string }, opts?: { reportError?: boolean }) => {
    expect(opts?.reportError).toBe(false)
    return p.owner_session_id === 'owner' ? await old.promise : response([], 'second')
  })
  await withSwitchableFollowups(rpc, async ({ screen, switchOwner }) => {
    act(() => switchOwner('second'))
    await settle(screen, 4)
    old.reject(new Error('The active conversation changed; refresh its follow-ups before acting'))
    expectFrame(await waitForFrame(screen, 'No follow-ups'), [], ['conversation changed', 'unavailable'])
  }, { expanded: true, height: 18, width: 80 })
})
