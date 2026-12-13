// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession, type TurnRunControls, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { chargeModelCall } from '../src/llms/callBudget.js'
import { admitGoalRound, completeGoal, createGoal, editGoal, getGoal, pauseGoal, resetGoalActivations } from '../src/runtime/goalDomain.js'
import { GoalTokenLedger } from '../src/runtime/goalTokenLedger.js'
import { claimGoalWake, queueGoalWake, readGoalWake } from '../src/runtime/goalWake.js'
import { joinMetadataSidecar, sidecarPathFor } from '../src/session/metadataSidecar.js'
import { InMemoryDaemonClient, SocketDaemonClient, type DaemonRpcFrame } from './support/daemonHarness.js'
import { deferred, waitUntil, withTempDir } from './support/tempWorkspace.js'

type GoalClient = InMemoryDaemonClient | SocketDaemonClient

async function persistedRecord(path: string): Promise<Record<string, any>> {
  const record = await Bun.file(path).json() as Record<string, any>; expect(await joinMetadataSidecar(record, sidecarPathFor(path))).toBe(0); return record
}

interface TurnRecord { readonly text: string; readonly displayText: string | undefined; readonly goalRound: number | undefined }

class GoalScriptRunner implements TurnRunner {
  readonly turns: TurnRecord[] = []
  constructor(private readonly script: (session: DaemonSession, turn: TurnRecord, index: number) => 'silent' | 'failed' | 'stalled' | void) {}
  async *run(session: DaemonSession, text: string, _signal: AbortSignal, controls?: TurnRunControls): AsyncGenerator<DaemonEvent> {
    const index = this.turns.length, record: TurnRecord = { text, displayText: controls?.displayText, goalRound: controls?.goalRound }; this.turns.push(record); const outcome = this.script(session, record, index); if (outcome === 'silent') return
    if (outcome === 'stalled') { yield { type: 'notification', payload: { level: 'error', message: 'Provider stream stalled: no chunk received within 120000ms (stream inactivity timeout)' } }; return }
    if (outcome === 'failed') {
      yield { type: 'notification', payload: { level: 'error', message: 'stream request failed (403): quota' } }
      yield { type: 'text_part', payload: { text: '[error] stream request failed (403): quota' } }; return
    }
    yield { type: 'text_part', payload: { text: `turn ${index}` } }
  }
}

async function withServer(
  prefix: string, runner: TurnRunner, body: (client: GoalClient, runtime: InMemoryDaemonRuntime, directory: string) => Promise<void>,
  serverOptions: Partial<ConstructorParameters<typeof DaemonServer>[0]> & { readonly realSocket?: boolean } = {},
): Promise<void> {
  resetGoalActivations(); const { realSocket, ...opts } = serverOptions
  await withTempDir(async directory => {
    const socketPath = join(directory, 'daemon.sock')
    const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: directory, model: 'goal-model', sessionDirectory: join(directory, 'sessions') })
    const goalTokenLedger = new GoalTokenLedger(join(directory, 'goal-tokens.sqlite'))
    const server = new DaemonServer({ socketPath, runtime, goalTokenLedger, autoTitle: false, ...opts }); if (realSocket) await server.start()
    const client: GoalClient = realSocket ? await SocketDaemonClient.connect(socketPath) : new InMemoryDaemonClient(server, 'goal-session')
    try {
      await client.call('initialize', { session_key: 'goal-session' }); await body(client, runtime, directory)
    } finally { client.close(); await server.stop(); goalTokenLedger.close(); resetGoalActivations() }
  }, prefix)
}

const waitFor = (predicate: () => boolean, timeoutMs = 3_000) => waitUntil(predicate, timeoutMs, 5)

for (const previousState of ['queued', 'running'] as const) test(`a ${previousState} goal wake survives restart without replay until explicit resume`, async () => {
  resetGoalActivations()
  await withTempDir(async directory => {
    const sessionDirectory = join(directory, 'sessions')
    const seed = new InMemoryDaemonRuntime(undefined, { sessionDirectory, currentProjectDirectory: directory }), original = await seed.openSession('seed')
    const goal = createGoal(original.metadata, original.id, { objective: 'finish after review', maxGoalRounds: 5 }, Date.now())
    const wake = queueGoalWake(original.metadata, original.id, goal.id, goal.revision, Date.now())
    if (previousState === 'running') claimGoalWake(original.metadata, original.id, wake.id, 'old-process', admitGoalRound(original.metadata, original.id, Date.now())!.round, Date.now())
    await seed.flushSessions(); const rounds: number[] = []; let persistedClaim = false
    const runner: TurnRunner = { async *run(session, _t, _s, controls) {
      rounds.push(controls!.goalRound!); const saved = await persistedRecord(join(sessionDirectory, `${session.id}.json`)), recorded = readGoalWake(saved.metadata, session.id)!
      persistedClaim = recorded.state === 'running' && recorded.round === controls?.goalRound && getGoal(saved.metadata, session.id)?.roundsStarted === controls?.goalRound
      completeGoal(session.metadata, session.id, getGoal(session.metadata, session.id)!, Date.now()); yield { type: 'text_part', payload: { text: 'Verified and complete' } }
    } }
    const runtime = new InMemoryDaemonRuntime(runner, { sessionDirectory, currentProjectDirectory: directory })
    const server = new DaemonServer({ socketPath: join(directory, 'restarted.sock'), runtime, autoTitle: false, goalTokenOwner: 'new-process' })
    const client = new InMemoryDaemonClient(server)
    try {
      await client.call('initialize', { resume_session_id: original.id, project_dir: directory }); const restored = runtime.sessionStatus(original.id)!
      expect(getGoal(restored.metadata, restored.id)?.activation).toBe('disarmed')
      expect(readGoalWake(restored.metadata, restored.id)?.state).toBe(previousState === 'running' ? 'interrupted' : 'queued'); await Bun.sleep(30); expect(rounds).toEqual([]); expect(JSON.stringify(await client.callRaw('goal.inspect'))).toContain('continuation')
      await Promise.all([client.call('session.goal', { input: 'resume' }), client.call('session.goal', { input: 'resume' })])
      await waitFor(() => readGoalWake(restored.metadata, restored.id)?.state === 'settled'); expect(rounds).toEqual([previousState === 'running' ? 2 : 1]); expect(persistedClaim).toBe(true)
      expect(getGoal(restored.metadata, restored.id)?.phase).toBe('complete')
    } finally { client.close(); await server.stop(); resetGoalActivations() }
  }, 'xerxes-goal-wake-restart-')
})

for (const action of ['submit', 'cancel', 'disconnect'] as const) test(`goal claim persistence retains ownership during ${action}`, async () => {
  const runner = new GoalScriptRunner(s => { completeGoal(s.metadata, s.id, getGoal(s.metadata, s.id)!, Date.now()) })
  await withServer(`xerxes-goal-claim-${action}-`, runner, async (client, runtime) => {
    const session = runtime.sessionStatus('goal-session')!, goal = createGoal(session.metadata, session.id, { objective: 'persist before running' }, Date.now())
    pauseGoal(session.metadata, session.id, goal, Date.now()); const flush = runtime.flushSessions.bind(runtime), gate = deferred(); let savingClaim = false
    runtime.flushSessions = async () => { if (!savingClaim && readGoalWake(session.metadata, session.id)?.state === 'running') { savingClaim = true; await gate.promise } await flush() }
    try {
      await client.call('session.goal', { input: 'resume' }); await waitFor(() => savingClaim); expect(runner.turns).toHaveLength(0)
      if (action === 'disconnect') {
        client.close(); await waitFor(() => session.cancelRequested); expect(runtime.sessionStatus('goal-session')).toBe(session)
      } else {
        const res = await client.callRaw(action === 'cancel' ? 'turn.cancel' : 'turn.submit', action === 'cancel' ? {} : { text: 'second submission' })
        if (action === 'submit' && !JSON.stringify(res).includes('a turn is already active')) await client.next(f => JSON.stringify(f).includes('a turn is already active'))
      }
      gate.resolve(); await waitFor(() => ['settled', 'interrupted'].includes(readGoalWake(session.metadata, session.id)?.state ?? ''))
      expect(runner.turns.map(t => t.goalRound)).toEqual(action === 'submit' ? [1] : [])
      expect(getGoal(session.metadata, session.id)?.phase).toBe(action === 'submit' ? 'complete' : 'paused')
      expect(readGoalWake(session.metadata, session.id)?.state).toBe(action === 'submit' ? 'settled' : 'interrupted')
    } finally { gate.resolve(); runtime.flushSessions = flush }
  })
})

test('human work already queued at resume precedes the automatic goal wake', async () => {
  const runner = new GoalScriptRunner(s => { completeGoal(s.metadata, s.id, getGoal(s.metadata, s.id)!, Date.now()) })
  await withServer('xerxes-goal-human-priority-', runner, async (client, runtime) => {
    const session = runtime.sessionStatus('goal-session')!, goal = createGoal(session.metadata, session.id, { objective: 'wait for the person' }, Date.now())
    queueGoalWake(session.metadata, session.id, goal.id, goal.revision, Date.now()); pauseGoal(session.metadata, session.id, goal, Date.now())
    await Promise.all([client.call('session.goal', { input: 'resume' }), client.call('turn.submit', { text: 'urgent human work' })])
    await waitFor(() => getGoal(session.metadata, session.id)?.phase === 'complete' && !session.activeTurnId)
    expect(runner.turns.map(t => t.text)).toEqual(['urgent human work'])
  })
})

test('milestone commands persist before acknowledgement and survive session reload', async () => {
  const runner = new GoalScriptRunner(() => {})
  await withServer('xerxes-goal-milestone-', runner, async (client, runtime, directory) => {
    const session = runtime.sessionStatus('goal-session')!; createGoal(session.metadata, session.id, { objective: 'finish the full goal' }, Date.now())
    expect(JSON.stringify(await client.callRaw('session.goal', { input: 'milestone Verify cancellation under load' }))).toContain('Verify cancellation under load')
    const path = join(directory, 'sessions', `${session.id}.json`)
    expect(JSON.stringify(await persistedRecord(path))).toContain('Verify cancellation under load')
    expect(JSON.stringify(await client.callRaw('goal.inspect'))).toContain('currentMilestone')
    const restoredRuntime = new InMemoryDaemonRuntime(undefined, { sessionDirectory: join(directory, 'sessions'), currentProjectDirectory: directory })
    const restored = await restoredRuntime.openSession(session.id, undefined, { resume: true, cwd: session.cwd })
    expect(getGoal(restored.metadata, restored.id)).toMatchObject({ objective: 'finish the full goal', currentMilestone: 'Verify cancellation under load', roundsStarted: 0, activation: 'disarmed' })
    await client.call('session.goal', { input: 'milestone clear' }); expect(getGoal(session.metadata, session.id)?.currentMilestone).toBeUndefined()
    expect(getGoal((await persistedRecord(path)).metadata, session.id)?.currentMilestone).toBeUndefined(); expect(runner.turns).toHaveLength(0)
  })
})

test('human criterion decisions bind to the viewed session and revision and persist before acknowledgement', async () => {
  const runner = new GoalScriptRunner(() => {})
  await withServer('xerxes-goal-decision-', runner, async (client, runtime, directory) => {
    const session = runtime.sessionStatus('goal-session')!
    const initial = createGoal(session.metadata, session.id, { objective: 'Ship the reviewed layout', criteria: [{ id: 'visual', description: 'The user accepts the layout' }] }, Date.now())
    const params = { session_id: session.id, goal_id: initial.id, revision: initial.revision, criterion_id: 'visual', summary: 'I reviewed the wide terminal layout and accept it.' }
    expect(JSON.stringify(await client.callRaw('goal.decision', { ...params, session_id: 'another-session' }))).toContain('active session changed')
    expect(JSON.stringify(await client.callRaw('goal.decision', { ...params, summary: '   ' }))).toContain('nonempty acceptance note')
    expect(JSON.stringify(await client.callRaw('goal.decision', { ...params, decisionId: 'caller-invented' }))).toContain('nonempty acceptance note')
    expect(getGoal(session.metadata, session.id)?.revision).toBe(initial.revision)
    expect(JSON.stringify(await client.callRaw('goal.decision', params))).toContain('user-decision'); const accepted = getGoal(session.metadata, session.id)!
    expect(accepted.criteria?.[0]?.evidence).toMatchObject({ kind: 'user-decision', summary: params.summary }); expect(accepted.phase).toBe('active')
    const stored = JSON.stringify(await persistedRecord(join(directory, 'sessions', `${session.id}.json`))); expect(stored).toContain('user-decision'); expect(stored).toContain(params.summary)
    expect(JSON.stringify(await client.callRaw('goal.decision', { ...params, summary: 'stale decision' }))).toContain('revision')
    expect(getGoal(session.metadata, session.id)?.criteria).toEqual(accepted.criteria)
    expect(JSON.stringify(await client.callRaw('goal.inspect'))).toContain(params.summary); expect(runner.turns).toHaveLength(0)
  })
})

test('a decision during a live turn is rejected without altering evidence', async () => {
  const gate = deferred()
  const runner: TurnRunner = { async *run(s) { yield { type: 'text_part', payload: { text: 'Reviewing' } }; await gate.promise; pauseGoal(s.metadata, s.id, getGoal(s.metadata, s.id)!, Date.now()) } }
  await withServer('xerxes-goal-decision-busy-', runner, async (client, runtime) => {
    const session = runtime.sessionStatus('goal-session')!, goal = createGoal(session.metadata, session.id, { objective: 'review', criteria: [{ id: 'review', description: 'User accepts review' }] }, Date.now())
    try {
      await client.call('turn.submit', { text: 'review' }); await waitFor(() => !!session.activeTurnId)
      expect(JSON.stringify(await client.callRaw('goal.decision', { session_id: session.id, goal_id: goal.id, revision: goal.revision, criterion_id: 'review', summary: 'I accept it' }))).toContain('Pause or wait')
      expect(getGoal(session.metadata, session.id)?.criteria?.[0]?.evidence).toBeUndefined()
    } finally { gate.resolve() }
    await waitFor(() => !session.activeTurnId)
  })
})

test('goal token spend spans real daemon rounds and survives reopening its ledger', async () => {
  const runner = new GoalScriptRunner(() => { chargeModelCall()!({ inputTokens: 4, outputTokens: 2 }) })
  await withServer('xerxes-goal-tokens-', runner, async (client, runtime, directory) => {
    await client.call('session.goal', { input: 'bounded work' }); await client.call('session.goal', { input: '--tokens 10' })
    await client.call('turn.submit', { text: 'start' })
    await waitFor(() => { const s = runtime.sessionStatus('goal-session')!; return getGoal(s.metadata, s.id)?.phase === 'blocked' && !s.activeTurnId })
    const session = runtime.sessionStatus('goal-session')!, goal = getGoal(session.metadata, session.id)!; expect(runner.turns).toHaveLength(2); expect(goal.blockedReason?.code).toBe('token-budget')
    const reloaded = new GoalTokenLedger(join(directory, 'goal-tokens.sqlite'))
    try { expect(reloaded.inspect(session.id, goal.id)).toMatchObject({ inputTokens: 8, outputTokens: 4, settledCalls: 2, complete: true }) } finally { reloaded.close() }
    expect(JSON.stringify(await client.callRaw('session.goal', { input: 'resume' }))).toContain('exhausted')
    expect(getGoal(session.metadata, session.id)?.phase).toBe('blocked')
    expect(JSON.stringify(await client.callRaw('goal.inspect'))).toContain('"inputTokens":8'); await client.call('session.goal', { input: '--tokens 20' })
    expect(JSON.stringify(await client.callRaw('session.goal', { input: 'resume' }))).toContain('Goal resumed')
    const afterRaise = JSON.stringify(await client.callRaw('goal.inspect')); expect(afterRaise).toContain('"inputTokens":8'); expect(afterRaise).toContain('"maxTotalTokens":20')
  })
})

test('an expired goal acknowledges an unstarted turn without starting a provider', async () => {
  const runner = new GoalScriptRunner(() => {})
  await withServer('xerxes-goal-expired-', runner, async (client, runtime) => {
    const session = runtime.sessionStatus('goal-session')!; createGoal(session.metadata, session.id, { objective: 'expired', maxDurationMs: 1 }, 1000)
    await client.call('turn.submit', { text: 'continue' }); const ended = await client.next(f => JSON.stringify(f).includes('"unstarted":true'))
    expect(JSON.stringify(ended)).toContain('turn_end'); expect(runner.turns).toHaveLength(0)
    expect(getGoal(session.metadata, session.id)?.blockedReason?.code).toBe('time-limit')
  })
})

test('a goal created mid-turn cancels live work at its wall-time deadline and persists the blocker', async () => {
  let aborted = false, calls = 0
  const runner: TurnRunner = {
    async *run(session, _t, signal) {
      calls++; createGoal(session.metadata, session.id, { objective: 'bounded work', maxDurationMs: 50 }, Date.now())
      yield { type: 'text_part', payload: { text: 'Working until cancelled' } }
      await new Promise<void>(r => { if (signal.aborted) { r(); return } signal.addEventListener('abort', () => r(), { once: true }) })
      aborted = signal.aborted
    },
  }
  await withServer('xerxes-goal-deadline-', runner, async (client, runtime, directory) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => aborted && !runtime.sessionStatus('goal-session')?.activeTurnId); const session = runtime.sessionStatus('goal-session')!
    expect(calls).toBe(1); expect(getGoal(session.metadata, session.id)).toMatchObject({ phase: 'blocked', blockedReason: { code: 'time-limit' } })
    await runtime.flushSessions(); expect(JSON.stringify(await persistedRecord(join(directory, 'sessions', `${session.id}.json`)))).toContain('time-limit')
  })
})

test('an active goal drives further rounds as real, separately attributed turns', async () => {
  const runner = new GoalScriptRunner((session, _t, index) => {
    if (index === 0) { createGoal(session.metadata, session.id, { objective: 'ship it', maxGoalRounds: 8 }, 1_000); return }
    if (index === 3) completeGoal(session.metadata, session.id, getGoal(session.metadata, session.id)!, 2_000)
  })
  await withServer('xerxes-goal-rounds-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => runner.turns.length === 4 && !runtime.sessionStatus('goal-session')?.activeTurnId)
    expect(runner.turns.map(t => t.goalRound)).toEqual([undefined, 1, 2, 3]); expect(runner.turns[0]?.text).toBe('start')
    for (const turn of runner.turns.slice(1)) {
      expect(turn.text).toContain('<goal_round>'); expect(turn.text).toContain('"ship it"'); expect(turn.text).toContain(`Round ${turn.goalRound} of 8`)
      expect(turn.displayText).toBe(`Goal round ${turn.goalRound}/8 — ship it`); expect(turn.displayText).not.toContain('<goal_round>')
    }
    const goal = getGoal(runtime.sessionStatus('goal-session')!.metadata, runtime.sessionStatus('goal-session')!.id); expect(goal?.phase).toBe('complete'); expect(goal?.roundsStarted).toBe(3); await Bun.sleep(30); expect(runner.turns.length).toBe(4)
  })
})

test('goal edits and clear reach the socket while the turn is still running', async () => {
  const gate = deferred()
  const runner: TurnRunner = {
    async *run(session) {
      editGoal(session.metadata, session.id, getGoal(session.metadata, session.id)!, { objective: 'Optimize TPU kernels' }, Date.now())
      yield { type: 'tool_result', payload: { name: 'update_goal', result: '{}' } }; await gate.promise; yield { type: 'text_part', payload: { text: 'Updated.' } }
    },
  }
  await withServer('xerxes-live-goal-', runner, async (client, runtime) => {
    const statusGoal = (objective: string | null) => (f: DaemonRpcFrame) => f.params?.type === 'status_update' && f.params?.payload?.goal === objective
    try {
      await client.call('session.goal', { input: 'Old review goal' }); await client.next(statusGoal('Old review goal'))
      expect(JSON.stringify(await client.callRaw('session.goal', { input: '--duration 30m' }))).toContain('Goal time limit updated')
      const limitedSession = runtime.sessionStatus('goal-session')!; expect(getGoal(limitedSession.metadata, limitedSession.id)?.maxDurationMs).toBe(1_800_000)
      await client.call('turn.submit', { text: 'edit the goal' }); await client.next(statusGoal('Optimize TPU kernels'))
      expect(runtime.sessionStatus('goal-session')?.activeTurnId).toBeTruthy(); await client.call('session.goal', { input: 'clear' }); await client.next(statusGoal(null))
      expect(getGoal(runtime.sessionStatus('goal-session')!.metadata, runtime.sessionStatus('goal-session')!.id)).toBeUndefined()
    } finally { gate.resolve() }
    await waitFor(() => !runtime.sessionStatus('goal-session')?.activeTurnId)
  }, { realSocket: true })
})

test("rounds stop at the goal's own cap without any completion claim", async () => {
  const runner = new GoalScriptRunner((s, _t, i) => { if (i === 0) createGoal(s.metadata, s.id, { objective: 'never done', maxGoalRounds: 2 }, 1_000) })
  await withServer('xerxes-goal-cap-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' })
    await waitFor(() => !runtime.sessionStatus('goal-session')?.activeTurnId && getGoal(runtime.sessionStatus('goal-session')!.metadata, runtime.sessionStatus('goal-session')!.id)?.phase === 'blocked')
    expect(runner.turns.map(t => t.goalRound)).toEqual([undefined, 1, 2]); const s = runtime.sessionStatus('goal-session')!, goal = getGoal(s.metadata, s.id)
    expect(goal?.phase).toBe('blocked'); expect(goal?.blockedReason?.code).toBe('round-limit'); expect(goal?.blockedReason?.message).toContain('2 rounds')
  })
})

test('a session with no goal runs exactly one turn', async () => {
  const runner = new GoalScriptRunner(() => {})
  await withServer('xerxes-goal-absent-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'hello' }); await waitFor(() => runner.turns.length === 1 && !runtime.sessionStatus('goal-session')?.activeTurnId); await Bun.sleep(40)
    expect(runner.turns.length).toBe(1)
  })
})

test('cancelling a turn withdraws continuation authority without erasing the goal', async () => {
  let turns = 0
  const runner: TurnRunner = { async *run(session, _t, signal, controls) {
    turns += 1
    if (controls?.goalRound === undefined) createGoal(session.metadata, session.id, { objective: 'keep going', maxGoalRounds: 9 }, 1_000)
    yield { type: 'text_part', payload: { text: `turn ${turns}` } }
    if (!signal.aborted) await new Promise<void>(r => signal.addEventListener('abort', () => r(), { once: true }))
  } }
  await withServer('xerxes-goal-cancel-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => turns >= 1); runtime.cancelTurn('goal-session')
    await waitFor(() => !runtime.sessionStatus('goal-session')?.activeTurnId)
    const s = runtime.sessionStatus('goal-session')!, goal = getGoal(s.metadata, s.id)!; expect(goal.objective).toBe('keep going'); expect(goal.activation).toBe('disarmed'); const before = turns; await Bun.sleep(40); expect(turns).toBe(before)
  })
})

test('interrupting an automatic round pauses the goal so a person can resume it', async () => {
  const started = { rounds: 0 }
  const runner: TurnRunner = { async *run(session, _t, signal, controls) {
    if (controls?.goalRound === undefined) { createGoal(session.metadata, session.id, { objective: 'long haul', maxGoalRounds: 9 }, 1_000); yield { type: 'text_part', payload: { text: 'Starting the goal' } }; return }
    started.rounds += 1; yield { type: 'text_part', payload: { text: 'Running until interrupted' } }
    if (!signal.aborted) await new Promise<void>(r => signal.addEventListener('abort', () => r(), { once: true }))
  } }
  await withServer('xerxes-goal-pause-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => started.rounds >= 1); await client.call('turn.cancel')
    await waitFor(() => readGoalWake(runtime.sessionStatus('goal-session')!.metadata, runtime.sessionStatus('goal-session')!.id)?.state === 'interrupted')
    const s = runtime.sessionStatus('goal-session')!, goal = getGoal(s.metadata, s.id)!; expect(goal.phase).toBe('paused'); expect(goal.objective).toBe('long haul')
  })
})

test('a round that produces nothing stops the run instead of spending the budget', async () => {
  const runner = new GoalScriptRunner((s, _t, i) => { if (i === 0) { createGoal(s.metadata, s.id, { objective: 'unreachable', maxGoalRounds: 24 }, 1_000); return } return 'silent' })
  await withServer('xerxes-goal-silent-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => runner.turns.length >= 2 && !runtime.sessionStatus('goal-session')?.activeTurnId); await Bun.sleep(60)
    expect(runner.turns.map(t => t.goalRound)).toEqual([undefined, 1]); const s = runtime.sessionStatus('goal-session')!, goal = getGoal(s.metadata, s.id)
    expect(goal?.phase).toBe('blocked'); expect(goal?.blockedReason?.code).toBe('round-produced-nothing')
    expect(readGoalWake(s.metadata, s.id)?.state).toBe('interrupted')
  })
})

test('a failing provider stops the run on the first round, not after the budget', async () => {
  const runner = new GoalScriptRunner((s, _t, i) => { if (i === 0) { createGoal(s.metadata, s.id, { objective: 'out of quota', maxGoalRounds: 24 }, 1_000); return } return 'failed' })
  await withServer('xerxes-goal-failed-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' }); await waitFor(() => runner.turns.length >= 2 && !runtime.sessionStatus('goal-session')?.activeTurnId); await Bun.sleep(60)
    expect(runner.turns.map(t => t.goalRound)).toEqual([undefined, 1]); const s = runtime.sessionStatus('goal-session')!, goal = getGoal(s.metadata, s.id)
    expect(goal?.phase).toBe('blocked'); expect(goal?.blockedReason?.code).toBe('round-failed'); expect(goal?.blockedReason?.message).toContain('403')
    expect(readGoalWake(s.metadata, s.id)?.state).toBe('interrupted')
  })
})

test('explicit goal resume clears a prior idle cancellation before scheduling the next round', async () => {
  const runner = new GoalScriptRunner(s => { completeGoal(s.metadata, s.id, getGoal(s.metadata, s.id)!, Date.now()) })
  await withServer('xerxes-goal-resume-cancel-', runner, async (client, runtime) => {
    const s = runtime.sessionStatus('goal-session')!, goal = createGoal(s.metadata, s.id, { objective: 'finish after interruption' }, Date.now())
    pauseGoal(s.metadata, s.id, goal, Date.now()); s.cancelRequested = true
    expect(await client.call('session.goal', { input: 'resume' })).toMatchObject({ ok: true }); await waitFor(() => runner.turns.length === 1); expect(runner.turns[0]?.goalRound).toBe(1)
    await waitFor(() => getGoal(s.metadata, s.id)?.phase === 'complete')
  })
})

test('a transient provider failure retries the goal round instead of blocking the goal', async () => {
  const runner = new GoalScriptRunner((s, _t, i) => { if (i === 0) { createGoal(s.metadata, s.id, { objective: 'survive a stall', maxGoalRounds: 24 }, 1_000); return } if (i === 1) return 'stalled' })
  await withServer('xerxes-goal-transient-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' })
    const noticeText = (f: DaemonRpcFrame) => f.method === 'event' && f.params?.type === 'notification' ? String(f.params?.payload?.message ?? '') : ''
    expect(noticeText(await client.next(f => noticeText(f).includes('Retrying in')))).toContain('1 of 3'); await waitFor(() => runner.turns.length >= 3); expect(runner.turns.map(t => t.goalRound).slice(0, 3)).toEqual([undefined, 1, 2])
    const s = runtime.sessionStatus('goal-session')!; expect(getGoal(s.metadata, s.id)?.phase).not.toBe('blocked')
  }, { goalTransientRetryDelaysMs: [20, 20, 20] })
})

test('repeated transient failures still block the goal once the retries run out', async () => {
  const runner = new GoalScriptRunner((s, _t, i) => { if (i === 0) { createGoal(s.metadata, s.id, { objective: 'provider is down', maxGoalRounds: 24 }, 1_000); return } return 'stalled' })
  await withServer('xerxes-goal-transient-exhausted-', runner, async (client, runtime) => {
    await client.call('turn.submit', { text: 'start' })
    await waitFor(() => { const s = runtime.sessionStatus('goal-session'); return Boolean(s && getGoal(s.metadata, s.id)?.phase === 'blocked') })
    expect(runner.turns.map(t => t.goalRound)).toEqual([undefined, 1, 2, 3]); const s = runtime.sessionStatus('goal-session')!; expect(getGoal(s.metadata, s.id)?.blockedReason?.code).toBe('round-failed')
  }, { goalTransientRetryDelaysMs: [20, 20] })
})
