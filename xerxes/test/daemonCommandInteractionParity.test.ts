// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { COMPACTION_REFERENCE_PREFIX } from '../src/context/compressor.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession, type TurnRunControls, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { createGoal, getGoal, resetGoalActivations } from '../src/runtime/goalDomain.js'
import { claimGoalWake, queueGoalWake } from '../src/runtime/goalWake.js'
import type { PermissionRequest } from '../src/streaming/events.js'
import { registerFileTools } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerProjectSetupTool } from '../src/tools/projectSetup.js'
import { InMemoryDaemonClient, SocketDaemonClient, eventFrame, withInMemoryDaemon } from './support/daemonHarness.js'
import { deferred, waitUntil, withTempDir } from './support/tempWorkspace.js'

async function initSession(client: InMemoryDaemonClient, sessionKey: string, dir: string): Promise<void> {
  expect(await client.call('initialize', { session_key: sessionKey, project_dir: dir })).toMatchObject({ ok: true, session: { key: sessionKey } })
  await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update'))
}

class SteerBoundaryRunner implements TurnRunner {
  private readonly gate = deferred()
  release(): void { this.gate.resolve() }
  async *run(_s: DaemonSession, _t: string, _sig: AbortSignal, controls?: TurnRunControls): AsyncGenerator<DaemonEvent> {
    yield { type: 'text_part', payload: { text: 'waiting for steer' } }; await this.gate.promise
    yield { type: 'text_part', payload: { text: `steer:${controls?.drainSteer?.().join('|') ?? ''}` } }
  }
}

class UnexpectedTurnRunner implements TurnRunner {
  async *run(): AsyncGenerator<DaemonEvent> { throw new Error('/compact must not submit a model turn') }
}

const noopRunner: TurnRunner = { async *run() {} }

test('startup loads existing commands, init adds workflows, and shell preprocessing requires explicit trust', () =>
  withTempDir(async root => {
    const skillDirectory = join(root, 'skill-home'); const tools = new ToolRegistry(); const paths = new WorkspacePathResolver(root)
    registerFileTools(tools, paths); registerProjectSetupTool(tools, paths, { skillsDirectory: skillDirectory }); const requests: string[] = []
    const runner: TurnRunner = {
      async *run(_s, text) {
        requests.push(text)
        if (text.startsWith('Initialize this repository')) {
          const result = await tools.execute({ id: 'create', type: 'function', function: { name: 'create_project_setup', arguments: { artifacts: [
            { kind: 'command', name: 'repo-test', description: 'Run repo tests', instructions: 'Inspect tests for $ARGUMENTS.' },
          ] } } }, { metadata: {} })
          yield { type: 'text_part', payload: { text: result } }
        } else yield { type: 'text_part', payload: { text: 'Workflow invoked' } }
      },
    }
    const existing = '---\ndescription: Existing workflow\n---\nReview $ARGUMENTS.'; await mkdir(join(root, '.xerxes/commands'), { recursive: true }); await writeFile(join(root, '.xerxes/commands/existing.md'), existing)
    const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, skillDirectory, machineSettingsPath: join(root, 'machines.json') })
    const client = new InMemoryDaemonClient(server, 'setup')
    try {
      await client.call('initialize', { session_key: 'setup', project_dir: root })
      expect(await client.call('slash', { command: '/features' })).toMatchObject({ ok: true, output: expect.stringContaining('/machine') })
      expect(requests).toHaveLength(0); expect(await client.call('slash', { command: '/machine' })).toMatchObject({ ok: true, machines: [] })
      expect(await client.call('slash', { command: '/machine add test host /srv/project' })).toMatchObject({ ok: true })
      expect(await client.call('slash', { command: '/machine connect test' })).toMatchObject({ ok: true, machine: { target: 'host', workspacePath: '/srv/project' } })
      expect(await client.call('slash', { command: '/custom-agents' })).toMatchObject({ ok: true, agents: [] })
      expect((await client.call('complete', { text: '/existing' })).completions).toContainEqual(expect.objectContaining({ value: '/existing ' }))
      expect(await readFile(join(root, '.xerxes/commands/existing.md'), 'utf8')).toBe(existing)
      expect(await Bun.file(join(skillDirectory, '.hub/trusted_hashes.json')).exists()).toBe(false)
      expect(await client.call('slash', { command: '/existing src' })).toMatchObject({ ok: true, queued: true }); await client.next(eventFrame('turn_end')); await waitUntil(() => runtime.sessionStatus('setup')?.status === 'idle'); expect(requests.pop()).toContain('Review src.'); const turnEndBefore = client.eventsOf('turn_end').length
      expect(await client.call('slash', { command: '/init focus on tests' })).toMatchObject({ ok: true, queued: true })
      await client.next(f => f.method === 'event' && f.params?.type === 'notification' && String(f.params.payload?.body).includes('Project initialization turn finished'))
      expect(requests[0]).toContain('create_project_setup'); expect(requests[0]).toContain('focus on tests'); expect(requests[0]).toContain('Do not overwrite existing')
      await waitUntil(() => client.eventsOf('turn_end').length > turnEndBefore && runtime.sessionStatus('setup')?.status === 'idle')
      expect((await client.call('complete', { text: '/repo-test' })).completions).toContainEqual(expect.objectContaining({ value: '/repo-test ' }))
      // The earlier /existing turn also emitted 'Workflow invoked'; only inspect this turn's output.
      const turnEndBefore2 = client.eventsOf('turn_end').length
      const textPartsBefore = client.eventsOf('text_part').length
      expect(await client.call('slash', { command: '/repo-test kernels' })).toMatchObject({ ok: true, queued: true })
      await waitUntil(() => client.eventsOf('turn_end').length > turnEndBefore2 && runtime.sessionStatus('setup')?.status === 'idle')
      expect(client.eventsOf('text_part').slice(textPartsBefore)).toContainEqual(expect.objectContaining({ text: 'Workflow invoked' }))
      expect(requests.at(-1)).toContain('Inspect tests for kernels.')
      await writeFile(join(root, '.xerxes/commands/existing.md'), '---\ndescription: Existing workflow\n---\nReview !`echo shell-expanded`.')
      expect(JSON.stringify(await client.callRaw('slash', { command: '/existing' }))).toContain('/skills trust')
      expect(await client.call('slash', { command: '/skills trust existing' })).toMatchObject({ ok: true, name: 'existing' })
      const turnEndBefore3 = client.eventsOf('turn_end').length
      expect(await client.call('slash', { command: '/existing' })).toMatchObject({ ok: true, queued: true })
      await waitUntil(() => client.eventsOf('turn_end').length > turnEndBefore3 && runtime.sessionStatus('setup')?.status === 'idle'); expect(requests.at(-1)).toContain('Review shell-expanded.')
      expect((await client.call('complete', { text: '/existing' })).completions).toContainEqual(expect.objectContaining({ value: '/existing ' }))
      expect(await client.call('slash', { command: '/skills trust missing' })).toMatchObject({ ok: false })
    } finally { client.close(); await server.stop() }
  }, 'xerxes-init-workflows-'))

test('daemon completion preserves command and path semantics while native skills remain invocable by slash', () =>
  withTempDir(async skillLibrary => {
    const skillDirectory = join(skillLibrary, 'deepscan'); await mkdir(skillDirectory, { recursive: true })
    await writeFile(join(skillDirectory, 'SKILL.md'), '---\nname: deepscan\ndescription: Deep scan the workspace for issues\n---\nScan.', 'utf8')
    await withInMemoryDaemon(async ({ client, dir }) => {
      await writeFile(join(dir, 'alpha.txt'), 'alpha', 'utf8'); await writeFile(join(dir, 'my file.md'), 'space', 'utf8')
      await writeFile(join(dir, '.hidden'), 'hidden', 'utf8'); await mkdir(join(dir, 'alphabeta')); await mkdir(join(dir, 'direct-output'))
      await writeFile(join(dir, 'alphabeta', 'nested-alpha.md'), 'nested', 'utf8'); await initSession(client, 'completion', dir)
      await mkdir(join(dir, 'folder with spaces')); await writeFile(join(dir, 'folder with spaces', 'notes.txt'), 'notes'); await mkdir(join(dir, '.git'))
      const browsed = (await client.call('complete', { path_prefix: './' })).completions as Array<{ label: string }>
      expect(browsed).toEqual(expect.arrayContaining([
        { value: './alpha.txt', label: 'alpha.txt', meta: 'file', modified_at: expect.any(String) },
        { value: './folder with spaces/', label: 'folder with spaces/', meta: 'dir' },
        { value: './.hidden', label: '.hidden', meta: 'file', modified_at: expect.any(String) },
      ]))
      expect(browsed.map(e => e.label)).not.toContain('.git/')
      expect((await client.call('complete', { path_prefix: './folder with spaces/' })).completions).toEqual([
        expect.objectContaining({ value: './folder with spaces/notes.txt', label: 'notes.txt', meta: 'file' }),
      ])
      expect((await client.callRaw('complete', { path_prefix: './missing-directory/' })).error).toBeDefined()
      expect((await client.call('complete', { path_prefix: 'my f' })).completions).toEqual([
        expect.objectContaining({ value: 'my file.md', label: 'my file.md', meta: 'file' }),
      ])
      const slash = await client.call('complete', { text: '/prov' }); expect(slash).toMatchObject({ ok: true, kind: 'slash' })
      expect(slash.completions).toEqual(expect.arrayContaining([expect.objectContaining({ value: '/provider', label: 'provider', meta: expect.any(String) })]))
      expect((await client.call('complete', { text: '/zzzz-not-a-command' })).completions).toEqual([])
      expect((await client.call('complete', { text: './alph' })).completions).toEqual(expect.arrayContaining([
        { value: './alpha.txt', label: 'alpha.txt', meta: 'file' }, { value: './alphabeta/', label: 'alphabeta/', meta: 'dir' },
      ]))
      expect((await client.call('complete', { text: '@./al' })).completions).toEqual([
        { value: '@alpha.txt', label: 'alpha.txt', meta: 'file' }, { value: '@alphabeta/nested-alpha.md', label: 'alphabeta/nested-alpha.md', meta: 'file' },
      ])
      expect((await client.call('complete', { text: 'inspect @alph' })).completions).toEqual([
        { value: '@alpha.txt', label: 'alpha.txt', meta: 'file' }, { value: '@alphabeta/nested-alpha.md', label: 'alphabeta/nested-alpha.md', meta: 'file' },
      ])
      expect((await client.call('complete', { text: '@' })).completions).toEqual([])
      expect((await client.call('complete', { text: '@my' })).completions).toEqual([{ value: '@"my file.md"', label: 'my file.md', meta: 'file' }])
      expect((await client.call('complete', { text: '@direct-output' })).completions).toEqual([{ value: '@direct-output/', label: 'direct-output/', meta: 'dir' }])
      expect((await client.call('complete', { text: './' })).completions).not.toEqual(expect.arrayContaining([expect.objectContaining({ label: '.hidden' })]))
      expect((await client.call('complete', { text: './.' })).completions).toEqual([
        { value: './.git/', label: '.git/', meta: 'dir' }, { value: './.hidden', label: '.hidden', meta: 'file' },
      ])
      expect((await client.call('complete', { text: 'bare word' })).completions).toEqual([])
      expect(await client.call('commands.catalog', {})).toMatchObject({ skill_count: expect.any(Number), sub: {} })
      expect((await client.call('complete', { text: '/deepscan' })).completions).toEqual([
        { value: '/deepscan ', label: 'deepscan', meta: 'Deep scan the workspace for issues' },
      ])
      expect((await client.call('complete', { text: '/deep' })).completions).toEqual([
        { value: '/deepscan ', label: 'deepscan', meta: 'Deep scan the workspace for issues' },
      ])
    }, { prefix: 'xerxes-daemon-completion-parity-', serverOptions: { skillDirectories: [skillLibrary] } })
  }, 'xerxes-daemon-skill-lib-'))

test('daemon question interactions emit a request, resolve matching answers, and fail safely when unwired or cancelled', async () => {
  const board = new DaemonInteractionBoard()
  await expect(board.ask('missing-session', { question: 'What should happen?' })).rejects.toThrow('outside an active daemon turn')
  const events: DaemonEvent[] = []; const release = board.bind('question-session', event => events.push(event))
  try {
    const answer = board.ask('question-session', { question: 'What is the goal?', toolCallId: 'tool-call-1' })
    const request = events[0], requestId = String(request?.payload.id)
    expect(request).toEqual({ type: 'question_request', payload: { id: requestId, tool_call_id: 'tool-call-1', questions: [{ id: 'answer', question: 'What is the goal?', options: [], allow_free_form: true }] } })
    expect(board.respondQuestion('unknown-request', { answer: 'ignored' })).toBe(false)
    expect(board.respondQuestion(requestId, { answer: 'ship the native port' })).toBe(true); await expect(answer).resolves.toBe('ship the native port')
    const controller = new AbortController(), cancelled = board.ask('question-session', { question: 'Wait for cancellation.' }, controller.signal)
    expect(board.pendingQuestionIds()).toHaveLength(1); controller.abort(); await expect(cancelled).resolves.toBe(''); expect(board.pendingQuestionIds()).toEqual([])
  } finally { release() }
})

test('slash steer attaches mentions only to the targeted active session and validates empty text', () => {
  const runner = new SteerBoundaryRunner()
  return withInMemoryDaemon(async ({ dir, connectClient }) => {
    await Bun.write(join(dir, 'steer.md'), 'steer attachment'); const canonicalDirectory = await realpath(dir); const other = connectClient('other'); const target = connectClient('target'); await initSession(other, 'other-session', dir); await initSession(target, 'target-session', dir)
    expect(await target.call('turn.submit', { text: 'start a controlled turn' })).toEqual({ ok: true }); await target.next(eventFrame('turn_begin'))
    expect((await target.next(eventFrame('text_part'))).params?.payload).toMatchObject({ text: 'waiting for steer' })
    expect(await target.call('slash', { command: '/steer focus @steer.md' })).toEqual({ ok: true })
    expect((await target.next(eventFrame('steer_input'))).params?.payload).toMatchObject({
      content: 'focus @steer.md', mentioned_files: [join(canonicalDirectory, 'steer.md')],
    })
    expect((await target.next(eventFrame('notification'))).params?.payload).toMatchObject({ category: 'slash', body: 'Steer accepted.' })
    expect((await other.call('session.status')).session).toMatchObject({ key: 'other-session', messages: 0 }); runner.release()
    await waitUntil(() => target.eventsOf('text_part').length >= 2); const steered = String(target.eventsOf('text_part')[1]?.text ?? '')
    expect(steered).toContain('<attached_files>'); expect(steered).toContain('1 | steer attachment'); expect(steered).toContain('focus @steer.md')
    await target.next(eventFrame('turn_end')); expect(await target.call('slash', { command: '/steer' })).toEqual({ ok: false, error: 'steer text is required' })
    expect(target.eventsOf('notification').at(-1)).toMatchObject({ category: 'slash', severity: 'warning', body: 'Usage: `/steer <hint>`.' })
  }, { prefix: 'xerxes-daemon-slash-steer-parity-', runner, runtimeOptions: { model: 'steer-model' } })
})

test('slash compact rewrites and persists the active native session without submitting a model turn', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const sessionDirectory = join(dir, 'sessions'); const nativeFetch = globalThis.fetch; const providerRequests: unknown[] = []
    globalThis.fetch = (async (_input: unknown, init?: RequestInit) => {
      providerRequests.push(typeof init?.body === 'string' ? JSON.parse(init.body) : undefined)
      return new Response('data: ' + JSON.stringify({ choices: [{ delta: { content: 'durable parity summary' }, finish_reason: 'stop' }] }) + '\n\ndata: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } })
    }) as typeof globalThis.fetch
    try {
      await initSession(client, 'compact-session', dir); const session = runtime.sessionStatus('compact-session'); if (!session) throw new Error('expected initialized compact session')
      session.messages = Array.from({ length: 12 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `message-${i} ${'context '.repeat(24)}` }))
      const statusBefore = client.eventsOf('status_update').length; const compacted = await client.call('slash', { command: '/compact' })
      expect(compacted).toMatchObject({ ok: true, compacted: true, tokens_before: expect.any(Number), tokens_after: expect.any(Number) })
      const notifs = client.eventsOf('notification'); expect(notifs[0]).toMatchObject({ category: 'slash', body: expect.stringContaining('Compacting') })
      expect(notifs[1]).toMatchObject({ category: 'history', body: expect.stringContaining('Compacted'), payload: { automatic: false } })
      expect(client.eventsOf('status_update')[statusBefore]).toMatchObject({ context_tokens: expect.any(Number), max_context: 0 })
      expect(providerRequests.length).toBeGreaterThan(0); expect(session.messages.length).toBeLessThan(12)
      const summary = session.messages.find(m => typeof m.content === 'string' && m.content.includes(COMPACTION_REFERENCE_PREFIX))
      expect(summary?.content).toEqual(expect.stringContaining('durable parity summary'))
      expect(session.metadata.last_compaction).toMatchObject({ tokens_before: expect.any(Number), tokens_after: expect.any(Number) })
      const persisted = JSON.parse(await readFile(join(sessionDirectory, `${session.id}.json`), 'utf8')) as { readonly messages: unknown[]; readonly metadata: Record<string, unknown> }
      expect(persisted.messages).toEqual(session.messages); expect(persisted.metadata.last_compaction).toEqual(session.metadata.last_compaction)
    } finally { globalThis.fetch = nativeFetch }
  }, {
    prefix: 'xerxes-daemon-compact-parity-', runner: new UnexpectedTurnRunner(),
    runtimeOptions: { model: 'compact-model', runtimeSettings: { base_url: 'https://api.openai.com/v1', model: 'compact-model', provider: 'openai' } },
  }))

test('a connected messaging channel defers an update, but not a change of mode', () => {
  let restarts = 0
  const channelManager = { hasConfiguredChannels: true, list: () => [], start: async () => {}, stop: async () => {} } as unknown as NonNullable<DaemonServerOptions['channelManager']>
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('busy', undefined, { cwd: dir }); session.status = 'working'
    expect(await client.call('runtime.restart_if_idle', { mode_change: true })).toMatchObject({ ok: false, busy: true, blockers: [expect.stringContaining('Work in')] }); session.status = 'idle'
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true, blockers: ['Messaging channels are connected'] }); expect(restarts).toBe(0)
    expect(await client.call('runtime.restart_if_idle', { mode_change: true })).toEqual({ ok: true })
    await waitUntil(() => restarts === 1, 1_000, 5)
  }, { prefix: 'xerxes-mode-channels-', runner: noopRunner, serverOptions: { channelManager, onRestart: () => { restarts += 1 } } })
})

test('work stopped for a change of mode is not taken up again under the new rules', () => {
  let restarts = 0
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const busy = await runtime.openSession('busy', undefined, { cwd: dir }); busy.status = 'working'; busy.metadata.turn_origin = 'human'
    const goal = await runtime.openSession('goal', undefined, { cwd: dir }); createGoal(goal.metadata, goal.id, { objective: 'keep improving overnight' }, 1_000)
    expect(await client.call('runtime.restart_if_idle', { mode_change: true, force: true })).toEqual({ ok: true })
    expect(busy.metadata.turn_resume_after_restart).toBeUndefined(); expect(goal.metadata.goal_rearm_after_restart).toBeUndefined()
    await waitUntil(() => restarts === 1, 1_000, 5)
  }, { prefix: 'xerxes-mode-stop-', runner: noopRunner, serverOptions: { onRestart: () => { restarts += 1 } } })
})

test('idle-only runtime restart rejects active work and closes admission before restarting', () => {
  let activeSubagents = 1; let restarts = 0
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true }); expect(restarts).toBe(0); activeSubagents = 0
    const session = await runtime.openSession('busy', undefined, { cwd: dir }); session.status = 'working'
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true }); expect(restarts).toBe(0)
    createGoal(session.metadata, session.id, { objective: 'keep improving overnight' }, 1_000)
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true }); expect(restarts).toBe(0); session.status = 'idle'; expect(await client.call('runtime.restart_if_idle')).toEqual({ ok: true })
    expect(session.metadata.goal_rearm_after_restart).toMatchObject({ goal_id: getGoal(session.metadata, session.id)!.id })
    expect(await client.call('initialize', { session_key: 'late' })).toMatchObject({ ok: false, error: expect.stringContaining('restarting') })
    await waitUntil(() => restarts === 1, 1_000, 5); expect(restarts).toBe(1)
  }, {
    prefix: 'xerxes-idle-update-', runner: noopRunner,
    runtimeOptions: { statusInventory: () => ({ activeSubagents }) }, serverOptions: { onRestart: () => { restarts += 1 } },
  })
})

test('a goal armed when an update restart drained it comes back armed in the fresh process', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('overnight', undefined, { cwd: dir })
    const goal = createGoal(session.metadata, session.id, { objective: 'keep improving overnight' }, Date.now())
    session.metadata.goal_rearm_after_restart = { goal_id: goal.id, revision: goal.revision, at: Date.now() }; resetGoalActivations(); expect(getGoal(session.metadata, session.id)?.activation).toBe('disarmed')
    expect(await client.call('initialize', { resume_session_id: session.id, project_dir: dir })).toMatchObject({ ok: true })
    await waitUntil(() => (getGoal(session.metadata, session.id)?.roundsStarted ?? 0) >= 1, 2_000, 10)
    expect(getGoal(session.metadata, session.id)?.roundsStarted).toBe(1)
    expect(session.metadata.goal_changes).toEqual(expect.arrayContaining([expect.objectContaining({ operation: 'resume' })]))
    expect(session.metadata.goal_rearm_after_restart).toBeUndefined()
  }, { prefix: 'xerxes-goal-rearm-', runner: noopRunner }))

test('an update restart resumes every armed goal at startup, not only the session a client reopens', () =>
  withTempDir(async root => {
    const goalRearmFile = join(root, 'daemon', 'goal-rearm.json'); const sessionDirectory = join(root, 'sessions')
    const before = new InMemoryDaemonRuntime(noopRunner, { currentProjectDirectory: root, sessionDirectory })
    const first = await before.openSession('first-goal', undefined, { cwd: root }); const second = await before.openSession('second-goal', undefined, { cwd: root })
    createGoal(first.metadata, first.id, { objective: 'port the kernels' }, Date.now()); createGoal(second.metadata, second.id, { objective: 'tune the scheduler' }, Date.now())
    const old = new DaemonServer({ socketPath: join(root, 'old.sock'), runtime: before, goalRearmFile, onRestart: () => {} })
    const client = new InMemoryDaemonClient(old)
    try { expect(await client.call('runtime.restart_if_idle')).toEqual({ ok: true }) } finally { client.close(); await old.stop() }
    resetGoalActivations(); const after = new InMemoryDaemonRuntime(noopRunner, { currentProjectDirectory: root, sessionDirectory })
    const fresh = new DaemonServer({ socketPath: join(root, 'new.sock'), runtime: after, goalRearmFile }); await fresh.start()
    try {
      const started = (id: string) => { const s = after.listSessions().find(c => c.id === id); return s ? getGoal(s.metadata, s.id)?.roundsStarted ?? 0 : 0 }
      await waitUntil(() => started(first.id) >= 1 && started(second.id) >= 1, 2_000, 10); expect(started(first.id)).toBe(1); expect(started(second.id)).toBe(1); expect(await Bun.file(goalRearmFile).exists()).toBe(false)
    } finally { await fresh.stop() }
  }, 'xerxes-goal-sweep-'))

test('a forced restart continues a person\'s interrupted turn in the fresh process; an idle session stays idle', () =>
  withTempDir(async root => {
    const goalRearmFile = join(root, 'daemon', 'goal-rearm.json'); const sessionDirectory = join(root, 'sessions')
    const before = new InMemoryDaemonRuntime(noopRunner, { currentProjectDirectory: root, sessionDirectory })
    const busy = await before.openSession('busy-turn', undefined, { cwd: root }); const idle = await before.openSession('idle-chat', undefined, { cwd: root })
    busy.messages.push({ role: 'user', content: 'port the kernels' } as never); busy.turnCount = 1; busy.status = 'working'; busy.metadata.turn_origin = 'human'
    const old = new DaemonServer({ socketPath: join(root, 'old.sock'), runtime: before, goalRearmFile, onRestart: () => {} })
    const client = new InMemoryDaemonClient(old)
    try {
      expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true }); expect(busy.metadata.turn_resume_after_restart).toBeUndefined()
      expect(await client.call('runtime.restart_if_idle', { force: true })).toEqual({ ok: true })
      expect(busy.metadata.turn_resume_after_restart).toMatchObject({ origin: 'human' }); expect(idle.metadata.turn_resume_after_restart).toBeUndefined()
    } finally { client.close(); await old.stop() }
    resetGoalActivations(); const prompts: { session: string; text: string }[] = []
    const after = new InMemoryDaemonRuntime({ async *run(session, text) { prompts.push({ session: session.id, text }) } }, { currentProjectDirectory: root, sessionDirectory })
    const fresh = new DaemonServer({ socketPath: join(root, 'new.sock'), runtime: after, goalRearmFile }); await fresh.start()
    try {
      await waitUntil(() => prompts.length >= 1, 2_000, 10); await Bun.sleep(50); expect(prompts).toHaveLength(1); expect(prompts[0]!.session).toBe(busy.id); expect(prompts[0]!.text).toContain('runtime restarted')
      const resumed = after.listSessions().find(s => s.id === busy.id)!; expect(resumed.metadata.turn_resume_after_restart).toBeUndefined(); expect(await Bun.file(goalRearmFile).exists()).toBe(false)
    } finally { await fresh.stop() }
  }, 'xerxes-turn-resume-'))

test('a goal resumed after an update restart can ask a leased window, and a window opened later still sees the wait', () =>
  withTempDir(async root => {
    const goalRearmFile = join(root, 'daemon', 'goal-rearm.json'); const sessionDirectory = join(root, 'sessions')
    const before = new InMemoryDaemonRuntime(noopRunner, { currentProjectDirectory: root, sessionDirectory })
    const goalSession = await before.openSession('ownerless-goal', undefined, { cwd: root })
    createGoal(goalSession.metadata, goalSession.id, { objective: 'send the nightly report' }, Date.now())
    const old = new DaemonServer({ socketPath: join(root, 'old.sock'), runtime: before, goalRearmFile, onRestart: () => {} })
    const restarter = new InMemoryDaemonClient(old)
    try { expect(await restarter.call('runtime.restart_if_idle')).toEqual({ ok: true }) } finally { restarter.close(); await old.stop() }
    resetGoalActivations(); const interactions = new DaemonInteractionBoard(); const gate = deferred(); let rounds = 0
    const runner: TurnRunner = {
      async *run(session, _text, signal) {
        if (++rounds > 1) return; await gate.promise
        const request: PermissionRequest = { requestId: 'goal-approval', description: 'Send the report.', inputs: {}, toolCall: { id: 'send-1', type: 'function', function: { name: 'send_message', arguments: {} } } }
        yield { type: 'approval_request', payload: { id: request.requestId, request_id: request.requestId, description: request.description } }
        yield { type: 'text_part', payload: { text: 'approval:' + await interactions.permissionBroker(session.id).request(request, signal) } }
        const answer = await interactions.ask(session.id, { question: 'Which channel?', options: ['email', 'chat'], allowFreeform: false }, signal)
        yield { type: 'text_part', payload: { text: 'answer:' + answer } }
      },
    }
    const after = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, sessionDirectory, interactions })
    const socketPath = join(root, 'new.sock'); const fresh = new DaemonServer({ socketPath, runtime: after, goalRearmFile, interactions }); await fresh.start()
    const clients: SocketDaemonClient[] = []
    try {
      await waitUntil(() => rounds >= 1, 2_000, 10); expect(rounds).toBe(1); const win = await SocketDaemonClient.connect(socketPath); clients.push(win)
      expect((await win.call('initialize', { resume_session_id: goalSession.id, project_dir: root, session_owned_turns: true })).ok).toBe(true)
      expect((await win.call('connection.lease')).ok).toBe(true); gate.resolve(); await win.next(eventFrame('approval_request'))
      expect(await win.call('permission_response', { request_id: 'goal-approval', response: 'approve' })).toEqual({ ok: true })
      expect((await win.next(eventFrame('text_part'))).params?.payload).toMatchObject({ text: 'approval:approve' })
      const question = await win.next(eventFrame('question_request')); const questionId = question.params?.payload?.id
      const later = await SocketDaemonClient.connect(socketPath); clients.push(later)
      const reopened = await later.call('initialize', { resume_session_id: goalSession.id, project_dir: root, session_owned_turns: true })
      expect(reopened.pending_interactions).toMatchObject([{ type: 'question_request', payload: { id: questionId } }])
      expect(await later.call('question_response', { request_id: questionId, answers: { answer: 'chat' } })).toEqual({ ok: true })
      expect((await win.next(eventFrame('question_response'))).params?.payload).toEqual({ id: questionId, answers: { answer: 'chat' } })
      await waitUntil(() => win.eventsOf('text_part').length >= 2); expect(win.eventsOf('text_part')[1]).toMatchObject({ text: 'answer:chat' })
    } finally { gate.resolve(); clients.forEach(c => c.close()); await fresh.stop() }
  }, 'xerxes-goal-ownerless-'))

test('a goal round a forced restart cut short continues in the fresh process instead of blocking for review', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('forced', undefined, { cwd: dir })
    const goal = createGoal(session.metadata, session.id, { objective: 'keep improving overnight' }, Date.now())
    const wake = queueGoalWake(session.metadata, session.id, goal.id, goal.revision, Date.now())
    claimGoalWake(session.metadata, session.id, wake.id, 'old-process', 1, Date.now())
    session.metadata.goal_rearm_after_restart = { goal_id: goal.id, revision: goal.revision, at: Date.now() }; resetGoalActivations()
    expect(await client.call('initialize', { resume_session_id: session.id, project_dir: dir })).toMatchObject({ ok: true })
    await waitUntil(() => (getGoal(session.metadata, session.id)?.roundsStarted ?? 0) >= 1, 2_000, 10)
    expect(getGoal(session.metadata, session.id)?.roundsStarted).toBe(1)
    expect(getGoal(session.metadata, session.id)?.blockedReason?.code).not.toBe('continuation-interrupted')
  }, { prefix: 'xerxes-goal-forced-', runner: noopRunner }))

test('a stale or mismatched re-arm marker is dropped without arming anything', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('stale', undefined, { cwd: dir })
    const goal = createGoal(session.metadata, session.id, { objective: 'old work' }, Date.now())
    session.metadata.goal_rearm_after_restart = { goal_id: goal.id, revision: goal.revision, at: Date.now() - 7 * 60 * 60 * 1000 }; resetGoalActivations()
    await client.call('initialize', { resume_session_id: session.id, project_dir: dir })
    expect(getGoal(session.metadata, session.id)?.activation).toBe('disarmed'); expect(session.metadata.goal_rearm_after_restart).toBeUndefined()
  }, { prefix: 'xerxes-goal-stale-', runner: noopRunner }))

test('an update waits for a running goal round without stalling it, then installs', () => {
  const gate = deferred(); const running = deferred(); let restarts = 0
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('drain', undefined, { cwd: dir })
    const goal = createGoal(session.metadata, session.id, { objective: 'keep improving overnight' }, Date.now())
    session.metadata.goal_rearm_after_restart = { goal_id: goal.id, revision: goal.revision, at: Date.now() }; resetGoalActivations()
    await client.call('initialize', { resume_session_id: session.id, project_dir: dir }); await running.promise
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true, waiting_for_goal_round: true }); expect(restarts).toBe(0)
    gate.resolve(); let result: unknown
    await waitUntil(async () => { result = await client.call('runtime.restart_if_idle'); return Boolean((result as { ok?: boolean }).ok) }, 2_000, 10)
    expect(result).toEqual({ ok: true }); await waitUntil(() => restarts === 1, 1_000, 5); expect(restarts).toBe(1)
  }, {
    prefix: 'xerxes-goal-drain-', serverOptions: { onRestart: () => { restarts += 1 } },
    runner: { async *run() { running.resolve(); await gate.promise; yield { type: 'text_part', payload: { text: 'round done' } } } },
  })
})

test('/delegate stores the conversation\'s agents preference and reports it', () =>
  withInMemoryDaemon(async ({ client, dir, runtime }) => {
    expect((await client.call('initialize', { project_dir: dir })).delegation_mode).toBe('auto'); const session = runtime.listSessions()[0]!
    expect(await client.call('slash', { command: '/delegate eager' })).toMatchObject({ ok: true, delegation_mode: 'eager' })
    expect(session.metadata.delegation_mode).toBe('eager'); expect(await client.call('slash', { command: '/delegate sometimes' })).toMatchObject({ ok: false }); expect(session.metadata.delegation_mode).toBe('eager')
    expect(await client.call('slash', { command: '/delegate auto' })).toMatchObject({ ok: true, delegation_mode: 'auto' })
    expect(session.metadata.delegation_mode).toBeUndefined()
  }, { prefix: 'xerxes-delegate-', runner: noopRunner }))

test('a client attaching mid-turn sees everything the running turn has done so far', () => {
  const gate = deferred(); const running = deferred(); let live: unknown[] | undefined
  const runner = {
    async *run(session: { messages: unknown[] }) {
      live = [...session.messages, { role: 'user', content: 'keep going' }, { role: 'assistant', content: 'Round one: profiled softmax_f16.' }, { role: 'assistant', content: 'Round two: patched the reduce.' }]
      running.resolve(); await gate.promise; yield { type: 'text_part' as const, payload: { text: 'done' } }
    },
    liveMessages: (session: { activeTurnId: string }) => session.activeTurnId ? live as never : undefined,
  }
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const session = await runtime.openSession('goal-round', undefined, { cwd: dir })
    const turn = runtime.submitTurn(session.sessionKey, 'keep going', () => {}); await running.promise
    const during = JSON.stringify(await client.call('session.history', { session_key: session.sessionKey, history_limit: 50 }))
    expect(during).toContain('Round one: profiled softmax_f16.'); expect(during).toContain('Round two: patched the reduce.'); gate.resolve(); await turn; expect(runtime.liveTurnMessages(session)).toBeUndefined()
  }, { prefix: 'xerxes-live-history-', runner: runner as never })
})

test('a reload during a running turn keeps that turn visible to clients that reopen the session', () =>
  withTempDir(async root => {
    const gate = deferred(); const running = deferred()
    const createRunner = (label: string) => {
      const live = new Map<string, unknown[]>()
      return {
        async *run(session: DaemonSession) {
          live.set(session.id, [{ role: 'user', content: 'keep going' }, { role: 'assistant', content: `Round one on ${label}.` }]); running.resolve(); await gate.promise; live.delete(session.id); yield { type: 'text_part' as const, payload: { text: 'done' } }
        },
        liveMessages: (session: DaemonSession) => live.get(session.id) as never,
        toolInventory: () => [{ name: `tool_from_${label}`, exposure: 'loaded' as const, reason: 'test' }],
      }
    }
    let generation = 0
    const runtime = new InMemoryDaemonRuntime(createRunner('initial') as never, {
      currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), turnRunnerFactory: () => createRunner(`reload-${++generation}`) as never,
    })
    try {
      runtime.reload({}); const session = await runtime.openSession('long-goal', undefined, { cwd: root })
      const turn = runtime.submitTurn(session.sessionKey, 'keep going', () => {}); await running.promise; runtime.reload({})
      expect(JSON.stringify(runtime.liveTurnMessages(session))).toContain('Round one on reload-1.')
      expect(runtime.toolInventory(session.sessionKey)?.map(e => e.name)).toEqual(['tool_from_reload-1']); gate.resolve(); await turn; expect(runtime.liveTurnMessages(session)).toBeUndefined()
      expect(runtime.toolInventory(session.sessionKey)?.map(e => e.name)).toEqual(['tool_from_reload-2'])
    } finally { gate.resolve() }
  }, 'xerxes-live-reload-'))

test('a busy runtime names what it is waiting on, and restarts now when told to', () => {
  let restarts = 0
  return withInMemoryDaemon(async ({ client, dir, runtime }) => {
    const busy = await runtime.openSession('busy-work', undefined, { cwd: dir }); busy.metadata.title = 'Port the kernels'; busy.status = 'working'
    const goal = createGoal(busy.metadata, busy.id, { objective: 'keep going' }, Date.now())
    expect(await client.call('runtime.restart_if_idle')).toMatchObject({ ok: false, busy: true, force_supported: true, blockers: ['Work in “Port the kernels”'] })
    expect(restarts).toBe(0); expect(await client.call('runtime.restart_if_idle', { force: true })).toEqual({ ok: true })
    expect(busy.metadata.goal_rearm_after_restart).toMatchObject({ goal_id: goal.id }); await waitUntil(() => restarts === 1, 1_000, 5); expect(restarts).toBe(1)
  }, { prefix: 'xerxes-force-restart-', runner: noopRunner, serverOptions: { onRestart: () => { restarts += 1 } } })
})
