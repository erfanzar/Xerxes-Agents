// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { realpath, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { InMemoryDaemonRuntime, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import type { LlmClient, LlmCompletion, LlmDelta } from '../src/llms/client.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'
import { SocketDaemonClient } from './support/daemonHarness.js'

afterEach(disposeAll)

/** One computer whose runtime can be started again on the same saved Superagent data. */
async function computer() {
  const root = await realpath(await tempDir('xh-background-')), dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const calls: { model: number; tool?: { name: string; arguments: JsonObject }; decline?: boolean } = { model: 0 }
  const hubModelClientFactory = (): LlmClient => ({
    async complete(): Promise<LlmCompletion> {
      calls.model += 1
      const { tool } = calls, usage = { inputTokens: 1, outputTokens: 1 }
      if (calls.decline) return { content: '', toolCalls: [], finishReason: 'refusal', usage }
      if (tool) { delete calls.tool; return { content: '', toolCalls: [{ id: 'call-1', type: 'function', function: tool }], usage } }
      return { content: '[SILENT_NOOP]', toolCalls: [], finishReason: 'stop', usage }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
  })
  let starts = 0
  const boot = async (lease: { readonly cronLeasePath?: string; readonly cronLeaseRetryInterval?: number } = {}, turnRunner?: TurnRunner) => {
    const id = starts += 1, socketPath = join(root, `d${id}.sock`)
    const server = new DaemonServer({
      skillDirectories: [], socketPath, projectDirectory: root, profileStore, hubModelClientFactory,
      runtime: new InMemoryDaemonRuntime(turnRunner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), ...(turnRunner === undefined ? {} : { model: 'anthropic/claude-sonnet-4' }) }),
      eventJournal: { directory: join(root, `events${id}`) }, autoTitle: false, autoSnapshotTurns: false,
      localSuperagentDbPath: dbPath, localSuperagentPersona: 'Test persona', ...lease,
    })
    await server.start(); registerCleanup(() => server.stop())
    return { server, socketPath }
  }
  /** Opens Superagent once, as Desktop does, so its saved data exists. Then the runtime stops. */
  const setUp = async () => {
    const { server, socketPath } = await boot(), desktop = await SocketDaemonClient.connect(socketPath)
    await desktop.call('superagent.open', {}); desktop.close(); await server.stop()
  }
  const withDb = <T>(use: (db: Database) => T): T => { const db = new Database(dbPath); try { return use(db) } finally { db.close() } }
  /** Saves an enabled schedule from the owner that is next due at `dueAt`. */
  const addSchedule = (dueAt: number) => withDb(db => {
    const now = Date.now(), thread = db.query<{ id: string; owner_id: string }, []>("SELECT id, owner_id FROM hub_supervisor_threads WHERE id LIKE 'private-%'").get()!
    db.query(`INSERT OR REPLACE INTO hub_superagent_schedules (id,owner,thread,workspace,name,cron_expr,timezone,reason,enabled,next_run_at,run_count,created_at,updated_at,origin)
      VALUES ('sched-1',?,?,'local','Morning check','0 9 * * *','UTC','Check the build.',1,?,0,?,?,'owner')`).run(thread.owner_id, thread.id, dueAt, now, now)
  })
  const runs = () => withDb(db => db.query<{ run_count: number }, []>("SELECT run_count FROM hub_superagent_schedules WHERE id='sched-1'").get()!.run_count)
  const schedule = () => withDb(db => db.query<{ enabled: number; last_status: string | null; run_count: number }, []>("SELECT enabled, last_status, run_count FROM hub_superagent_schedules WHERE id='sched-1'").get()!)
  /** Makes the saved schedule due, starts the runtime, waits for that run to end, then stops the runtime. */
  const runDue = async () => {
    withDb(db => { db.query("UPDATE hub_superagent_schedules SET next_run_at=? WHERE id='sched-1'").run(Date.now() - 60_000) })
    const before = runs(), { server } = await boot()
    for (let i = 0; i < 200 && (runs() === before || schedule().last_status === 'running'); i += 1) await Bun.sleep(10)
    await server.stop()
  }
  const notices = () => withDb(db => db.query<{ text: string }, []>("SELECT text FROM hub_supervisor_messages WHERE role='system'").all().map(m => m.text))
  const setLimits = (limits: Readonly<Record<string, number>>) => withDb(db => { db.query('UPDATE hub_superagent_control SET limits=?').run(JSON.stringify(limits)) })
  return { root, boot, setUp, withDb, addSchedule, setLimits, runs, schedule, runDue, notices, calls }
}

test('a saved schedule runs after a restart even when no app connects', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() - 60_000)
  await mac.boot()
  for (let i = 0; i < 200 && (mac.runs() === 0 || mac.calls.model === 0); i += 1) await Bun.sleep(10)
  expect(mac.runs()).toBe(1)
  expect(mac.calls.model).toBe(1)
})

test('a schedule that came due while paused runs after Resume', async () => {
  const mac = await computer()
  await mac.setUp()
  const dueAt = Date.now() + 1_000
  mac.addSchedule(dueAt)
  const { socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  expect(await desktop.call('superagent.control', { paused: true })).toMatchObject({ ok: true, control: { paused: true } })
  expect(Date.now()).toBeLessThan(dueAt)
  await Bun.sleep(dueAt + 200 - Date.now())
  expect(mac.runs()).toBe(0)
  expect(await desktop.call('superagent.control', { paused: false })).toMatchObject({ ok: true, control: { paused: false } })
  for (let i = 0; i < 200 && mac.runs() === 0; i += 1) await Bun.sleep(10)
  expect(mac.runs()).toBe(1)
})

test('a daily token limit lets work run until it is used up, then says why it stopped', async () => {
  const mac = await computer()
  await mac.setUp()
  // Each scripted reply reports 2 tokens, so the third message finds the limit used up.
  mac.setLimits({ tokens: 3 })
  const { socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  const open = async () => await desktop.call('superagent.open', {}) as { working: boolean; messages: { role: string; text: string }[] }
  for (const text of ['One', 'Two', 'Three']) {
    const before = (await open()).messages.length
    expect(await desktop.call('superagent.send', { text })).toMatchObject({ accepted: true })
    // The message itself, then a reply or the reason there is none.
    for (let i = 0; i < 200; i += 1) { const now = await open(); if (!now.working && now.messages.length >= before + 2) break; await Bun.sleep(10) }
  }
  expect(mac.calls.model).toBe(2)
  const last = (await open()).messages.at(-1)
  expect(last?.role).toBe('system'); expect(last?.text).toContain('daily token limit')
})

test('the chat warns once before a daily limit stops work, even across a restart', async () => {
  const mac = await computer()
  await mac.setUp()
  // Each scripted reply reports 2 tokens, so the second one reaches 80%.
  mac.setLimits({ tokens: 5 })
  const warnings = () => mac.notices().filter(text => text.includes('today’s token limit'))
  for (const [i, expected] of [0, 1, 1].entries()) {
    const { server, socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
    expect(await desktop.call('superagent.send', { text: `Message ${i}` })).toMatchObject({ accepted: true })
    for (let n = 0; n < 200; n += 1) {
      if (mac.calls.model > i && !(await desktop.call('superagent.open', {}) as { working: boolean }).working) break
      await Bun.sleep(10)
    }
    desktop.close(); await server.stop()
    expect(mac.calls.model).toBe(i + 1)
    expect(warnings()).toHaveLength(expected)
  }
  expect(warnings()[0]).toContain('4 of 5')
})

test('a schedule that keeps meeting a used-up limit says so once a day', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.setLimits({ tokens: 0 })
  const status = () => mac.withDb(db => db.query<{ last_status: string | null }, []>("SELECT last_status FROM hub_superagent_schedules WHERE id='sched-1'").get()!.last_status)
  for (let run = 0; run < 2; run += 1) {
    mac.addSchedule(Date.now() - 60_000)
    const { server } = await mac.boot()
    for (let i = 0; i < 200 && status() !== 'failed'; i += 1) await Bun.sleep(10)
    expect(status()).toBe('failed')
    await server.stop()
  }
  expect(mac.calls.model).toBe(0)
  expect(mac.withDb(db => db.query<{ n: number }, []>("SELECT COUNT(*) AS n FROM hub_supervisor_messages WHERE text LIKE '%daily token limit%'").get()!.n)).toBe(1)
})

test('the owner can pause, resume and delete a schedule without asking the model', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() + 3_600_000)
  mac.withDb(db => { db.query("UPDATE hub_superagent_schedules SET failures=2, last_error='no such task', origin='untrusted'").run() })
  const { socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  const change = (schedule: Readonly<Record<string, unknown>>) => desktop.call('superagent.control', { schedule: { id: 'sched-1', ...schedule } })
  const row = () => mac.withDb(db => db.query('SELECT enabled, failures, last_error, origin FROM hub_superagent_schedules').get())
  expect(await change({ action: 'toggle', enabled: false })).toMatchObject({ ok: true, schedule: { id: 'sched-1', enabled: false } })
  expect(row()).toMatchObject({ enabled: 0, failures: 2 })
  // Resuming starts the count again, and never gives the schedule more rights than it had.
  expect(await change({ action: 'toggle', enabled: true })).toMatchObject({ ok: true, schedule: { id: 'sched-1', enabled: true } })
  expect(row()).toEqual({ enabled: 1, failures: 0, last_error: null, origin: 'untrusted' })
  expect(await change({ action: 'remove' })).toMatchObject({ ok: true, schedule: { id: 'sched-1', removed: true } })
  expect(row()).toBeNull()
  const resumed = await change({ action: 'toggle', enabled: true }).then(r => (r as { ok?: boolean }).ok === true, () => false)
  expect(resumed).toBe(false)
  expect(mac.calls.model).toBe(0)
})

test('a schedule whose task is gone pauses itself after three failed checks and says why once', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() - 60_000)
  for (let run = 1; run <= 3; run += 1) {
    expect(mac.schedule().enabled).toBe(1)
    // The check cannot read its task, yet the model still ends the turn normally.
    mac.calls.tool = { name: 'task_digest', arguments: { workspace_id: 'local', task_id: 'gone' } }
    await mac.runDue()
    expect(mac.schedule()).toMatchObject({ run_count: run, last_status: 'failed' })
  }
  expect(mac.schedule().enabled).toBe(0)
  const paused = mac.notices().filter(text => text.includes('Morning check'))
  expect(paused).toHaveLength(1); expect(paused[0]).toContain('paused')
  // It stays paused after another restart.
  const { server } = await mac.boot()
  await Bun.sleep(150); await server.stop()
  expect(mac.runs()).toBe(3)
})

test('a schedule the model keeps declining pauses itself', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() - 60_000)
  mac.calls.decline = true
  for (let run = 0; run < 3; run += 1) await mac.runDue()
  expect(mac.schedule()).toMatchObject({ enabled: 0, run_count: 3, last_status: 'failed' })
  expect(mac.notices().filter(text => text.includes('Morning check'))).toHaveLength(1)
})

test('quiet runs, a good run between failures and a used-up limit never pause a schedule', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() - 60_000)
  for (let run = 0; run < 6; run += 1) await mac.runDue()
  expect(mac.schedule()).toMatchObject({ enabled: 1, run_count: 6, last_status: 'delivered' })
  mac.calls.decline = true
  for (let run = 0; run < 2; run += 1) await mac.runDue()
  mac.calls.decline = false
  await mac.runDue()
  mac.calls.decline = true
  for (let run = 0; run < 2; run += 1) await mac.runDue()
  expect(mac.schedule().enabled).toBe(1)
  // The limit is not the schedule's fault, so it does not add the third failure.
  mac.setLimits({ tokens: 0 })
  for (let run = 0; run < 2; run += 1) await mac.runDue()
  expect(mac.schedule()).toMatchObject({ enabled: 1, last_status: 'failed' })
}, 20_000)

test('a computer that cannot be reached is recorded but never pauses a schedule', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() + 3_600_000)
  const { server, socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  await desktop.call('superagent.open', {})
  await desktop.call('superagent.remotes.sync', { workspaces: [{ id: 'ssh-away', label: 'Away', host: 'away', project_dir: '/srv/away', socket_path: join(mac.root, 'nobody.sock') }] })
  for (let run = 0; run < 6; run += 1) {
    mac.withDb(db => { db.query("UPDATE hub_superagent_schedules SET next_run_at=? WHERE id='sched-1'").run(Date.now() - 1_000) })
    mac.calls.tool = { name: 'task_digest', arguments: { workspace_id: 'ssh-away', task_id: 'there' } }
    await server['localSuperagent']!['supervisor'].abilities.schedules.tick()
  }
  expect(mac.schedule()).toMatchObject({ enabled: 1, run_count: 6, last_status: 'failed' })
  const { schedules } = await desktop.call('superagent.list', { kind: 'schedules' }) as { schedules: { last_error?: string; auto_paused?: boolean }[] }
  expect(schedules[0]?.last_error).toContain('cannot be reached'); expect(schedules[0]?.auto_paused).toBeUndefined()
})

test('a project that left this computer pauses its schedule, and a linked computer that is away does not', async () => {
  for (const [workspaceId, enabled] of [['ws-0123456789ab', 0], ['ssh:away:0123456789ab', 1]] as const) {
    const mac = await computer()
    await mac.setUp()
    mac.addSchedule(Date.now() + 3_600_000)
    const { server, socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
    registerCleanup(() => desktop.close())
    await desktop.call('superagent.open', {})
    for (let run = 0; run < 3; run += 1) {
      mac.withDb(db => { db.query("UPDATE hub_superagent_schedules SET next_run_at=? WHERE id='sched-1'").run(Date.now() - 1_000) })
      mac.calls.tool = { name: 'task_digest', arguments: { workspace_id: workspaceId, task_id: 'there' } }
      await server['localSuperagent']!['supervisor'].abilities.schedules.tick()
    }
    expect(mac.schedule(), workspaceId).toMatchObject({ enabled, run_count: 3, last_status: 'failed' })
  }
})

test('a key inside a command Autopilot ran is masked in the saved notice, even where the notice is cut short', async () => {
  const mac = await computer()
  await mac.setUp()
  const { socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  await desktop.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
  // Made up. The padding puts the 140-character cut inside the key, leaving too little of it to recognize afterwards.
  const key = 'AQ.' + 'Ab1_x'.repeat(10)
  mac.calls.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', script: `: ${'x'.repeat(118)}; K='${key}'; echo hi` } }
  await desktop.call('superagent.send', { text: 'Run it' })
  const ran = () => mac.notices().filter(text => text.startsWith('Autopilot did:'))
  for (let i = 0; i < 200 && ran().length === 0; i += 1) await Bun.sleep(10)
  // The private chat and the shared feed each keep a copy.
  const saved = ran()
  expect(saved.length).toBeGreaterThan(0)
  for (const text of saved) { expect(text).toContain('Run workspace script'); expect(text).not.toContain('AQ.Ab1') }
})

test('a key inside a message to a task is masked in the saved notice, even where the notice is cut short', async () => {
  const mac = await computer()
  await mac.setUp()
  const { socketPath } = await mac.boot({}, { async *run() { yield { type: 'text_part', payload: { text: 'Done' } } } }), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  await desktop.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
  // Made up. The 160-character cut falls inside the key.
  mac.calls.tool = { name: 'task_start', arguments: { workspace_id: 'local', text: `${'x'.repeat(144)} ${'AQ.' + 'Ab1_x'.repeat(10)}` } }
  await desktop.call('superagent.send', { text: 'Start it' })
  const started = () => mac.notices().filter(text => text.includes('Start a new task'))
  for (let i = 0; i < 200 && started().length === 0; i += 1) await Bun.sleep(10)
  expect(started().length).toBeGreaterThan(0)
  for (const text of mac.notices()) expect(text).not.toContain('AQ.Ab1')
})

test('a wake-up that meets a used-up daily limit waits for the next day', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.setLimits({ tokens: 0 })
  mac.withDb(db => {
    const thread = db.query<{ id: string; owner_id: string }, []>("SELECT id, owner_id FROM hub_supervisor_threads WHERE id LIKE 'private-%'").get()!
    db.query("INSERT INTO hub_superagent_wakes (id,owner,thread,workspace,at,reason,state,origin) VALUES ('wake-1',?,?,'local',?,'task_report: it ended','pending','owner')").run(thread.owner_id, thread.id, Date.now() - 1_000)
  })
  await mac.boot()
  const wake = () => mac.withDb(db => db.query<{ state: string; at: number }, []>("SELECT state, at FROM hub_superagent_wakes WHERE id='wake-1'").get()!)
  for (let i = 0; i < 200 && wake().state !== 'failed' && wake().at < Date.now(); i += 1) await Bun.sleep(10)
  expect(wake()).toEqual({ state: 'pending', at: (Math.floor(Date.now() / 86_400_000) + 1) * 86_400_000 })
  expect(mac.calls.model).toBe(0)
})

test('a question from an external agent such as Claude Code is on the list of what needs the owner', async () => {
  const mac = await computer()
  await mac.setUp()
  const { server, socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  const { session_id } = await desktop.call('initialize', { session_key: 'work', project_dir: mac.root }) as { session_id: string }
  const questions = server['pendingAcpQuestions']
  questions.set('acp-1', { abort: () => {}, resolve: () => {}, sessionId: session_id, signal: undefined, specs: [], title: 'Which branch?', toolCallId: 'tool-1' })
  const needs = async () => (await desktop.call('superagent.needs', {}) as { needs: unknown[] }).needs
  expect(await needs()).toMatchObject([{ kind: 'question', title: 'Which branch?', task_id: session_id, request_id: 'acp-1' }])
  questions.delete('acp-1')
  expect(await needs()).toEqual([])
})

test('closing Xerxes while a delegated task runs keeps its report owed', async () => {
  const mac = await computer()
  await mac.setUp()
  let running = false
  const { server, socketPath } = await mac.boot({}, {
    async *run(_session, _text, signal) {
      running = true
      yield { type: 'text_part', payload: { text: 'Working' } }
      await new Promise<void>(resolve => { if (signal.aborted) resolve(); else signal.addEventListener('abort', () => resolve(), { once: true }) })
    },
  })
  const desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  await desktop.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
  mac.calls.tool = { name: 'task_start', arguments: { workspace_id: 'local', text: 'Fix the build' } }
  await desktop.call('superagent.send', { text: 'Get the build fixed' })
  for (let i = 0; i < 300 && !running; i += 1) await Bun.sleep(10)
  expect(running, JSON.stringify(mac.withDb(db => db.query('SELECT tool, state, outcome, error_message FROM hub_supervisor_actions').all()))).toBe(true)
  const owed = () => mac.withDb(db => db.query<{ n: number }, []>('SELECT COUNT(*) AS n FROM hub_superagent_task_reports').get()!.n)
  expect(owed()).toBe(1)
  await server.stop()
  expect(owed()).toBe(1)
  expect(mac.withDb(db => db.query<{ n: number }, []>("SELECT COUNT(*) AS n FROM hub_superagent_wakes WHERE reason LIKE 'task_report%'").get()!.n)).toBe(0)
})

test('an action refused by a daily limit names that limit', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.setLimits({ actions: 0 })
  const { socketPath } = await mac.boot(), desktop = await SocketDaemonClient.connect(socketPath)
  registerCleanup(() => desktop.close())
  mac.calls.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['hi'] } }
  await desktop.call('superagent.send', { text: 'Run it' })
  const card = async () => (await desktop.call('superagent.open', {}) as { confirmations: { id: string; state: string; message?: string }[] }).confirmations[0]
  let now = await card()
  for (let i = 0; i < 200 && now === undefined; i += 1) { await Bun.sleep(10); now = await card() }
  if (now?.state === 'pending') await desktop.call('superagent.respond', { confirmation_id: now.id, decision: 'confirm' }).catch(() => undefined)
  for (let i = 0; i < 200 && now?.message === undefined; i += 1) { await Bun.sleep(10); now = await card() }
  expect(now?.message).toContain('the daily action limit of 0 is used up')
})

test('a second runtime leaves saved work alone until it owns scheduled work', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.addSchedule(Date.now() - 60_000)
  // Another live process holds the lease.
  const cronLeasePath = join(mac.root, 'scheduler.lease')
  await writeFile(cronLeasePath, JSON.stringify({ acquired_at: new Date().toISOString(), command: '', owner_key: 'other runtime', pid: process.ppid }))
  const { server } = await mac.boot({ cronLeasePath, cronLeaseRetryInterval: 30 })
  await Bun.sleep(200)
  expect(server['localSuperagent']).toBeUndefined(); expect(mac.runs()).toBe(0)
  await rm(cronLeasePath)
  for (let i = 0; i < 200 && mac.runs() === 0; i += 1) await Bun.sleep(10)
  expect(mac.runs()).toBe(1)
})

test('a task that still owes a report loads Superagent after a restart', async () => {
  const mac = await computer()
  await mac.setUp()
  mac.withDb(db => { db.query("INSERT INTO hub_superagent_task_reports (workspace,task_id,owner,thread,origin,created_at) VALUES ('local','t1','owner','private-x','untrusted',?)").run(Date.now()) })
  const { server } = await mac.boot()
  for (let i = 0; i < 200 && server['localSuperagent'] === undefined; i += 1) await Bun.sleep(10)
  expect(server['localSuperagent']).toBeDefined()
})

test('without background work, a restart leaves Superagent unloaded', async () => {
  const mac = await computer()
  await mac.setUp()
  const { server } = await mac.boot()
  await Bun.sleep(150)
  expect(server['localSuperagent']).toBeUndefined()
  expect(mac.calls.model).toBe(0)
})
