// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID } from 'node:crypto'
import { realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { HubEventStore } from '../src/hub/eventStore.js'
import { ensureHubDirectories, hubPaths } from '../src/hub/paths.js'
import { createHubService } from '../src/hub/service.js'
import { createHubSigner } from '../src/hub/signer.js'
import { OWNER_CHAT_THREAD_ID, OwnerChat, type OwnerChatOptions } from '../src/hub/supervisor/ownerChat.js'
import type { SupervisorVoiceBridge } from '../src/hub/voice/supervisorBridge.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import type { LlmClient, LlmCompletion, LlmDelta } from '../src/llms/client.js'
import { paramsHash, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { enrollHub, hubMethodPolicy } from '../src/security/hubIdentityVerifier.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { FakeIdentity, TestClient, disposeAll, registerCleanup, standardUsers, tempDir, until } from './hubHarness.js'
import { SocketDaemonClient } from './support/daemonHarness.js'

afterEach(disposeAll)

type Row = Record<string, unknown>
const rows = (value: unknown): Row[] => (Array.isArray(value) ? value as Row[] : [])
const newSigner = () => {
  const pem = generateKeyPairSync('ed25519').privateKey.export({ type: 'pkcs8', format: 'pem' }).toString()
  return { pem, signer: createHubSigner(pem) }
}

/** A real runtime and a real Hub on one computer. `tool` is what the model proposes in reply to the next message. */
async function rig(task?: { readonly interactions: DaemonInteractionBoard; readonly runner: AgentTurnRunner; readonly model: string }) {
  const root = await realpath(await tempDir('xh-owner-')), { pem, signer } = newSigner(), stranger = newSigner().signer
  const socketPath = join(root, 'd.sock'), enrollment = join(root, 'enrollment.json'), keyPath = join(root, 'hub-key.pem')
  await writeFile(keyPath, pem, { mode: 0o600 })
  for (const s of [signer, stranger]) enrollHub(enrollment, { hub_id: s.hubId, public_key_pem: s.publicKeyPem, project_dirs: ['/'] })
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  // `steps` scripts several model calls in a row; undefined is a plain reply.
  const next: { tool?: { name: string; arguments: JsonObject }; steps: ({ name: string; arguments: JsonObject } | undefined)[] } = { steps: [] }
  const hubModelClientFactory = (): LlmClient => ({
    async complete(): Promise<LlmCompletion> {
      const tool = next.tool ?? next.steps.shift()
      if (tool) { delete next.tool; return { content: '', thinking: '', toolCalls: [{ id: randomUUID(), type: 'function', function: tool }], usage: { inputTokens: 1, outputTokens: 1 } } }
      return { content: 'Noted.', thinking: '', toolCalls: [], usage: { inputTokens: 1, outputTokens: 1 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
  })
  const server = new DaemonServer({
    skillDirectories: [], socketPath, projectDirectory: root, profileStore, hubEnrollmentPath: enrollment, ownHubKeyPath: keyPath, hubModelClientFactory,
    runtime: new InMemoryDaemonRuntime(task?.runner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), ...(task ? { interactions: task.interactions, model: task.model } : {}) }),
    ...(task ? { interactions: task.interactions } : {}),
    eventJournal: { directory: join(root, 'events') }, autoTitle: false, autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent.sqlite'), localSuperagentPersona: 'Test persona',
  })
  await server.start(); registerCleanup(() => server.stop())
  const desktop = await SocketDaemonClient.connect(socketPath); registerCleanup(() => desktop.close())
  const paths = hubPaths({ XERXES_HOME: join(root, 'home') }); await ensureHubDirectories(paths)
  const registry = new WorkspaceRegistry(paths.workspacesPath), machine = await registry.upsertMachine({ label: 'Mac', socketPath })
  // The project Alice may read, on the same runtime.
  const withProject = new WorkspaceRegistry(paths.workspacesPath, { generateId: () => 'w1' })
  await withProject.add({ label: 'Project', projectDir: root, endpoint: { kind: 'local', socketPath }, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, (await withProject.load()).revision)
  const identity = standardUsers(new FakeIdentity())
  const service = createHubService({
    paths, signer, registry, identity, exposure: { port: 0 }, registryPollMs: 0, isHubOwner: id => id === 'owner', onError: () => undefined,
    pool: { ownSocketPath: socketPath, clientOptions: { retryBaseMs: 10, retryMaxMs: 25 } },
  })
  registerCleanup(() => service.stop()); const info = await service.start(); await service.workspacesSettled
  await until(() => service.pool?.health(machine.id)?.state === 'online')
  const connect = async (who: string) => { const c = await TestClient.connect(info.port, who); if (!c) throw new Error(`${who} was refused`); return c }
  const signed = (by: typeof signer, method: string, params: Row, over: Partial<HubAuthClaims> = {}) => desktop.call(method, { ...params, hub_auth: by.sign({
    hub_id: by.hubId, principal_id: 'owner', principal_kind: 'user', user_id: 'owner', device_id: 'phone', hub_owner: true, display_name: 'Owner', workspace_id: 'w', method,
    params_hash: paramsHash(params), request_id: randomUUID(), nonce: randomUUID(), issued_at: Date.now(), expires_at: Date.now() + 10_000, scopes: ['session.read', 'session.submit'], ...over,
  }) })
  const desktopSees = async (text: string) => {
    for (let i = 0; i < 400; i++) { const open = await desktop.call('superagent.open', {}) as Row; if (rows(open.messages).some(m => m.text === text) && open.working === false) return open; await Bun.sleep(10) }
    throw new Error(`Desktop never showed ${text}`)
  }
  return { root, desktop, service, connect, signed, signer, stranger, next, machine, desktopSees }
}
const say = (text: string) => ({ message_id: randomUUID(), text, thread_id: OWNER_CHAT_THREAD_ID })
const pendingCard = async (phone: TestClient): Promise<Row> => {
  for (let i = 0; i < 100; i++) {
    const card = rows((await phone.ok('supervisor.thread.open', {})).confirmations).find(c => c.state === 'pending')
    if (card) return card
    await Bun.sleep(30)
  }
  throw new Error('no card is waiting')
}
const ownerMessages = (c: TestClient) => c.events('supervisor.thread_event').filter(f => f.payload.thread_id === OWNER_CHAT_THREAD_ID)

test('Desktop and the owner’s phone show one chat, live in both directions, and nobody else sees it', async () => {
  const t = await rig(), phone = await t.connect('owner')
  const fromDesktop = 'Typed on the Mac'
  await t.desktop.call('superagent.send', { text: fromDesktop }); await t.desktopSees('Noted.')
  const opened = await phone.ok('supervisor.thread.open', {})
  expect(opened).toMatchObject({ thread_id: OWNER_CHAT_THREAD_ID, kind: 'private', config_status: 'configured', busy: false })
  expect(rows(opened.messages).map(m => m.text)).toEqual([fromDesktop, 'Noted.'])
  const sent = say('Typed on the phone')
  expect(await phone.ok('supervisor.message.submit', sent)).toMatchObject({ duplicate: false, messages: [{ id: sent.message_id }] })
  const reply = await phone.event('supervisor.thread_event', p => (p.message as Row | undefined)?.causal_message_id === sent.message_id)
  expect(reply.payload).toMatchObject({ thread_id: OWNER_CHAT_THREAD_ID, message: { role: 'xerxes', text: 'Noted.' } })
  expect(rows((await t.desktopSees('Typed on the phone')).messages).filter(m => m.id === sent.message_id)).toHaveLength(1)
  // A retried send is the same message.
  expect(await phone.ok('supervisor.message.submit', sent)).toMatchObject({ duplicate: true })

  // Everyone else keeps the Team thread, and the private one is not there for them.
  const alice = await t.connect('alice')
  expect(await alice.fails('supervisor.thread.open', { thread_id: OWNER_CHAT_THREAD_ID })).toBe('not_found')
  const after = say('Sent while Alice is connected'); await phone.ok('supervisor.message.submit', after)
  await phone.event('supervisor.thread_event', p => (p.message as Row | undefined)?.causal_message_id === after.message_id)
  expect(ownerMessages(alice)).toEqual([])
  expect(await phone.ok('supervisor.thread.open', { thread_id: 'shared' })).toMatchObject({ thread_id: 'shared', messages: [] })
  // Nor is it in the event log that people with access to a project can read.
  const ids = [t.machine.id, ...(t.service.pool?.derivedWorkspaces() ?? []).map(w => w.id)]
  expect(t.service.store!.read(0, { workspaceIds: ids }).events.filter(e => e.type === 'superagent_event')).toEqual([])
})

test('a command asked for from the phone always waits, shows the whole request, and then runs from either side', async () => {
  const t = await rig(), phone = await t.connect('owner'), tail = `end-${'x'.repeat(300)}`
  await phone.ok('supervisor.thread.open', {})
  t.next.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: [tail] } }
  await phone.ok('supervisor.message.submit', say('Run it'))
  const live = await phone.event('supervisor.thread_event', p => (p.confirmation as Row | undefined)?.state === 'pending')
  expect(live.payload).toMatchObject({ refresh: true, confirmation: { needs_detail: true } }); expect(JSON.stringify(live.payload)).not.toContain(tail)
  const card = await pendingCard(phone)
  expect(card).toMatchObject({ tool: 'workspace.run', state: 'pending' }); expect(String(card.detail)).toContain(tail)
  expect(await phone.ok('supervisor.confirmation.respond', { confirmation_id: card.id, decision: 'confirm' })).toMatchObject({ confirmation: { id: card.id, state: 'confirmed' } })
  expect(await phone.ok('supervisor.action.status', { confirmation_id: card.id })).toMatchObject({ confirmation: { state: 'confirmed' } })

  // Too long to read on a phone: it can be cancelled there, but only confirmed on the computer.
  t.next.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['y'.repeat(3000), 'z'.repeat(3000)] } }
  await phone.ok('supervisor.message.submit', say('Run the long one'))
  const long = await pendingCard(phone)
  expect(long).toMatchObject({ local_only: true }); expect(long.detail).toBeUndefined()
  expect(await phone.request('supervisor.confirmation.respond', { confirmation_id: long.id, decision: 'confirm' })).toMatchObject({ ok: false, error: { message: expect.stringContaining('on your computer') } })
  expect(await t.desktop.call('superagent.respond', { confirmation_id: long.id, decision: 'confirm' })).toMatchObject({ ok: true, state: 'confirmed' })
})

test.each(['Mac', 'phone'] as const)('with Autopilot on Auto, a command scheduled from the %s later runs only if it was asked for on the Mac', async from => {
  const t = await rig(), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  await t.desktop.call('superagent.control', { autopilot: { workspace_id: 'local', enabled: true, mode: 'auto' } })
  t.next.steps.push({ name: 'schedule_wakeup', arguments: { workspace_id: 'local', after_seconds: 0, reason: 'Run the command.' } }, undefined,
    { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['later'] } })
  if (from === 'Mac') await t.desktop.call('superagent.send', { text: 'Run it in a moment' })
  else await phone.ok('supervisor.message.submit', say('Run it in a moment'))
  let card: Row | undefined
  for (let i = 0; i < 300 && (card === undefined || (from === 'Mac' && card.state !== 'confirmed')); i++) {
    await Bun.sleep(10); card = rows((await t.desktop.call('superagent.open', {}) as Row).confirmations).find(c => c.tool === 'workspace.run')
  }
  if (from === 'Mac') { expect(card).toMatchObject({ state: 'confirmed', auto: true }); return }
  await Bun.sleep(100)
  card = rows((await t.desktop.call('superagent.open', {}) as Row).confirmations).find(c => c.tool === 'workspace.run')
  expect(card?.state).toBe('pending'); expect(card?.auto).not.toBe(true)
})

test('after a message from the phone, work scheduled on the Mac asks before commands until Auto is turned on again there', async () => {
  const t = await rig(), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  const auto = (enabled: boolean, instruction?: string, workspace_id = 'local') => t.desktop.call('superagent.control', { autopilot: { workspace_id, enabled, mode: 'auto', ...(instruction === undefined ? {} : { instruction }) } })
  const open = async () => await t.desktop.call('superagent.open', {}) as Row
  const hints = async () => rows((await open()).messages).filter(m => String(m.text).includes('from another device')).length
  /** Schedules a command from the Mac and returns its card once the scheduled run is over. */
  const scheduled = async (word: string): Promise<Row> => {
    t.next.steps.push({ name: 'schedule_wakeup', arguments: { workspace_id: 'local', after_seconds: 0, reason: 'Run the command.' } }, undefined,
      { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: [word] } })
    await t.desktop.call('superagent.send', { text: 'Run it in a moment' })
    for (let i = 0; i < 400; i++) {
      await Bun.sleep(10)
      const now = await open(), card = rows(now.confirmations).find(c => c.tool === 'workspace.run' && JSON.stringify(c).includes(word))
      if (card && now.working === false && (card.state === 'confirmed' || (card.state === 'pending' && card.auto !== true))) return card
    }
    throw new Error(`no settled card for ${word}`)
  }

  const fromPhone = async (text: string) => {
    const sent = say(text); await phone.ok('supervisor.message.submit', sent)
    await phone.event('supervisor.thread_event', p => (p.message as Row | undefined)?.causal_message_id === sent.message_id)
    await t.desktopSees(text)
  }

  await auto(true)
  await fromPhone('Hello from the phone')
  expect((await scheduled('first')).state).toBe('pending'); expect(await hints()).toBe(1)
  // Editing a running Auto is not turning it on again, and the reason is given once.
  await auto(true, 'Be careful')
  expect((await scheduled('second')).state).toBe('pending'); expect(await hints()).toBe(1)
  await auto(false); await auto(true)
  expect(await scheduled('third')).toMatchObject({ state: 'confirmed', auto: true }); expect(await hints()).toBe(1)
  // Writing from the phone again brings the rule back, and the reason with it.
  await auto(false); await auto(true); await fromPhone('Hello again')
  expect((await scheduled('fourth')).state).toBe('pending'); expect(await hints()).toBe(2)
  // Editing one workspace while Auto runs through All workspaces is not turning it on again either.
  await auto(false); await auto(true, undefined, '*'); await fromPhone('And once more')
  await auto(true, 'Be quick')
  expect((await scheduled('fifth')).state).toBe('pending'); expect(await hints()).toBe(3)
  // With both on, turning the workspace off leaves Auto running through All workspaces. Watch only and back is what the notice advises.
  await auto(false); await auto(true)
  expect((await scheduled('sixth')).state).toBe('pending')
  await t.desktop.call('superagent.control', { autopilot: { workspace_id: 'local', enabled: true, mode: 'observe' } }); await auto(true)
  expect(await scheduled('seventh')).toMatchObject({ state: 'confirmed', auto: true })
})

test('a task from the phone that would turn on the swarm coordinator waits for Confirm', async () => {
  const t = await rig(), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  t.next.tool = { name: 'task_start', arguments: { workspace_id: 'local', text: '/immortals build it' } }
  await phone.ok('supervisor.message.submit', say('Use a swarm'))
  expect(await pendingCard(phone)).toMatchObject({ tool: 'task.start' })
})

test('a confirmation with an unknown outcome stays in progress instead of offering Confirm again', async () => {
  const identity = standardUsers(new FakeIdentity()), { signer } = newSigner()
  const pool: OwnerChatOptions['pool'] = {
    ownerChatMachine: () => ({ id: 'mac', label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: [] }),
    ownerChatRemotes: () => [], callOwnerChat: async () => ({ state: 'unknown', error: { code: 'outcome_unknown', message: 'The connection dropped' } }),
  }
  const handlers = new OwnerChat({ pool, signer, grantsFor: id => identity.grantsFor(id), audit: r => identity.audit(r), broadcast: () => undefined }).handlers({})
  expect(await handlers['supervisor.confirmation.respond']!({ context: identity.context('owner'), grants: [] }, { thread_id: OWNER_CHAT_THREAD_ID, confirmation_id: 'c1', decision: 'confirm' }))
    .toMatchObject({ confirmation: { id: 'c1', state: 'confirming' } })
})

test('a long command confirmed from the phone does not hold up the chat or the link to this computer', async () => {
  const t = await rig(), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  t.next.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'sleep', args: ['1'] } }
  await phone.ok('supervisor.message.submit', say('Run the slow one'))
  const card = await pendingCard(phone)
  let answered = false
  const slow = phone.request('supervisor.confirmation.respond', { confirmation_id: card.id, decision: 'confirm' }).then(r => { answered = true; return r })
  await Bun.sleep(150)
  await phone.ok('supervisor.thread.open', {})
  expect(answered).toBe(false); expect(t.service.pool?.health(t.machine.id)?.state).toBe('online')
  expect(await slow).toMatchObject({ ok: true, result: { confirmation: { state: 'confirmed' } } })
})

test('Xerxes answers a waiting task question when the owner asks from the phone', async () => {
  const interactions = new DaemonInteractionBoard(), model = 'gpt-4o', replies: string[] = []
  const runner = new AgentTurnRunner({
    interactions, model, tools: [{ type: 'function', function: { name: 'AskUserQuestionTool', description: 'Ask', parameters: { type: 'object' } } }],
    llm: { async *stream(req) {
      const completed = req.messages.find(m => m.role === 'tool')
      if (completed) { replies.push(String(completed.content)); yield { content: 'Done' }; return }
      yield { toolCalls: [{ id: 'ask', type: 'function', function: { name: 'AskUserQuestionTool', arguments: { id: 'report', question: 'Which report?', options: ['Daily', 'Weekly'], allow_free_form: false } } }] }
    } },
  })
  const t = await rig({ interactions, runner, model }), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  const task = await t.desktop.call('initialize', { session_key: 'work', project_dir: t.root, session_owned_turns: true }) as Row, task_id = String(task.session_id)
  registerCleanup(() => { interactions.cancelSession(task_id) })
  expect(await t.desktop.call('turn.submit', { session_key: 'work', text: 'Help me decide' })).toMatchObject({ ok: true })
  await until(() => interactions.pendingQuestionIds().length === 1)
  const where = { workspace_id: 'local', task_id }
  t.next.steps.push({ name: 'pending_interactions', arguments: where },
    { name: 'answer_question', arguments: { ...where, request_id: interactions.pendingQuestionIds()[0]!, answers: { report: 'Weekly' } } })
  await phone.ok('supervisor.message.submit', say('Tell it weekly'))
  await until(() => replies.length === 1)
  expect(replies[0]).toContain('Weekly'); expect(interactions.pendingQuestionIds()).toEqual([])
})

test('Pause and daily limits set on the phone reach the chat it shows', async () => {
  const t = await rig(), phone = await t.connect('owner'), alice = await t.connect('alice')
  await phone.ok('supervisor.thread.open', {})
  const onMac = async () => (await t.desktop.call('superagent.list', { kind: 'control' }) as Row).control as Row
  const revision = async () => ((await phone.ok('supervisor.control.get', {})).control as Row).revision
  expect(await phone.ok('supervisor.control.set', { revision: await revision(), paused: true })).toMatchObject({ control: { paused: true } })
  expect(await onMac()).toMatchObject({ paused: true })
  expect(await phone.request('supervisor.message.submit', say('Sent while paused'))).toMatchObject({ ok: false })
  // A change based on an old view is refused instead of overwriting a newer one.
  expect(await phone.request('supervisor.control.set', { revision: 0, paused: false })).toMatchObject({ ok: false })
  expect(await onMac()).toMatchObject({ paused: true })
  expect(await phone.ok('supervisor.control.set', { revision: await revision(), paused: false, limits: { actions: 5 } })).toMatchObject({ control: { paused: false, limits: { actions: 5 } } })
  expect(await onMac()).toMatchObject({ paused: false, limits: { actions: 5 } })
  expect(await alice.request('supervisor.control.set', { revision: await revision(), paused: true })).toMatchObject({ ok: false })
  expect(await onMac()).toMatchObject({ paused: false })
  // Resuming on the Mac does not resume the Hub's own Superagent, so the phone is told they differ.
  const both = await phone.ok('supervisor.control.set', { revision: await revision(), paused: true })
  expect(both).toMatchObject({ control: { paused: true } }); expect(both.partial).toBeUndefined()
  await t.desktop.call('superagent.control', { paused: false })
  expect(await phone.ok('supervisor.control.get', {})).toMatchObject({ control: { paused: false }, partial: true })
  await phone.ok('supervisor.control.set', { revision: await revision(), paused: false })
  expect((await phone.ok('supervisor.control.get', {})).partial).toBeUndefined()
})

test('the phone and Desktop show one Needs you list, and hiding an item on one hides it on the other', async () => {
  const t = await rig(), phone = await t.connect('owner'), alice = await t.connect('alice')
  await phone.ok('supervisor.thread.open', {})
  t.next.tool = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['hi'] } }
  await phone.ok('supervisor.message.submit', say('Run it'))
  const card = await pendingCard(phone)
  const onMac = async () => rows((await t.desktop.call('superagent.needs', {}) as Row).needs)
  const [item] = rows((await phone.ok('supervisor.needs.list', {})).needs), id = item?.id
  expect(item).toMatchObject({ kind: 'card', card_id: card.id, can_dismiss: false })
  expect(await onMac()).toEqual([item!])
  await phone.event('supervisor.thread_event', p => p.needs_changed === true)
  // It still waits for an answer, so it can be put off but not thrown away.
  expect(await phone.request('supervisor.needs.update', { id, action: 'dismiss' })).toMatchObject({ ok: false })
  expect(await onMac()).toHaveLength(1)
  expect(await alice.request('supervisor.needs.list', {})).toMatchObject({ ok: false })
  expect(await alice.request('supervisor.needs.update', { id, action: 'snooze', minutes: 60 })).toMatchObject({ ok: false })
  expect(await onMac()).toHaveLength(1)
  expect((await phone.ok('supervisor.needs.update', { id, action: 'snooze', minutes: 60 })).needs).toEqual([])
  expect(await onMac()).toEqual([])
  expect(await phone.ok('supervisor.needs.update', { id, action: 'snooze', minutes: 60 })).toMatchObject({ applied: false })
  // Snoozing answers nothing: the card itself is still waiting.
  expect((await pendingCard(phone)).id).toBe(card.id)
})

test('a runtime too old to keep the list is unsupported rather than broken, and one that comes back has its list read again', async () => {
  const identity = standardUsers(new FakeIdentity()), { signer } = newSigner(), owner = identity.context('owner'), told: unknown[] = []
  const pool: OwnerChatOptions['pool'] = {
    ownerChatMachine: () => ({ id: 'mac', label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: [] }), ownerChatRemotes: () => [],
    callOwnerChat: async method => ({ state: 'rejected', error: { code: 'invalid_request', message: `hub_auth is not accepted for ${method}` } }),
  }
  const chat = new OwnerChat({ pool, signer, grantsFor: id => identity.grantsFor(id), audit: r => identity.audit(r), broadcast: (_type, build) => { told.push(build(owner)) } })
  const handlers = chat.handlers({ 'supervisor.control.get': async () => ({ control: { revision: 1, paused: false, killed: false, limits: {} }, usage: {} }) })
  const code = (method: 'supervisor.needs.list' | 'supervisor.control.get') => Promise.resolve(handlers[method]!({ context: owner, grants: [] }, {})).then(() => 'ok', (e: { code?: string }) => e.code)
  expect(await code('supervisor.needs.list')).toBe('unsupported')
  // Pause must never look as if it reached a chat that it did not reach.
  expect(await code('supervisor.control.get')).toBe('unavailable')
  chat.reconnected('mac')
  // Two frames, because the app handles each of them on its own.
  expect(told).toEqual([expect.objectContaining({ refresh: true }), expect.objectContaining({ needs_changed: true })])
})

test('private chat events saved by an earlier version are never read back', async () => {
  const path = join(await tempDir('xh-old-events-'), 'events.sqlite'), before = new HubEventStore(path)
  before.append({ workspace_id: 'w1', session_id: 's1', type: 'superagent_event', payload: { kind: 'message', message: { text: 'private' } } })
  before.append({ workspace_id: 'w1', session_id: 's1', type: 'turn_end', payload: {} })
  before.close()
  const store = new HubEventStore(path); registerCleanup(() => store.close())
  expect(store.read(0, { workspaceIds: ['w1'] }).events.map(e => e.type)).toEqual(['turn_end'])
  expect(store.readLatest(undefined, { workspaceIds: ['w1'] }).events.map(e => e.type)).toEqual(['turn_end'])
})

test('machines the Hub links join the chat without replacing or removing the ones Desktop reports', async () => {
  const t = await rig(), remote = (id: string, project: string) => ({ id, label: id, host: 'box', project_dir: project, socket_path: '/nonexistent/x.sock' })
  const listed = async () => rows((await t.desktop.call('superagent.open', {}) as Row).workspaces).map(w => w.id).filter(id => String(id).startsWith('hub-') || String(id).startsWith('ssh-')).sort()
  await t.signed(t.signer, 'superagent.open', { remotes: [remote('hub-a', '/srv/a'), remote('hub-b', '/srv/b')] })
  expect(await listed()).toEqual(['hub-a', 'hub-b'])
  await t.desktop.call('superagent.remotes.sync', { workspaces: [remote('ssh-a', '/srv/a')] })
  expect(await listed()).toEqual(['hub-b', 'ssh-a'])
  await t.signed(t.signer, 'superagent.open', { remotes: [remote('hub-a', '/srv/a')] })
  expect(await listed()).toEqual(['ssh-a'])
})

test('a phone call speaks into the same chat, and an older runtime falls back to the Team thread', async () => {
  const identity = standardUsers(new FakeIdentity()), { signer } = newSigner(), sent: Row[] = []
  let supported = true
  const pool: OwnerChatOptions['pool'] = {
    ownerChatMachine: () => ({ id: 'mac', label: 'Mac', health: 'online', readOnly: false, modelsSupported: true, workspaceIds: [] }),
    ownerChatRemotes: () => [],
    callOwnerChat: async (method, params) => {
      if (!supported) return { state: 'rejected', error: { code: 'unsupported', message: 'Update Xerxes' } }
      if (method === 'superagent.send') { sent.push({ ...params }); return { state: 'accepted', result: { ok: true, accepted: true, message_id: params.message_id } } }
      return { state: 'accepted', result: { ok: true, messages: [], confirmations: [], steps: [], working: false, config: { profile: 'p', model: 'm', effort: null } } }
    },
  }
  const chat = new OwnerChat({ pool, signer, grantsFor: id => identity.grantsFor(id), audit: r => identity.audit(r), broadcast: () => undefined })
  const handlers = chat.handlers({ 'supervisor.thread.open': async () => ({ thread_id: 'shared' }) }), owner = identity.context('owner')
  const open = () => handlers['supervisor.thread.open']!({ context: owner, grants: [] }, {})
  const hubVoice = { authorize: async () => true, submit: async () => ({ accepted: true, duplicate: false }) } as unknown as SupervisorVoiceBridge
  const voice = chat.voice(hubVoice), heard: string[] = []
  // A voice link names only a device, so it works once that device has opened the chat.
  expect(await voice.authorize(OWNER_CHAT_THREAD_ID, owner.actor)).toBe(false)
  expect(await open()).toMatchObject({ thread_id: OWNER_CHAT_THREAD_ID })
  expect(await voice.authorize(OWNER_CHAT_THREAD_ID, owner.actor)).toBe(true)
  expect(await voice.authorize(OWNER_CHAT_THREAD_ID, identity.context('alice').actor)).toBe(false)
  const spoken = await voice.submit(OWNER_CHAT_THREAD_ID, 'What is running?', owner.actor, 'voice:utterance:1')
  expect(spoken.accepted).toBe(true); expect(spoken.messageId).toMatch(/^[a-zA-Z0-9-]{1,80}$/)
  expect(sent[0]).toMatchObject({ text: 'What is running?', source: 'voice', message_id: spoken.messageId })
  voice.onReply(OWNER_CHAT_THREAD_ID, r => { heard.push(`${r.inReplyTo}: ${r.text}`) })
  chat.event({ kind: 'message', message: { id: 'r', role: 'xerxes', text: 'Two tasks.', created_at: 1, causal_message_id: spoken.messageId } })
  chat.event({ kind: 'message', dot_id: 'd1', message: { id: 's', role: 'xerxes', text: 'From a Satrap', created_at: 1 } })
  expect(heard).toEqual([`${spoken.messageId}: Two tasks.`])
  supported = false; expect(await open()).toEqual({ thread_id: 'shared' })
})

test('the phone cannot reach Antigravity, and another Hub, person or agent cannot open the chat', async () => {
  const t = await rig(), phone = await t.connect('owner')
  await phone.ok('supervisor.thread.open', {})
  t.next.tool = { name: 'task_start', arguments: { workspace_id: 'local', text: 'Do it', runtime: 'antigravity' } }
  const sent = say('Ask Antigravity'); await phone.ok('supervisor.message.submit', sent)
  const refused = await phone.event('supervisor.thread_event', p => (p.message as Row | undefined)?.causal_message_id === sent.message_id)
  expect(String((refused.payload.message as Row).text)).toContain('only be used from Xerxes on this computer')
  expect(rows((await phone.ok('supervisor.thread.open', {})).confirmations)).toEqual([])

  expect(await t.signed(t.signer, 'superagent.open', {})).toMatchObject({ ok: true })
  expect(await t.signed(t.stranger, 'superagent.open', {})).toMatchObject({ ok: false, code: 'forbidden' })
  await expect(t.signed(t.signer, 'superagent.open', {}, { hub_owner: false })).rejects.toThrow('only for the Hub owner')
  await expect(t.signed(t.signer, 'superagent.send', { text: 'hi' }, { principal_kind: 'agent' })).rejects.toThrow('only for the Hub owner')
  for (const method of ['superagent.control', 'superagent.computer_use', 'superagent.attach', 'superagent.list', 'superagent.remotes.sync']) {
    expect(hubMethodPolicy(method, {}).kind, method).toBe('refused')
    await expect(t.signed(t.signer, method, {}), method).rejects.toThrow('hub_auth')
  }
})
