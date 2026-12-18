// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { Database } from 'bun:sqlite'
import { SupervisorOperatorMemory } from '../src/hub/supervisor/abilities/operatorMemory.js'
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { createServer, type Socket } from 'node:net'
import { join } from 'node:path'
import { desktopPersonalization } from '../src/cli/daemon.js'
import type { ProfileSnapshot } from '../src/client/personalization.js'
import { collabState } from '../src/daemon/collaboration.js'
import { InMemoryDaemonRuntime, type PersonalTurn } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { DaemonRpc, type DaemonRpcOptions } from '../src/desktop/main/daemon.js'
import { daemonAddress } from '../src/desktop/main/spawn.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'

function fixture(legacy = false) {
  const home = realpathSync(mkdtempSync(join(tmpdir(), 'personal-test-')))
  const project = join(home, 'workspace')
  mkdirSync(join(home, 'daemon')); mkdirSync(join(project, '.git'), { recursive: true })
  writeFileSync(join(project, '.git', 'HEAD'), 'ref: refs/heads/test\n')
  const auth = { ...desktopPersonalization(home)!, store: new PersonalizationStore(home, home) }
  const turns: Array<PersonalTurn | undefined> = []
  const suppressed: boolean[] = []
  const runtime = new InMemoryDaemonRuntime({
    async *run(_session, _text, _signal, controls) {
      turns.push(controls?.personalization)
      suppressed.push(controls?.suppressWorkflowCapture === true)
      yield { type: 'text_part', payload: { text: 'synthetic response' } }
    },
  }, { currentProjectDirectory: project, sessionDirectory: join(home, 'sessions'), model: 'offline' })
  if (legacy) auth.close()
  const server = new DaemonServer({ skillDirectories: [], projectDirectory: project, runtime, socketPath: join(home, 'fake.sock'), localSuperagentDbPath: join(home, 'owner.sqlite'), ...(legacy ? {} : { personalization: auth }) })
  const client = new InMemoryDaemonClient(server)
  const connections = (server as unknown as { connections: Set<object> }).connections
  Object.assign(client.connection, { socket: { destroyed: false } })
  connections.add(client.connection)
  // Drive the real host proof and lease flow in memory. No socket or process is launched.
  const host = (overrides: DaemonRpcOptions = {}) => {
    const rpc = new DaemonRpc({ env: { XERXES_HOME: home }, personalDesktop: true, projectDir: project, ...overrides })
    const socket = {}
    return Object.assign(rpc as object, { socket, personalSocket: socket, ensure: async () => {}, send: client.call.bind(client) }) as unknown as DaemonRpc
  }
  const close = async () => {
    connections.clear(); client.close(); auth.close()
    expect(existsSync(join(home, 'daemon', 'desktop-personal.key'))).toBe(false)
    await server.stop(); rmSync(home, { recursive: true, force: true })
  }
  return { home, host, runtime, project, close, auth, client, connections, turns, suppressed, server }
}

const session_key = 'desktop-offline'

test('only an authenticated private Desktop session can inspect, correct and delete local Superagent notes', async () => {
  const f = fixture()
  try {
    const db = new Database(join(f.home, 'owner.sqlite'))
    const memory = new SupervisorOperatorMemory(db)
    memory.put('local-owner', { key: 'city', text: 'I live in Delft.', kind: 'fact' })
    memory.put('someone-else', { key: 'private', text: 'Unrelated.', kind: 'fact' })
    db.close()
    const settings = f.host({ personalDesktop: 'settings' })
    const list = { global: true, action: 'list' }
    expect(await settings.call('personalization.superagent', list)).toMatchObject({ ok: true, entries: [{ key: 'city', text: 'I live in Delft.' }] })
    expect((await settings.call('personalization.superagent', { ...list, path: f.project })).ok).toBe(false)
    const host = f.host(), init = await host.call('initialize', { session_key })
    const call = (params: Record<string, unknown>) => host.call('personalization.superagent', { session_key, session_id: init.session_id, ...params })
    expect((await call({ action: 'list', session_id: 'other' })).ok).toBe(false)
    expect(await call({ action: 'list' })).toMatchObject({ ok: true, entries: [{ key: 'city', text: 'I live in Delft.' }] })
    const change = { action: 'correct', key: 'city', original: 'I live in Delft.' }
    expect((await call({ ...change, text: 'My password is fake.' })).code).toBe('invalid')
    expect(await call({ ...change, text: 'I live in Leiden.' })).toMatchObject({ ok: true, entries: [{ text: 'I live in Leiden.' }] })
    expect((await call({ ...change, action: 'delete' })).code).toBe('stale')
    expect(await call({ ...change, action: 'delete', original: 'I live in Leiden.' })).toEqual({ ok: true, entries: [] })
  } finally { await f.close() }
})

test('owner proof is short-lived, project-bound, not reusable or exposed to the renderer', async () => {
  const f = fixture()
  try {
    const proof = (f.host() as unknown as { personalProof(): string }).personalProof()
    expect(f.auth.authenticate(proof, 'other')).toBe(false)
    expect(f.auth.authenticate(proof, f.project)).toBe(true)
    expect(f.auth.authenticate(proof, f.project)).toBe(false)
    const fresh = (f.host() as unknown as { personalProof(): string }).personalProof()
    for (const host of [f.host({ personalDesktop: false }), f.host({ socketPath: '/custom/remote' }), f.host({ env: { XERXES_DAEMON_SOCKET: '/override' } })]) {
      const result = await host.call('initialize', { session_key, personalization_proof: fresh })
      expect(result.personalization_supported).not.toBe(true)
      await expect(host.call('personalization.get')).rejects.toThrow('local Desktop')
    }
    f.connections.clear()
    expect((await f.client.init(session_key, { project_dir: f.project, personalization_proof: fresh })).personalization_supported).not.toBe(true)
    expect(JSON.stringify(f.client.frames)).not.toContain(fresh)
  } finally { await f.close() }
})

test('exact active session, no profile events or raw transcript persistence, chat-off before first message and on resume', async () => {
  const f = fixture()
  try {
    const host = f.host()
    const init = await host.call('initialize', { session_key })
    expect(init.personalization_supported).toBe(true)
    const context = { session_key, session_id: init.session_id }
    const get = async () => (await host.call('personalization.get', context)).profile as ProfileSnapshot
    expect((await host.call('personalization.get', { ...context, session_id: 'other' })).ok).toBe(false)
    expect((await host.call('personalization.get', { ...context, session_key: 'other' })).ok).toBe(false)
    const update = async (revision: number, mutation: unknown) => host.call('personalization.update', { ...context, revision, mutation })
    const revision = (await get()).revision
    expect((await update(revision, { action: 'chat', off: true })).ok).toBe(true)
    expect((await update(revision, { action: 'chat', off: false })).code).toBe('stale')
    const note = { scope: 'project', category: 'workflow', text: 'I prefer synthetic autumn colors.' }
    expect((await update((await get()).revision, { action: 'save', note })).ok).toBe(true)
    expect((await get()).notes[0]?.text).toBe(note.text)
    expect((await host.call('turn.submit', { session_key, text: 'hello', personalization_input: true })).ok).toBe(true)
    await f.client.nextEvent('turn_end')
    const capability = f.turns[0]!
    expect(capability.text).toBe('hello')
    expect(f.suppressed).toEqual([false])
    expect((await capability.store.get(capability.context)).chatOff).toBe(true)
    expect(JSON.stringify(f.runtime.sessionStatus(session_key))).not.toContain(note.text)
    expect(JSON.stringify(f.client.frames.filter(frame => frame.method === 'event'))).not.toContain(note.text)
    await host.call('initialize', { session_key, resume_session_id: init.session_id })
    expect((await get()).chatOff).toBe(true)
    expect(capability.eligible()).toBe(false)
  } finally { await f.close() }
})

test('shared, relayed and ACP sessions reject reads and writes; composed prompts get no capability', async () => {
  const f = fixture()
  try {
    const host = f.host(), init = await host.call('initialize', { session_key })
    const session = f.runtime.sessionStatus(session_key)!
    const params = { session_key, session_id: init.session_id }
    const deny = async () => {
      for (const method of ['personalization.get', 'personalization.update', 'personalization.legacy', 'personalization.scan', 'personalization.superagent']) {
        expect((await host.call(method, params)).code).toBe('unavailable')
      }
    }
    expect((await host.call('turn.submit', { session_key, text: 'composed action', display_text: 'Continue', personalization_input: true })).ok).toBe(true)
    await f.client.nextEvent('turn_end')
    expect(f.turns).toEqual([undefined])
    session.metadata.acp_binding = { agent_id: 'external', transport: 'acp' }; await deny(); delete session.metadata.acp_binding
    session.metadata.local_provider_binding = {}; await deny(); delete session.metadata.local_provider_binding
    session.metadata.session_kind = 'subagent'; await deny(); delete session.metadata.session_kind
    const state = collabState(session.metadata)
    state.participants.push('human:remote'); await deny()
    state.participants = []; state.shared = true; await deny()
    state.shared = false
    const invalidHub = await f.client.callRaw('personalization.get', { ...params, hub_auth: {} })
    expect(invalidHub.error?.code).toBe(-32001)
    expect((await f.client.call('personalization.get', params)).ok).toBe(true)
    await f.client.init(session_key, { project_dir: f.project, resume_session_id: init.session_id, personalization_proof: 'forged' })
    await deny()
  } finally { await f.close() }
})

test('temporary default Desktop socket: initialization lease, save, eligible turn, new chat and resume', async () => {
  const f = fixture(), env = { XERXES_HOME: f.home }
  f.connections.clear()
  // Exercise the real socket parser and queue without starting cron, external
  // services, OS process discovery, or the user's local daemon.
  const listener = createServer(socket => (f.server as unknown as { attach(s: Socket): void }).attach(socket))
  const host = new DaemonRpc({ env, projectDir: f.project, personalDesktop: true, launch: () => { throw new Error('No process launch allowed') } })
  try {
    await new Promise<void>((resolve, reject) => {
      listener.once('error', reject)
      listener.listen(daemonAddress(f.project, env).socketPath, () => resolve())
    })
    const settings = new DaemonRpc({ env, projectDir: f.home, personalDesktop: 'settings', launch: () => { throw new Error('No process launch allowed') } })
    try {
      const start = await settings.call('personalization.get', { global: true })
      expect(start.profile).toMatchObject({ revision: 0, notes: [], used: [] })
      const preview = await settings.call('personalization.scan', { global: true })
      expect(preview.sources).toHaveLength(3)
      expect(f.runtime.listSessions()).toHaveLength(0)
      // A large memory import and its full reply cross the real socket in one frame each.
      const entries = Array.from({ length: 1500 }, (_, i) => ({ source: 'paste', note: { text: `I logged voyage ${i}. ${'Calm water. '.repeat(400)}`.trim(), category: 'background', scope: 'global' } }))
      const imported = await settings.call('personalization.update', { global: true, revision: 0, mutation: { action: 'import', entries } })
      expect((imported.profile as ProfileSnapshot).notes).toHaveLength(1500)
      const reread = (await settings.call('personalization.get', { global: true })).profile as ProfileSnapshot
      expect(reread.notes.at(-1)?.text).toBe(entries.at(-1)!.note.text)
    } finally { settings.dispose() }
    const init = await host.call('initialize', { session_key })
    expect(init.personalization_supported).toBe(true)
    expect((host as unknown as { connectionLeaseAttached: boolean }).connectionLeaseAttached).toBe(true)
    const ctx = { session_key, session_id: init.session_id }
    const initial = (await host.call('personalization.get', ctx)).profile as ProfileSnapshot
    const note = { scope: 'project', category: 'workflow', text: 'I prefer small incremental changes.' }
    const saved = await host.call('personalization.update', { ...ctx, revision: initial.revision, mutation: { action: 'save', note } })
    expect((saved.profile as ProfileSnapshot).notes.at(-1)?.text).toBe(note.text)
    const turn = new Promise<void>(resolve => host.onEvent(type => { if (type === 'turn_end') resolve() }))
    expect((await host.call('turn.submit', { session_key, text: 'What is my preference?', personalization_input: true })).ok).toBe(true)
    await turn
    expect(f.turns[0]?.eligible()).toBe(true)
    const second = await host.call('initialize', { session_key: 'desktop-second' })
    expect(second.personalization_supported).toBe(true)
    expect(f.turns[0]?.eligible()).toBe(false)
    expect((await host.call('personalization.get', ctx)).ok).toBe(false)
    const resumed = await host.call('initialize', { session_key, resume_session_id: init.session_id })
    expect(resumed.personalization_supported).toBe(true)
    expect(((await host.call('personalization.get', ctx)).profile as ProfileSnapshot).notes.at(-1)?.text).toBe(note.text)
  } finally {
    host.dispose()
    await new Promise<void>(resolve => listener.close(() => resolve()))
    await f.close()
  }
}, 15_000) // Importing and rereading the ~7 MB profile over real sockets can exceed Bun's 5 s default on CI.

test('ordinary chat still works without a daemon key or personalization service', async () => {
  const f = fixture(true)
  try {
    const host = f.host()
    const init = await host.call('initialize', { session_key })
    expect(init.personalization_supported).toBeUndefined()
    expect((await host.call('personalization.get', { session_key, session_id: init.session_id })).ok).toBe(false)
    expect((await host.call('turn.submit', { session_key, text: 'hello' })).ok).toBe(true)
    await f.client.nextEvent('turn_end')
    expect(f.turns).toEqual([undefined])
  } finally { await f.close() }
})

test('composer marker is necessary but not sufficient and cannot authorize collaboration', async () => {
  for (const [personalDesktop, params] of [
    [true, {}], [false, { personalization_input: true }], [true, { personalization_input: true, if_busy: 'steer' }],
  ] as const) {
    const f = fixture()
    try {
      const host = f.host({ personalDesktop })
      await host.call('initialize', { session_key })
      expect((await host.call('turn.submit', { session_key, text: 'Remember that I prefer concise explanations.', ...params })).ok).toBe(true)
      await f.client.nextEvent('turn_end')
      expect(f.turns).toEqual([undefined])
      expect(f.suppressed).toEqual([personalDesktop])
    } finally { await f.close() }
  }
})

test('owner Settings changes both switches and only global rows without creating or borrowing a chat', async () => {
  const f = fixture()
  try {
    const owner = f.host({ personalDesktop: 'settings' })
    const ctx = { sessionId: 'private', projectRoot: f.project }
    const note = { scope: 'project', category: 'workflow', text: 'I prefer violet diagrams.' }
    const project = await f.auth.store.update(ctx, 0, { action: 'save', note })
    const id = project.notes[0]!.id
    const initial = await owner.call('personalization.get', { global: true })
    expect(initial.profile).toMatchObject({ revision: 1, notes: [], chatOff: false, used: [] })
    const change = (revision: number, mutation: unknown) => owner.call('personalization.update', { global: true, revision, mutation })
    const configured = await change(1, { action: 'configure', enabled: true, learning: true })
    expect(configured.profile).toMatchObject({ enabled: true, learning: true, revision: 2 })
    for (const action of [{ action: 'save', note }, { action: 'chat', off: true }, { action: 'forget', id },
      { action: 'save', note: { ...note, scope: 'global' }, id },
      { action: 'import', entries: [{ note: { ...note, scope: 'global' }, source: 'codex' }, { note, source: 'claude' }] },
    ]) expect((await change(2, action)).ok).toBe(false)
    const saved = (await change(2, { action: 'save', note: { ...note, scope: 'global' } })).profile as ProfileSnapshot
    expect(saved.notes.map(n => n.scope)).toEqual(['global'])
    expect((await change(2, { action: 'forget', id: saved.notes[0]!.id })).code).toBe('stale')
    expect((await change(3, { action: 'save', id: saved.notes[0]!.id, note: { ...note, scope: 'global', text: 'I prefer green diagrams.' } })).ok).toBe(true)
    expect((await change(4, { action: 'forget', id: saved.notes[0]!.id })).profile).toMatchObject({ revision: 5, notes: [] })
    expect((await f.auth.store.get(ctx)).notes).toEqual(project.notes)
    expect(f.runtime.listSessions()).toHaveLength(0)
    expect(f.client.frames.filter(frame => frame.method === 'event')).toEqual([])
  } finally { await f.close() }
})

test('global settings and scans refuse unverified, replayed, relayed, leased and path-bearing calls', async () => {
  const f = fixture()
  try {
    const owner = f.host({ personalDesktop: 'settings' })
    const sign = (method: string) => (owner as unknown as { personalProof(binding: string): string }).personalProof('\0' + method)
    const scan = 'personalization.scan', get = 'personalization.get'
    let scans = 0
    const read = f.auth.store.scan.bind(f.auth.store)
    f.auth.store.scan = async () => { scans++; return read() }
    await owner.call(get, { global: true })
    expect(scans).toBe(0)
    for (const method of [get, scan, 'personalization.update', 'personalization.superagent']) {
      const bad = await f.client.call(method, { global: true, personalization_proof: 'forged' })
      expect(bad.code).toBe('unavailable')
      expect((await f.client.call(method, { global: true })).ok).toBe(false)
      await expect(f.host({ socketPath: '/custom/remote', personalDesktop: 'settings' }).call(method, { global: true })).rejects.toThrow()
      await expect(f.host({ personalDesktop: false }).call(method, { global: true })).rejects.toThrow()
    }
    const request = { global: true, personalization_proof: sign(scan) }
    expect((await f.client.call(get, request)).ok).toBe(false)
    expect((await f.client.callRaw(scan, { ...request, hub_auth: {} })).error?.code).toBe(-32001)
    for (const extra of [{ path: '/tmp/arbitrary' }, { project_dir: f.project }, { session_id: 'any' }, { session_key }]) {
      expect((await owner.call(scan, { global: true, ...extra })).ok).toBe(false)
    }
    expect(scans).toBe(0)
    expect((await f.client.call(scan, request)).ok).toBe(true)
    expect((await f.client.call(scan, request)).ok).toBe(false)
    expect(scans).toBe(1)
    expect(JSON.stringify(f.client.frames)).not.toContain(request.personalization_proof)
    await f.host().call('initialize', { session_key })
    expect((await owner.call(scan, { global: true })).ok).toBe(false)
    expect(scans).toBe(1)
  } finally { await f.close() }
})

test('autonomous computer control can only be flipped with its own single-use Desktop owner proof', async () => {
  const f = fixture()
  try {
    const owner = f.host()
    const sign = (binding: string) => (owner as unknown as { personalProof(binding: string): string }).personalProof(binding)
    const refused = { ok: false, error: 'Turn autonomous computer control on or off from the local Desktop app.' }
    // This runtime has no native screen session, so a verified request stops at the owner switch itself.
    const reached = { ok: false, error: 'Screen control is not available in this runtime.' }
    expect(await f.client.call('superagent.computer_use', { autonomous: true })).toMatchObject(refused)
    expect(await f.client.call('superagent.computer_use', { autonomous: true, proof: 'forged' })).toMatchObject(refused)
    // A screen-control proof cannot flip autonomy, and one request cannot change both switches.
    expect(await f.client.call('superagent.computer_use', { autonomous: true, proof: sign('\0superagent.computer_use') })).toMatchObject(refused)
    expect(await f.client.call('superagent.computer_use', { autonomous: true, enabled: true, proof: sign('\0superagent.computer_use.autonomous') })).toMatchObject(refused)
    const proof = sign('\0superagent.computer_use.autonomous')
    expect(await f.client.call('superagent.computer_use', { autonomous: true, proof })).toMatchObject(reached)
    expect(await f.client.call('superagent.computer_use', { autonomous: true, proof })).toMatchObject(refused)
    // Desktop main mints the proof itself; a renderer-supplied proof is dropped.
    expect(await owner.call('superagent.computer_use', { autonomous: false, proof: 'forged' })).toMatchObject(reached)
    expect(await f.client.call('superagent.computer_use', {})).toMatchObject({ ok: true, computer_use: { enabled: false, available: false, autonomous: false } })
  } finally { await f.close() }
})
