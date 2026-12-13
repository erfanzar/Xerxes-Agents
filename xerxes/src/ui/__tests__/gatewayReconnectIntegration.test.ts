// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import type { Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, it, vi } from 'vitest'

import type { ConnectionLeases } from '../../daemon/connectionLease.js'
import { DaemonInteractionBoard } from '../../daemon/interactions.js'
import { InMemoryDaemonRuntime, type TurnRunner } from '../../daemon/runtime.js'
import { DaemonServer } from '../../daemon/server.js'
import { GatewayClient } from '../gatewayClient.js'
import type { AnyEvent, SessionCreateResponse, SessionResumeResponse } from '../gatewayTypes.js'

const gate = () => Promise.withResolvers<void>()
async function withHost(runner: TurnRunner, fn: (h: { client: GatewayClient; runtime: InMemoryDaemonRuntime; session: SessionCreateResponse; server: DaemonServer }) => Promise<void>, interactions?: DaemonInteractionBoard) {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-replay-'))), socketPath = join(dir, 'rpc.sock')
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'fixture', currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions'), interactions })
  const server = new DaemonServer({ runtime, socketPath, projectDirectory: dir, interactions })
  const client = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir })
  await server.start(); await client.start()
  const session = await client.request<SessionCreateResponse>('session.create')
  try { await fn({ client, runtime, session, server }) } finally { client.close(); await server.stop(); await rm(dir, { force: true, recursive: true }) }
}
async function drop(client: GatewayClient) {
  ;(client as unknown as { socket: Socket }).socket.destroy()
  await vi.waitFor(() => expect(client.connected).toBe(false))
  await Bun.sleep(20)
}
const resumeView = (client: GatewayClient, sid: string) => client.request<SessionResumeResponse>('session.resume', { session_id: sid, preserve_view: true })

it('keeps the real daemon turn alive and delivers missed deltas once, before new live output', async () => {
  const continueOffline = gate(), offlineWritten = gate(), finish = gate(), finalWritten = gate()
  try {
    await withHost({
      async *run(_s, _t, signal) {
        yield { type: 'text_part', payload: { text: 'before ' } }; await continueOffline.promise; expect(signal.aborted).toBe(false)
        yield { type: 'text_part', payload: { text: 'offline ' } }; offlineWritten.resolve(); await finish.promise
        yield { type: 'text_part', payload: { text: 'after' } }; finalWritten.resolve()
      }
    }, async ({ client, session }) => {
      const deltas: string[] = [], transcripts: AnyEvent[] = []
      client.on('message.delta', e => deltas.push(e.payload.text)); client.on('transcript.append', e => transcripts.push(e))
      expect(client.hasConnectionLease).toBe(true); await client.request('turn.submit', { text: 'stream' })
      await vi.waitFor(() => expect(deltas).toEqual(['before ']))
      await drop(client); continueOffline.resolve(); await offlineWritten.promise; await client.start()
      expect(await resumeView(client, session.session_id)).toMatchObject({ reconnected: true, running: true }); expect(deltas).toEqual(['before '])
      finish.resolve(); await finalWritten.promise; await client.request('runtime.status'); expect(deltas).toEqual(['before '])
      client.finishSessionRecovery('wrong-session'); expect(deltas).toEqual(['before '])
      client.finishSessionRecovery(session.session_id); client.finishSessionRecovery(session.session_id)
      expect(deltas).toEqual(['before ', 'offline ', 'after']); expect(transcripts).toEqual([])
    })
  } finally { continueOffline.resolve(); finish.resolve() }
})

it('restores only the current question after reclaim and keeps response ownership', () => {
  const board = new DaemonInteractionBoard()
  return withHost({
    async *run(s, _t, signal) { yield { type: 'text_part', payload: { text: await board.ask(s.id, { question: 'Continue?', options: ['yes', 'no'] }, signal) } } }
  }, async ({ client, session }) => {
    const questions: AnyEvent[] = [], answers: string[] = []
    client.on('event', e => { if (e.type === 'clarify.request') questions.push(e) }); client.on('message.delta', e => answers.push(e.payload.text))
    await client.request('turn.submit', { text: 'question' }); await vi.waitFor(() => expect(questions).toHaveLength(1))
    await drop(client); await client.start(); expect((await resumeView(client, session.session_id)).reconnected).toBe(true)
    client.finishSessionRecovery(session.session_id); client.finishSessionRecovery(session.session_id)
    expect(questions).toHaveLength(2); expect(questions[1]).toEqual(questions[0])
    expect(await client.request('question_response', { request_id: board.pendingQuestionIds()[0]!, answers: { answer: 'yes' } })).toMatchObject({ ok: true })
    await vi.waitFor(() => expect(answers).toEqual(['yes']))
  }, board)
})

it('restores an authoritative snapshot when another drop discards an undelivered journal', async () => {
  const offline = gate(), written = gate(), finish = gate()
  try {
    await withHost({
      async *run() { yield { type: 'text_part', payload: { text: 'before ' } }; await offline.promise; yield { type: 'text_part', payload: { text: 'offline' } }; written.resolve(); await finish.promise }
    }, async ({ client, session }) => {
      const deltas: string[] = []; client.on('message.delta', e => deltas.push(e.payload.text))
      await client.request('turn.submit', { text: 'stream' }); await vi.waitFor(() => expect(deltas).toEqual(['before ']))
      await drop(client); offline.resolve(); await written.promise; await client.start()
      expect((await resumeView(client, session.session_id)).reconnected).toBe(true)
      await drop(client); await client.start()
      const second = await resumeView(client, session.session_id)
      expect(second).toMatchObject({ reconnected: false, running: true })
      expect(JSON.stringify(second.inflight)).toContain('before offline'); expect(deltas).toEqual(['before '])
    })
  } finally { offline.resolve(); finish.resolve() }
})

it('reattaches to running session-owned work after lease expiry and still supports explicit stop', () => {
  let calls = 0, cancelled = false
  return withHost({
    async *run(_s, _t, signal) { calls++; yield { type: 'text_part', payload: { text: 'retained before expiry' } }; await new Promise<void>(r => signal.addEventListener('abort', () => { cancelled = true; r() }, { once: true })) }
  }, async ({ client, session, server }) => {
    await client.request('turn.submit', { text: 'wait' }); await vi.waitFor(() => expect(calls).toBe(1)); await drop(client)
    ;(server as unknown as { connectionLeases: ConnectionLeases }).connectionLeases.close(); expect(cancelled).toBe(false)
    await client.start(); const restored = await resumeView(client, session.session_id)
    expect(restored).toMatchObject({ reconnected: false, running: true }); expect(JSON.stringify(restored.inflight)).toContain('retained before expiry')
    expect(calls).toBe(1); expect(client.hasConnectionLease).toBe(true)
    await client.request('turn.cancel'); await vi.waitFor(() => expect(cancelled).toBe(true))
  })
})

it('failed explicit resume preserves the real daemon and client selection for the next turn', () => {
  const owners: string[] = []
  return withHost({ async *run(s) { owners.push(s.id); yield { type: 'text_part', payload: { text: 'same conversation' } } } }, async ({ client, runtime, session }) => {
    const before = runtime.listSessions().map(s => s.id)
    await expect(client.request('session.resume', { session_id: 'missing123' })).rejects.toThrow('saved conversation is missing')
    expect(runtime.listSessions().map(s => s.id)).toEqual(before)
    await client.request('turn.submit', { text: 'keep working here' }); await vi.waitFor(() => expect(owners).toEqual([session.session_id]))
    expect(runtime.sessionStatus('missing123')).toBeUndefined()
  })
})
