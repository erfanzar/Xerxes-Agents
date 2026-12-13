// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { DaemonInteractionBoard } from '../../daemon/interactions.js'
import { InMemoryDaemonRuntime, type TurnRunner } from '../../daemon/runtime.js'
import { DaemonServer } from '../../daemon/server.js'
import { queueSessionNotification } from '../../daemon/sessionNotifications.js'
import { GatewayClient } from '../gatewayClient.js'
import type { AnyEvent, SessionActivateResponse, SessionCreateResponse } from '../gatewayTypes.js'

const gate = () => { let release!: () => void; return { promise: new Promise<void>(r => { release = r }), release } }

interface HostFixture { client: GatewayClient; first: SessionCreateResponse; runtime: InMemoryDaemonRuntime; server: DaemonServer }

async function withHost(runner: TurnRunner, fn: (f: HostFixture) => Promise<void>, opts: { interactions?: DaemonInteractionBoard; release?: (() => void)[] } = {}) {
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-switch-')))
  const socketPath = join(dir, 'rpc.sock')
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'fixture', currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions'), ...(opts.interactions ? { interactions: opts.interactions } : {}) })
  const server = new DaemonServer({ runtime, socketPath, projectDirectory: dir, ...(opts.interactions ? { interactions: opts.interactions } : {}) })
  const client = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir })
  await server.start(); await client.start()
  try {
    const first = await client.request<SessionCreateResponse>('session.create')
    await fn({ client, first, runtime, server })
  } finally {
    for (const r of opts.release ?? []) r()
    client.close(); await server.stop(); await rm(dir, { force: true, recursive: true })
  }
}

it('re-offers a question the background tab raised while the user watched another tab', async () => {
  const board = new DaemonInteractionBoard(), ask = gate()
  await withHost({ async *run(session, _text, signal) {
    await ask.promise
    const answer = await board.ask(session.id, { question: 'Continue?', options: ['yes', 'no'] }, signal)
    yield { type: 'text_part', payload: { text: answer } }
  } }, async ({ client, first }) => {
    const questions: AnyEvent[] = [], answers: string[] = []
    client.on('event', e => { if (e.type === 'clarify.request') questions.push(e) })
    client.on('message.delta', e => answers.push(e.payload.text))
    await client.request('turn.submit', { text: 'question' })
    await client.request<SessionCreateResponse>('session.create')
    ask.release()
    await vi.waitFor(() => expect(board.pendingQuestionIds()).toHaveLength(1))
    await client.request('runtime.status'); expect(questions).toEqual([])
    const back = await client.request<SessionActivateResponse>('session.activate', { session_id: first.session_id })
    expect(back.recovery_pending).toBe(true)
    client.finishSessionRecovery(back.session_id); expect(questions).toHaveLength(1)
    expect(await client.request('question_response', { request_id: board.pendingQuestionIds()[0]!, answers: { answer: 'yes' } })).toMatchObject({ ok: true })
    await vi.waitFor(() => expect(answers).toEqual(['yes']))
  }, { interactions: board, release: [ask.release] })
})

it('holds the activated session\'s stream until the view has been reset onto it', async () => {
  const more = gate(), written = gate()
  await withHost({ async *run() {
    yield { type: 'text_part', payload: { text: 'one ' } }; await more.promise
    yield { type: 'text_part', payload: { text: 'two' } }; written.release()
  } }, async ({ client, first }) => {
    const deltas: string[] = []
    client.on('message.delta', e => deltas.push(e.payload.text))
    await client.request('turn.submit', { text: 'stream' })
    await vi.waitFor(() => expect(deltas).toEqual(['one ']))
    await client.request<SessionCreateResponse>('session.create')
    const back = await client.request<SessionActivateResponse>('session.activate', { session_id: first.session_id })
    expect(back.inflight?.assistant).toBe('one ')
    more.release(); await written.promise; await client.request('runtime.status'); expect(deltas).toEqual(['one '])
    client.finishSessionRecovery(back.session_id); expect(deltas).toEqual(['one ', 'two'])
  }, { release: [more.release] })
})

it('does not replay output that session.open already folded into its snapshot', async () => {
  const more = gate(), written = gate(), last = gate()
  await withHost({ async *run() {
    yield { type: 'text_part', payload: { text: 'one ' } }; await more.promise
    yield { type: 'text_part', payload: { text: 'two' } }; written.release()
    await last.promise; yield { type: 'text_part', payload: { text: ' three' } }
  } }, async ({ client, first, server }) => {
    const deltas: string[] = []
    client.on('message.delta', e => deltas.push(e.payload.text))
    await client.request('turn.submit', { text: 'stream' })
    await vi.waitFor(() => expect(deltas).toEqual(['one ']))
    await client.request<SessionCreateResponse>('session.create')
    const internals = server as unknown as { rearmGoalAfterRestart: (...args: unknown[]) => Promise<void> }
    const rearm = internals.rearmGoalAfterRestart.bind(server)
    internals.rearmGoalAfterRestart = async (...args: unknown[]) => { more.release(); await written.promise; return rearm(...args) }
    const back = await client.request<SessionActivateResponse>('session.activate', { session_id: first.session_id })
    expect(back.inflight?.assistant).toBe('one two')
    client.finishSessionRecovery(back.session_id); expect(deltas).toEqual(['one '])
    last.release()
    await vi.waitFor(() => expect(deltas).toEqual(['one ', ' three']))
  }, { release: [more.release, last.release] })
})

it('delivers notices drained by session.open after the switch commits, not before', async () => {
  await withHost({ async *run() { yield { type: 'text_part', payload: { text: 'ok' } } } }, async ({ client, first, runtime }) => {
    const notices: string[] = []
    client.on('event', e => { if (e.type === 'notification.show') notices.push(String((e.payload as { text?: unknown }).text ?? '')) })
    await client.request<SessionCreateResponse>('session.create')
    queueSessionNotification(runtime.listSessions().find(s => s.id === first.session_id)!.metadata, { at: Date.now(), level: 'error', message: 'Background task bg-1 failed: boom' })
    const back = await client.request<SessionActivateResponse>('session.activate', { session_id: first.session_id })
    expect(notices).toEqual([])
    client.finishSessionRecovery(back.session_id)
    expect(notices.join('\n')).toContain('Background task bg-1 failed: boom')
  })
})
