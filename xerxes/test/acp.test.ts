// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { version as packageVersion } from '../package.json' with { type: 'json' }
import { AcpEventKind, toAcpEvent } from '../src/acp/events.js'
import { AcpPermissionBoard, routePermission } from '../src/acp/permissions.js'
import { ACP_REGISTRY_METADATA, writeAcpRegistryFile } from '../src/acp/registry.js'
import { AcpServer, ServerCapabilities } from '../src/acp/server.js'
import { AcpSessionConflictError, AcpSessionStore } from '../src/acp/session.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

test('ACP registry manifest preserves IDE discovery metadata', () => withTempDir(async directory => {
  const output = await writeAcpRegistryFile(directory)
  expect(output).toBe(join(directory, 'xerxes', 'agent.json'))
  expect(JSON.parse(await readFile(output, 'utf8'))).toEqual(ACP_REGISTRY_METADATA)
  expect(ACP_REGISTRY_METADATA.distribution).toEqual({ type: 'command', command: 'xerxes-acp', args: [] })
  expect(ACP_REGISTRY_METADATA.version).toBe(packageVersion)
}))

test('ACP event conversion preserves streaming event semantics', () => {
  expect(toAcpEvent({ type: 'text', text: 'hello' }).toWire()).toEqual({ kind: AcpEventKind.TEXT_DELTA, text: 'hello' })
  expect(toAcpEvent({ type: 'thinking', text: 'plan' }).toWire()).toEqual({ kind: AcpEventKind.THINKING_DELTA, text: 'plan' })
  expect(toAcpEvent({
    type: 'tool_start',
    call: { id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } },
  }).toWire()).toEqual({ kind: AcpEventKind.TOOL_CALL_START, name: 'ReadFile', inputs: { path: 'README.md' }, tool_call_id: 'call-1' })
  expect(toAcpEvent({
    type: 'turn_done', model: 'gpt-4o', toolCallsCount: 2,
    usage: { inputTokens: 3, outputTokens: 5, cacheReadTokens: 7, cacheCreationTokens: 11 },
  }).toWire()).toEqual({
    kind: AcpEventKind.TURN_END, input_tokens: 3, output_tokens: 5, tool_calls_count: 2, model: 'gpt-4o', cache_read_tokens: 7, cache_creation_tokens: 11,
  })
  expect(toAcpEvent({ type: 'provider_retry', attempt: 1 }).kind).toBe(AcpEventKind.UNKNOWN)
})

test('ACP session store creates, mutates, and removes isolated sessions', () => {
  const sessions = new AcpSessionStore()
  const session = sessions.create('/workspace', { model: 'gpt-4o', title: 'Investigate tests' })
  expect(sessions.get(session.sessionId)).toBe(session)
  expect(sessions.setModel(session.sessionId, 'claude-sonnet-4-5')).toBe(true)
  expect(session.modelOverride).toBe('claude-sonnet-4-5')
  expect(sessions.cancel(session.sessionId)).toBe(true)
  expect(session.cancelled).toBe(true)
  expect(sessions.drop(session.sessionId)).toBe(true)
  expect(sessions.get(session.sessionId)).toBeUndefined()
})

test('ACP session store rejects duplicate attachExisting instead of dropping state', () => {
  const sessions = new AcpSessionStore()
  const session = sessions.create('/workspace', { model: 'gpt-4o', title: 'Keep me' })
  sessions.cancel(session.sessionId)

  expect(() => sessions.attachExisting({ sessionId: session.sessionId }, '/elsewhere')).toThrow(AcpSessionConflictError)
  const retained = sessions.get(session.sessionId)
  expect(retained).toBe(session)
  expect(retained?.title).toBe('Keep me')
  expect(retained?.modelOverride).toBe('gpt-4o')
  expect(retained?.cancelled).toBe(true)

  const attached = sessions.attachExisting({ sessionId: 'external-session-1' }, '/elsewhere')
  expect(attached.sessionId).toBe('external-session-1')
  expect(sessions.get('external-session-1')).toBe(attached)
})

test('ACP permission board resolves pending decisions and cleans up aborted waits', async () => {
  const board = new AcpPermissionBoard()
  const req = routePermission({ sessionId: 'session-1', toolName: 'WriteFile', description: 'Write a file', inputs: {} })
  const decision = board.submit(req)
  expect(board.snapshotPending()).toEqual([req])
  expect(board.resolve(req.id, true)).toBe(true)
  await expect(decision).resolves.toBe(true)
  expect(board.resolve(req.id, false)).toBe(false)
  expect(board.snapshotPending()).toEqual([])

  const controller = new AbortController()
  const cancelled = routePermission({ sessionId: 'session-1', toolName: 'Bash', description: 'Run a command', inputs: {} })
  const waiting = board.awaitDecision(cancelled, controller.signal)
  controller.abort()
  await expect(waiting).resolves.toBe(false)
  expect(board.get(cancelled.id)).toBeUndefined()
})

test('ACP server exposes capabilities, live sessions, prompts, and approval responses', async () => {
  let received: { readonly sessionId: string; readonly text: string } | undefined
  const closedSessions: string[] = []
  const server = new AcpServer({
    capabilities: new ServerCapabilities({ protocolVersion: '0.9-test', fork: false }),
    promptHandler: async ({ session, text }) => { received = { sessionId: session.sessionId, text }; return { ok: true, echo: text } },
    toolListProvider: () => [{ type: 'function', function: { name: 'echo', description: 'Echo text.', parameters: { type: 'object' } } }],
    modelListProvider: () => [{ id: 'gpt-4o', name: 'GPT-4o' }],
    onSessionClose: sid => closedSessions.push(sid),
  })

  expect(server.initialize()).toEqual({
    server_name: 'xerxes',
    capabilities: { protocol_version: '0.9-test', streaming: true, tools: true, permissions: true, fork: false },
  })
  expect(server.listTools()[0]?.function.name).toBe('echo')
  expect(server.listModels()).toEqual([{ id: 'gpt-4o', name: 'GPT-4o' }])

  const sid = String(server.openSession('/workspace', { model: 'gpt-4o', title: 'Demo' }).session_id)
  await expect(server.prompt(sid, 'hello ACP')).resolves.toEqual({ ok: true, echo: 'hello ACP' })
  expect(received).toEqual({ sessionId: sid, text: 'hello ACP' })
  expect(server.listSessions()).toEqual([{ session_id: sid, cwd: '/workspace', model: 'gpt-4o', title: 'Demo', cancelled: false }])

  const pid = String(server.requestPermission({ sessionId: sid, toolName: 'WriteFile', description: 'Write a file', inputs: {} }).permission_id)
  expect(server.pendingPermissions()[0]).toMatchObject({ id: pid, session_id: sid })
  expect(server.respondPermission(pid, true)).toEqual({ ok: true })
  expect(server.pendingPermissions()).toEqual([])
  expect(server.cancel(sid)).toEqual({ ok: true })
  expect(closedSessions).toEqual([])
  expect(server.closeSession(sid)).toEqual({ ok: true })
  expect(closedSessions).toEqual([sid])
})

test('ACP queued prompts do not run after their session closes', async () => {
  const started = deferred(), release = deferred()
  const calls: string[] = []
  const server = new AcpServer({
    promptHandler: async ({ text }) => { calls.push(text); if (text === 'first') { started.resolve(); await release.promise } return { ok: true } },
  })
  const sid = String(server.openSession('/workspace').session_id)
  const first = server.prompt(sid, 'first')
  await started.promise
  const queued = server.prompt(sid, 'queued')
  expect(server.closeSession(sid)).toEqual({ ok: true })
  release.resolve()
  await first
  await expect(queued).resolves.toEqual({ error: `unknown session: ${sid}` })
  expect(calls).toEqual(['first'])
})

test('ACP close detaches a stale prompt chain before the session id is reattached', async () => {
  const firstStarted = deferred(), releaseFirst = deferred(), reattachedStarted = deferred(), releaseReattached = deferred()
  const calls: string[] = []
  const server = new AcpServer({
    promptHandler: async ({ text }) => {
      calls.push(text)
      if (text === 'first') { firstStarted.resolve(); await releaseFirst.promise }
      else if (text === 'reattached') { reattachedStarted.resolve(); await releaseReattached.promise }
      return { ok: true }
    },
  })
  const sid = String(server.openSession('/workspace').session_id)
  const first = server.prompt(sid, 'first')
  await firstStarted.promise
  const queued = server.prompt(sid, 'stale queued')

  expect(server.closeSession(sid)).toEqual({ ok: true })
  server.sessions.attachExisting({ sessionId: sid }, '/reattached')
  const reattached = server.prompt(sid, 'reattached')
  await reattachedStarted.promise
  expect(calls).toEqual(['first', 'reattached'])

  releaseReattached.resolve()
  await expect(reattached).resolves.toEqual({ ok: true })
  releaseFirst.resolve()
  await expect(first).resolves.toEqual({ ok: true })
  await expect(queued).resolves.toEqual({ error: `unknown session: ${sid}` })
  expect(calls).toEqual(['first', 'reattached'])
})

test('ACP shutdown clears prompt chains for still-attached sessions', async () => {
  const firstStarted = deferred(), releaseFirst = deferred(), afterStarted = deferred()
  const server = new AcpServer({
    promptHandler: async ({ text }) => {
      if (text === 'first') { firstStarted.resolve(); await releaseFirst.promise } else afterStarted.resolve()
      return { ok: true }
    },
  })
  const sid = String(server.openSession('/workspace').session_id)
  const first = server.prompt(sid, 'first')
  await firstStarted.promise
  expect(server.shutdown()).toBe(0)
  const after = server.prompt(sid, 'after shutdown')
  await afterStarted.promise
  await expect(after).resolves.toEqual({ ok: true })
  releaseFirst.resolve()
  await expect(first).resolves.toEqual({ ok: true })
})

test('ACP server serializes prompts per session while keeping sessions concurrent', async () => {
  const order: string[] = []
  const gates = new Map<string, () => void>()
  const server = new AcpServer({
    promptHandler: async ({ session, text }) => {
      order.push(`start:${session.sessionId}:${text}`)
      await new Promise<void>(r => gates.set(`${session.sessionId}:${text}`, r))
      order.push(`end:${session.sessionId}:${text}`)
      return { ok: true }
    },
  })
  const s1 = String(server.openSession('/workspace').session_id)
  const s2 = String(server.openSession('/workspace').session_id)
  const first = server.prompt(s1, 'one'), queued = server.prompt(s1, 'two'), other = server.prompt(s2, 'parallel')
  await Bun.sleep(20)
  expect(order).toEqual([`start:${s1}:one`, `start:${s2}:parallel`])
  gates.get(`${s2}:parallel`)?.()
  await other
  gates.get(`${s1}:one`)?.()
  await first
  await Bun.sleep(20)
  expect(order).toContain(`start:${s1}:two`)
  gates.get(`${s1}:two`)?.()
  await queued
  expect(order).toEqual([`start:${s1}:one`, `start:${s2}:parallel`, `end:${s2}:parallel`, `end:${s1}:one`, `start:${s1}:two`, `end:${s1}:two`])

  const failing = new AcpServer({ promptHandler: ({ text }) => { if (text === 'fail') throw new Error('handler exploded'); return { ok: true } } })
  const fs = String(failing.openSession('/workspace').session_id)
  await expect(failing.prompt(fs, 'fail')).rejects.toThrow('handler exploded')
  await expect(failing.prompt(fs, 'after')).resolves.toEqual({ ok: true })
})
