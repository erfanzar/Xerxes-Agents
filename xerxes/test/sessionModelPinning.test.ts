// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { LOCAL_PROVIDER_BINDING } from '../src/daemon/remoteProviderBindings.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { withTempDir } from './support/tempWorkspace.js'

const mkRuntime = (dir: string, extra: Record<string, unknown> = {}) =>
  new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, model: 'claude-code/default', sessionDirectory: join(dir, 'sessions'), ...extra })

const inRuntime = (run: (rt: InMemoryDaemonRuntime, dir: string) => Promise<void>, model = 'claude-code/default') =>
  withTempDir(dir => run(mkRuntime(dir, { model }), dir), 'xerxes-session-model-')

const seedHistory = (session: { messages: Array<Record<string, unknown>> }) =>
  session.messages.push({ role: 'user', content: 'hello' }, { role: 'assistant', content: 'hi — the pinned reply' })

test('two open sessions hold different models at the same time', () => inRuntime(async rt => {
  const first = await rt.openSession('alpha'), second = await rt.openSession('beta')
  await rt.setSessionModel('alpha', 'codex/gpt-5.5')
  expect(rt.sessionStatus('alpha')?.model).toBe('codex/gpt-5.5')
  expect(rt.sessionStatus('beta')?.model).toBe('claude-code/default')
  expect(first.id).not.toBe(second.id)
}))

test('a global reload leaves a session that picked its own model alone', () => inRuntime(async rt => {
  await rt.openSession('pinned'); await rt.openSession('follower')
  await rt.setSessionModel('pinned', 'codex/gpt-5.5')
  rt.reload({ model: 'claude-sonnet-4-6' })
  expect(rt.sessionStatus('pinned')?.model).toBe('codex/gpt-5.5')
  expect(rt.sessionStatus('follower')?.model).toBe('claude-sonnet-4-6')
}))

test('a session that never chose still follows the daemon default', () => inRuntime(async rt => {
  await rt.openSession('drifter')
  rt.reload({ model: 'claude-sonnet-4-6' })
  expect(rt.sessionStatus('drifter')?.model).toBe('claude-sonnet-4-6')
}))

test('local provider sessions do not adopt remote default effort on reload or resume', () => inRuntime(async (rt, dir) => {
  const local = await rt.openSession('local'), follower = await rt.openSession('remote')
  local.metadata[LOCAL_PROVIDER_BINDING] = { version: 1, source: 'fixture' }
  local.messages.push({ role: 'user', content: 'Retain the local selection' }, { role: 'assistant', content: 'Saved local fixture reply' })
  rt.reload({ reasoning_effort: 'high' })
  expect(local.reasoningEffort).toBeUndefined()
  expect(follower.reasoningEffort).toBe('high')
  await rt.flushSessions()
  const restarted = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
  const resumed = await restarted.openSession(local.id, undefined, { resume: true })
  restarted.reload({ reasoning_effort: 'low' })
  expect(resumed.reasoningEffort).toBeUndefined()
  await restarted.setSessionReasoning(resumed.sessionKey, 'off')
  restarted.reload({ reasoning_effort: 'high' })
  expect(resumed.reasoningEffort).toBe('off')
  expect(resumed.reasoningPinned).toBe(true)
  await restarted.shutdown()
}))

test('resuming history continues on the model that wrote it', () => inRuntime(async (rt, dir) => {
  const opened = await rt.openSession('original')
  seedHistory(opened)
  await rt.setSessionModel('original', 'codex/gpt-5.5', 'codex')
  const restarted = mkRuntime(dir, { model: 'claude-sonnet-4-6' })
  const resumed = await restarted.openSession(opened.id, undefined, { resume: true })
  expect(resumed.model).toBe('codex/gpt-5.5')
  expect(resumed.metadata.provider_profile).toBe('codex')
  restarted.reload({ model: 'claude-opus-4-6' })
  expect(restarted.sessionStatus(opened.id)?.model).toBe('codex/gpt-5.5')
}))

test('an explicit model on reopen pins the session', () => inRuntime(async rt => {
  await rt.openSession('reopened')
  await rt.openSession('reopened', undefined, { model: 'codex/gpt-5.4' })
  rt.reload({ model: 'claude-sonnet-4-6' })
  expect(rt.sessionStatus('reopened')?.model).toBe('codex/gpt-5.4')
}))

test('setting an empty model leaves the session untouched', () => inRuntime(async rt => {
  await rt.openSession('blank')
  await rt.setSessionModel('blank', '   ')
  expect(rt.sessionStatus('blank')?.model).toBe('claude-code/default')
}))

test('two open sessions hold different reasoning efforts at the same time', () => inRuntime(async rt => {
  await rt.openSession('alpha'); await rt.openSession('beta')
  await rt.setSessionReasoning('alpha', 'xhigh')
  expect(rt.sessionStatus('alpha')?.reasoningEffort).toBe('xhigh')
  expect(rt.sessionStatus('beta')?.reasoningEffort).toBeUndefined()
}))

test('a global reload leaves a session that picked its own effort alone', () => inRuntime(async rt => {
  await rt.openSession('pinned'); await rt.openSession('follower')
  await rt.setSessionReasoning('pinned', 'max')
  rt.reload({ reasoning_effort: 'low' })
  expect(rt.sessionStatus('pinned')?.reasoningEffort).toBe('max')
  expect(rt.sessionStatus('follower')?.reasoningEffort).toBe('low')
}))

test('resuming history restores an acknowledged effort without a turn or shutdown flush', () => inRuntime(async (rt, dir) => {
  const opened = await rt.openSession('original')
  seedHistory(opened)
  await rt.setSessionModel('original', 'codex/gpt-5.5')
  await rt.setSessionReasoning('original', 'xhigh')
  const restarted = mkRuntime(dir, { model: 'claude-sonnet-4-6' })
  expect((await restarted.openSession(opened.id, undefined, { resume: true })).reasoningEffort).toBe('xhigh')
  restarted.reload({ reasoning_effort: 'low' })
  expect(restarted.sessionStatus(opened.id)?.reasoningEffort).toBe('xhigh')
}))

test('setting an empty effort leaves the session untouched', () => inRuntime(async rt => {
  await rt.openSession('blank')
  await rt.setSessionReasoning('blank', 'high')
  await rt.setSessionReasoning('blank', '  ')
  expect(rt.sessionStatus('blank')?.reasoningEffort).toBe('high')
}))

test('two open sessions hold different permission modes at the same time', () => inRuntime(async rt => {
  await rt.openSession('careful'); await rt.openSession('throwaway')
  await rt.setSessionPermissionMode('careful', 'manual')
  expect(rt.sessionStatus('careful')?.permissionMode).toBe('manual')
  expect(rt.sessionStatus('throwaway')?.permissionMode).toBeUndefined()
}))

test('a global reload leaves a session that set its own permission mode alone', () => inRuntime(async rt => {
  await rt.openSession('pinned'); await rt.openSession('follower')
  await rt.setSessionPermissionMode('pinned', 'manual')
  rt.reload({ permission_mode: 'accept-all' })
  expect(rt.sessionStatus('pinned')?.permissionMode).toBe('manual')
  expect(rt.sessionStatus('follower')?.permissionMode).toBe('accept-all')
}))

test('resuming restores a stricter stored permission mode', () => inRuntime(async (rt, dir) => {
  const opened = await rt.openSession('locked')
  seedHistory(opened)
  await rt.setSessionPermissionMode('locked', 'manual')
  await rt.flushSessions()
  const restarted = mkRuntime(dir, { permissionMode: 'accept-all' })
  expect((await restarted.openSession(opened.id, undefined, { resume: true })).permissionMode).toBe('manual')
}))

test('resuming never loosens permissions from a stored value', () => inRuntime(async (rt, dir) => {
  const opened = await rt.openSession('wideopen')
  seedHistory(opened)
  await rt.setSessionPermissionMode('wideopen', 'accept-all')
  await rt.flushSessions()
  const restarted = mkRuntime(dir, { permissionMode: 'manual' })
  const resumed = await restarted.openSession(opened.id, undefined, { resume: true })
  expect(resumed.permissionMode).toBeUndefined()
  expect(resumed.id).toBe(opened.id)
  expect(resumed.messages).toEqual(opened.messages)
}))
