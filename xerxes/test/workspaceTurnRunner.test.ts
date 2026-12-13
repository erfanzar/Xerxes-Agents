// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { InMemoryDaemonRuntime, type TurnRunner } from '../src/daemon/runtime.js'
import { WorkspaceTurnRunner } from '../src/daemon/workspaceTurnRunner.js'
import { DaemonWorkspaces } from '../src/daemon/workspaceResources.js'
import { parseSkillMarkdown } from '../src/extensions/skills.js'
import { withTempDir } from './support/tempWorkspace.js'

test('parallel workspaces retain separate capabilities, runners and cancellation', async () => {
  await withTempDir(async home => {
    const resources = new DaemonWorkspaces({ home, allowWorkspace: false, report() {} })
    const runtime = new InMemoryDaemonRuntime(undefined, { sessionDirectory: join(home, 'sessions') })
    try {
      const [a, b] = await Promise.all([runtime.openSession('a', 'default', { cwd: join(home, 'a') }), runtime.openSession('b', 'default', { cwd: join(home, 'b') })])
      const [ra, rb] = await Promise.all([resources.get(a.cwd), resources.get(b.cwd)])
      expect(await resources.get(a.cwd)).toBe(ra)
      expect(ra.mcpManager).not.toBe(rb.mcpManager)
      expect(ra.agentPresetRoster).not.toBe(rb.agentPresetRoster)
      for (const [resource, label] of [[ra, 'alpha'], [rb, 'beta']] as const) resource.skillRegistry.register(parseSkillMarkdown(`---\nname: isolated\ndescription: test\n---\n${label}`, join(home, label, 'SKILL.md')))
      let created = 0
      const runner = new WorkspaceTurnRunner(resources, (cwd, resource): TurnRunner => {
        created++
        return { async *run(session, _text, signal) {
          yield { type: 'text_delta', payload: { text: resource.skillRegistry.get('isolated')?.instructions, cwd, session: session.id } }
          await Promise.resolve(); signal.throwIfAborted()
          yield { type: 'text_delta', payload: { text: resource.skillRegistry.get('isolated')?.instructions } }
        } }
      })
      const ca = new AbortController(), cb = new AbortController()
      const aa = runner.run(a, 'run', ca.signal)[Symbol.asyncIterator](), bb = runner.run(b, 'run', cb.signal)[Symbol.asyncIterator]()
      expect((await aa.next()).value?.payload.text).toBe('alpha')
      expect((await bb.next()).value?.payload.text).toBe('beta')
      ca.abort(new Error('stop alpha'))
      await expect(aa.next()).rejects.toThrow('stop alpha')
      expect((await bb.next()).value?.payload.text).toBe('beta')
      await bb.next()
      expect(created).toBe(2)
      for await (const _ of runner.run(b, 'again', cb.signal)) { /* consume */ }
      expect(created).toBe(2)
    } finally { await resources.close(); await runtime.shutdown() }
  })
})

test('workspace initialization failures are observable and retryable', async () => {
  let attempts = 0
  const resources = new DaemonWorkspaces({ home: '/tmp', allowWorkspace: false, report() {}, beforeOpen: async () => { attempts++; throw new Error('ownership unavailable') } })
  await expect(resources.get('/not-owned')).rejects.toThrow('ownership unavailable')
  await expect(resources.get('/not-owned')).rejects.toThrow('ownership unavailable')
  expect(attempts).toBe(2)
  await resources.close()
  await expect(resources.get('/not-owned')).rejects.toThrow('closed')
})

test('a released load finishing late cannot replace a reopened workspace', async () => {
  await withTempDir(async home => {
    const gate = Promise.withResolvers<void>()
    let opens = 0
    const resources = new DaemonWorkspaces({ home, allowWorkspace: false, report() {}, beforeOpen: async () => { if (++opens === 1) await gate.promise } })
    try {
      const oldLoad = resources.get(home), release = resources.release(home), reopened = await resources.get(home)
      expect(resources.peek(home)).toBe(reopened)
      gate.resolve()
      expect(await oldLoad).not.toBe(reopened)
      await release
      expect(resources.peek(home)).toBe(reopened)
      expect(await resources.get(home)).toBe(reopened)
    } finally { gate.resolve(); await resources.close() }
  })
})

test("a running turn's live messages reach the daemon through the workspace wrapper", async () => {
  await withTempDir(async home => {
    const resources = new DaemonWorkspaces({ home, allowWorkspace: false, report() {} })
    const runtime = new InMemoryDaemonRuntime(undefined, { sessionDirectory: join(home, 'sessions') })
    try {
      const session = await runtime.openSession('live', 'default', { cwd: home })
      const paused = Promise.withResolvers<void>(), release = Promise.withResolvers<void>()
      const live = [{ role: 'user', content: 'summary', xerxes_compaction_summary: true }]
      const runner = new WorkspaceTurnRunner(resources, (): TurnRunner => ({ liveMessages: () => live, async *run() { paused.resolve(); await release.promise } }))
      expect(runner.liveMessages(session)).toBeUndefined()
      const turn = (async () => { for await (const _ of runner.run(session, 'go', new AbortController().signal)) { /* consume */ } })()
      await paused.promise
      expect(runner.liveMessages(session)).toBe(live)
      release.resolve(); await turn
    } finally { await resources.close(); await runtime.shutdown() }
  })
})
