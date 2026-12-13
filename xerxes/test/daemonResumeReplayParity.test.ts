// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { InMemoryDaemonClient, eventFrame } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const notifFrame = (type: string) => (f: { readonly method?: string; readonly params?: { readonly type?: string; readonly payload?: Record<string, unknown> } }) =>
  f.method === 'event' && f.params?.type === 'notification' && f.params.payload?.type === type

test('explicit daemon resume replays visible turns but filters internal prompts and tool output', () =>
  withTempDir(async directory => {
    const sessionDirectory = join(directory, 'sessions'), sessionId = 'b1c2d3e4'
    const store = new DaemonTranscriptStore({ currentProjectDirectory: directory, directory: sessionDirectory, workspaceRoot: join(directory, 'agents') })
    await store.save({
      agentId: 'default', cwd: directory, extra: {}, format: 'bun-v2', interactionMode: 'code', key: sessionId,
      messages: [
        { role: 'user', content: 'visible question' },
        { role: 'assistant', content: [{ text: 'visible answer' }, { content: 'with a second line' }], thinking: 'persisted reasoning trace', tool_calls: [{ id: 'tool-1', name: 'ReadFile', input: { path: 'README.md' } }] },
        { role: 'tool', tool_call_id: 'tool-1', content: 'large tool payload must not reach scrollback' },
        { role: 'user', content: "[Skill 'autoresearch' activated]\n\nprivate instructions" },
        { role: 'user', content: '[sub-agent events]\n[Agent scan] -> ReadFile' },
        { role: 'user', content: 'Please compact this conversation: internal compaction prompt' },
        { role: 'user', content: 'visible follow up' }, { role: 'assistant', content: 'visible final answer' },
      ],
      metadata: {}, pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId, thinkingContent: ['persisted reasoning trace'],
      toolExecutions: [{ tool_call_id: 'tool-1', name: 'ReadFile', permitted: true, duration_ms: 120, inputs: { path: 'README.md' } }],
      totalInputTokens: 0, totalOutputTokens: 0, turnCount: 2, updatedAt: '2026-07-13T00:00:00.000Z', workspace: join(directory, 'agents', 'default'),
    })
    const server = new DaemonServer({ socketPath: join(directory, 'daemon.sock'), runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: directory, model: 'gpt-4o', sessionDirectory, workspaceRoot: join(directory, 'agents') }) })
    const client = new InMemoryDaemonClient(server)
    try {
      expect(await client.call('initialize', { project_dir: directory, resume_session_id: sessionId })).toMatchObject({ ok: true, session: { id: sessionId, key: sessionId, messages: 8 } })
      await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update')); const resumed = await client.next(notifFrame('resumed'))
      const history = client.eventsOf('notification').filter(p => p.category === 'history').map(p => ({ body: p.body, payload: p.payload, type: p.type }))
      expect(history).toEqual([
        { type: 'replay_user', body: '✨ visible question', payload: {} },
        { type: 'replay_assistant', body: 'visible answer\nwith a second line', payload: { thinking: 'persisted reasoning trace' } },
        { type: 'replay_tool', body: '✓ ReadFile', payload: { name: 'ReadFile', ok: true, context: '{"path":"README.md"}', duration_ms: 120 } },
        { type: 'replay_user', body: '✨ visible follow up', payload: {} }, { type: 'replay_assistant', body: 'visible final answer', payload: {} },
        { type: 'resumed', body: `── resumed session ${sessionId} (4 messages) ──`, payload: {} },
      ])
      expect(resumed.params?.payload?.body).toContain('(4 messages)'); const wire = JSON.stringify(history); expect(wire).not.toContain('private instructions'); expect(wire).not.toContain('sub-agent events')
      expect(wire).not.toContain('internal compaction prompt'); expect(wire).not.toContain('large tool payload')
    } finally { client.close(); await server.stop() }
  }, 'xerxes-daemon-replay-parity-'))

test('resumed sessions strip <turn-context> from replay, transcript, history, and preview while keeping the LLM transcript intact', () =>
  withTempDir(async directory => {
    const sessionDirectory = join(directory, 'sessions'), sessionId = 'ab123456'
    const injectedPrompt = [
      '<turn-context>', 'Xerxes attached this to the message below; the user did not type it.', '',
      'Current goal: "audit every harness path" — phase active, round 0 of unlimited, armed.', '', '## Approved lessons for this workspace',
      '- lesson-1 · cue "example"', '</turn-context>', '', 'follow as the goal says',
    ].join('\n')
    const multipartPrompt = [
      { type: 'text', text: '<turn-context>\nCurrent goal: active\n</turn-context>\n\ncheck this screenshot' },
      { type: 'image_url', image_url: { url: 'https://example.invalid/shot.png' } },
    ]
    const store = new DaemonTranscriptStore({ currentProjectDirectory: directory, directory: sessionDirectory, workspaceRoot: join(directory, 'agents') })
    await store.save({
      agentId: 'default', cwd: directory, extra: {}, format: 'bun-v2', interactionMode: 'code', key: sessionId,
      messages: [
        { role: 'user', content: injectedPrompt }, { role: 'assistant', content: 'Checking the repo, including literal <turn-context> handling.' },
        { role: 'user', content: '<turn-context>\nCurrent goal: active\n</turn-context>\n\nGoal round 1/unlimited — keep going', origin: 'goal' },
        { role: 'user', content: multipartPrompt }, { role: 'user', content: 'why does <turn-context> leak?' }, { role: 'assistant', content: 'Fixed.' },
      ],
      metadata: {}, pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId, thinkingContent: [], toolExecutions: [],
      totalInputTokens: 0, totalOutputTokens: 0, turnCount: 3, updatedAt: '2026-07-13T00:00:00.000Z', workspace: join(directory, 'agents', 'default'),
    })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: directory, model: 'gpt-4o', sessionDirectory, workspaceRoot: join(directory, 'agents') })
    const server = new DaemonServer({ socketPath: join(directory, 'daemon.sock'), runtime }), client = new InMemoryDaemonClient(server)
    try {
      const init = await client.call('initialize', { project_dir: directory, resume_session_id: sessionId }) as { session: { preview: string; transcript: Array<{ role: string; content: unknown }> } }
      await client.next(notifFrame('resumed')); expect(init.session.preview).toBe('follow as the goal says')
      expect(init.session.transcript[0]?.content).toBe('follow as the goal says')
      expect(init.session.transcript[1]?.content).toBe('Checking the repo, including literal <turn-context> handling.')
      expect(init.session.transcript[3]?.content).toEqual([{ type: 'text', text: 'check this screenshot' }, { type: 'image_url', image_url: { url: 'https://example.invalid/shot.png' } }])
      expect(init.session.transcript[4]?.content).toBe('why does <turn-context> leak?')
      expect(client.eventsOf('notification').filter(p => p.category === 'history' && p.type === 'replay_user').map(p => p.body)).toEqual([
        '✨ follow as the goal says', '✨ check this screenshot', '✨ why does <turn-context> leak?',
      ])
      const historyResult = await client.call('session.history', { history_limit: 20 }) as { history: { actions: Array<{ messages: Array<{ role: string; content: unknown }> }> } }
      const historyUsers = historyResult.history.actions.flatMap(a => a.messages).filter(m => m.role === 'user').map(m => m.content)
      expect(historyUsers[0]).toBe('follow as the goal says')
      expect(historyUsers[2]).toEqual([{ type: 'text', text: 'check this screenshot' }, { type: 'image_url', image_url: { url: 'https://example.invalid/shot.png' } }])
      expect(historyUsers[3]).toBe('why does <turn-context> leak?'); expect(runtime.sessionStatus(sessionId)?.messages[0]?.content).toBe(injectedPrompt)
    } finally { client.close(); await server.stop() }
  }, 'xerxes-turn-context-strip-'))
