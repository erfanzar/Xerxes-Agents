// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { withTempDir } from './support/tempWorkspace.js'

const overwriteGeneration = async (store: DaemonTranscriptStore, id: string, ask: string, answer: string) => {
  const path = store.pathFor(id), disk = await Bun.file(path).json() as Record<string, unknown>
  await Bun.write(path, JSON.stringify({ ...disk, generation: (disk.generation as number) + 5, messages: [{ role: 'user', content: ask }, { role: 'assistant', content: answer }] }))
}

test('a live session that loses a save conflict is preserved before the daemon reloads the saved copy', async () => {
  await withTempDir(async dir => {
    const sessionDirectory = join(dir, 'sessions')
    const store = new DaemonTranscriptStore({ directory: sessionDirectory, currentProjectDirectory: dir })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, transcriptStore: store })
    try {
      const session = await runtime.openSession('task')
      session.messages.push({ role: 'user', content: 'first ask' }, { role: 'assistant', content: 'first answer' })
      await runtime.flushSessions()
      await overwriteGeneration(store, session.id, 'older ask', 'older answer')
      session.messages.push({ role: 'user', content: 'latest ask' }, { role: 'assistant', content: 'latest answer' })
      await runtime.flushSessions()
      const kept = await readdir(join(sessionDirectory, 'divergent'))
      expect(kept).toHaveLength(1)
      const preserved = await Bun.file(join(sessionDirectory, 'divergent', kept[0]!)).json() as { messages: Array<{ content: string }>; divergent_reason: string }
      expect(preserved.messages.map(m => m.content)).toEqual(['first ask', 'first answer', 'latest ask', 'latest answer'])
      expect(preserved.divergent_reason).toContain('conflicts with persisted history')
      expect((await store.listEntries()).map(e => e.sessionId)).toEqual([session.id])
    } finally { await runtime.shutdown() }
  }, 'xerxes-divergent-')
})

test('a session evicted for a save conflict is reloaded under the slot key its window still uses', async () => {
  await withTempDir(async dir => {
    const store = new DaemonTranscriptStore({ directory: join(dir, 'sessions'), currentProjectDirectory: dir })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, transcriptStore: store })
    try {
      const session = await runtime.openSession('desktop-ab12xyz9')
      session.messages.push({ role: 'user', content: 'first ask' }, { role: 'assistant', content: 'first answer' })
      await runtime.flushSessions()
      await overwriteGeneration(store, session.id, 'saved ask', 'saved answer')
      session.messages.push({ role: 'user', content: 'diverged ask' }, { role: 'assistant', content: 'diverged answer' })
      await runtime.flushSessions()
      const reopened = await runtime.openSession('desktop-ab12xyz9')
      expect(reopened.id).toBe(session.id)
      expect(reopened.messages.map(m => m.content)).toEqual(['saved ask', 'saved answer'])
      reopened.messages.push({ role: 'user', content: 'next ask' }, { role: 'assistant', content: 'next answer' })
      await runtime.flushSessions()
      expect((await store.load(session.id))?.messages.map(m => m.content)).toEqual(['saved ask', 'saved answer', 'next ask', 'next answer'])
    } finally { await runtime.shutdown() }
  }, 'xerxes-divergent-reload-')
})
