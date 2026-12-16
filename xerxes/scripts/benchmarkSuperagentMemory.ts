// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { SupervisorOperatorMemory } from '../src/hub/supervisor/abilities/operatorMemory.js'
import { OwnerRecall } from '../src/hub/supervisor/abilities/ownerRecall.js'
import { SupervisorThreads, type UserPrincipal } from '../src/hub/supervisor/threads.js'

// Offline. Measure just the memory path with a file-backed WAL, including
// incremental indexing, a durable upsert, global reads and history filtering.
const home = await mkdtemp(join(tmpdir(), 'xerxes-memory-bench-'))
process.env.XERXES_HOME = home
const user: UserPrincipal = { kind: 'user', id: 'owner', deviceId: 'offline', displayName: 'Owner', hubOwner: true }
const author = { id: user.id, name: user.displayName }
const ms = (start: number) => +(performance.now() - start).toFixed(3)

async function benchmark(size: number) {
  const db = new Database(join(home, size + '.sqlite'))
  db.exec('PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL')
  const threads = new SupervisorThreads({ db, identity: { grantsFor: () => [] } })
  const thread = threads.privateFor(user)
  const notes = new SupervisorOperatorMemory(db)
  const recall = new OwnerRecall(db, notes, () => true, error => { throw error }, true)
  try {
    db.transaction(() => {
      for (let i = 0; i < size; i++) threads.append({ threadId: thread.id, role: 'user', author,
        source: i % 2 ? 'text' : 'voice',
        text: (i % 173 === 0 ? 'Kyoto itinerary and train rides' : 'Check the release plan and next steps') + ' for meeting number ' + i })
    })()
    const start = performance.now()
    while (recall.history.catchUp(user.id, thread.id)) { /* exclude timer gaps */ }
    const indexMs = ms(start)
    const measurements: number[] = []
    let bytes = 0, sharedReads = 0
    for (let i = 0; i < 120; i++) {
      const current = threads.append({ threadId: thread.id, role: 'user', author,
        text: 'I enjoy cycling. What was the Kyoto itinerary and release plan?' }).message
      const window = threads.messagesFor(thread.id, user.id, 40)
      const t = performance.now()
      recall.capture(threads, thread, user, current)
      const result = await recall.prepare(thread, user, window, current)
      window.flatMap(result.recent)
      const elapsed = ms(t)
      if (!result.context.includes('train rides') || !result.context.includes('operator_memory')) throw new Error('Missing recall at ' + i)
      if (i >= 20) {
        measurements.push(elapsed)
        if (result.context.includes('global_agent_memory')) sharedReads++
        bytes = Math.max(bytes, Buffer.byteLength(result.context))
      }
    }
    measurements.sort((a, b) => a - b)
    console.log(JSON.stringify({ size, indexMs, samples: measurements.length, sharedReads, medianMs: measurements[49],
      p95Ms: measurements[94], bytes, extraBytesOverOperator: bytes - Buffer.byteLength(notes.context(user.id)) }))
  } finally { recall.history.close(); threads.close(); db.close() }
}

try {
  await Bun.write(join(home, 'memory/USER.md'), 'Enjoys cycling and visiting Kyoto.')
  await Bun.write(join(home, 'memory/KNOWLEDGE.md'), 'Verify the release plan.')
  for (const size of [1000, 50000]) await benchmark(size)
} finally { await rm(home, { recursive: true, force: true }) }
