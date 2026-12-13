// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { runMemoryCommand } from '../src/runtime/memoryCommand.js'
import { withTempDir } from './support/tempWorkspace.js'

test('memory command records, reviews, classifies, and lists governed records', async () => {
  await withTempDir(async directory => {
    expect((await runMemoryCommand({ action: 'record', id: 'fact-1', content: 'Xerxes uses Bun.', source: 'cli', agentId: 'agent-a', sensitivity: 'internal', directory })).ok).toBeTrue()
    expect((await runMemoryCommand({ action: 'review', id: 'fact-1', content: 'approved', directory })).ok).toBeTrue()
    expect((await runMemoryCommand({ action: 'classify', id: 'fact-1', sensitivity: 'confidential', directory })).ok).toBeTrue()
    const list = await runMemoryCommand({ action: 'list', directory })
    expect(list.ok).toBeTrue()
    for (const text of ['fact-1', 'approved', 'confidential']) expect(list.message).toContain(text)
  }, 'xerxes-memory-cmd-')
})
