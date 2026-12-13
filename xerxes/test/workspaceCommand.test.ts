// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { runWorkspaceCommand } from '../src/runtime/workspaceCommand.js'
import { withTempDir } from './support/tempWorkspace.js'

test('workspace command creates, writes, reads, executes, and destroys a local workspace', async () => {
  await withTempDir(async workingDir => {
    const create = await runWorkspaceCommand({ action: 'create', id: 'ws-test', workingDir })
    expect(create.ok).toBeTrue()
    expect(create.connection?.workingDir).toBe(workingDir)
    expect((await runWorkspaceCommand({ action: 'write', id: 'ws-test', path: 'hello.txt', content: 'hello workspace', workingDir })).ok).toBeTrue()
    const read = await runWorkspaceCommand({ action: 'read', id: 'ws-test', path: 'hello.txt', workingDir })
    expect(read.ok).toBeTrue()
    expect(read.content).toBe('hello workspace')
    const exec = await runWorkspaceCommand({ action: 'exec', id: 'ws-test', command: ['cat', 'hello.txt'], workingDir })
    expect(exec.ok).toBeTrue()
    expect(exec.stdout).toContain('hello workspace')
    expect((await runWorkspaceCommand({ action: 'destroy', id: 'ws-test', workingDir })).ok).toBeTrue()
  }, 'xerxes-workspace-cmd-')
})
