// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, realpath } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { getActiveSession, runWithActiveSession } from '../src/runtime/sessionContext.js'
import { registerCoreTools } from '../src/tools/index.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const call = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })

test('shared core tools route concurrent file reads and commands to each active session workspace', () =>
  withTempDir(async root => {
    const a = join(root, 'a'), b = join(root, 'b')
    await Promise.all([mkdir(a), mkdir(b)])
    await Promise.all([Bun.write(join(a, 'marker.txt'), 'project A'), Bun.write(join(b, 'marker.txt'), 'project B')])
    const reg = new ToolRegistry()
    registerCoreTools(reg, { workspaceRoot: a, activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd })
    const results = await Promise.all([a, b].map((cwd, i) => runWithActiveSession({ cwd }, async () => {
      const ctx = { sessionId: String(i), metadata: {} }
      const content = await reg.execute(call('ReadFile', { file_path: 'marker.txt' }), ctx)
      const cmd = JSON.parse(await reg.execute(call('exec_command', { cmd: process.execPath, args: ['-e', 'console.log(process.cwd())'] }), ctx))
      await expect(reg.execute(call('ReadFile', { file_path: join(i ? a : b, 'marker.txt') }), ctx)).rejects.toThrow('workspace root')
      return { content, cwd: cmd.stdout.trim() }
    })))
    expect(results[0]?.content).toContain('project A')
    expect(results[1]?.content).toContain('project B')
    expect(results.map(r => r.cwd)).toEqual([await realpath(a), await realpath(b)])
    expect(getActiveSession()).toBeUndefined()
  }, 'xerxes-tools-project-'))
