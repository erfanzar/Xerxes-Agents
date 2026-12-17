// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { SpawnedAgentManager } from '../src/operators/subagents.js'
import { registerClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { argvRewriteHint, executeCommand, registerProcessTools } from '../src/tools/processTools.js'

/** Description + guidance chars for these three before the dedup slice (measured 2026-12-17). */
const BASELINE_CHARS = 4_251
const NAMES = ['exec_command', 'AgentTool', 'SpawnAgents'] as const

function registry(availableAgents?: readonly { name: string; description: string }[]): ToolRegistry {
  const reg = new ToolRegistry()
  registerProcessTools(reg, { resolveInWorkspace: (v: string) => v } as never)
  registerClaudeAgentTools(reg, { manager: new SpawnedAgentManager({ runner: async () => ({ content: 'ok' }) }), ...(availableAgents ? { availableAgents } : {}) })
  return reg
}
const text = (reg: ToolRegistry, name: string): string =>
  `${reg.definitions().find(d => d.function.name === name)?.function.description ?? ''}\n${reg.guidanceForTools([name])[0]?.text ?? ''}`
const count = (hay: string, needle: string): number => hay.split(needle).length - 1

describe('core tool text', () => {
  test('description + guidance is at least 25% smaller than the baseline and each description stays over 240 chars', () => {
    const reg = registry()
    const total = NAMES.reduce((n, name) => n + text(reg, name).length - 1, 0)
    expect(total).toBeLessThanOrEqual(Math.floor(BASELINE_CHARS * 0.75))
    for (const name of NAMES) expect(reg.definitions().find(d => d.function.name === name)!.function.description.length).toBeGreaterThan(240)
  })

  test('each key clause appears exactly once across description + guidance', () => {
    const reg = registry()
    const clauses: Record<(typeof NAMES)[number], readonly string[]> = {
      exec_command: ['no shell', 'exitCode is a normal successful call', 'never a single shell string', 'runs alone', 'backgrounded:true', 'never `&` or nohup', 'Pass a script as `stdin`', 'command sandbox', 'unsandboxed:true', 'pty_open/pty_write', 'default 30000', 'default 20000'],
      AgentTool: ['SpawnAgents', 'AwaitAgents', 'resume=<id>'],
      SpawnAgents: ['isolation=worktree', 'AwaitAgents', 'share no context'],
    }
    for (const name of NAMES) {
      const t = text(reg, name)
      for (const clause of clauses[name]) expect(`${name}: ${clause} x${count(t, clause)}`).toBe(`${name}: ${clause} x1`)
    }
  })

  test('a shell-string cmd is rejected with a concrete argv rewrite and never runs', async () => {
    const reject = (cmd: string) => executeCommand({ cmd }, { resolve: async () => { throw new Error('must not resolve') } } as never)
    await expect(reject('bun -e "console.log(1)"')).rejects.toThrow('must contain one executable only; pass arguments separately and do not use shell syntax')
    await expect(reject('bun -e "console.log(1)"')).rejects.toThrow('Use {"cmd":"bun","args":["-e","console.log(1)"]}')
    await expect(reject('rm check.ts')).rejects.toThrow('Use {"cmd":"rm","args":["check.ts"]}')
    const long: string = await reject(`node ${'x'.repeat(500)}`).then(() => '', (e: Error) => e.message)
    expect(long).toContain('…')
    expect(long.length).toBeLessThan(1_200)
    expect(argvRewriteHint('ls|grep')).toBe('')
  })

  test('the subagent catalog is attached once, to AgentTool only', () => {
    const reg = registry([{ name: 'specialist', description: 'Audit code' }])
    expect(text(reg, 'AgentTool')).toContain('specialist: Audit code')
    for (const name of ['SpawnAgents', 'TaskCreateTool', 'Workflow']) expect(text(reg, name)).not.toContain('specialist: Audit code')
  })
})
