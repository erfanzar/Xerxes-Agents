// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { resolve } from 'node:path'

const PROJECT_ROOT = resolve(import.meta.dir, '../..')
const TSC = resolve(PROJECT_ROOT, 'xerxes/node_modules/typescript/bin/tsc')
const EXAMPLES = [
  ['examples/deepsearch_agent_demo.ts', ['--topic', 'native test', '--queries', '2'], 'Collected 3 illustrative results'],
  ['examples/interactive_agent.ts', [], 'INTERACTIVE BUN AGENT'],
  ['examples/openclaw_capabilities_demo.ts', [], 'OPENCLAW-CLASS CAPABILITIES'],
  ['examples/scenario_1_conversational_assistant.ts', [], 'CONVERSATIONAL ASSISTANT WITH MEMORY'],
  ['examples/scenario_2_code_analyzer.ts', [], 'INTELLIGENT CODE ANALYSIS AGENT'],
  ['examples/scenario_4_streaming_research_assistant.ts', [], 'STREAMING RESEARCH ASSISTANT'],
  ['examples/textual_tui.ts', [], 'XERXES NATIVE TERMINAL UI'],
] as const

async function exec(cmd: readonly string[]) {
  const proc = Bun.spawn([...cmd], { cwd: PROJECT_ROOT, stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
  return { stdout, stderr, exitCode }
}

test('root Bun examples typecheck and run their offline defaults', async () => {
  const [typecheck, ...results] = await Promise.all([
    exec([process.execPath, TSC, '--noEmit', '-p', 'examples/tsconfig.json']),
    ...EXAMPLES.map(([path, args]) => exec([process.execPath, path, ...args])),
  ])
  expect(typecheck.exitCode).toBe(0)
  expect(typecheck.stderr).toBe('')
  for (const [i, [path, , expected]] of EXAMPLES.entries()) {
    const result = results[i]!
    expect(result.exitCode, `${path}\n${result.stderr}`).toBe(0)
    expect(result.stderr, path).toBe('')
    expect(result.stdout, path).toContain(expected)
  }
}, 60_000)
