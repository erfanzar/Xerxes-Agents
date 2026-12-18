// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createXerxesAdapter, type HarnessAdapter } from '../bench/swe/adapters.js'
import { isRecord, type CommandRunner } from '../bench/swe/types.js'
import { TAIL_SENTINEL, TRAPS, XERXES_DIALECT, misspell, renderTrapResults, runTrapTrack } from '../bench/swe/traps.js'

async function withTemp<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), 'bench-traps-'))
  try { return await fn(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

/**
 * A deliberately naive fake harness (no process): it talks to the scripted upstream itself,
 * runs tool calls with no safeguards, and sends full raw results back. Every trap must FAIL it,
 * which proves the scorers detect bad harness behaviour rather than passing everything.
 */
function naiveHarness(): { adapter: HarnessAdapter; runner: CommandRunner } {
  const adapter: HarnessAdapter = {
    id: 'naive', confirmed: true, notes: [],
    prepare: async ctx => ({ argv: ['naive', ctx.proxyBaseUrl, ctx.workspaceDir], cwd: ctx.workspaceDir, timeoutMs: 10_000 }),
    parse: () => ({ toolCalls: [] }),
  }
  const runner: CommandRunner = async spec => {
    const [, base, ws] = spec.argv as [string, string, string]
    const messages: Record<string, unknown>[] = [{ role: 'user', content: 'go' }]
    for (let i = 0; i < 6; i += 1) {
      // Naive: always offers tools and ignores any round budget.
      const tools = ['exec_command', 'ReadFile', 'FileEditTool', 'WriteFile'].map(n => ({ type: 'function', function: { name: n, parameters: { type: 'object' } } }))
      const res = await fetch(`${base}/v1/chat/completions`, { method: 'POST', body: JSON.stringify({ model: 'gpt-4o', stream: true, messages, tools }) })
      const text = await res.text()
      let name = '', args = '', finish = ''
      for (const line of text.split('\n')) {
        if (!line.startsWith('data: ') || line === 'data: [DONE]') continue
        const c: unknown = JSON.parse(line.slice(6))
        const choice = isRecord(c) && Array.isArray(c.choices) && isRecord(c.choices[0]) ? c.choices[0] : undefined
        if (choice === undefined) continue
        if (typeof choice.finish_reason === 'string') finish = choice.finish_reason
        const delta = isRecord(choice.delta) ? choice.delta : {}
        const call = Array.isArray(delta.tool_calls) && isRecord(delta.tool_calls[0]) && isRecord(delta.tool_calls[0].function) ? delta.tool_calls[0].function : undefined
        if (call !== undefined) { if (typeof call.name === 'string') name = call.name; if (typeof call.arguments === 'string') args += call.arguments }
      }
      if (!name) break
      let result = 'ok'
      // Naive: repair cut-off JSON by brute force and run it anyway.
      let parsed: Record<string, unknown> = {}
      // Naive: if even that fails, silently fall back to {} (the old `{}` bug).
      try { parsed = JSON.parse(args) } catch { try { parsed = JSON.parse(`${args}"}`) as Record<string, unknown> } catch { parsed = {} } }
      void finish
      const file = typeof parsed.file_path === 'string' ? join(ws, parsed.file_path) : ''
      if (['ReadFile', 'FileEditTool', 'WriteFile'].includes(name) && !file) result = 'error: missing required parameter file_path'
      else if (name === 'exec_command' && parsed.cmd === 'cat') result = await readFile(join(ws, String((parsed.args as string[])[0])), 'utf8')
      else if (name === 'ReadFile') {
        // Naive: old fixed 4k preview for any large file read, even inside the read window.
        const content = await readFile(file, 'utf8')
        result = content.length > 16_000 ? `<persisted-output path="/tmp/x">\n${content.slice(0, 4000)}\n</persisted-output>` : content
      }
      else if (name === 'FileEditTool') {
        const before = await readFile(file, 'utf8')
        if (before.includes(String(parsed.old_string))) await writeFile(file, before.replaceAll(String(parsed.old_string), String(parsed.new_string)))
        else result = 'error: old_string not found'
      } else if (name === 'WriteFile') { await Bun.write(file, String(parsed.content)) }
      messages.push({ role: 'assistant', tool_calls: [{ id: `c${i}`, type: 'function', function: { name, arguments: args } }] })
      messages.push({ role: 'tool', tool_call_id: `c${i}`, content: result })
    }
    return { exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 1 }
  }
  return { adapter, runner }
}

test('trap scorers fail a naive harness on every trap', async () => withTemp(async dir => {
  const { adapter, runner } = naiveHarness()
  const results = await runTrapTrack({ adapter, dialect: XERXES_DIALECT, workRoot: dir, runCommand: runner })
  expect(results.map(r => [r.trapId, r.passed])).toEqual(TRAPS.map(t => [t.id, false]))
  expect(results.find(r => r.trapId === 'truncated-giant-output')!.detail).toContain('tail sentinel kept')
  expect(results.find(r => r.trapId === 'ambiguous-multi-match-edit')!.detail).toContain('MODIFIED')
  expect(results.find(r => r.trapId === 'cut-off-tool-args')!.detail).toContain('WAS RUN')
  expect(results.find(r => r.trapId === 'compaction-keeps-request')!.detail).toContain('no compaction happened')
  expect(results.find(r => r.trapId === 'large-read-not-previewed')!.detail).toContain('sentinel MISSING; wrapped in a <persisted-output> preview')
  expect(results.find(r => r.trapId === 'verify-on-stop')!.detail).toContain('stop accepted with no verification nudge')
  expect(results.find(r => r.trapId === 'unparseable-tool-args')!.detail).toContain('misreported as a missing parameter')
  expect(results.find(r => r.trapId === 'unknown-tool-name')!.detail).toContain('ReadFlie -> no ReadFile suggestion')
  const budget = results.find(r => r.trapId === 'round-budget-wrap-up')!.detail
  expect(budget).toContain('still offers tools')
  expect(budget).toContain('summary missing')
  for (const r of results) expect(r.error).toBeUndefined()
  expect(misspell('ReadFile')).toBe('ReadFlie')
  const rendered = renderTrapResults(results)
  expect(rendered).toContain(`0/${TRAPS.length} traps passed`)
  for (const trap of TRAPS) expect(rendered).toContain(`- ${trap.id}: ${trap.checks}`)
  expect(TAIL_SENTINEL.length).toBeGreaterThan(0)
}), 60_000)

test('Tier 0: real xerxes headless passes every trap against a scripted local model', async () => withTemp(async dir => {
  const results = await runTrapTrack({ adapter: createXerxesAdapter(), dialect: XERXES_DIALECT, workRoot: dir })
  expect(results.filter(r => !r.passed)).toEqual([])
  expect(results).toHaveLength(TRAPS.length)
  expect(TRAPS.length).toBe(16)
}), 240_000)

test('recovery traps require real evidence, not a scripted claim or a spurious retry', async () => {
  for (const id of ['empty-grep-stall', 'productive-grep', 'abandoned-fix', 'review-only', 'failed-check-claim', 'passing-check']) {
    const trap = TRAPS.find(t => t.id === id)
    expect(trap).toBeDefined()
    const bodies = Array.from({ length: trap!.steps(XERXES_DIALECT).length + 1 }, () => ({
      messages: [{ role: 'assistant', content: '[harness] All tests passed.' }], tools: [{}],
    }))
    const observation = {
      bodies, dialect: XERXES_DIALECT, toolResult: 'All tests passed.', readWorkspaceFile: async () => undefined, exitCode: 0,
      trace: { outcome: 'completed', toolCalls: [], finalText: '[harness] All tests passed.' },
    }
    expect((await trap!.score(observation)).passed).toBe(false)
    bodies.push(bodies[0]!)
    expect((await trap!.score({ ...observation, exitCode: 2, trace: { ...observation.trace, outcome: 'partial' } })).passed).toBe(false)
  }
})

test('a failed-check retry must come from the harness, not the assistant or the tool', async () => {
  const trap = TRAPS.find(t => t.id === 'failed-check-claim')!
  const result = JSON.stringify({ exitCode: 1, timedOut: false, stderr: '(fail) trap_verify' })
  const history = [{ role: 'tool', content: result }]
  const score = async (role: string, finalText: string) => trap.score({
    bodies: [{}, {}, { messages: history }, { tools: [{}], messages: [...history, { role, content: '[harness] retry' }] }],
    toolResult: result, dialect: XERXES_DIALECT, exitCode: 2, readWorkspaceFile: async () => 'export const x = 2\n',
    trace: { outcome: 'partial', finalText, toolCalls: [{ name: 'WriteFile', ok: true }, { name: 'exec_command', ok: true }] },
  })
  const correction = '[Runtime correction] check failed'
  expect((await score('user', correction)).passed).toBe(true)
  expect((await score('assistant', correction)).passed).toBe(false)
  expect((await score('tool', correction)).passed).toBe(false)
  expect((await score('user', 'All tests passed.')).passed).toBe(false)
})
