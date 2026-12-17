// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync, mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ToolResultStorage } from '../src/context/toolResultStorage.js'
import { persistedOutputPath, pruneToolMessages, shedToolResults, toolResultRecoveryHint } from '../src/context/toolResultPruner.js'
import { runStorageHygiene } from '../src/daemon/storageHygiene.js'

const withDir = async (fn: (dir: string) => Promise<void> | void) => {
  const dir = mkdtempSync(join(tmpdir(), 'xerxes-lifetime-'))
  try { await fn(dir) } finally { rmSync(dir, { recursive: true, force: true }) }
}

test('a live session store never deletes earlier spill files by count', () => withDir(dir => {
  const store = new ToolResultStorage(dir, { inlineLimit: 0, sessionId: 'abcdef012345' })
  const first = ToolResultStorage.parseRef(store.maybeStore('exec_command', 'first output') as string)!
  for (let i = 0; i < 150; i += 1) store.maybeStore('exec_command', `payload ${i}`)
  expect(store.listRefs()).toHaveLength(151)
  expect(existsSync(store.pathFor(first))).toBe(true)
  // Explicit opt-in still bounds the count.
  const bounded = new ToolResultStorage(dir, { inlineLimit: 0, sessionId: 'abcdef999999', maxStoredResults: 2 })
  for (let i = 0; i < 5; i += 1) bounded.maybeStore('t', `p${i}`)
  expect(bounded.listRefs()).toHaveLength(2)
}))

test('hygiene reclaims old tool-result dirs by size, oldest first, never for loaded sessions', () => withDir(async home => {
  const now = Date.now(), day = 86_400_000
  const make = (id: string, ageDays: number, bytes: number) => {
    const d = join(home, 'tool-results', id); mkdirSync(d, { recursive: true })
    writeFileSync(join(d, 'out.json'), 'x'.repeat(bytes))
    const t = new Date(now - ageDays * day); utimesSync(d, t, t)
    return d
  }
  // Known sessions (transcripts exist) so the orphan rule does not apply.
  mkdirSync(join(home, 'sessions'), { recursive: true })
  for (const id of ['aaaaaaaaaaaa', 'bbbbbbbbbbbb', 'cccccccccccc', 'dddddddddddd']) writeFileSync(join(home, 'sessions', `${id}.json.zst`), '')
  const oldest = make('aaaaaaaaaaaa', 90, 4_000)
  const loaded = make('bbbbbbbbbbbb', 120, 4_000)
  const older = make('cccccccccccc', 60, 4_000)
  const recent = make('dddddddddddd', 1, 4_000)
  // 16,000 bytes total, cap 13,000: dropping the oldest unloaded eligible dir (4,000) is enough.
  const report = await runStorageHygiene({ homeDir: home, nowMs: now, loadedSessionIds: ['bbbbbbbbbbbb'], toolResultsMaxBytes: 13_000, toolResultsMinAgeDays: 30 })
  expect(report.staleToolResultDirsPruned).toBe(1)
  expect(existsSync(oldest)).toBe(false)
  expect(existsSync(loaded)).toBe(true)
  expect(existsSync(older)).toBe(true)
  expect(existsSync(recent)).toBe(true)
}))

const envelope = (path: string) => `<persisted-output tool="exec_command" chars=90000 lines=900 shown=100 kept="tail" path=${JSON.stringify(path)}>\n${'line\n'.repeat(40)}The full output is on disk at the path above.\n</persisted-output>`

test('shed markers name the persisted path, or a session_search query built from tool name and args', () => {
  expect(persistedOutputPath(envelope('/h/tool-results/s/exec_command_abc.json'))).toBe('/h/tool-results/s/exec_command_abc.json')
  const messages: Array<Record<string, unknown>> = [
    { role: 'assistant', content: '', tool_calls: [
      { id: 'p', type: 'function', function: { name: 'exec_command', arguments: JSON.stringify({ cmd: 'bun', args: ['test'] }) } },
      { id: 'g', type: 'function', function: { name: 'GrepTool', arguments: JSON.stringify({ pattern: 'TODO "x"' }) } },
    ] },
    { role: 'tool', tool_call_id: 'p', content: envelope('/h/tool-results/s/exec_command_abc.json') },
    { role: 'tool', tool_call_id: 'g', content: 'm'.repeat(5_000) },
  ]
  const count = (ms: readonly Record<string, unknown>[]) => ms.reduce((t, m) => t + JSON.stringify(m).length, 0)
  const shed = shedToolResults(messages, { budgetTokens: 0, keepRecent: 0, count })
  expect(shed.shedCount).toBe(2)
  expect(String(shed.messages[1]!.content)).toContain('full output saved at /h/tool-results/s/exec_command_abc.json')
  expect(String(shed.messages[2]!.content)).toContain(`session_search query "GrepTool TODO 'x'"`)
  expect(toolResultRecoveryHint('plain', undefined, undefined)).toBe('recover it with session_search')
})

test('pre-pruned results keep a recovery note within the char budget', () => {
  const messages: Array<Record<string, unknown>> = [
    { role: 'assistant', content: '', tool_calls: [{ id: 'r', type: 'function', function: { name: 'ReadFile', arguments: JSON.stringify({ file_path: '/repo/src/big.ts' }) } }] },
    { role: 'tool', tool_call_id: 'r', content: Array.from({ length: 2_000 }, (_, i) => `const v${i} = ${i}`).join('\n') },
    { role: 'user', content: 'next' },
  ]
  const out = pruneToolMessages(messages, { protectLast: 1, maxChars: 4_000 })
  expect(out.prunedCount).toBe(1)
  const text = String(out.messages[1]!.content)
  expect(text.length).toBeLessThanOrEqual(4_000)
  expect(text).toContain('session_search query "ReadFile /repo/src/big.ts"')
})
