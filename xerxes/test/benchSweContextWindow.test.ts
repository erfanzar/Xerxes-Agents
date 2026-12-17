// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import type { AdapterRunContext, HarnessAdapter } from '../bench/swe/adapters.js'
import { parseContextWindow } from '../bench/swe/cli.js'
import type { PrivateTask } from '../bench/swe/manifest.js'
import { createMeteringCore } from '../bench/swe/proxy.js'
import { priceLookup } from '../bench/swe/pricing.js'
import { runSweep } from '../bench/swe/runner.js'
import type { CommandRunner } from '../bench/swe/types.js'

const task = (): PrivateTask => ({
  kind: 'private', id: 'cw-task', prompt: 'noop',
  repoFiles: [{ path: 'src/a.ts', content: 'export const a = 1\n' }],
  canonicalTests: [], hiddenTests: [{ path: 'test/h.test.ts', content: 'hidden\n' }],
  testCommand: ['bun', 'test'], testTimeoutMs: 1_000, groundTruthFiles: ['src/a.ts'],
})

/** Runs one offline sweep and returns the context every arm's prepare() received. */
async function contextsSeen(contextWindow: number | undefined): Promise<AdapterRunContext[]> {
  const dir = await mkdtemp(join(tmpdir(), 'bench-cw-'))
  try {
    const seen: AdapterRunContext[] = []
    const arm = (id: string): HarnessAdapter => ({
      id, confirmed: true, notes: [],
      prepare: async ctx => { seen.push(ctx); return { argv: ['fake-harness'], cwd: ctx.workspaceDir, timeoutMs: 1000 } },
      parse: () => ({ toolCalls: [] }),
    })
    const core = createMeteringCore({
      upstream: 'https://upstream.invalid', prices: priceLookup({}), maxUsd: Number.POSITIVE_INFINITY,
      defaultRunCaps: { maxCalls: 40 }, fetch: async () => Response.json({}),
    })
    const runCommand: CommandRunner = async () => ({ exitCode: 0, stdout: '', stderr: '', timedOut: false, wallMs: 1 })
    await runSweep({
      tasks: [task()], arms: [arm('a'), arm('b')], seeds: 1, workRoot: dir,
      proxy: { core, baseUrlFor: id => `http://127.0.0.1/r/${id}` },
      runCommand, provider: 'openai', model: 'm', maxCallsPerRun: 40, harnessTimeoutMs: 1000,
      ...(contextWindow === undefined ? {} : { contextWindow }),
    })
    return seen
  } finally { await rm(dir, { recursive: true, force: true }) }
}

const windowOf = (ctx: AdapterRunContext): unknown => (ctx as { contextWindow?: unknown }).contextWindow

test('--context-window reaches every arm identically and is absent when omitted', async () => {
  const set = await contextsSeen(65_536)
  expect(set.map(c => c.runId)).toEqual(['cw-task.a.s1', 'cw-task.b.s1'])
  expect(set.map(windowOf)).toEqual([65_536, 65_536])

  const unset = await contextsSeen(undefined)
  expect(unset).toHaveLength(2)
  for (const ctx of unset) expect('contextWindow' in ctx).toBeFalse()
})

test('runSweep rejects a non-positive or fractional context window before any run', async () => {
  for (const bad of [0, -1, 1.5, Number.NaN]) {
    await expect(contextsSeen(bad)).rejects.toThrow('contextWindow must be a positive integer')
  }
})

test('parseContextWindow: omitted is undefined, positive integers pass, everything else throws', () => {
  expect(parseContextWindow(undefined)).toBeUndefined()
  expect(parseContextWindow('65536')).toBe(65_536)
  for (const bad of ['0', '-4096', '1.5', 'abc', '', '1e400']) {
    expect(() => parseContextWindow(bad)).toThrow('--context-window must be a positive integer token count')
  }
})
