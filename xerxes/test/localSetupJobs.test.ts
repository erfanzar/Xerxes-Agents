// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { createLocalSetupJobs, localStatusFromDoctor, type LocalCommandRunner, type LocalSetupJob } from '../src/daemon/localSetup.js'
import { NO_ENGINE_HELP } from '../src/local/command.js'

const llamaDoctor = {
  ok: true, engine: 'llama-server', ready: false,
  hardware: { platform: 'darwin', arch: 'arm64', total_mem_bytes: 24 * 2 ** 30, apple_silicon: true, gpu: { vendor: 'apple' } },
  selection: { ok: true, model: 'ternary-bonsai-2-27b' },
  llama_server: { found: true, path: '/opt/homebrew/bin/llama-server', build: 12110, version: '0.9.0', new_enough: true },
  model: { id: 'ternary-bonsai-2-27b', label: 'Ternary local-model 2 27B', present: false, verified: false, source_configured: true, bytes: 7_626_008_928 },
  server: { running: false, healthy: false, stale: false },
}

function harness(run: LocalCommandRunner, onSucceeded?: () => Promise<void>) {
  const published: LocalSetupJob[] = []
  let notify: () => void = () => {}
  const jobs = createLocalSetupJobs({ run, publish: job => { published.push(job); notify() }, ...(onSucceeded === undefined ? {} : { onSucceeded }), now: () => 1000 })
  const settled = () => new Promise<LocalSetupJob>(res => { const check = () => { const j = published.at(-1); if (j !== undefined && j.state !== 'running') res(j) }; notify = check; check() })
  return { jobs, published, settled }
}

test('doctor output becomes one status, whichever engine it reported on', () => {
  expect(localStatusFromDoctor(llamaDoctor)).toEqual({
    ready: false, engine: { name: 'llama-server', label: 'llama.cpp', found: true, version: '0.9.0', newEnough: true },
    model: { id: 'ternary-bonsai-2-27b', label: 'Ternary local-model 2 27B', bytes: 7_626_008_928, downloaded: false },
    server: { running: false, port: null, contextLength: null }, memoryBytes: 24 * 2 ** 30, blocker: null,
  })
  expect(localStatusFromDoctor({
    engine: 'mlx', ready: true, selection: { ok: true },
    mlx_server: { found: true, mlx_lm_version: '0.32.2', new_enough: true },
    model: { id: 'ternary-bonsai-2-27b', files_verified: 9, files_total: 9 },
    server: { running: true, port: 11581, context_length: 32768 },
  })).toMatchObject({ engine: { name: 'mlx', label: 'MLX', version: '0.32.2' }, model: { downloaded: true }, server: { running: true, port: 11581, contextLength: 32768 } })
})

test('a missing or outdated engine, or a machine too small, is what blocks setup', () => {
  expect(localStatusFromDoctor({ ...llamaDoctor, llama_server: { found: false } }).blocker).toBe(NO_ENGINE_HELP)
  expect(localStatusFromDoctor({ ...llamaDoctor, llama_server: { found: true, build: 9000, new_enough: false } }).blocker).toContain('llama.cpp build 9000 is older than this model needs')
  expect(localStatusFromDoctor({ ...llamaDoctor, selection: { ok: false, reason: 'Needs 20 GiB of memory.' } }).blocker).toBe('Needs 20 GiB of memory.')
})

test('an engine setup can install itself is no blocker; too little memory or disk is, in plain words', () => {
  expect(localStatusFromDoctor({ ...llamaDoctor, llama_server: { found: false, installable: true } })).toMatchObject({ engine: { found: false }, blocker: null })
  expect(localStatusFromDoctor({ ...llamaDoctor, llama_server: { found: true, build: 9000, new_enough: false, installable: true } }).blocker).toBeNull()
  const disk = { free_bytes: 3e9, needed_bytes: 7.6e9, reason: 'The local model needs 9.6 GB of free disk space. This Mac has 3 GB free.' }
  expect(localStatusFromDoctor({ ...llamaDoctor, disk }).blocker).toBe(disk.reason)
  expect(localStatusFromDoctor({ ...llamaDoctor, disk, model: { ...llamaDoctor.model, verified: true } }).blocker).toBeNull()
  const unavailable = 'The local model needs 24 GB of memory. This Mac has 16 GB.'
  expect(localStatusFromDoctor({ ...llamaDoctor, unavailable, llama_server: { found: false, installable: true } }).blocker).toBe(unavailable)
})

test('setup progress is published line by line, and the result once the command succeeds', async () => {
  const applied: string[] = []
  const { jobs, published, settled } = harness(async (argv, io) => {
    expect(argv).toEqual(['setup', '--json'])
    io.stderr('Probing hardware…\nDownloading ternary-bonsai-2-27b: 45% (3.2 GiB / 7.1 GiB)\nDownload ver'); io.stderr('ified (sha256 ok).\n')
    io.stdout(JSON.stringify({ ok: true, engine: 'llama-server', context_length: 32768 }) + '\n')
    return 0
  }, async () => { applied.push('mode') })
  expect(jobs.start()).toMatchObject({ ok: true, job: { state: 'running', step: 'Starting…' } })
  expect(jobs.start()).toMatchObject({ ok: false, code: 'busy' })
  expect(await settled()).toMatchObject({ state: 'done', result: { engine: 'llama-server', context_length: 32768 } })
  expect(applied).toEqual(['mode'])
  expect(published.filter(j => j.state === 'running').map(j => [j.step, j.state === 'running' ? j.percent : null])).toEqual([
    ['Starting…', null], ['Probing hardware…', null], ['Downloading ternary-bonsai-2-27b: 45% (3.2 GiB / 7.1 GiB)', 45], ['Download verified (sha256 ok).', 45],
  ])
  expect(jobs.start().ok).toBe(true)
})

test('a failed setup keeps the command\'s own error, and a failed mode change is reported as such', async () => {
  const failing = harness(async (_a, io) => { io.stdout(JSON.stringify({ ok: false, error: { code: 'BINARY_NOT_FOUND', message: 'Install llama.cpp.' } }) + '\n'); return 1 })
  failing.jobs.start()
  expect(await failing.settled()).toMatchObject({ state: 'failed', error: { code: 'BINARY_NOT_FOUND', message: 'Install llama.cpp.' } })
  const unapplied = harness(async (_a, io) => { io.stdout('{"ok":true}\n'); return 0 }, async () => { throw new Error('no window') })
  unapplied.jobs.start()
  expect(await unapplied.settled()).toMatchObject({ state: 'failed', error: { code: 'MODE_NOT_APPLIED', message: 'The local model is ready, but Xerxes could not switch to the mode you chose: no window' } })
})

test('cancelling stops the command through its signal', async () => {
  const { jobs, settled } = harness((_a, io) => new Promise((_res, rej) => io.signal.addEventListener('abort', () => rej(new Error('aborted')))))
  expect(jobs.cancel()).toBe(false); jobs.start(); expect(jobs.cancel()).toBe(true)
  expect(await settled()).toMatchObject({ state: 'cancelled' })
})

test('status reports doctor\'s view and the last job', async () => {
  const { jobs } = harness(async (argv, io) => { expect(argv).toEqual(['doctor', '--json']); io.stdout(JSON.stringify(llamaDoctor) + '\n'); return 1 })
  expect(await jobs.status()).toMatchObject({ ok: true, status: { engine: { found: true } }, job: null })
  const broken = harness(async (_a, io) => { io.stdout('not json\n'); return 1 })
  expect(await broken.jobs.status()).toMatchObject({ ok: false, code: 'BAD_OUTPUT' })
})
