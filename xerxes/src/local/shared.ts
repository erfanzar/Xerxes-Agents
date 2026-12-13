// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { dirname } from 'node:path'

import { atomicWriteJson, readJson } from '../core/atomicFs.js'

export const posInt = (v: unknown): number | undefined => typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : undefined

export const readStateJson = async <T>(path: string, guard: (v: unknown) => v is T): Promise<T | undefined> => {
  const parsed = await readJson(path)
  return guard(parsed) ? parsed : undefined
}

export async function writePrivateJson(path: string, value: unknown): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 })
  await atomicWriteJson(path, value, { mode: 0o600 })
}

export async function tryRunStdout(run: (argv: string[]) => Promise<{ readonly exitCode: number; readonly stdout: string }>, argv: string[]): Promise<string | undefined> {
  try {
    const r = await run(argv), text = r.exitCode === 0 ? r.stdout.trim() : ''
    return text === '' ? undefined : text
  } catch { return undefined }
}

export async function spawnCaptured(argv: readonly string[], timeoutMs: number, pipeStderr = false) {
  const proc = Bun.spawn({ cmd: [...argv], stdin: 'ignore', stdout: 'pipe', stderr: pipeStderr ? 'pipe' : 'ignore' })
  let timedOut = false
  const timer = setTimeout(() => { timedOut = true; proc.kill() }, timeoutMs)
  timer.unref?.()
  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      proc.stdout instanceof ReadableStream ? new Response(proc.stdout).text() : Promise.resolve(''),
      pipeStderr && proc.stderr instanceof ReadableStream ? new Response(proc.stderr).text() : Promise.resolve(''),
      proc.exited,
    ])
    return { exitCode, stdout, stderr, timedOut }
  } finally { clearTimeout(timer) }
}

export async function pollUntil<T>(clock: { now(): number; sleep(ms: number): Promise<void> }, withinMs: number, pollMs: number, probe: () => Promise<T | undefined>): Promise<T | undefined> {
  const deadline = clock.now() + withinMs
  for (;;) {
    const value = await probe()
    if (value !== undefined) return value
    if (clock.now() >= deadline) return undefined
    await clock.sleep(pollMs)
  }
}
