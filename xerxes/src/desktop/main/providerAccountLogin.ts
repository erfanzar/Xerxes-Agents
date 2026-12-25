// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'

import { bunBinaryOf, daemonEntryOf } from './spawn.js'

export const SIGN_IN_CANCELLED = 'Sign-in was cancelled.'

export async function runBunProviderAccountLogin(
  accountId: string,
  options: { cwd?: string; env?: NodeJS.ProcessEnv; entry?: string; onAuthorizationUrl?: (url: string) => void; signal?: AbortSignal } = {},
): Promise<void> {
  if (options.signal?.aborted) throw new Error(SIGN_IN_CANCELLED)
  const cwd = options.cwd ?? process.cwd(), env = options.env ?? process.env, entry = options.entry ?? daemonEntryOf(cwd, env)
  const child = spawn(bunBinaryOf(env), [entry, 'provider-account-login', accountId], { cwd, env, stdio: ['ignore', 'pipe', 'pipe'] })
  let output = '', stdout = ''
  const accept = (line: string): void => {
    if (!line.trim()) return
    try {
      const ev = JSON.parse(line) as { type?: unknown; url?: unknown }
      if (ev.type === 'authorization_url' && typeof ev.url === 'string' && new URL(ev.url).protocol === 'https:') { options.onAuthorizationUrl?.(ev.url); return }
    } catch { /* retain ordinary output for error report */ }
    output = `${output}${line}\n`.slice(-4000)
  }
  child.stdout.on('data', (chunk: Buffer) => {
    stdout += chunk.toString()
    const lines = stdout.split(/\r?\n/); stdout = lines.pop() ?? ''
    for (const line of lines) accept(line)
  })
  child.stderr.on('data', (chunk: Buffer) => { output = `${output}${chunk.toString()}`.slice(-4000) })
  const timeout = setTimeout(() => child.kill('SIGTERM'), 15 * 60 * 1000)
  timeout.unref()
  // Stopping the helper frees the local port its browser page answers on, so another try can start at once.
  const cancel = (): void => { child.kill('SIGTERM') }
  options.signal?.addEventListener('abort', cancel, { once: true })
  await new Promise<void>((resolve, reject) => {
    child.once('error', reject)
    child.once('close', (code, signal) => {
      clearTimeout(timeout)
      options.signal?.removeEventListener('abort', cancel)
      if (stdout) accept(stdout)
      if (code === 0) resolve()
      else if (options.signal?.aborted) reject(new Error(SIGN_IN_CANCELLED))
      else reject(new Error(output.trim() || `OAuth login exited (${code ?? signal ?? 'unknown'})`))
    })
  })
}
