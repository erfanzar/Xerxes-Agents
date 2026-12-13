// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Run multiple Bun package scripts in parallel with buffered non-interleaved
 * output and fail-fast exit propagation. Parses `package.json` directly and
 * spawns `process.execPath` without a shell so it stays cross-platform
 * (macOS, Linux, Windows) and sandbox-safe.
 *
 * Usage:
 *   bun ./scripts/runParallel.ts [--cwd <dir>] <script1> <script2> ...
 */

import { join, resolve } from 'node:path'

interface PackageManifest {
  readonly scripts?: Readonly<Record<string, string>>
}

interface StepOutput {
  readonly code: number
  readonly stderr: string
  readonly stdout: string
}

const manifestCache = new Map<string, PackageManifest>()

async function readManifest(cwd: string): Promise<PackageManifest> {
  const key = resolve(cwd)
  let cached = manifestCache.get(key)
  if (!cached) {
    cached = (await Bun.file(join(key, 'package.json')).json()) as PackageManifest
    manifestCache.set(key, cached)
  }
  return cached
}

function splitTokens(command: string): string[] {
  const tokens: string[] = []
  let current = ''
  let quote: '"' | "'" | undefined
  for (let i = 0; i < command.length; i += 1) {
    const ch = command[i]!
    if (quote) {
      if (ch === quote) quote = undefined
      else current += ch
    } else if (ch === '"' || ch === "'") {
      quote = ch
    } else if (/\s/.test(ch)) {
      if (current) {
        tokens.push(current)
        current = ''
      }
    } else {
      current += ch
    }
  }
  if (current) tokens.push(current)
  return tokens
}

async function runSingleCommand(cwd: string, raw: string): Promise<StepOutput> {
  const tokens = splitTokens(raw)
  if (tokens.length === 0) return { code: 0, stdout: '', stderr: '' }

  // Resolve nested `bun run [--cwd <dir>] <script>` directly against package.json
  // to avoid extra bun-run startup overhead and parent-directory walks.
  if (tokens[0] === 'bun' && tokens[1] === 'run') {
    let targetCwd = cwd
    let idx = 2
    if (tokens[idx] === '--cwd' && tokens[idx + 1]) {
      targetCwd = resolve(cwd, tokens[idx + 1]!)
      idx += 2
    }
    const scriptName = tokens[idx]
    if (scriptName && idx === tokens.length - 1) {
      return runPackageScript(targetCwd, scriptName)
    }
  }

  const argv = tokens[0] === 'bun' ? [process.execPath, ...tokens.slice(1)] : tokens
  const proc = Bun.spawn(argv, {
    cwd,
    env: process.env,
    stdout: 'pipe',
    stderr: 'pipe',
  })
  const [code, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ])
  return { code, stdout, stderr }
}

async function runPackageScript(cwd: string, scriptName: string): Promise<StepOutput> {
  const manifest = await readManifest(cwd)
  const command = manifest.scripts?.[scriptName]
  if (!command) {
    return { code: 1, stdout: '', stderr: `runParallel: unknown script "${scriptName}" in ${join(cwd, 'package.json')}\n` }
  }
  const steps = command.split(/\s*&&\s*/).map(s => s.trim()).filter(Boolean)
  let stdout = ''
  let stderr = ''
  for (const step of steps) {
    const res = await runSingleCommand(cwd, step)
    stdout += res.stdout
    stderr += res.stderr
    if (res.code !== 0) return { code: res.code, stdout, stderr }
  }
  return { code: 0, stdout, stderr }
}

async function main(): Promise<number> {
  const args = process.argv.slice(2)
  let cwd = resolve(import.meta.dir, '..')
  const scripts: string[] = []

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--cwd') {
      const next = args[i + 1]
      if (!next) {
        console.error('runParallel: --cwd requires a directory argument')
        return 2
      }
      cwd = resolve(process.cwd(), next)
      i += 1
      continue
    }
    scripts.push(arg)
  }

  if (scripts.length === 0) {
    console.error('runParallel: expected at least one package script name')
    return 2
  }

  const started = performance.now()
  const results = await Promise.all(
    scripts.map(async name => {
      const t0 = performance.now()
      const res = await runPackageScript(cwd, name)
      return { name, ...res, ms: Math.round(performance.now() - t0) }
    }),
  )

  let failed = false
  for (const result of results) {
    const status = result.code === 0 ? 'ok' : `FAIL(${result.code})`
    console.log(`[${status}] ${result.name} (${result.ms}ms)`)
    if (result.code !== 0) {
      failed = true
      if (result.stdout.trim()) process.stdout.write(result.stdout)
      if (result.stderr.trim()) process.stderr.write(result.stderr)
    }
  }

  const totalMs = Math.round(performance.now() - started)
  console.log(`parallel(${results.length}) finished in ${totalMs}ms`)
  return failed ? 1 : 0
}

if (import.meta.main) {
  process.exitCode = await main()
}
