// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'
import { Benchmark } from './benchmark.js'
import { errResult, formatKvLines, okResult, type CommandResult } from './commandOptions.js'
import { FailureInjector, type FailureRule } from './failureInjector.js'

export type TelemetryCommandAction = 'record' | 'list' | 'benchmark' | 'inject'
export type TelemetryCommandResult = CommandResult

export interface TelemetryCommandOptions {
  readonly action: TelemetryCommandAction
  readonly event?: string | undefined
  readonly data?: string | undefined
  readonly name?: string | undefined
  readonly iterations?: number | undefined
  readonly target?: 'sandbox' | 'fs' | undefined
  readonly operation?: string | undefined
  readonly mode?: 'error' | 'latency' | 'hang' | undefined
  readonly probability?: number | undefined
  readonly latencyMs?: number | undefined
  readonly errorMessage?: string | undefined
  readonly directory?: string | undefined
}

interface TelemetryEvent { readonly timestamp: number; readonly event: string; readonly data: unknown }

export async function runTelemetryCommand(options: TelemetryCommandOptions): Promise<TelemetryCommandResult> {
  const directory = options.directory ?? join(xerxesHome(), 'telemetry')
  await mkdir(directory, { recursive: true })
  const logPath = join(directory, 'events.jsonl')
  switch (options.action) {
    case 'record': {
      if (!options.event) return errResult('record requires --event')
      const event: TelemetryEvent = { timestamp: Date.now(), event: options.event, data: options.data === undefined ? null : JSON.parse(options.data) as unknown }
      await writeFile(logPath, `${JSON.stringify(event)}\n`, { flag: 'a' })
      return okResult(`recorded ${options.event}`)
    }
    case 'list': {
      const contents = await readFile(logPath, 'utf8').catch(() => '')
      const lines = contents.split('\n').filter(Boolean).map(line => {
        const e = JSON.parse(line) as TelemetryEvent
        return `${new Date(e.timestamp).toISOString()}\t${e.event}\t${JSON.stringify(e.data)}`
      })
      return okResult(lines.join('\n') || 'no telemetry events')
    }
    case 'benchmark': {
      const benchPath = join(directory, 'bench.txt')
      const summary = await new Benchmark({ name: options.name ?? 'default', iterations: options.iterations ?? 10 }).run(async () => {
        await Bun.write(benchPath, 'benchmark')
        await Bun.file(benchPath).text()
      })
      return okResult(formatKvLines([
        ['name', summary.name], ['iterations', summary.iterations], ['successes', summary.successes], ['failures', summary.failures],
        ['min', `${summary.minMs.toFixed(3)}ms`], ['mean', `${summary.meanMs.toFixed(3)}ms`],
        ['p95', `${summary.p95Ms.toFixed(3)}ms`], ['p99', `${summary.p99Ms.toFixed(3)}ms`],
      ]))
    }
    case 'inject': {
      if (!options.operation || !options.mode) return errResult('inject requires --operation and --mode')
      const rule: FailureRule = {
        mode: options.mode, probability: options.probability ?? 1.0,
        ...(options.latencyMs === undefined ? {} : { latencyMs: options.latencyMs }),
        ...(options.errorMessage === undefined ? {} : { errorMessage: options.errorMessage }),
        match: op => op === options.operation,
      }
      try {
        const res = await new FailureInjector({ rules: [rule] }).inject(options.operation, async () => {
          await Bun.write(join(directory, 'inject-test.txt'), 'ok')
          return 'ok'
        })
        return okResult(`inject completed: ${res}`)
      } catch (error) {
        return errResult(error)
      }
    }
  }
}
