// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute, relative, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'

import { NativeEvaluationAgent } from './harness.js'
import { createEvaluationIsolation, type EvaluationIsolation } from './isolation.js'
import type {
  EvaluationSessionPort,
  EvaluationSessionPortFactory,
  EvaluationTransportContext,
  EvaluationTurnResult,
} from './types.js'

export interface StandardSuiteCliOptions {
  readonly help: boolean
  readonly keyword: string | undefined
  readonly profileSourceDirectory: string | undefined
  readonly runRoot: string
  readonly transportModule: string | undefined
  readonly verbose: boolean
}

export interface StandardSuiteCliDependencies {
  readonly createIsolation?: (options: Parameters<typeof createEvaluationIsolation>[0]) => Promise<EvaluationIsolation>
  readonly createSessionPort?: EvaluationSessionPortFactory
  readonly write?: (text: string) => void | Promise<void>
  readonly writeError?: (text: string) => void | Promise<void>
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function errorName(error: unknown): string {
  return error instanceof Error && error.name ? error.name : 'Error'
}

export function requiredArgument(value: string | undefined, name: string): string {
  if (typeof value !== 'string' || !value.trim() || value.startsWith('-')) {
    throw new TypeError(`${name} requires a non-empty value`)
  }
  return value.trim()
}

export function requiredText(value: string, label: string): string {
  const text = value.trim()
  if (!text) throw new Error(`${label} must not be empty`)
  return text
}

export function requiredDirectory(value: string, label: string): string {
  return resolve(requiredText(value, label))
}

export function positiveInteger(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new Error(`${label} must be a positive integer`)
  return value
}

export function nonNegativeInteger(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${label} must be a non-negative integer`)
  return value
}

export function integerInRange(value: number, name: string, minimum: number, maximum: number): number {
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
    throw new Error(`${name} must be an integer from ${minimum} to ${maximum}`)
  }
  return value
}

export function safeChildPath(parent: string, child: string, errorPrefix: string): string {
  const candidate = resolve(parent, child)
  const fromParent = relative(parent, candidate)
  if (!fromParent || fromParent === '..' || fromParent.startsWith(`..${sep}`) || fromParent.startsWith('../') || isAbsolute(fromParent)) {
    throw new Error(`${errorPrefix}: ${child}`)
  }
  return candidate
}

export async function loadSessionPortFactory(modulePath: string): Promise<EvaluationSessionPortFactory> {
  const absolutePath = resolve(process.cwd(), modulePath.trim())
  const loaded: unknown = await import(pathToFileURL(absolutePath).href)
  if (!isRecord(loaded) || typeof loaded.createEvaluationSessionPort !== 'function') {
    throw new TypeError(`${absolutePath} must export createEvaluationSessionPort(context)`)
  }
  return loaded.createEvaluationSessionPort as EvaluationSessionPortFactory
}

export function assertSessionPort(value: unknown): asserts value is EvaluationSessionPort {
  if (
    !isRecord(value)
    || !['approve', 'close', 'reset', 'start', 'submit'].every(m => typeof value[m] === 'function')
    || (value.getCompactionCount !== undefined && typeof value.getCompactionCount !== 'function')
  ) {
    throw new TypeError('createEvaluationSessionPort(context) must return an EvaluationSessionPort')
  }
}

export function cliWriters(deps: { readonly write?: (t: string) => void | Promise<void>; readonly writeError?: (t: string) => void | Promise<void> }): {
  readonly write: (t: string) => void | Promise<void>
  readonly writeError: (t: string) => void | Promise<void>
} {
  return {
    write: deps.write ?? (text => { process.stdout.write(text) }),
    writeError: deps.writeError ?? (text => { process.stderr.write(text) }),
  }
}

export function parseStandardSuiteCliOptions(
  args: readonly string[],
  defaultRunRoot = resolve(process.cwd(), '.xerxes', 'evaluations'),
  extraBoolFlag?: string,
): StandardSuiteCliOptions & { readonly extraFlag: boolean } {
  let help = false, verbose = false, extraFlag = false
  let keyword: string | undefined, profileSourceDirectory: string | undefined, transportModule: string | undefined
  let runRoot = defaultRunRoot
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === '--help' || arg === '-h') help = true
    else if (arg === '--verbose' || arg === '-v') verbose = true
    else if (extraBoolFlag !== undefined && arg === extraBoolFlag) extraFlag = true
    else if (arg === '--keyword' || arg === '-k') keyword = requiredArgument(args[++i], arg)
    else if (arg === '--profile-dir') profileSourceDirectory = requiredArgument(args[++i], arg)
    else if (arg === '--run-root') runRoot = resolve(requiredArgument(args[++i], arg))
    else if (arg === '--transport') transportModule = requiredArgument(args[++i], arg)
    else throw new TypeError(`unknown argument: ${String(arg)}`)
  }
  return { help, keyword, profileSourceDirectory, runRoot, transportModule, verbose, extraFlag }
}

export async function createAgentForContext(
  context: EvaluationTransportContext,
  factory: EvaluationSessionPortFactory,
): Promise<{ readonly agent: NativeEvaluationAgent; readonly port: EvaluationSessionPort }> {
  const port = await factory(context)
  assertSessionPort(port)
  const agent = new NativeEvaluationAgent({
    start: { homeDirectory: context.homeDirectory, permissionMode: 'accept-all', workspaceDirectory: context.workspaceDirectory },
    transport: port,
  })
  return { agent, port }
}

export function formatVerboseStep(
  taskName: string,
  prompt: string,
  result: EvaluationTurnResult,
  promptLimit: number,
  textLimit: number,
): string {
  return [
    `    · [${taskName}] ${JSON.stringify(prompt.slice(0, promptLimit))}`,
    `        -> ${JSON.stringify(result.text.slice(0, textLimit))}  (tools=${JSON.stringify(result.tools)}, ${(result.latencyMs / 1_000).toFixed(1)}s)`,
  ].join('\n') + '\n'
}

export async function runStandardSuiteCli(config: {
  readonly args: readonly string[]
  readonly dependencies: StandardSuiteCliDependencies
  readonly label: string
  readonly usage: string
  readonly parse: (args: readonly string[]) => StandardSuiteCliOptions
  readonly execute: (
    options: StandardSuiteCliOptions,
    agent: NativeEvaluationAgent,
    context: EvaluationTransportContext,
    write: (text: string) => void | Promise<void>,
  ) => Promise<boolean>
}): Promise<number> {
  const { write, writeError } = cliWriters(config.dependencies)
  let options: StandardSuiteCliOptions
  try {
    options = config.parse(config.args)
  } catch (error) {
    await writeError(`${config.label}: ${errorMessage(error)}\n\n${config.usage}\n`)
    return 2
  }
  if (options.help) { await write(`${config.usage}\n`); return 0 }
  if (config.dependencies.createSessionPort === undefined && options.transportModule === undefined) {
    await writeError(`${config.label}: --transport <module> is required\n\n${config.usage}\n`)
    return 2
  }
  const createIsolation = config.dependencies.createIsolation ?? createEvaluationIsolation
  let isolation: EvaluationIsolation | undefined
  try {
    isolation = await createIsolation({
      rootDirectory: options.runRoot,
      ...(options.profileSourceDirectory === undefined ? {} : { profileSourceDirectory: options.profileSourceDirectory }),
    })
    const context: EvaluationTransportContext = {
      homeDirectory: isolation.homeDirectory,
      runDirectory: isolation.runDirectory,
      workspaceDirectory: isolation.workspaceDirectory,
    }
    const factory = config.dependencies.createSessionPort ?? await loadSessionPortFactory(requiredArgument(options.transportModule, '--transport'))
    const { agent } = await createAgentForContext(context, factory)
    return (await config.execute(options, agent, context, write)) ? 0 : 1
  } catch (error) {
    await writeError(`${config.label}: ${errorMessage(error)}\n`)
    return 1
  } finally {
    if (isolation !== undefined) await isolation.cleanup()
  }
}
