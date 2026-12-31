// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstatSync, realpathSync } from 'node:fs'
import { isAbsolute, join, resolve } from 'node:path'
import { factoryArgv, factoryPathKey, isFactoryEdit, isFactoryLocked } from '../client/factory.js'
import { errorMessage } from '../core/parse.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import type { LlmClient } from '../llms/client.js'
import type { RunSafetyPort } from '../runtime/runSafety.js'
import type { BoundaryPermissionPort } from '../security/dataBoundary.js'
import { redactString } from '../security/redact.js'
import type { PermissionMode, ToolPolicy } from '../streaming/permissions.js'
import { parsePatch } from '../tools/applyPatchTool.js'
import { isEnoent, WorkspacePathResolver } from '../tools/pathSafety.js'
import { sArr, sStr, toolDef } from '../tools/schemaKit.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../types/toolCalls.js'
import type { DaemonSession } from './runtime.js'
import { ignoredTargets } from './factoryCarry.js'
import { inNewFolder, isFactoryCheckControlPath } from './factoryChecks.js'

export interface FactoryWorkerUsage {
  readonly calls: number
  readonly inputTokens: number
  readonly outputTokens: number
  readonly complete: boolean
  readonly estimatedUsd?: number
}

/** `path` is set only when the owner could unlock that file. */
export interface FactoryRefusal { readonly reason: string; readonly path?: string }

/** Host capability for one ephemeral turn. Never recover this from session metadata or tool input. */
export interface FactoryWorkerControl {
  readonly role: 'scout' | 'planner' | 'critic' | 'builder' | 'verifier' | 'reviewer' | 'discussion'
  readonly owner: DaemonSession
  readonly command?: readonly string[]
  readonly onDispatch?: () => void | Promise<void>
  readonly record?: (result: string) => void
  readonly protectedPaths?: readonly string[]
  /** Locked files the owner approved for this build, by exact path. */
  readonly edits?: readonly string[]
  /** Folders the project had before this build. Manifests may be created in any other folder. */
  readonly folders?: ReadonlySet<string>
  /** What the checkout started from, with the owner's uncommitted files. */
  readonly tree?: string
  /** Told about every refused write, so the coordinator can ask the owner instead of guessing. */
  readonly onRefused?: (refusal: FactoryRefusal) => void
  /** Outside the checkout. Compilers keep their work here between checks of one job. */
  readonly cacheFolder?: string
  readonly timeoutMs?: number
  /** The owner approved ports on this computer and GPU shaders for this job's checks. */
  readonly localAccess?: boolean
  readonly onUsage?: (usage: FactoryWorkerUsage) => void
}

const READS = new Set(['ReadFile', 'ListDir', 'GlobTool', 'GrepTool', 'FileOutlineTool'])
const INSTALLED = new Set(['node_modules', '.venv', 'venv', 'site-packages'])
const WRITES = new Set(['WriteFile', 'FileEditTool', 'ApplyPatchTool'])
/** Long enough for a cold build of a real project. A stop or an expired window still ends it at once. */
export const FACTORY_CHECK_TIMEOUT_MS = 900_000
const BUILDER_OUTPUT = 12_000
const CHECK = toolDef('exec_command', 'Run the specified verification command once, in the foreground sandbox. Copy its exact executable and argument list.',
  { cmd: sStr(), args: sArr(sStr()) }, ['cmd', 'args'])
const TRY = toolDef('exec_command', 'Run one of the project\'s own test, build, type-check or lint commands to check your work, for example cmd "cargo" with args ["test","--test","server"], or cmd "bun" with args ["test","tests/app.test.ts"]. It runs offline with the project read-only; only the temporary and build cache folders are writable. No shell, pipes, installs or other programs. Returns the exit code and output. This is for your own feedback: the host runs the approved checks again after you finish.',
  { cmd: sStr('The runner, such as cargo, bun, npm, vitest, pytest, go or make.'), args: sArr(sStr()) }, ['cmd', 'args'])

class Refused extends Error {
  constructor(message: string, readonly path?: string) { super(message) }
}

/** The approved argv form for a structured call, or nothing if a check could never run it. */
function builderCommand(args: JsonObject): string[] | undefined {
  const list = args.args ?? []
  if (typeof args.cmd !== 'string' || !Array.isArray(list) || !list.every((arg): arg is string => typeof arg === 'string')) return
  const argv = [args.cmd, ...list]
  // Go through the owner's own command grammar, so the builder can never run anything a brief could not ask for.
  const parsed = factoryArgv(argv.map(arg => /[ ']/.test(arg) ? `"${arg}"` : arg).join(' '))
  return parsed && parsed.length === argv.length && parsed.every((arg, i) => arg === argv[i]) ? parsed : undefined
}

function fileTargets({ name, arguments: args }: ToolCall['function']): string[] {
  if (name === 'ApplyPatchTool') {
    if (typeof args.patch !== 'string') throw new Error('Missing patch')
    return parsePatch(args.patch).operations.flatMap(op => op.kind === 'update' && op.moveTo !== undefined ? [op.filePath, op.moveTo] : [op.filePath])
  }
  const target = name === 'ListDir' ? args.directory_path ?? '.' : name === 'GlobTool' || name === 'GrepTool' ? args.path ?? '.' : args.file_path
  if (typeof target !== 'string') throw new Error('Missing workspace path')
  const glob = name === 'GlobTool' ? args.pattern : name === 'GrepTool' ? args.glob : undefined
  if (typeof glob === 'string' && !relativeTarget(glob)) throw new Error('Invalid factory glob')
  return [target]
}

const relativeTarget = (path: string): boolean => !!path.trim() && !isAbsolute(path) && !/^[\\/]|[:\0]/.test(path) && !path.split(/[\\/]/).includes('..')

function writeParts(target: string): string[] {
  if (!relativeTarget(target) || /[\\\r\n]/.test(target) || target.length > 4_096) throw new Refused(`Use a path relative to the project root, such as "src/app.ts". "${target.slice(0, 200)}" is outside this checkout.`)
  const parts = target.split('/').filter(part => part && part !== '.')
  if (!parts.length || parts.length > 64) throw new Error('Invalid build write path')
  return parts
}

function writeKey(part: string): string {
  const key = factoryPathKey(part)
  if (!key || /[\\/:\0]/.test(key)) throw new Error('Invalid build write path')
  return key
}

// Permission policy is synchronous. Walk the existing components without
// dereferencing links, and repeat at dispatch after awaits in approvals/hooks.
function assertUnaliasedWrite(cwd: string, parts: readonly string[]): void {
  if (!lstatSync(cwd).isDirectory()) throw new Error('Build writes require a real checkout directory')
  let current = realpathSync(cwd)
  for (const [index, part] of parts.entries()) {
    const next = join(current, part)
    const last = index === parts.length - 1
    try {
      const info = lstatSync(next)
      if (last ? (!info.isFile() || info.nlink !== 1) : !info.isDirectory()) throw new Error('Build writes cannot follow aliases or special files')
    } catch (error) {
      if (isEnoent(error)) break
      throw error
    }
    current = next
  }
  if (realpathSync(current) !== current) throw new Error('Build writes cannot follow aliases')
}

/** Models often quote the full path they saw in the request. Map it onto the same file in this checkout. */
function insideCheckout(roots: readonly string[], target: string): string {
  for (const root of roots) {
    if (target === root) return '.'
    if (target.startsWith(root + '/')) return target.slice(root.length + 1)
  }
  return target
}

const PATH_FIELDS = ['file_path', 'directory_path', 'path'] as const
function relativeCall<T extends Pick<ToolCall, 'function'>>(roots: readonly string[], call: T): T {
  const { name, arguments: args } = call.function
  const changed: JsonObject = {}
  for (const field of PATH_FIELDS) {
    const value = args[field]
    if (typeof value === 'string' && insideCheckout(roots, value) !== value) changed[field] = insideCheckout(roots, value)
  }
  if (name === 'ApplyPatchTool' && typeof args.patch === 'string') {
    // Only header lines name files. Never rewrite the patch's content.
    const patch = args.patch.replace(/^(\*\*\* (?:Add File|Update File|Delete File|Move to): |(?:---|\+\+\+) )(\/.*)$/gm, (_line, header: string, path: string) => header + insideCheckout(roots, path))
    if (patch !== args.patch) changed.patch = patch
  }
  return Object.keys(changed).length ? { ...call, function: { name, arguments: { ...args, ...changed } } } : call
}

function writeTargetGuard(cwd: string, paths: readonly string[], edits: readonly string[], folders?: ReadonlySet<string>) {
  const protectedKeys = new Set<string>(), protectedAncestors = new Set<string>()
  const allowedKeys = new Set(edits.map(path => writeParts(path).map(writeKey).join('/')))
  for (const path of paths) {
    const parts = writeParts(path).map(writeKey)
    if (allowedKeys.has(parts.join('/'))) continue
    for (let i = 1; i < parts.length; i++) protectedAncestors.add(parts.slice(0, i).join('/'))
    protectedKeys.add(parts.join('/'))
  }
  return (fn: ToolCall['function']): string[] => {
    const targets = fileTargets(fn)
    for (const target of targets) {
      if (!relativeTarget(target)) throw new Refused(`Use a path relative to the project root. "${target.slice(0, 200)}" is outside this checkout.`)
      if (!WRITES.has(fn.name)) continue
      const parts = writeParts(target), keys = parts.map(writeKey), key = keys.join('/'), shown = parts.join('/')
      if (keys.some(isFactoryLocked)) throw new Refused(`"${shown}" holds repository settings, credentials or agent instructions. A build can never change it. Solve this without that file.`)
      // Ignored by Git, so a change here would shape the checks without ever showing in the patch.
      if (keys.some(k => INSTALLED.has(k))) throw new Refused(`"${shown}" is an installed dependency. The build cannot change it, and it would not be part of the patch. Change the project's own code instead.`)
      const locked = isFactoryCheckControlPath(key) && !inNewFolder(key, folders) ? 'It decides how the checks run'
        : protectedAncestors.has(key) || keys.some((_key, i) => protectedKeys.has(keys.slice(0, i + 1).join('/'))) ? 'It is an existing test or check definition' : ''
      if (locked && !allowedKeys.has(key)) {
        throw new Refused(`"${shown}" is locked. ${locked} and is not on the approved list of files to change. Prefer a solution without it, such as a new test file. If the task cannot be done otherwise, finish everything else, then end your final answer with the line NEEDS FILE: ${shown}`, shown)
      }
      assertUnaliasedWrite(cwd, parts)
    }
    return targets
  }
}

function exactCommand(args: JsonObject, command: readonly string[]): boolean {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return false
  const argv = args.args === undefined ? [] : args.args
  return !!command[0] && args.cmd === command[0] && Object.keys(args).every(k => k === 'cmd' || k === 'args')
    && Array.isArray(argv) && argv.length === command.length - 1 && command.slice(1).every((arg, i) => arg === argv[i])
}

interface WorkerPorts {
  readonly permitted: () => readonly ToolDefinition[]
  readonly permissionMode: () => PermissionMode
  readonly delegate: ToolExecutor | undefined
  readonly policy: ToolPolicy | undefined
  readonly boundary: BoundaryPermissionPort | undefined
  readonly safety: RunSafetyPort | undefined
}

/** The policy gate runs before approvals. Recheck the effective call at dispatch too:
 * neither a stale schema, a permission grant nor a hook can expand the role. */
export function factoryWorkerTools(control: FactoryWorkerControl, cwd: string, signal: AbortSignal, ports: WorkerPorts) {
  const { permitted, permissionMode, delegate, policy, boundary, safety } = ports
  const paths = new WorkspacePathResolver(cwd)
  const checkedTargets = writeTargetGuard(cwd, control.protectedPaths ?? [], control.edits ?? [], control.folders)
  // The checkout first: on most hosts it lives inside the owner's own folder.
  const roots = [cwd, realpathSync(cwd), control.owner.cwd]
  const localize = <T extends Pick<ToolCall, 'function'>>(call: T): T => relativeCall(roots, call)
  // Keyed by the exact call: a denial's reason must never answer for a different one.
  const refusals = new WeakMap<ToolCall['function'], string>()
  const builder = control.role === 'builder'
  const sandboxed = () => safety?.commandSandbox()?.isolatedCheck === true
  const command = [...(control.command ?? [])], timeoutMs = Math.min(control.timeoutMs ?? FACTORY_CHECK_TIMEOUT_MS, FACTORY_CHECK_TIMEOUT_MS)
  let check: ToolCall['function'] | 'finished' | undefined
  const admits = (name: string) => {
    if (READS.has(name)) return control.role !== 'verifier'
    if (permissionMode() === 'plan') return false
    if (builder) return WRITES.has(name) || (name === 'exec_command' && sandboxed())
    return control.role === 'verifier' && name === 'exec_command' && check !== 'finished' && !!command[0] && sandboxed()
  }
  const refreshTools = () => check ? [] : permitted().filter(t => admits(t.function.name)).map(t => t.function.name === 'exec_command' ? builder ? TRY : CHECK : t)
  const allowed = (name: string, agentId?: string) => admits(name) && policy?.check(name, agentId) !== 'deny'
    && permitted().some(t => t.function.name === name)
  const dataBoundary: BoundaryPermissionPort = {
    toolDisposition(original, agentId) {
      const call = localize(original)
      if (builder && call.function.name === 'exec_command') {
        if (!builderCommand(call.function.arguments)) {
          refusals.set(original.function, 'Only the project\'s own test, build, type-check and lint commands can run here, one at a time and without extra options. Use ReadFile, GrepTool or ListDir to look at files.')
          return 'deny'
        }
      } else if (call.function.name === 'exec_command') {
        // Reserve before approval, not after execution: a batch cannot prompt
        // twice or override a denial by repeating a call (even with the same id).
        if (check || !exactCommand(call.function.arguments, command)) return 'deny'
        check = call.function
      } else {
        try { checkedTargets(call.function) } catch (error) {
          const reason = errorMessage(error), path = error instanceof Refused ? error.path : undefined
          refusals.set(original.function, reason)
          control.onRefused?.({ reason, ...(path !== undefined && isFactoryEdit(path) ? { path } : {}) })
          return 'deny'
        }
      }
      return boundary?.toolDisposition(call, agentId)
    },
    reason: (call, agentId) => refusals.get(call.function) ?? boundary?.reason(localize(call), agentId),
  }
  const toolExecutor: ToolExecutor = {
    async execute(original, context, execSignal) {
      const call = localize(original)
      const { name, arguments: args } = call.function
      if (!delegate || !allowed(name, context.agentId)) throw new Error('Tool unavailable to this factory worker')
      signal.throwIfAborted()
      if (name !== 'exec_command') {
        // The owner boundary evaluates relative paths in the original project.
        // A worktree alias must not change what an approved path denotes.
        const root = await paths.resolve('.')
        for (const target of checkedTargets(call.function)) {
          const physical = await paths.recheck(await paths.resolve(target))
          if (physical !== resolve(root, target)) throw new Error('Build paths cannot follow aliases')
        }
        if (WRITES.has(name)) {
          const [ignored] = await ignoredTargets(root, checkedTargets(call.function), control.tree)
          if (ignored) throw new Error(`"${ignored}" is ignored by Git, so it would never reach the owner's project. Put the file somewhere Git tracks.`)
          checkedTargets(call.function)
        }
        signal.throwIfAborted()
        return delegate.execute(call, context, execSignal)
      }
      const commandSandbox = safety?.commandSandbox()
      if (builder) {
        const argv = builderCommand(args)
        if (!commandSandbox?.isolatedCheck || !argv) throw new Error('Only sandboxed project checks can run here')
        execSignal?.throwIfAborted()
        const invocation = { ...call, function: { name, arguments: { cmd: argv[0]!, args: argv.slice(1), timeout_ms: FACTORY_CHECK_TIMEOUT_MS, max_output_chars: BUILDER_OUTPUT } } }
        return redactString(await delegate.execute(invocation, { ...context, commandSandbox }, execSignal ? AbortSignal.any([signal, execSignal]) : signal))
      }
      if (!commandSandbox?.isolatedCheck || check !== original.function || !exactCommand(args, command)) throw new Error('Build verification requires the exact sandboxed command')
      check = 'finished'
      // Keep the receipt on the host. Only bounded, redacted evidence from the
      // coordinator is available for review; do not loop raw output into a model.
      try { await control.onDispatch?.() } catch { throw new Error('Could not save the verification dispatch checkpoint') }
      signal.throwIfAborted()
      execSignal?.throwIfAborted()
      const deadline = AbortSignal.any([signal, ...(execSignal ? [execSignal] : []), AbortSignal.timeout(timeoutMs + 30_000)])
      const invocation = { ...call, function: { name, arguments: { cmd: command[0]!, args: command.slice(1), timeout_ms: timeoutMs } } }
      const result = await delegate.execute(invocation, { ...context, commandSandbox }, deadline).catch(() => {
        throw new Error('The isolated check could not complete')
      })
      deadline.throwIfAborted()
      control.record?.(result)
      return 'The host recorded the check result. Do not retry.'
    },
  }
  const workerPolicy: ToolPolicy = { check: (name, agentId) => allowed(name, agentId) ? 'allow' : 'deny' }
  // Auto mode asks before touching the owner's untracked files. This is a disposable copy
  // and every target has already passed the guard above, so there is nothing of theirs to protect.
  const runSafety: RunSafetyPort | undefined = safety && builder ? {
    toolDisposition: call => WRITES.has(call.function.name) ? 'allow' : safety.toolDisposition(call),
    commandSandbox: () => safety.commandSandbox(),
    approved: call => safety.approved(call),
  } : safety
  return { refreshTools, policy: workerPolicy, dataBoundary, toolExecutor, ...(runSafety ? { runSafety } : {}) }
}

/** Issues the one approved command and nothing else. Running a check needs no judgement,
 * so no model is asked: it still passes the ordinary policy, hook, approval and sandbox path. */
export function factoryVerifierClient(command: readonly string[]): LlmClient {
  let issued = false
  return {
    async *stream() {
      if (issued) { yield { content: 'Done', finishReason: 'stop' }; return }
      issued = true
      yield { toolCalls: [{ id: crypto.randomUUID(), type: 'function', function: { name: 'exec_command', arguments: { cmd: command[0] ?? '', args: command.slice(1) } } }], finishReason: 'tool_calls' }
    },
  }
}
