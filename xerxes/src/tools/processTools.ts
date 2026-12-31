// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { stat } from 'node:fs/promises'

import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { localOnlyActive, localOnlyRefusal } from '../runtime/localOnly.js'
import { memoryGuardNote } from '../runtime/memoryGuard.js'
import { ProcessRegistry, sweepProcessGroupAfterExit, terminateProcessSubtree, type ProcessSignal } from '../runtime/processRegistry.js'
import { parseTerminalOutputCursor } from '../runtime/terminalOutput.js'
import type { TerminalRegistry } from '../runtime/terminalRegistry.js'
import type { BoundCommandSandbox, CommandSandboxRunner } from '../security/commandSandbox.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { BackgroundCommandManager, type BackgroundStartResult, MAX_CHECK_WAIT_MS } from './backgroundCommands.js'
import { optionalBoolean, optionalInteger, optionalString, optionalStringArray, requireRange, requiredString } from './inputs.js'
import type { WorkspacePathResolver } from './pathSafety.js'
import { BoundedOutputBuffer, drainStream, PROCESS_GROUPS_AVAILABLE, raceBounded, type StreamDrain } from './processOutput.js'
import { sArr, sBool, sEnum, sInt, sObj, sStr, toolDef } from './schemaKit.js'

export type CommandCompletionWatch = (owner: string, terminalId: string) => { readonly id: string; readonly expiresAt: number }

const DEFAULT_TIMEOUT_MS = 30_000
const DEFAULT_MAX_OUTPUT_CHARS = 20_000
const OUTPUT_SETTLE_MS = 50
const PROC_ID_PROP = sStr('Identifier returned by exec_command run_in_background.')
const MAX_OUTPUT_PROP = sInt('Maximum characters returned per output stream.', { default: DEFAULT_MAX_OUTPUT_CHARS })
const READ_ONLY_CAPS = { concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true } as const

export const MAX_STDIN_CHARS = 1_000_000
/** Batching contract only; the argv/no-shell facts live in the description. */
export const EXEC_COMMAND_GUIDANCE = 'Pass a command name and an args array, never a single shell string. Independent read-only commands (git status, ls) may run concurrently in one round; anything that writes runs alone, so do not batch it with calls that must see its effect.'

export const EXEC_COMMAND_DEFINITION: ToolDefinition = toolDef(
  'exec_command',
  `Run one executable directly from an argv list. There is no shell: \`cmd\` is rejected if it contains whitespace or any of ;&|\`$<>` + `, and each \`args\` entry reaches the program literally, so pipes, redirection, &&, globs, ~ and $VAR do not exist ("*.ts" arrives unexpanded). Filter with the program's own flags; when shell semantics are truly needed, run the interpreter as cmd (the approval gate then sees only that interpreter). Pass a script as \`stdin\` to its interpreter (python3 with ["-"], sh with ["-s"]). Without \`stdin\` the program reads empty input, so a prompting command waits out the timeout: pass non-interactive flags (--yes, --no-pager, CI mode). A non-zero exitCode is a normal successful call, not an exception: read stderr. The call itself fails only for shell syntax in \`cmd\`, a workdir outside the workspace, or cancellation. timeout_ms (default ${DEFAULT_TIMEOUT_MS}, ceiling 120000) does NOT kill the command where the host supports backgrounding: it keeps running and the call returns backgrounded:true with a proc_id for check_command; where no background host exists it kills and returns timedOut:true. Use run_in_background:true for work you know is long, and never \`&\` or nohup. stdout and stderr are each capped at max_output_chars (default ${DEFAULT_MAX_OUTPUT_CHARS}), keeping start and end around a "…[N chars omitted]…" marker with truncated:true. No cwd, env or shell state carries between calls; for a live session (SSH, REPL) use pty_open/pty_write where enabled. Under a command sandbox there is no network, writes go only to the working folder and temp, and pre-existing files cannot change; unsandboxed:true asks the user to run it outside.`,
  {
    cmd: sStr('Executable name or path, without shell syntax.'),
    args: sArr(sStr(), 'Arguments passed directly to the executable.', { default: [] }),
    stdin: sStr('Text written to standard input, e.g. a script for python3 with args ["-"].'),
    unsandboxed: sBool('Run outside the command sandbox (for network access or changing a file that was there when the task started). Asks the user first.', { default: false }),
    workdir: sStr('Workspace-relative working directory.', { default: '.' }),
    description: sStr('Short human description of what the command does (for example "Watch worker 0 for 20 minutes"). Shown to the user in place of the raw command line in the background task list.'),
    timeout_ms: sInt('Foreground wait before the command is backgrounded (ceiling 120000); it is a kill deadline only where no background host exists.', { default: DEFAULT_TIMEOUT_MS }),
    max_output_chars: MAX_OUTPUT_PROP,
    notify_on_completion: sBool('Arrange one model follow-up if this command backgrounds, including timeout adoption. Requires a completion-capable host. The watch expires after 24 hours; the follow-up is limited to 60 seconds. Foreground completion returns normally. Inspect completion_watch or completion_watch_error in the result.', { default: false }),
    run_in_background: sBool('Start the command and return a proc_id at once instead of waiting for it. timeout_ms does not apply — the process runs until it exits or you kill it. Read its output with check_command.', { default: false }),
  },
  ['cmd'],
)

export const CHECK_COMMAND_DEFINITION: ToolDefinition = toolDef(
  'check_command',
  `Read the progress of a background command started by exec_command with run_in_background:true. Returns running, exitCode (null while running), and the output produced since your last check — output is consumed, so successive calls show new work rather than repeating from the start, and an empty stdout on a running process means nothing new, not nothing at all. Only the most recent ~1M characters per stream are retained; droppedOutput:true means a chatty process outran your polling and the earliest output is gone. truncated:true means more is buffered than max_output_chars carried, so call again. Set wait_ms to give a command that is nearly done a chance to finish (ceiling ${MAX_CHECK_WAIT_MS}) rather than returning running:true and being asked again immediately. A finished process stays readable until you kill_command it, so its final output is never lost by checking too late.`,
  { proc_id: PROC_ID_PROP, max_output_chars: MAX_OUTPUT_PROP, wait_ms: sInt('Block up to this long for the process to exit before answering.', { default: 0 }) },
  ['proc_id'],
)

export const KILL_COMMAND_DEFINITION: ToolDefinition = toolDef(
  'kill_command',
  'Stop a background command and stop tracking it. SIGTERM by default so it can shut down cleanly; pass SIGKILL for one that ignores it. signalled:false means the process had already exited on its own, which is not an error. Read any output you still want with check_command first — the buffer is released here. Killing is how a background process ends; anything still running is terminated when the session ends.',
  { proc_id: PROC_ID_PROP, signal: sEnum(['SIGTERM', 'SIGKILL'], 'Signal to deliver.', { default: 'SIGTERM' }) },
  ['proc_id'],
)

export const LIST_COMMANDS_DEFINITION: ToolDefinition = toolDef(
  'list_commands',
  'List background commands this session started that have not been killed, with their proc_id, pid, command line and start time. Use it to recover a proc_id you did not record, or to confirm nothing was left running. A command that already exited stays listed until kill_command releases it, so presence here does not mean it is still running: read its state and output with check_command. Commands from other sessions and PTY sessions (see pty_list) are not included.',
  {},
)

const READ_TERMINAL_OUTPUT_DEFINITION: ToolDefinition = toolDef(
  'read_terminal_output',
  'Read incremental retained output from an owned terminal without consuming another reader’s buffer. Pass the returned cursor to get only subsequent output. droppedChars reports retention gaps. Use run:<run_id> for archived terminals from Runs. This does not wait: use a completion watch instead of polling in a loop.',
  {
    terminal_id: sStr(),
    max_output_chars: sInt(undefined, { minimum: 1, maximum: 200000, default: 20000 }),
    cursor: sObj({ streamId: sStr(), offset: sInt(undefined, { minimum: 0 }) }, ['streamId', 'offset']),
  },
  ['terminal_id'],
)

export interface AutoBackgroundedResult {
  readonly backgrounded: true; readonly command: readonly string[]; readonly cwd: string
  readonly pid: number; readonly procId: string; readonly running: true; readonly timedOut: true
}

export interface ProcessResult {
  readonly command: readonly string[]; readonly cwd: string; readonly exitCode: number
  readonly stderr: string; readonly stdout: string; readonly timedOut: boolean
  readonly truncated: boolean; readonly sandbox?: CommandSandboxRunner
}

export function registerProcessTools(
  registry: ToolRegistry, paths: WorkspacePathResolver, backgroundManager?: BackgroundCommandManager, terminals?: TerminalRegistry, completionWatch?: CommandCompletionWatch,
): void {
  if (terminals) {
    registry.register(READ_TERMINAL_OUTPUT_DEFINITION, (inputs, context) =>
      terminals.readOutput(requiredOwnerSessionId(context.sessionId), requiredString(inputs, 'terminal_id'),
        parseTerminalOutputCursor(inputs.cursor), optionalInteger(inputs, 'max_output_chars', 20000)),
    'default', { concurrencySafe: true, destructive: false, openWorld: false, readOnly: true })
  }
  const background = backgroundManager ?? new BackgroundCommandManager(new ProcessRegistry(), terminals)
  registry.register(EXEC_COMMAND_DEFINITION, async (inputs, context, signal) => {
    const owner = requiredOwnerSessionId(context.sessionId)
    const notify = optionalBoolean(inputs, 'notify_on_completion', false)
    if (notify && context.metadata.goal_turn_human !== true) throw new ValidationError('notify_on_completion', 'requires a direct user turn')
    if (notify && !completionWatch) throw new ValidationError('notify_on_completion', 'is not enabled by this host')
    const sandbox = inputs.unsandboxed === true ? undefined : context.commandSandbox
    if (localOnlyActive() && sandbox === undefined) {
      throw localOnlyRefusal(inputs.unsandboxed === true
        ? 'running a command outside the no-network sandbox'
        : 'running a command, because no sandbox without network is available here')
    }
    const result = await executeCommand(inputs, paths, signal, background, terminals, owner, sandbox)
    if (!notify || !('procId' in result)) return result
    try {
      signal?.throwIfAborted()
      const watch = completionWatch!(owner, result.procId)
      return { ...result, completion_watch: { id: watch.id, expires_at: watch.expiresAt } }
    } catch (error) {
      return { ...result, completion_watch_error: error instanceof Error ? error.message : 'Completion watch could not be created' }
    }
  }, 'default', { concurrencySafe: false, defer: false, destructive: true, openWorld: true, readOnly: false },
  EXEC_COMMAND_GUIDANCE)

  registry.register(CHECK_COMMAND_DEFINITION, async (inputs, context, signal) => background.checkForOwner(
    requiredOwnerSessionId(context.sessionId), requiredString(inputs, 'proc_id'),
    requireRange(optionalInteger(inputs, 'max_output_chars', DEFAULT_MAX_OUTPUT_CHARS), 'max_output_chars', 1, 1_000_000),
    requireRange(optionalInteger(inputs, 'wait_ms', 0), 'wait_ms', 0, MAX_CHECK_WAIT_MS),
    signal, context.wakeSignal,
  ), 'default', READ_ONLY_CAPS)

  registry.register(LIST_COMMANDS_DEFINITION, async (_inputs, context) =>
    ({ processes: background.listForOwner(requiredOwnerSessionId(context.sessionId)) }),
  'default', READ_ONLY_CAPS)

  registry.register(KILL_COMMAND_DEFINITION, async (inputs, context) => background.killForOwner(
    requiredOwnerSessionId(context.sessionId), requiredString(inputs, 'proc_id'), killSignal(optionalString(inputs, 'signal')),
  ), 'default', { concurrencySafe: false, defer: false, destructive: true, openWorld: false, readOnly: false })
}

const HINT_VALUE_CHARS = 120
/** Best-effort argv rewrite for a whole command line sent as `cmd`. Only text for the error; never executed. */
export function argvRewriteHint(command: string): string {
  const line = command.trim(), split = line.search(/\s/)
  if (split < 0) return ''
  const clip = (s: string): string => (s.length > HINT_VALUE_CHARS ? `${s.slice(0, HINT_VALUE_CHARS - 1)}…` : s)
  const unquote = (s: string): string => (s.length >= 2 && (s[0] === '"' || s[0] === "'") && s.at(-1) === s[0] ? s.slice(1, -1) : s)
  const exe = line.slice(0, split), rest = line.slice(split).trim()
  const flag = /^(-\S+)\s+([\s\S]+)$/.exec(rest)
  const args = flag ? [flag[1]!, unquote(flag[2]!.trim())] : [unquote(rest)]
  return ` Use {"cmd":${JSON.stringify(clip(exe))},"args":[${args.map(a => JSON.stringify(clip(a))).join(',')}]}, one array entry per argument.`
}

function requiredOwnerSessionId(sessionId: string | undefined): string {
  if (sessionId === undefined || sessionId.trim() === '') throw new ValidationError('sessionId', 'is required for background command tools')
  return sessionId
}

function killSignal(value: string | undefined): 'SIGKILL' | 'SIGTERM' {
  if (value === undefined || value === 'SIGTERM') return 'SIGTERM'
  if (value === 'SIGKILL') return 'SIGKILL'
  throw new ValidationError('signal', 'must be SIGTERM or SIGKILL', value)
}

export async function executeCommand(
  inputs: JsonObject, paths: WorkspacePathResolver, signal?: AbortSignal, background?: BackgroundCommandManager,
  terminals?: TerminalRegistry, ownerSessionId?: string, sandbox?: BoundCommandSandbox,
): Promise<AutoBackgroundedResult | BackgroundStartResult | ProcessResult> {
  const command = requiredString(inputs, 'cmd')
  if (/\s/.test(command) || /[;&|`$<>]/.test(command)) {
    throw new ValidationError('cmd', `must contain one executable only; pass arguments separately and do not use shell syntax.${argvRewriteHint(command)}`, command)
  }
  const args = optionalStringArray(inputs, 'args'), stdin = optionalString(inputs, 'stdin')
  if (stdin !== undefined && stdin.length > MAX_STDIN_CHARS) {
    throw new ValidationError('stdin', `must be at most ${MAX_STDIN_CHARS} characters; write larger input to a file and pass its path`, `${stdin.length} characters`)
  }
  const workdir = optionalString(inputs, 'workdir') ?? '.', argv = [command, ...args]
  const taskName = optionalString(inputs, 'description')?.replace(/\s+/g, ' ').trim().slice(0, 120) || argv.join(' ').slice(0, 60)
  const timeout = requireRange(optionalInteger(inputs, 'timeout_ms', DEFAULT_TIMEOUT_MS), 'timeout_ms', 1, sandbox?.isolatedCheck ? 900_000 : 120_000)
  const maxOutputChars = requireRange(optionalInteger(inputs, 'max_output_chars', DEFAULT_MAX_OUTPUT_CHARS), 'max_output_chars', 1, 1_000_000)
  const cwd = await paths.resolve(workdir)
  if (!(await isDirectory(cwd))) throw new ValidationError('workdir', 'must refer to an existing workspace directory', workdir)
  if (signal?.aborted) throw new DOMException('Command interrupted before execution.', 'AbortError')

  if (optionalBoolean(inputs, 'run_in_background', false)) {
    if (sandbox?.isolatedCheck) throw new ValidationError('run_in_background', 'not allowed for an isolated check')
    if (background === undefined) throw new ValidationError('run_in_background', 'is not enabled by this host', true)
    if (stdin !== undefined) throw new ValidationError('stdin', 'cannot be combined with run_in_background; write the input to a file and pass its path', true)
    const [startCommand = command, ...startArgs] = sandbox ? sandbox.wrap(argv) : argv
    const startOptions = { command: startCommand, args: startArgs, cwd, name: taskName, ...(sandbox ? { env: sandbox.env } : {}) }
    return ownerSessionId === undefined ? background.start(startOptions) : background.startForOwner(ownerSessionId, startOptions)
  }

  let timedOut = false, child: Bun.Subprocess | undefined, childStartedAt = Date.now(), cancelRequested = false, termination: Promise<void> | undefined
  const requestTermination = (initialSignal: ProcessSignal): void => {
    if (child === undefined || termination !== undefined) return
    termination = terminateProcessSubtree(child, { initialSignal, processGroupLeader: PROCESS_GROUPS_AVAILABLE })
  }
  const cancel = (): void => { cancelRequested = true; requestTermination('SIGTERM') }
  signal?.addEventListener('abort', cancel, { once: true })

  const canAdopt = !sandbox?.isolatedCheck && background !== undefined && ownerSessionId !== undefined
  let requestAdoption: (() => void) | undefined
  const adoption = new Promise<'adopt'>(resolve => { requestAdoption = () => resolve('adopt') })
  const timer = setTimeout(() => { if (canAdopt) { requestAdoption?.(); return }; timedOut = true; requestTermination('SIGTERM') }, timeout)

  const stdoutBuffer = new BoundedOutputBuffer(maxOutputChars * 8, maxOutputChars)
  const stderrBuffer = new BoundedOutputBuffer(maxOutputChars * 8, maxOutputChars)
  let stdoutDrain: StreamDrain | undefined, stderrDrain: StreamDrain | undefined
  let observedExit: number | null = null, adoptedByBackground = false, fallbackExit: number | undefined

  const mirror = ownerSessionId === undefined || sandbox?.isolatedCheck ? undefined : terminals?.open({
    id: `fg_${crypto.randomUUID().replaceAll('-', '').slice(0, 10)}`, kind: 'foreground', ownerSessionId,
    command: argv.join(' ') + (stdin === undefined ? '' : ` < stdin (${stdin.length} chars)`), cwd,
    control: { kill: async sig => { requestTermination(sig) } },
  })
  let appendSink: (text: string) => void = text => mirror?.append(text)

  try {
    childStartedAt = Date.now()
    const proc = Bun.spawn(sandbox ? sandbox.wrap(argv) : argv, {
      cwd, ...(sandbox ? { env: sandbox.isolatedCheck ? sandbox.env : { ...process.env, ...sandbox.env } } : {}),
      stdin: stdin === undefined ? 'ignore' : new TextEncoder().encode(stdin),
      stdout: 'pipe', stderr: 'pipe', ...(PROCESS_GROUPS_AVAILABLE ? { detached: true } : {}),
    })
    child = proc
    if (timedOut || cancelRequested || signal?.aborted) { cancelRequested = true; requestTermination('SIGTERM') }
    stdoutDrain = drainStream(proc.stdout, stdoutBuffer, text => appendSink(text))
    stderrDrain = drainStream(proc.stderr, stderrBuffer, text => appendSink(text))

    const outcome = await Promise.race([proc.exited.then(code => ({ code, kind: 'exit' as const })), adoption.then(kind => ({ code: null, kind }))])
    if (outcome.kind === 'adopt' && background !== undefined && ownerSessionId !== undefined) {
      try {
        const adopted = background.adoptForOwner(
          ownerSessionId,
          { child: proc, command: argv, cwd, drains: [stdoutDrain, stderrDrain], stdout: stdoutBuffer, stderr: stderrBuffer, name: taskName, startedAt: childStartedAt },
          handle => { handle.append(mirror?.handOff() ?? ''); appendSink = text => handle.append(text) },
        )
        adoptedByBackground = true
        mirror?.handOff()
        return { backgrounded: true, timedOut: true, ...adopted }
      } catch {
        timedOut = true; requestTermination('SIGTERM'); fallbackExit = await proc.exited
        observedExit = typeof fallbackExit === 'number' ? fallbackExit : null
      }
    }
    const exitCode: number = outcome.kind === 'exit' ? outcome.code : (fallbackExit ?? 137)
    observedExit = exitCode
    if (sandbox?.isolatedCheck) {
      // A runner can exit zero while a worker still owns its pipes or keeps
      // running. Do not issue a receipt until the foreground group is gone.
      await termination
      await sweepProcessGroupAfterExit(proc)
      await confirmGroupExit(proc.pid)
    }
    await raceBounded(Promise.all([stdoutDrain.done, stderrDrain.done]).then(() => undefined), OUTPUT_SETTLE_MS)

    const stdoutResult = stdoutBuffer.summarize(maxOutputChars), stderrResult = stderrBuffer.summarize(maxOutputChars)
    if (signal?.aborted && !timedOut) {
      const reason = signal.reason instanceof Error ? signal.reason.message : typeof signal.reason === 'string' ? signal.reason : ''
      throw new DOMException([
        `Command interrupted before completion${reason ? ': ' + reason.slice(0, 300) : ''}.`,
        'This is not a successful run; partial output follows.',
        ...(stdoutResult.text ? ['stdout:\n' + stdoutResult.text] : []),
        ...(stderrResult.text ? ['stderr:\n' + stderrResult.text] : []),
        ...(stdoutResult.truncated || stderrResult.truncated ? ['Output truncated.'] : []),
      ].join('\n'), 'AbortError')
    }
    const guardNote = memoryGuardNote(child?.pid, childStartedAt)
    return {
      command: argv, cwd: await paths.relative(cwd), exitCode, stdout: stdoutResult.text,
      stderr: guardNote ? (stderrResult.text ? `${stderrResult.text}\n` : '') + guardNote : stderrResult.text,
      timedOut, truncated: stdoutResult.truncated || stderrResult.truncated,
      ...(sandbox ? { sandbox: sandbox.runner } : {}),
    }
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', cancel)
    if (!adoptedByBackground) { stdoutDrain?.cancel(); stderrDrain?.cancel() }
    mirror?.close(observedExit)
  }
}

async function confirmGroupExit(pid: number): Promise<void> {
  for (let attempt = 0; attempt < 50; attempt++) {
    try { process.kill(-pid, 0) } catch (error) {
      if (error instanceof Error && 'code' in error && error.code === 'ESRCH') return
      // Darwin can return EPERM between SIGKILL and reaping the last group
      // member. Only ESRCH is evidence of exit; a persistent EPERM must fail.
      if (!(error instanceof Error && 'code' in error && error.code === 'EPERM')) throw error
    }
    await Bun.sleep(20)
  }
  throw new Error('The isolated check left a running process')
}

async function isDirectory(path: string): Promise<boolean> {
  try { return (await stat(path)).isDirectory() } catch (error) { if (isMissingFileError(error)) return false; throw error }
}
