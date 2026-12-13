// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { PtySessionManager } from '../operators/pty.js'
import { assertNotLocalOnly } from '../runtime/localOnly.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, optionalString, requireRange, requiredString } from './inputs.js'
import { sBool, sInt, sStr, toolDef } from './schemaKit.js'

const DEFAULT_YIELD_MS = 1_000
const MAX_YIELD_MS = 60_000
const DEFAULT_MAX_OUTPUT_CHARS = 4_000
const SESSION_ID_PROP = sStr('Identifier returned by pty_open.')

export const PTY_OPEN_DEFINITION: ToolDefinition = toolDef(
  'pty_open',
  'Open a persistent interactive terminal (a real PTY) running a shell command, and keep it alive across calls. Unlike exec_command, everything carries over: cwd, environment, shell state, and the process itself. This is the right tool for an SSH connection you run many commands on (`ssh user@host`, then keep sending commands with pty_write), a REPL (python, node, psql), or any interactive program. It is the WRONG tool for a one-shot command — use exec_command for that. The command runs through the login shell, so shell syntax is available here (unlike exec_command). Returns session_id plus the output produced within yield_time_ms; a still-running session says so and is polled by writing more (or empty chars). Open at most the sessions you truly use concurrently, and pty_close them when done.',
  {
    command: sStr('Shell command to run in the new terminal (e.g. "ssh user@host").'),
    workdir: sStr('Workspace-relative working directory.', { default: '.' }),
    yield_time_ms: sInt(`How long to wait for initial output before answering (ceiling ${MAX_YIELD_MS}).`, { default: DEFAULT_YIELD_MS }),
    max_output_chars: sInt('Maximum output characters returned; the rest stays buffered for later reads.', { default: DEFAULT_MAX_OUTPUT_CHARS }),
  },
  ['command'],
)

export const PTY_WRITE_DEFINITION: ToolDefinition = toolDef(
  'pty_write',
  'Write to a PTY session opened with pty_open and read what it printed since your last call — output is consumed per call, so successive calls show new work. Send a command as chars ending in "\\n". With no chars at all this is a pure poll. interrupt:true delivers Ctrl+C to the foreground command WITHOUT killing the shell, close_stdin:true sends EOF (^D). Answers after yield_time_ms or first output, whichever first.',
  {
    session_id: SESSION_ID_PROP,
    chars: sStr('Text to type into the terminal; include "\\n" to submit a line.'),
    interrupt: sBool('Send Ctrl+C instead of typing.', { default: false }),
    close_stdin: sBool('Send EOF (^D) after any chars.', { default: false }),
    yield_time_ms: sInt(`How long to wait for output before answering (ceiling ${MAX_YIELD_MS}).`, { default: DEFAULT_YIELD_MS }),
    max_output_chars: sInt('Maximum output characters returned; the rest stays buffered.', { default: DEFAULT_MAX_OUTPUT_CHARS }),
  },
  ['session_id'],
)

export const PTY_CLOSE_DEFINITION: ToolDefinition = toolDef(
  'pty_close',
  'Close a PTY session opened with pty_open: SIGTERM, then SIGKILL after a short grace. Returns the exit code. Sessions still open when your Xerxes session ends are closed automatically.',
  { session_id: SESSION_ID_PROP },
  ['session_id'],
)

export const PTY_LIST_DEFINITION: ToolDefinition = toolDef(
  'pty_list',
  'List PTY sessions this session opened that are still tracked, with session_id, command, running state and exit code. Use it to recover a session_id you did not record.',
  {},
)

function requireOwner(sessionId: string | undefined): string {
  if (sessionId === undefined || sessionId.trim() === '') throw new ValidationError('sessionId', 'is required for PTY session tools')
  return sessionId
}

function ptyBounds(inputs: JsonObject): { readonly yieldTimeMs: number; readonly maxOutputChars: number } {
  return {
    yieldTimeMs: requireRange(optionalInteger(inputs, 'yield_time_ms', DEFAULT_YIELD_MS), 'yield_time_ms', 0, MAX_YIELD_MS),
    maxOutputChars: requireRange(optionalInteger(inputs, 'max_output_chars', DEFAULT_MAX_OUTPUT_CHARS), 'max_output_chars', 1, 1_000_000),
  }
}

export function registerPtyTools(registry: ToolRegistry, manager: PtySessionManager): void {
  registry.register(PTY_OPEN_DEFINITION, async (inputs, context) => {
    assertNotLocalOnly('opening a terminal, which runs outside the no-network sandbox')
    const workdir = optionalString(inputs, 'workdir')
    return manager.createSession(requiredString(inputs, 'command'), {
      ownerSessionId: requireOwner(context.sessionId),
      ...(workdir === undefined ? {} : { workdir }),
      ...ptyBounds(inputs),
    })
  }, 'default', { concurrencySafe: false, defer: true, destructive: true, openWorld: true, readOnly: false },
  'Open one PTY per interactive context (one SSH host, one REPL) and reuse it with pty_write instead of opening a new terminal per command; pty_close when the work is done.')

  registry.register(PTY_WRITE_DEFINITION, async (inputs, context) => {
    const chars = optionalString(inputs, 'chars')
    return manager.writeForOwner(requireOwner(context.sessionId), requiredString(inputs, 'session_id'), {
      ...(chars === undefined ? {} : { chars }),
      interrupt: optionalBoolean(inputs, 'interrupt', false),
      closeStdin: optionalBoolean(inputs, 'close_stdin', false),
      ...ptyBounds(inputs),
    })
  }, 'default', { concurrencySafe: false, defer: true, destructive: false, openWorld: true, readOnly: false })

  registry.register(PTY_CLOSE_DEFINITION, async (inputs, context) =>
    manager.closeForOwner(requireOwner(context.sessionId), requiredString(inputs, 'session_id')),
  'default', { concurrencySafe: false, defer: true, destructive: true, openWorld: false, readOnly: false })

  registry.register(PTY_LIST_DEFINITION, async (_inputs, context) =>
    ({ sessions: manager.listForOwner(requireOwner(context.sessionId)) }),
  'default', { concurrencySafe: true, defer: true, destructive: false, openWorld: false, readOnly: true })
}
