// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { buildBootstrapSystemPrompt } from '../src/runtime/bootstrap.js'

const tool = (name: string, properties: Readonly<Record<string, unknown>>, required: readonly string[]) => ({
  type: 'function', function: { name, description: `Test definition for ${name}.`, parameters: { type: 'object', properties, required } },
})

test('bootstrap prompt retains guidance only for the supplied terminal, mode, and memory tools', () => {
  const prompt = buildBootstrapSystemPrompt({ cwd: '/workspace', date: '2026-07-13 Sunday', model: 'gpt-4o', platform: 'darwin' }, '', [
    tool('exec_command', { cmd: { type: 'string' }, args: { type: 'array', items: { type: 'string' } } }, ['cmd']),
    tool('write_stdin', { session_id: { type: 'string' } }, ['session_id']),
    tool('close_terminal_session', { session_id: { type: 'string' } }, ['session_id']),
    tool('agent_memory_read', { namespace: { type: 'string' }, path: { type: 'string' } }, ['namespace', 'path']),
    tool('SetInteractionModeTool', { mode: { type: 'string' } }, ['mode']),
  ])
  for (const s of [
    '# Tools available this turn\n- exec_command, write_stdin, close_terminal_session, agent_memory_read, SetInteractionModeTool',
    'exec_command uses direct argv: cmd is one executable and each argument belongs in args',
    'Poll or interact with a live terminal session through write_stdin.',
    'Close terminal sessions with close_terminal_session',
    '- objective: hard-goal loop for measurable outcomes.',
    'SetInteractionModeTool schedules a mode for the next user turn',
    'Do not final-answer in objective mode while acceptance criteria are unmet',
    '`<persisted-output>` envelope carrying a bounded preview',
    'absolute path of the full output on disk',
    'successful result, not a failure',
  ]) expect(prompt).toContain(s)
  for (const s of ['"required":["cmd"]', 'stored in project agent memory', 'apply_patch']) expect(prompt).not.toContain(s)
})
