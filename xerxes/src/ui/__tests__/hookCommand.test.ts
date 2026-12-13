// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it, vi } from 'vitest'
import { opsCommands } from '../app/slash/commands/ops.js'
import type { SlashRunCtx } from '../app/slash/types.js'

it.each([
  ['forwards hook inspection and surfaces unavailable hosts', 'hooks', 'list', { warning: 'Shell hook inspection unavailable' }, 'Shell hook inspection unavailable', undefined],
  ['forwards previews and preserves transcript on invalid event', 'hooks', 'preview typo ReadFile', { output: 'error: Hook preview: unknown event' }, '', 'preview'],
  ['forwards event-filtered failure inspection without replacing transcript', 'hooks', 'failures PreToolUse', { output: '' }, undefined, 'failures'],
  ['forwards workspace review without replacing chat history', 'workspaces', 'inspect retained-id', { output: '' }, undefined, undefined],
] as const)('%s', async (_l, name, args, reply, sysText, helpText) => {
  const request = vi.fn(async () => reply), sys = vi.fn(), page = vi.fn()
  const ctx = { sid: 'session', stale: () => false, guardedErr: vi.fn(), gateway: { gw: { request } }, transcript: { sys, page } } as unknown as SlashRunCtx
  const cmd = opsCommands.find(c => c.name === name)!; cmd.run(args, ctx, name)
  if (sysText !== undefined) await vi.waitFor(() => expect(sys).toHaveBeenCalled(), { interval: 2 })
  await vi.waitFor(() => expect(request).toHaveBeenCalledWith('slash.exec', { command: `${name} ${args}`, session_id: 'session' }), { interval: 2 })
  if (sysText) expect(String(sys.mock.calls[0]?.[0])).toContain(sysText)
  if (helpText) expect(cmd.help).toContain(helpText)
  expect(page).not.toHaveBeenCalled()
})
