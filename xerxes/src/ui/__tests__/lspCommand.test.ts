// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it, vi } from 'vitest'
import { opsCommands } from '../app/slash/commands/ops.js'
import type { SlashRunCtx } from '../app/slash/types.js'

it.each([
  ['inspects LSP through the active session without replacing the conversation', 'session', 'status', 'Language servers · fixture · idle', 'status'],
  ['forwards host release through the active session without replacing chat', 'selected', 'release typescript', 'Language server host released', undefined],
] as const)('%s', async (_l, sid, args, output, helpText) => {
  const request = vi.fn(async () => ({ output })), page = vi.fn(), cmd = opsCommands.find(c => c.name === 'lsp')!
  cmd.run(args, { sid, stale: () => false, guardedErr: vi.fn(), gateway: { gw: { request } }, transcript: { sys: vi.fn(), page } } as unknown as SlashRunCtx, 'lsp')
  await vi.waitFor(() => expect(request).toHaveBeenCalledWith('slash.exec', { command: `lsp ${args}`, session_id: sid }), { interval: 2 })
  expect(page).not.toHaveBeenCalled()
  if (helpText) expect(cmd.help).toContain(helpText)
})
