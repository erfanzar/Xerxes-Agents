// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SlashExecResponse } from '../../gatewayTypes.js'
import { slashExecText } from '../../lib/slashOutput.js'
import type { SlashRunCtx } from './types.js'

export function renderSlashText(
  transcript: Pick<SlashRunCtx['transcript'], 'page' | 'sys'>,
  response: null | SlashExecResponse | undefined,
  title: string
): boolean {
  const text = slashExecText(response)
  if (!text) return false
  const long = text.length > 180 || text.split('\n').filter(Boolean).length > 2
  long ? transcript.page(text, title) : transcript.sys(text)
  return true
}

/** Execute a command through the Bun daemon's canonical `slash.exec` RPC. */
export function runNativeSlash(ctx: SlashRunCtx, command: string, title?: string): void {
  const normalized = command.trim().replace(/^[/!]+/, '')
  if (!normalized) return ctx.transcript.sys('error: native command is required')
  ctx.gateway.gw
    .request<SlashExecResponse>('slash.exec', { command: normalized, session_id: ctx.sid })
    .then(r => { if (!ctx.stale()) renderSlashText(ctx.transcript, r, title ?? normalized.split(/\s+/, 1)[0] ?? 'Command') })
    .catch(ctx.guardedErr)
}
