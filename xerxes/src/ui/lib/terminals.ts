// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj, isPlainObject, mapFiltered, num, oneOf, str, trimStr } from '../../client/wireSchema.js'
import type { GatewayRpc } from '../app/interfaces.js'

export interface TerminalSummary {
  canInterrupt: boolean; canKill: boolean; canWrite: boolean; command: string; cwd: string
  endedAt?: number; exitCode: null | number; id: string; kind: 'background' | 'foreground' | 'pty'
  label: string; outputChars: number; pid?: number; running: boolean; startedAt: number
}
export interface TerminalInspection extends TerminalSummary { output: string; outputTruncated: boolean }
export type TerminalAction = 'interrupt' | 'kill' | 'write'

const KINDS = new Set(['background', 'foreground', 'pty'])

function asSummary(value: unknown): null | TerminalSummary {
  if (!isPlainObject(value)) return null
  const id = trimStr(value.id)
  if (!id) return null
  return {
    id,
    kind: oneOf<TerminalSummary['kind']>(value.kind, KINDS, 'foreground'),
    label: str(value.label) ?? str(value.command) ?? id,
    command: str(value.command) ?? '',
    cwd: str(value.cwd) ?? '',
    running: value.running === true,
    exitCode: num(value.exitCode) ?? null,
    startedAt: num(value.startedAt) ?? 0,
    outputChars: num(value.outputChars) ?? 0,
    canWrite: value.canWrite === true,
    canInterrupt: value.canInterrupt === true,
    canKill: value.canKill === true,
    ...compactObj({ pid: typeof value.pid === 'number' ? value.pid : undefined, endedAt: num(value.endedAt) }),
  }
}

export async function listTerminals(rpc: GatewayRpc): Promise<TerminalSummary[]> {
  const res = await rpc<{ error?: string; ok?: boolean; terminals?: unknown }>('terminal.list', {})
  if (res?.ok === false) throw new Error(res.error || 'Unable to list terminals')
  return mapFiltered(res?.terminals, v => asSummary(v) ?? undefined)
    .sort((a, b) => (a.running !== b.running ? (a.running ? -1 : 1) : (b.endedAt ?? b.startedAt) - (a.endedAt ?? a.startedAt)))
}

export async function inspectTerminal(rpc: GatewayRpc, terminalId: string, maxOutputChars = 60_000): Promise<null | TerminalInspection> {
  const res = await rpc<{ error?: string; ok?: boolean; terminal?: unknown }>('terminal.inspect', { terminal_id: terminalId, max_output_chars: maxOutputChars })
  if (res?.ok === false) throw new Error(res.error || 'Unable to inspect terminal')
  const summary = asSummary(res?.terminal)
  if (!summary) return null
  const detail = res?.terminal as Record<string, unknown>
  return { ...summary, output: str(detail.output) ?? '', outputTruncated: detail.outputTruncated === true }
}

export async function controlTerminal(rpc: GatewayRpc, terminalId: string, action: TerminalAction, options: { chars?: string; force?: boolean } = {}): Promise<null | string> {
  try {
    const res = await rpc<{ error?: string; ok?: boolean }>('terminal.control', {
      terminal_id: terminalId, action,
      ...(options.chars === undefined ? {} : { chars: options.chars }),
      ...(options.force ? { signal: 'SIGKILL' } : {}),
    })
    return res?.ok === false ? (res.error?.trim() || 'the daemon rejected the request') : null
  } catch (err) {
    return err instanceof Error && err.message ? err.message : 'request failed'
  }
}

export function terminalAge(entry: TerminalSummary, now: number): string {
  const s = Math.max(0, Math.round(((entry.running ? now : (entry.endedAt ?? now)) - entry.startedAt) / 1_000))
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  return m < 60 ? `${m}m ${s % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`
}

export const terminalState = (entry: TerminalSummary): 'exited' | 'failed' | 'running' =>
  entry.running ? 'running' : entry.exitCode === 0 || entry.exitCode === null ? 'exited' : 'failed'
