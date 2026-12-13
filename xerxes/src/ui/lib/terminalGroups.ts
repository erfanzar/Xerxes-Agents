// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { NocturneState } from '../domain/nocturne.js'
import type { TerminalSummary } from './terminals.js'

export type TerminalGroup = 'failed' | 'interactive' | 'running' | 'succeeded'

export const TERMINAL_GROUP_LABEL: Record<TerminalGroup, string> = { failed: 'FAILED', interactive: 'INTERACTIVE', running: 'RUNNING', succeeded: 'SUCCEEDED' }
export const TERMINAL_GROUP_STATE: Record<TerminalGroup, NocturneState> = { failed: 'failed', interactive: 'needsInput', running: 'working', succeeded: 'done' }

const RANK: Record<TerminalGroup, number> = { running: 0, failed: 1, interactive: 2, succeeded: 3 }
const recency = (entry: TerminalSummary): number => entry.endedAt ?? entry.startedAt ?? 0

export const terminalGroup = (entry: TerminalSummary): TerminalGroup =>
  entry.running ? (entry.kind === 'pty' && entry.canWrite ? 'interactive' : 'running') : entry.exitCode === 0 ? 'succeeded' : 'failed'

export const orderTerminals = (entries: readonly TerminalSummary[]): TerminalSummary[] =>
  [...entries].sort((a, b) => (RANK[terminalGroup(a)] - RANK[terminalGroup(b)]) || (recency(b) - recency(a)))

export function terminalHeading(entries: readonly TerminalSummary[], index: number): string {
  const entry = entries[index]
  if (!entry) return ''
  const group = terminalGroup(entry), prev = entries[index - 1]
  if (prev && terminalGroup(prev) === group) return ''
  return `${TERMINAL_GROUP_LABEL[group]} · ${entries.filter(c => terminalGroup(c) === group).length}`
}
