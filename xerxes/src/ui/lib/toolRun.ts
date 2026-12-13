// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isToolTrailResultLine, parseToolTrailResultLine, toolTrailParts } from './text.js'
import { spawnRosterFromLine } from './toolStartDisplay.js'

export const TOOL_RUN_MIN = 3
export interface ToolRunSummary { duration: number; slowest: string; slowestDuration: number; tally: string; total: number }
export type ToolRunGroup = { kind: 'row'; line: string } | { kind: 'run'; lines: string[]; summary: ToolRunSummary }

const VERB_ALIASES: Record<string, string> = {
  'apply patch': 'patch', 'create goal': 'goal', 'file edit': 'edit', 'file edit tool': 'edit',
  'get goal': 'goal', 'todo write': 'todo', 'todo write tool': 'todo', 'update goal': 'goal',
}

const succeeded = (line: string): boolean => isToolTrailResultLine(line) && parseToolTrailResultLine(line)?.mark === '✓'

export const toolTrailSeconds = (line: string): number => {
  const parsed = parseToolTrailResultLine(line)
  if (!parsed) return 0
  const v = Number.parseFloat(toolTrailParts(parsed.call).duration)
  return Number.isFinite(v) ? v : 0
}

const verb = (line: string): string => {
  const parsed = parseToolTrailResultLine(line)
  const lower = (parsed ? toolTrailParts(parsed.call).name : line).trim().toLowerCase()
  return VERB_ALIASES[lower] ?? (lower.split(/\s+/)[0] ?? lower)
}

function summarize(lines: string[]): ToolRunSummary {
  const counts = new Map<string, number>()
  let duration = 0, slowest = '', slowestDuration = -1
  for (const line of lines) {
    const k = verb(line)
    counts.set(k, (counts.get(k) ?? 0) + 1)
    const took = toolTrailSeconds(line)
    duration += took
    if (took > slowestDuration) {
      slowestDuration = took
      const parsed = parseToolTrailResultLine(line), parts = parsed ? toolTrailParts(parsed.call) : null
      slowest = parts ? [parts.name, parts.args].filter(Boolean).join(' ') : line
    }
  }
  return { duration, slowest, slowestDuration: Math.max(0, slowestDuration), tally: [...counts].map(([n, c]) => `${n} ×${c}`).join(' · '), total: lines.length }
}

export function groupToolRun(lines: readonly string[], min = TOOL_RUN_MIN): ToolRunGroup[] {
  const groups: ToolRunGroup[] = []
  let run: string[] = []
  const flush = () => {
    if (run.length >= min) groups.push({ kind: 'run', lines: run, summary: summarize(run) })
    else run.forEach(line => groups.push({ kind: 'row', line }))
    run = []
  }
  for (const line of lines) {
    if (succeeded(line)) { run.push(line); continue }
    flush(); groups.push({ kind: 'row', line })
  }
  flush()
  return groups
}

export const toolRunSpawnRoster = (lines: readonly string[]): { extra: number; names: string[] } | null =>
  lines.reduce<{ extra: number; names: string[] } | null>((acc, line) => {
    const next = spawnRosterFromLine(line)
    return next ? { extra: (acc?.extra ?? 0) + next.extra, names: [...new Set([...(acc?.names ?? []), ...next.names])] } : acc
  }, null)

export const collapsedRunHeight = (group: ToolRunGroup): number => {
  if (group.kind === 'row') return 1
  const roster = toolRunSpawnRoster(group.lines)
  return 1 + (roster?.names.length ?? 0) + (roster?.extra ? 1 : 0)
}
