// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export function parseTodoList(text: string): readonly Record<string, unknown>[] {
  const items: Record<string, unknown>[] = []
  for (const line of text.split('\n')) {
    const m = /^\s*(\d+)\.\s+\[([ x~])\]\s+(.*\S)\s*$/.exec(line)
    if (m) items.push({ content: m[3], id: `todo-${m[1]}`, status: m[2] === 'x' ? 'completed' : m[2] === '~' ? 'in_progress' : 'pending' })
  }
  return items
}

export function latestTodosFromExecutions(executions: readonly unknown[]): readonly Record<string, unknown>[] | undefined {
  for (let i = executions.length - 1; i >= 0; i--) {
    const row = executions[i]
    if (!isRecord(row) || row.name !== 'TodoWriteTool' || row.permitted === false || row.error) continue
    const result = row.result ?? row.return_value
    if (typeof result === 'string') return parseTodoList(result)
  }
  return undefined
}

export const todosFromExecutions = (executions: readonly unknown[]): readonly Record<string, unknown>[] => latestTodosFromExecutions(executions) ?? []
