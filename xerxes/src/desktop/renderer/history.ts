// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { blocksFromStoredMessages } from './blocks.js'
import type { Block } from './types.js'

export interface HistoryPage {
  actions: Array<{ id: string; messages: unknown[]; executions: unknown[]; thinking: unknown[] }>
  before: string | null
  has_more: boolean
}

export function readHistoryPage(value: unknown): HistoryPage | null {
  if (value === undefined) return null
  if (!value || typeof value !== 'object') throw new Error('Invalid history page')
  const page = value as HistoryPage
  if (!Array.isArray(page.actions) || page.actions.length > 100 || typeof page.has_more !== 'boolean' || (page.before !== null && typeof page.before !== 'string') || page.has_more !== Boolean(page.before)) {
    throw new Error('Invalid history cursor')
  }
  const ids = new Set<string>()
  for (const a of page.actions) {
    if (!a || typeof a.id !== 'string' || ids.has(a.id) || !Array.isArray(a.messages) || !Array.isArray(a.executions) || !Array.isArray(a.thinking)) throw new Error('Invalid history action')
    ids.add(a.id)
  }
  return page
}

const MSG_RE = /^(\d+):message$/, TOOL_RE = /^(\d+):tool(?::|$)/

export function historyBlocks(page: HistoryPage, ids = new Map<string, number>()): Block[] {
  const perAction = page.actions.map(action => {
    const msgIdx = MSG_RE.exec(action.id)?.[1]
    const actionMessageIndex = msgIdx !== undefined ? Number(msgIdx) : undefined
    return {
      actionId: action.id,
      blocks: blocksFromStoredMessages(action.messages, { executions: action.executions, thinking: action.thinking }).map((block, index) => {
        const key = `${action.id}:${index}`
        const id = ids.get(key) ?? -(ids.size + 1)
        ids.set(key, id)
        return block.kind === 'user' && actionMessageIndex !== undefined ? { ...block, id, messageIndex: actionMessageIndex } : { ...block, id }
      }),
    }
  })

  const out: Block[] = []
  for (let i = 0; i < perAction.length;) {
    const cur = perAction[i]!, m = MSG_RE.exec(cur.actionId)
    if (m && cur.blocks.some(b => b.kind === 'agent')) {
      let toolEnd = i + 1
      while (toolEnd < perAction.length && TOOL_RE.exec(perAction[toolEnd]!.actionId)?.[1] === m[1]) toolEnd += 1
      if (toolEnd > i + 1) {
        let laterAgent = false
        for (let k = toolEnd; k < perAction.length; k += 1) {
          if (perAction[k]!.blocks.some(b => b.kind === 'user')) break
          if (perAction[k]!.blocks.some(b => b.kind === 'agent')) { laterAgent = true; break }
        }
        if (!laterAgent) {
          out.push(...cur.blocks.filter(b => b.kind === 'thinking'))
          for (let t = i + 1; t < toolEnd; t += 1) out.push(...perAction[t]!.blocks)
          out.push(...cur.blocks.filter(b => b.kind !== 'thinking'))
          i = toolEnd
          continue
        }
      }
    }
    out.push(...cur.blocks)
    i += 1
  }
  return out
}
