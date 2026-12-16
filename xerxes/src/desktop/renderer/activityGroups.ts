// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Block } from './types.js'

export function isGroupedActivity(block: Block, _approvalToolId?: string): boolean {
  if (block.kind === 'notice' && block.planDecision) return false
  return block.kind !== 'user' && block.kind !== 'agent' && block.kind !== 'agents' && block.kind !== 'reflection'
}

export function isDisclosedActivity(blocks: readonly Block[], approvalToolId?: string): boolean {
  return blocks.length > 0 && isGroupedActivity(blocks[0]!, approvalToolId)
    && blocks.some(b => b.kind === 'tools' || b.kind === 'thinking' || b.kind === 'agents' || (b.kind === 'notice' && b.error))
}

export function activityGroupKey(blocks: readonly Block[]): string { return `block:${blocks[0]?.id}` }

export function keyedActivityGroups(blocks: readonly Block[], approvalToolId?: string): { key: string; blocks: Block[] }[] {
  let turn = 'history'
  return groupActivity(blocks, approvalToolId).map(group => {
    if (group[0]?.kind === 'user') turn = `user:${group[0].id}`
    return { key: `${turn}:${activityGroupKey(group)}`, blocks: group }
  })
}

export function groupActivity(blocks: readonly Block[], approvalToolId?: string): Block[][] {
  const groups: Block[][] = []
  let activity: Block[] | null = null, turnActivity: Block[] | null = null
  for (const block of blocks) {
    if (block.kind === 'user') turnActivity = null
    if (block.kind === 'checkpoint' && !activity && turnActivity) { turnActivity.push(block); continue }
    if (isGroupedActivity(block, approvalToolId)) {
      if (!activity) { activity = []; groups.push(activity) }
      activity.push(block)
      turnActivity = activity
    } else { activity = null; groups.push([block]) }
  }
  return groups
}

export function replyEnds(blocks: readonly Block[], turnActive: boolean): ReadonlyMap<number, { readonly text: string; readonly latest: boolean }> {
  const ends = new Map<number, { text: string; latest: boolean }>()
  let parts: string[] = [], last: number | undefined, newest: number | undefined
  const close = () => {
    if (last !== undefined && parts.length) { ends.set(last, { text: parts.join('\n\n'), latest: false }); newest = last }
    parts = []; last = undefined
  }
  for (const block of blocks) {
    if (block.kind === 'user' && !block.contextSummary) close()
    else if (block.kind === 'agent' && !block.streaming && block.text.trim()) { parts.push(block.text.trim()); last = block.id }
  }
  if (!turnActive) close()
  if (newest) ends.get(newest)!.latest = true
  return ends
}

function sameBlockList(a: readonly Block[] | undefined, b: readonly Block[]): boolean {
  if (!a || a.length !== b.length) return false
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false
  return true
}

export function createTranscriptWindow() {
  let history: readonly Block[] = []
  let groups: ReturnType<typeof keyedActivityGroups> = []
  let ends = replyEnds([], false)
  let previousTool: string | undefined
  let previousTail: ReturnType<typeof keyedActivityGroups> = []
  return (blocks: readonly Block[], active: boolean, limit: number, approvalToolId?: string) => {
    let boundary = blocks.length
    if (active) {
      while (boundary > 0) {
        const block = blocks[--boundary]!
        if (block.kind === 'user' && !block.contextSummary) break
      }
    }
    if (history.length !== boundary || history.some((b, i) => b !== blocks[i])) {
      history = blocks.slice(0, boundary)
      ends = replyEnds(history, false)
      groups = keyedActivityGroups(history, approvalToolId)
      previousTool = approvalToolId
    } else if (previousTool !== approvalToolId) {
      groups = keyedActivityGroups(history, approvalToolId)
      previousTool = approvalToolId
    }
    const tail = keyedActivityGroups(blocks.slice(boundary), approvalToolId)
    for (let i = 0; i < tail.length; i++) {
      const prev = previousTail[i], entry = tail[i]!
      if (prev?.key === entry.key && sameBlockList(prev.blocks, entry.blocks)) tail[i] = prev
    }
    previousTail = tail
    const groupCount = groups.length + tail.length
    const hiddenGroupCount = Math.max(0, groupCount - limit)
    const shownGroups = hiddenGroupCount >= groups.length
      ? tail.slice(hiddenGroupCount - groups.length)
      : groups.slice(hiddenGroupCount).concat(tail)
    return { ends, shownGroups, groupCount, hiddenGroupCount }
  }
}
