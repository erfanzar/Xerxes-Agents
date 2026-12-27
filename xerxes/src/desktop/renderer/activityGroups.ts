// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Block } from './types.js'

export function isGroupedActivity(block: Block, _approvalToolId?: string): boolean {
  if (block.kind === 'notice' && block.planDecision) return false
  return block.kind !== 'user' && block.kind !== 'agent' && block.kind !== 'agents' && block.kind !== 'reflection' && block.kind !== 'files'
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

export interface ReplyPrompt { readonly text: string; readonly messageIndex?: number }
export interface ReplyEnd { readonly text: string; readonly latest: boolean; readonly prompt?: ReplyPrompt }

const RESTART_PROMPT = 'Continue after the runtime restart'

// Only a plain typed message can be sent again as-is: images, slash commands, steers and unsent drafts cannot.
function retryPromptOf(block: Extract<Block, { kind: 'user' }>): ReplyPrompt | undefined {
  const text = block.text.trim()
  if (!text || block.contextSummary || block.unsent || block.followUp || block.images?.length || text.startsWith('/') || text === RESTART_PROMPT) return undefined
  return { text: block.text, ...(block.messageIndex !== undefined ? { messageIndex: block.messageIndex } : {}) }
}

export function replyEnds(blocks: readonly Block[], turnActive: boolean): ReadonlyMap<number, ReplyEnd> {
  const ends = new Map<number, { text: string; latest: boolean; prompt?: ReplyPrompt }>()
  let parts: string[] = [], last: number | undefined, newest: number | undefined, prompt: ReplyPrompt | undefined, unanswered = false
  const close = () => {
    if (last !== undefined && parts.length) { ends.set(last, { text: parts.join('\n\n'), latest: false, ...(prompt ? { prompt } : {}) }); newest = last; unanswered = false }
    parts = []; last = undefined
  }
  for (const block of blocks) {
    // A compaction summary sits inside a turn: it neither ends the reply nor replaces its prompt.
    if (block.kind === 'user') { if (!block.contextSummary) { close(); prompt = retryPromptOf(block); unanswered = true } }
    else if (block.kind === 'agent' && !block.streaming && block.text.trim()) { parts.push(block.text.trim()); last = block.id }
  }
  if (!turnActive) close()
  if (newest !== undefined) {
    const end = ends.get(newest)!
    end.latest = true
    // A newer message without a reply (failed or still running) follows this one, so retrying here would drop it.
    if (unanswered) delete end.prompt
  }
  return ends
}

function withoutLatestPrompt(ends: ReadonlyMap<number, ReplyEnd>): ReadonlyMap<number, ReplyEnd> {
  for (const [id, end] of ends) {
    if (!end.latest || !end.prompt) continue
    const next = new Map(ends); next.set(id, { text: end.text, latest: true }); return next
  }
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
  let ends = replyEnds([], false), activeEnds = ends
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
      activeEnds = withoutLatestPrompt(ends)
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
    // While a turn runs, its message follows the newest settled reply, which therefore cannot be retried.
    const head = blocks[boundary], liveTurn = active && head?.kind === 'user' && !head.contextSummary
    return { ends: liveTurn ? activeEnds : ends, shownGroups, groupCount, hiddenGroupCount }
  }
}
