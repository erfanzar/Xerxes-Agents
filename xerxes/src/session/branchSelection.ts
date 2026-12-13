// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isCompactionSummaryMessage } from '../context/compressor.js'

export interface BranchTurnSelection { readonly messageCount: number; readonly turnCount: number }

const isRecord = (v: unknown): v is Readonly<Record<string, unknown>> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isStandaloneUserTurn = (m: Readonly<Record<string, unknown>> | undefined): boolean =>
  m?.role === 'user' && !isCompactionSummaryMessage(m) && m.origin !== 'harness'
const incompleteTurn = (sel: number, cur: number, detail = 'tool activity or the final response is incomplete'): Error =>
  new Error(`retained user turn ${sel} is incomplete (turn ${cur}: ${detail})`)

export function selectBranchTurn(messages: readonly Readonly<Record<string, unknown>>[], turn: number): BranchTurnSelection {
  if (!Number.isSafeInteger(turn) || turn < 1) throw new RangeError('turn must be a positive 1-based integer')
  const starts: number[] = []
  for (let i = 0; i < messages.length; i += 1) if (isStandaloneUserTurn(messages[i])) starts.push(i)
  const selectedStart = starts[turn - 1]
  if (selectedStart === undefined) throw new RangeError(`retained user turn ${turn} is out of range`)
  let messageCount = messages.length
  for (let i = selectedStart + 1; i < messages.length; i += 1) {
    if (isStandaloneUserTurn(messages[i]) || isCompactionSummaryMessage(messages[i])) { messageCount = i; break }
  }
  validatePrefix(messages, selectedStart, messageCount, turn)
  return { messageCount, turnCount: turn }
}

function validatePrefix(messages: readonly Readonly<Record<string, unknown>>[], selectedStart: number, messageCount: number, selectedTurn: number): void {
  let currentTurn = 0, turnOpen = false, postSummaryTail = false, sawAssistant = false, sawFinalAssistant = false
  let pending = new Set<string>()
  const finish = (): void => {
    if (turnOpen && (pending.size > 0 || !sawAssistant || !sawFinalAssistant)) throw incompleteTurn(selectedTurn, currentTurn)
    if (!turnOpen && postSummaryTail && (pending.size > 0 || (sawAssistant && !sawFinalAssistant))) throw incompleteTurn(selectedTurn, currentTurn || 1)
    if (!turnOpen && !postSummaryTail) return
    turnOpen = postSummaryTail = sawAssistant = sawFinalAssistant = false
    pending = new Set()
  }
  for (let i = 0; i < messageCount; i += 1) {
    const m = messages[i]
    if (!m) throw new Error(`message ${i} is missing`)
    const role = m.role
    if (role === 'system') { if (pending.size > 0) throw incompleteTurn(selectedTurn, currentTurn || 1); continue }
    if (isCompactionSummaryMessage(m)) { finish(); postSummaryTail = true; continue }
    if (role === 'user') {
      if (m.origin === 'harness') {
        if (!turnOpen && !postSummaryTail) throw new Error(`harness message ${i} precedes the first user turn`)
        if (pending.size > 0) throw incompleteTurn(selectedTurn, currentTurn || 1)
        continue
      }
      finish(); currentTurn += 1; turnOpen = true; continue
    }
    if (role === 'assistant') {
      if (!turnOpen && !postSummaryTail) throw new Error(`assistant message ${i} precedes the first user turn`)
      if (pending.size > 0) throw incompleteTurn(selectedTurn, currentTurn || 1)
      const ids = assistantToolCallIds(m, i, selectedTurn, currentTurn || 1)
      sawAssistant = true
      if (ids.length === 0) sawFinalAssistant = true
      else { sawFinalAssistant = false; pending = new Set(ids) }
      continue
    }
    if (role === 'tool') {
      if (!turnOpen && !postSummaryTail) throw new Error(`tool message ${i} precedes the first user turn`)
      const id = m.tool_call_id
      if (typeof id !== 'string' || id.trim() === '' || !pending.delete(id)) throw incompleteTurn(selectedTurn, currentTurn || 1)
      continue
    }
    throw new Error(`message ${i} has unsupported role`)
  }
  if (currentTurn === 0 || !turnOpen || selectedStart >= messageCount) throw new RangeError(`retained user turn ${selectedTurn} is out of range`)
  finish()
}

function assistantToolCallIds(m: Readonly<Record<string, unknown>>, index: number, sel: number, cur: number): string[] {
  const raw = m.tool_calls
  if (raw === undefined) return []
  if (!Array.isArray(raw)) throw incompleteTurn(sel, cur, `assistant message ${index} has malformed tool_calls`)
  const ids: string[] = [], seen = new Set<string>()
  for (const call of raw) {
    if (!isRecord(call) || typeof call.id !== 'string' || call.id.trim() === '') {
      throw incompleteTurn(sel, cur, `assistant message ${index} has a tool call without an ID`)
    }
    if (seen.has(call.id)) throw incompleteTurn(sel, cur, `assistant message ${index} repeats a tool call ID`)
    seen.add(call.id); ids.push(call.id)
  }
  return ids
}
