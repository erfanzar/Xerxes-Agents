// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ToolDiff } from '../types.js'

export type ApprovalChoice = 'always' | 'deny' | 'once' | 'session'
export interface ApprovalKey { downArrow?: boolean; escape?: boolean; return?: boolean; upArrow?: boolean }
export type ApprovalAction = { choice: ApprovalChoice; kind: 'choose' } | { delta: -1 | 1; kind: 'move' } | { kind: 'noop' }
export interface DiffPreviewLine { kind: 'add' | 'del' | 'header' | 'meta'; text: string }

const DEFAULT_APPROVAL_CHOICES: readonly ApprovalChoice[] = ['once', 'session', 'always', 'deny']
const OPTION_CHOICE: Readonly<Record<string, ApprovalChoice>> = {
  reject_once: 'deny', reject_always: 'deny', reject: 'deny', deny: 'deny',
  allow_always: 'always', allow_session: 'session', approve_for_session: 'session'
}
const OPTION_CONSEQUENCE: Readonly<Record<string, string>> = {
  allow_once: 'asks again next time', allow_always: 'remembers this permission',
  reject_once: 'denies this request', reject_always: 'always denies this action'
}

export const approvalChoiceForOptionKind = (kind: string): ApprovalChoice => OPTION_CHOICE[kind] ?? 'once'
export const approvalConsequenceForOptionKind = (kind: string): string => OPTION_CONSEQUENCE[kind] ?? ''

export function formatApprovalDiffPreview(diffs: readonly ToolDiff[], maxLines = 10): DiffPreviewLine[] {
  const all: DiffPreviewLine[] = []
  for (const entry of diffs) {
    all.push({ kind: 'header', text: entry.path || '(file diff)' })
    if (typeof entry.old_text === 'string' && entry.old_text.length > 0) {
      for (const line of entry.old_text.split('\n')) all.push({ kind: 'del', text: `- ${line}` })
    }
    if (typeof entry.new_text === 'string' && entry.new_text.length > 0) {
      for (const line of entry.new_text.split('\n')) all.push({ kind: 'add', text: `+ ${line}` })
    }
  }
  if (all.length <= maxLines) return all
  const visible = all.slice(0, Math.max(1, maxLines - 1))
  const remaining = all.length - visible.length
  return [...visible, { kind: 'meta', text: `… +${remaining} more diff line${remaining === 1 ? '' : 's'}` }]
}

export function approvalAction(
  input: string, key: ApprovalKey, selected: number, choices: readonly ApprovalChoice[] = DEFAULT_APPROVAL_CHOICES
): ApprovalAction {
  if (key.escape) return { choice: 'deny', kind: 'choose' }
  const quick = Number.parseInt(input, 10)
  if (quick >= 1 && quick <= choices.length) return { choice: choices[quick - 1]!, kind: 'choose' }
  if (key.return && choices[selected]) return { choice: choices[selected]!, kind: 'choose' }
  if (key.upArrow && selected > 0) return { delta: -1, kind: 'move' }
  if (key.downArrow && selected < choices.length - 1) return { delta: 1, kind: 'move' }
  return { kind: 'noop' }
}
