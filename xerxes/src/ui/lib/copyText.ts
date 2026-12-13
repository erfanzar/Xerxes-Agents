// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { Msg } from '../types.js'
import { writeClipboardText } from './clipboard.js'
import { writeOsc52Clipboard } from './osc52.js'
import { compactPreview } from './text.js'

export type CopyBackend = 'native' | 'osc52'
export interface CopyOutcome { backend: CopyBackend | null; characters: number }
export interface CopyTextDeps { env?: NodeJS.ProcessEnv; native?: (text: string) => Promise<boolean>; osc52?: (text: string) => boolean }
export interface CopyableMessage { ordinal: number; role: 'assistant' | 'user'; text: string }
export type CopyResolution = { kind: 'empty'; message: string } | { items: CopyableMessage[]; kind: 'picker' } | { kind: 'text'; text: string } | { kind: 'usage' }

export const COPY_USAGE = 'usage: /copy [n] | /copy user [n] | /copy last | /copy all  (bare /copy opens a picker)'
export const copyPreview = compactPreview

export const forceOsc52Clipboard = (env: NodeJS.ProcessEnv = process.env): boolean => {
  const raw = env.XERXES_TUI_FORCE_OSC52?.trim().toLowerCase()
  return Boolean(raw) && raw !== '0' && raw !== 'false' && raw !== 'off'
}

export async function copyTextToClipboard(text: string, deps: CopyTextDeps = {}): Promise<CopyOutcome> {
  if (!text) return { backend: null, characters: 0 }
  if (!forceOsc52Clipboard(deps.env ?? process.env)) {
    try { if (await (deps.native ?? writeClipboardText)(text)) return { backend: 'native', characters: text.length } } catch { /* fall through */ }
  }
  try { return { backend: (deps.osc52 ?? writeOsc52Clipboard)(text) ? 'osc52' : null, characters: text.length } }
  catch { return { backend: null, characters: text.length } }
}

export function formatCopyOutcome(outcome: CopyOutcome): string {
  if (outcome.backend === 'native') return `copied ${outcome.characters} characters`
  if (outcome.backend === 'osc52') return `sent OSC52 copy sequence (${outcome.characters} characters; terminal clipboard support required)`
  return 'copy failed: no clipboard backend available (native tools and OSC52 both failed) — set XERXES_TUI_FORCE_OSC52=1 to skip native tools, or use /copy all with the pager'
}

export function copyableMessages(items: readonly Msg[]): CopyableMessage[] {
  const out: CopyableMessage[] = []
  let assistantOrd = 0, userOrd = 0
  for (const item of items) {
    if ((item.role !== 'user' && item.role !== 'assistant') || !item.text.trim()) continue
    out.push({ ordinal: item.role === 'user' ? ++userOrd : ++assistantOrd, role: item.role, text: item.text })
  }
  return out
}

export const copyRoleLabel = (m: CopyableMessage): string => (m.role === 'user' ? `you #${m.ordinal}` : `xerxes #${m.ordinal}`)

export const formatTranscriptForCopy = (items: readonly CopyableMessage[]): string =>
  items.map(m => `[${m.role === 'user' ? `You #${m.ordinal}` : `Xerxes #${m.ordinal}`}]\n${m.text.trim()}`).join('\n\n')

export function resolveCopyArg(rawArg: string, items: readonly CopyableMessage[]): CopyResolution {
  const arg = rawArg.trim()
  if (!items.length) return { kind: 'empty', message: 'nothing to copy — start a conversation first' }
  if (!arg) return { items: [...items], kind: 'picker' }
  const parts = arg.toLowerCase().split(/\s+/), head = parts[0]!
  if (head === 'all') return parts.length > 1 ? { kind: 'usage' } : { kind: 'text', text: formatTranscriptForCopy(items) }
  if (head === 'last') return parts.length > 1 ? { kind: 'usage' } : { kind: 'text', text: items.at(-1)!.text }
  if (head === 'user') {
    if (parts.length > 2) return { kind: 'usage' }
    const users = items.filter(m => m.role === 'user')
    if (!users.length) return { kind: 'empty', message: 'no user messages to copy yet' }
    if (parts.length === 2) {
      if (!/^\d+$/.test(parts[1]!) || parts[1] === '0') return { kind: 'usage' }
      return { kind: 'text', text: users[Math.min(parseInt(parts[1]!, 10), users.length) - 1]!.text }
    }
    return { kind: 'text', text: users.at(-1)!.text }
  }
  if (parts.length > 1 || !/^\d+$/.test(head) || head === '0') return { kind: 'usage' }
  const assistants = items.filter(m => m.role === 'assistant')
  if (!assistants.length) return { kind: 'empty', message: 'no assistant messages to copy yet' }
  return { kind: 'text', text: assistants[Math.min(parseInt(head, 10), assistants.length) - 1]!.text }
}

export async function copyLatestAssistantMessage(
  items: readonly Msg[],
  copy: (text: string) => Promise<CopyOutcome> = copyTextToClipboard,
): Promise<string> {
  const target = copyableMessages(items).filter(m => m.role === 'assistant').at(-1)
  if (!target) return 'nothing to copy — no assistant message yet'
  try { return formatCopyOutcome(await copy(target.text)) } catch (err) { return `copy failed: ${String(err)}` }
}
