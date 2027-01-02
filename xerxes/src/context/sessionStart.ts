// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChatMessage } from '../types/messages.js'
import { LEADING_TURN_CONTEXT, renderTurnContext } from './assembly.js'

/**
 * The date and git state a chat starts with. They differ between chats, so they travel with the first user message
 * instead of the system prompt: a server that reuses identical prompt prefixes can then share the system prompt and
 * tool definitions between chats. The text is saved with that message and never refreshed, so resuming resends it as is.
 */
const START_HEADING = '# Session start\n- Date: '
const START_DATE_RE = /(?:^|\n)# Session start\n- Date: ([^\n]+)/
const DATE_CHANGE_RE = /(?:^|\n)Today's date is now ([^\n]+)\.(?=\n|$)/

export const sessionStartText = (date: string, git = '', scratch = ''): string =>
  [`${START_HEADING}${date}`,
    ...(scratch ? [`- Scratch folder: ${scratch} (private to this chat, deleted after a week without use). Have commands save temporary files here, not in the project or the system temp folder; ReadFile and ViewImage can read them.`] : []),
    ...(git ? ['', '# Git (snapshot taken with this message; it does not update as you work)', git] : [])].join('\n')
export const dateChangeText = (date: string): string => `Today's date is now ${date}.`

function leadingContext(message: ChatMessage): string {
  if (message.role !== 'user') return ''
  const { content } = message
  const text = typeof content === 'string' ? content : content.find(p => p.type === 'text')?.text ?? ''
  return LEADING_TURN_CONTEXT.exec(text)?.[0] ?? ''
}

/** Whether the transcript still holds its start snapshot. Summarizing or rewinding a chat can remove it. */
export const hasSessionStart = (messages: readonly ChatMessage[]): boolean => messages.some(m => START_DATE_RE.test(leadingContext(m)))

/** The last date this transcript told the model. */
export function toldDate(messages: readonly ChatMessage[]): string | undefined {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const context = leadingContext(messages[i]!)
    const date = context && (DATE_CHANGE_RE.exec(context)?.[1] ?? START_DATE_RE.exec(context)?.[1])
    if (date) return date
  }
  return undefined
}

/** `text` with the start snapshot when the transcript has none, or with a note when the day has changed since. */
export function withSessionStart(text: string, messages: readonly ChatMessage[], date: string, git = '', scratch = ''): string {
  const started = hasSessionStart(messages)
  if (started && toldDate(messages) === date) return text
  return `${renderTurnContext([{ name: 'session_start', text: started ? dateChangeText(date) : sessionStartText(date, git, scratch) }])}\n\n${text}`
}
