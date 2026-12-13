// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { PendingAttachment } from '../app/attachmentsStore.js'
import type { Msg } from '../types.js'

export interface QueuedMessage { displayText: string; images?: readonly PendingAttachment[]; submissionId: string; submitText: string }

export const queuedMessage = (displayText: string, submitText = displayText): QueuedMessage =>
  ({ displayText, submissionId: crypto.randomUUID(), submitText })

export const queuedMessageDisplays = (queue: readonly QueuedMessage[]): string[] =>
  queue.map(m => (m.images?.length ? `${m.displayText} · ${m.images.length} image(s)` : m.displayText))

export const appendQueuedMessage = (queue: readonly QueuedMessage[], message: QueuedMessage): QueuedMessage[] => [...queue, message]

export const shiftQueuedMessage = (queue: readonly QueuedMessage[]): { message: QueuedMessage | undefined; rest: QueuedMessage[] } => {
  const [message, ...rest] = queue
  return { message, rest }
}

export const queuedUserMessage = (message: QueuedMessage): Msg => {
  const images = message.images?.length ? message.images.map(({ mediaType, name, size }) => ({ mediaType, name, size })) : undefined
  return { ...(images ? { images } : {}), role: 'user', text: message.displayText }
}
