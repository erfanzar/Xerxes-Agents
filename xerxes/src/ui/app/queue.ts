// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export type SubmitDecision =
  | { kind: 'send'; text: string }
  | { kind: 'queue'; text: string }
  | { kind: 'interrupt' }
  | { kind: 'drain' }
  | { kind: 'noop' }

export function decideSubmit(draft: string, busy: boolean, queueLen: number): SubmitDecision {
  const text = draft.trim()
  if (text) return busy ? { kind: 'queue', text } : { kind: 'send', text }
  if (queueLen > 0) return busy ? { kind: 'interrupt' } : { kind: 'drain' }
  return { kind: 'noop' }
}

export const enqueue = (queue: readonly string[], text: string): string[] => {
  const t = text.trim()
  return t ? [...queue, t] : [...queue]
}

export const dequeue = (queue: readonly string[]): { next: string | undefined; rest: string[] } =>
  queue.length === 0 ? { next: undefined, rest: [] } : { next: queue[0], rest: queue.slice(1) }

export const replaceLast = (queue: readonly string[], text: string): string[] =>
  enqueue(queue.length === 0 ? queue : queue.slice(0, -1), text)
