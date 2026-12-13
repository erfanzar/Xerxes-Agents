// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface QueuedSessionNotification { readonly at: number; readonly level: 'error' | 'info' | 'warning'; readonly message: string }

const PENDING_NOTIFICATIONS_KEY = 'pending_notifications'
export const MAX_PENDING_SESSION_NOTIFICATIONS = 32

export function queueSessionNotification(metadata: Record<string, unknown>, notification: QueuedSessionNotification): void {
  metadata[PENDING_NOTIFICATIONS_KEY] = [...readSessionNotifications(metadata), notification].slice(-MAX_PENDING_SESSION_NOTIFICATIONS)
}

export function readSessionNotifications(metadata: Readonly<Record<string, unknown>>): readonly QueuedSessionNotification[] {
  const raw = metadata[PENDING_NOTIFICATIONS_KEY]
  return Array.isArray(raw) ? raw.filter(isQueuedNotification) : []
}

export function takeSessionNotifications(metadata: Record<string, unknown>): readonly QueuedSessionNotification[] {
  const drained = readSessionNotifications(metadata)
  if (drained.length) delete metadata[PENDING_NOTIFICATIONS_KEY]
  return drained
}

function isQueuedNotification(v: unknown): v is QueuedSessionNotification {
  if (typeof v !== 'object' || v === null) return false
  const c = v as Record<string, unknown>
  return typeof c.at === 'number' && typeof c.message === 'string' && (c.level === 'error' || c.level === 'info' || c.level === 'warning')
}
