// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

import { formatBytes, MAX_IMAGE_ATTACHMENTS_TOTAL_BYTES } from '../lib/imageAttachment.js'

export interface PendingAttachment {
  readonly data: string; readonly mediaType: string; readonly name: string; readonly path: string; readonly size: number
}

export const $attachments = atom<PendingAttachment[]>([])
export const getAttachments = () => $attachments.get()

export function addAttachment(item: PendingAttachment): string | null {
  const current = $attachments.get()
  if (current.some(e => e.path === item.path)) return `${item.name} is already attached`
  const total = attachmentsTotalBytes(current) + item.size
  if (total > MAX_IMAGE_ATTACHMENTS_TOTAL_BYTES) {
    return `attachments would total ${formatBytes(total)} — the per-message limit is ${formatBytes(MAX_IMAGE_ATTACHMENTS_TOTAL_BYTES)}`
  }
  $attachments.set([...current, item])
  return null
}

export const clearAttachments = (): void => { $attachments.set([]) }

export function takeAttachments(): PendingAttachment[] {
  const current = $attachments.get()
  if (current.length) $attachments.set([])
  return current
}

export function restoreAttachments(items: readonly PendingAttachment[]): void {
  if (items.length) $attachments.set([...items, ...$attachments.get()])
}

export const attachmentsTotalBytes = (items: readonly PendingAttachment[]): number =>
  items.reduce((sum, item) => sum + item.size, 0)

export const promptSubmitImages = (items: readonly PendingAttachment[]): { data: string; media_type: string }[] =>
  items.map(item => ({ data: item.data, media_type: item.mediaType }))
