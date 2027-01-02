// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ImageUrlContentPart, MessageContent, UserMessage, XerxesActor } from '../types/messages.js'

export interface SteerAuthor {
  readonly display_name: string
  readonly actor?: XerxesActor
  readonly steer_id?: string
  readonly submission_id?: string
  readonly queue_sequence?: number
}

export type SteerInput =
  | string
  | { readonly text: string; readonly images: readonly ImageUrlContentPart[]; readonly author?: SteerAuthor }

export const steerText = (steer: SteerInput): string => (typeof steer === 'string' ? steer : steer.text)
export const steerImages = (steer: SteerInput): readonly ImageUrlContentPart[] => (typeof steer === 'string' ? [] : steer.images)
export const steerAuthor = (steer: SteerInput): SteerAuthor | undefined => (typeof steer === 'string' ? undefined : steer.author)
export const steerLabel = (displayName: string): string =>
  displayName.replace(/[[\]\r\n]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 60) || 'participant'

const MAX_STEER_EVENT_IMAGE_BYTES = 768 * 1024

export interface SteerAttachment { readonly index: number; readonly image_count: number; readonly images?: readonly string[] }

/** The images of each steer, by its position in the announced list, bounded so one event stays deliverable. */
export function steerAttachments(steers: readonly SteerInput[]): SteerAttachment[] {
  let budget = MAX_STEER_EVENT_IMAGE_BYTES
  return steers.flatMap((steer, index) => {
    const urls = steerImages(steer).map(part => part.image_url.url)
    if (!urls.length) return []
    const images = urls.filter(url => {
      const size = Buffer.byteLength(url)
      if (size > budget) return false
      budget -= size
      return true
    })
    return [{ index, image_count: urls.length, ...(images.length ? { images } : {}) }]
  })
}

export function steerPrefix(prefix: string, steer: SteerInput): string {
  const author = steerAuthor(steer)
  return author ? prefix.replace('[steer from user', `[steer from ${steerLabel(author.display_name)}`) : prefix
}

export function steerContent(prefix: string, steer: SteerInput): MessageContent | undefined {
  const text = steerText(steer).trim()
  const images = steerImages(steer)
  if (!text && !images.length) return undefined
  const head = `${steerPrefix(prefix, steer)}\n${text}`.trimEnd()
  return images.length ? [{ type: 'text', text: head }, ...images] : head
}

export function steerMessage(prefix: string, steer: SteerInput): UserMessage | undefined {
  const content = steerContent(prefix, steer)
  if (content === undefined) return undefined
  const author = steerAuthor(steer)
  return { role: 'user', content, ...(author?.actor ? { xerxes_actor: author.actor } : {}) }
}
