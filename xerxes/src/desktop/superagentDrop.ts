// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SupervisorAttachment } from '../client/hubParsers.js'

export interface DraftAttachment extends SupervisorAttachment { readonly preview?: string }
export type AttachmentResult = { readonly ok: true; readonly attachment: DraftAttachment } | { readonly ok: false; readonly error: string }
export type AttachmentListener = (files: readonly Promise<AttachmentResult>[]) => void
export const ATTACH_CHANNEL = 'superagent:selection'
export const ATTACH_LIMIT = 'Attach up to 4 images or videos per message.'
export const LOCAL_ONLY = 'Attachments are available in local XERXES only. Hub and Satrap chats support text only.'
export const IMAGE_LIMIT = 24 * 1024 * 1024

/** This handler lives exclusively in the isolated preload. Never accept a path from text/URI data. */
export function supervisorSelection(event: DragEvent | ClipboardEvent | Event, pathFor: (file: File) => string,
  register: (source: string | Uint8Array, extension?: string) => Promise<AttachmentResult>, receive: AttachmentListener): void {
  if (!event.isTrusted || !(event.target instanceof Element)) return
  const form = event.target.closest('form.supervisor__dock')
  if (!form) return
  const picker = event.type === 'change' && event.target instanceof HTMLInputElement && event.target.matches('input[data-media-picker]') ? event.target : null
  const paste = 'clipboardData' in event ? event.clipboardData : null
  const transfer = 'dataTransfer' in event ? event.dataTransfer : paste
  if (!picker && !transfer?.types.includes('Files') && !transfer?.files.length) return
  if (!paste?.getData('text/plain')) event.preventDefault()
  if (event.type === 'dragover') return
  const files = Array.from(picker?.files ?? transfer?.files ?? [])
  if (picker) picker.value = ''
  const fail = (error: string) => receive([Promise.resolve({ ok: false, error })])
  if (!form.hasAttribute('data-local-media')) return fail(LOCAL_ONLY)
  if (!files.length) return fail('Could not read the file. Try the attachment button.')
  if (files.length > 4) return fail(ATTACH_LIMIT)
  receive(files.map(async file => {
    const path = pathFor(file)
    if (path) return register(path)
    // Clipboard bitmaps have no native path. Only an actual image File may supply bytes.
    const extension = /^image\/(png|jpeg|webp|gif)$/.exec(file.type)?.[1]
    if (!paste || !extension || /\.heic$/i.test(file.name)) throw new Error('Unsupported file. Convert HEIC to PNG or JPEG, or choose a local image, MOV or MP4 with the attachment button.')
    if (file.size > IMAGE_LIMIT) throw new Error('Image too large (24 MiB maximum).')
    return register(new Uint8Array(await file.arrayBuffer()), extension)
  }))
}
