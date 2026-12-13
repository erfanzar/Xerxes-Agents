// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { readClipboardImage, type ReadClipboardImageOptions } from '../lib/clipboardImage.js'
import {
  formatBytes, ImageAttachmentError, isImageFilePath, loadImageAttachment, MAX_IMAGE_ATTACHMENT_BYTES, parseDroppedPaths
} from '../lib/imageAttachment.js'

import { addAttachment } from './attachmentsStore.js'

export interface ClipboardPasteOutcome { readonly attached: boolean; readonly message: string }
export interface DroppedImageAttachOutcome { readonly attachedCount: number; readonly consumed: boolean; readonly errors: readonly string[] }

export async function attachClipboardImage(options: ReadClipboardImageOptions = {}): Promise<ClipboardPasteOutcome> {
  const result = await readClipboardImage(options)
  switch (result.kind) {
    case 'image': {
      const rejected = addAttachment(result.attachment)
      if (rejected) return { attached: false, message: `error: ${rejected}` }
      const dims = result.width && result.height ? `, ${result.width}x${result.height}` : ''
      return { attached: true, message: `📎 attached clipboard image (${formatBytes(result.attachment.size)}${dims}) — /image to review` }
    }
    case 'no-image': return { attached: false, message: 'nothing to paste — the clipboard has no usable text or image' }
    case 'not-image': return { attached: false, message: 'error: clipboard image data was not a png, jpeg, gif, or webp image' }
    case 'too-large': return { attached: false, message: `error: clipboard image is ${formatBytes(result.size)} — the per-image limit is ${formatBytes(MAX_IMAGE_ATTACHMENT_BYTES)}` }
    case 'unsupported': return { attached: false, message: `clipboard image paste is not supported on ${result.platform} — save the image to a file and attach it with /image <path>` }
    case 'error': return { attached: false, message: `error: could not read the clipboard image: ${result.message}` }
  }
}

export async function attachDroppedImagePaths(rawText: string, cwd: string): Promise<DroppedImageAttachOutcome> {
  const paths = parseDroppedPaths(rawText, cwd)
  if (!paths.length || !paths.every(isImageFilePath)) return { attachedCount: 0, consumed: false, errors: [] }

  let attachedCount = 0
  const errors: string[] = []
  const results = await Promise.all(paths.map(path => loadImageAttachment(path).then(loaded => ({ loaded, path }), (error: unknown) => ({ error, path }))))

  for (const r of results) {
    if ('error' in r) {
      errors.push(`error: ${r.error instanceof ImageAttachmentError ? r.error.message : `could not attach ${r.path}`}`)
      continue
    }
    const rejected = addAttachment(r.loaded)
    if (rejected) errors.push(`error: ${rejected}`)
    else attachedCount += 1
  }
  return { attachedCount, consumed: true, errors }
}
