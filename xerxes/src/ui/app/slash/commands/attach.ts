// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { existsSync } from 'node:fs'
import { formatBytes, ImageAttachmentError, loadImageAttachment, resolveAttachmentPath } from '../../../lib/imageAttachment.js'
import { addAttachment, attachmentsTotalBytes, clearAttachments, getAttachments } from '../../attachmentsStore.js'
import { runNativeSlash } from '../nativeSlash.js'
import type { SlashCommand } from '../types.js'
import { words } from './helpers.js'

export const attachCommands: SlashCommand[] = [
  {
    name: 'image', aliases: ['attach'],
    help: 'attach image files to the next message (or generate an image from a prompt)',
    usage: '/image <path…> attach · /image list · /image clear · /image <prompt> generate',
    run: (arg, ctx) => {
      const trimmed = arg.trim(), lower = trimmed.toLowerCase()
      if (!trimmed || lower === 'list') {
        const pending = getAttachments()
        return ctx.transcript.sys(pending.length ? [
          `pending image attachments (${formatBytes(attachmentsTotalBytes(pending))} total, next message only):`,
          ...pending.map(i => `  📎 ${i.name} · ${i.mediaType} · ${formatBytes(i.size)} · ${i.path}`)
        ].join('\n') : 'no pending image attachments — add one with /image <path>')
      }
      if (lower === 'clear') {
        const count = getAttachments().length
        clearAttachments()
        return ctx.transcript.sys(count ? `cleared ${count} image attachment${count === 1 ? '' : 's'}` : 'no pending image attachments')
      }
      const cwd = ctx.ui.info?.cwd || process.cwd(), tokens = words(trimmed), resolved = tokens.map(t => resolveAttachmentPath(t, cwd))
      if (!tokens.length || !resolved.every(p => existsSync(p))) return runNativeSlash(ctx, `image ${trimmed}`, 'Image')
      void Promise.all(resolved.map(path => loadImageAttachment(path).then(loaded => ({ loaded, path }), (error: unknown) => ({ error, path }))))
        .then(results => {
          if (ctx.stale()) return
          for (const res of results) {
            if ('error' in res) {
              ctx.transcript.sys(`error: ${res.error instanceof ImageAttachmentError ? res.error.message : `could not attach ${res.path}`}`)
            } else {
              const rejected = addAttachment(res.loaded)
              ctx.transcript.sys(rejected ? `error: ${rejected}` : `📎 attached ${res.loaded.name} · ${res.loaded.mediaType} · ${formatBytes(res.loaded.size)}`)
            }
          }
        })
    }
  }
]
