// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { existsSync, lstatSync, mkdirSync, readdirSync, realpathSync, unlinkSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'

import type { SupervisorAttachment } from '../client/hubParsers.js'
import { AnchoredWorkspaceFiles } from '../hub/supervisor/abilities/anchoredFiles.js'
import type { MediaTurn } from '../hub/supervisor/abilities/localMedia.js'
import { JPEG_PREFIX, MEDIA_FRAMES, MEDIA_IMAGE_BYTES, mediaImage } from '../hub/supervisor/abilities/mediaImage.js'
import type { SelectedMedia, createLocalMediaTurn } from './superagentMedia.js'

const MAX_DRAFTS = 32, MAX_PREVIEWS = 128
const HOUR = 3600_000, PREVIEW_AGE = 7 * 24 * HOUR
const ID = /^[a-f0-9]{32}$/
type Turn = ReturnType<typeof createLocalMediaTurn>
interface Draft extends SupervisorAttachment {
  readonly selected: SelectedMedia
  readonly expires: number
  /** Captured by the local Desktop host itself (screen look), never a renderer selection. */
  readonly screen?: true
}

/** Only re-encoded frames survive selection. An id is a single-use capability, never a path. */
export class SuperagentAttachments {
  private readonly drafts = new Map<string, Draft>()
  private readonly sweep: ReturnType<typeof setInterval>
  private reserved = 0
  private closed = false

  constructor(private readonly db: Database, private readonly directory: string, private readonly now = Date.now) {
    db.exec(`CREATE TABLE IF NOT EXISTS local_attachments (id TEXT PRIMARY KEY, message TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, digest TEXT);
      CREATE INDEX IF NOT EXISTS local_attachments_message ON local_attachments(message)`)
    const cleanup = () => {
      try { this.prune() } catch { console.warn('Unable to clean local XERXES previews') }
    }
    cleanup()
    this.sweep = setInterval(cleanup, HOUR)
    this.sweep.unref?.()
  }

  close(): void { this.closed = true; clearInterval(this.sweep); this.drafts.clear() }

  private checkDirectory(): void {
    const stat = lstatSync(this.directory)
    if (!stat.isDirectory() || (stat.mode & 0o777) !== 0o700 || stat.uid !== process.getuid?.() || realpathSync(this.directory) !== this.directory) {
      throw new Error('XERXES needs a private attachment directory (0700).')
    }
  }

  prune(reserve = 0): void {
    const now = this.now()
    for (const [id, draft] of this.drafts) if (draft.expires <= now) this.drafts.delete(id)
    if (!existsSync(this.directory)) return
    this.checkDirectory()
    const files = readdirSync(this.directory).filter(n => /^[a-f0-9]{32}\.jpg$/.test(n))
      .map(n => { const path = join(this.directory, n); return { path, time: lstatSync(path).mtimeMs } })
      .sort((a, b) => b.time - a.time)
    for (const [index, file] of files.entries()) {
      if (index >= MAX_PREVIEWS - reserve || file.time <= now - PREVIEW_AGE) unlinkSync(file.path)
    }
  }

  async register(path: string, workspace: string, turn: Turn, screen = false) {
    const kind = /\.(mov|mp4)$/i.test(path) ? 'video' : 'image'
    if (screen && kind !== 'image') { turn.close(); throw new Error('A screen capture must be an image.') }
    if (kind === 'image' && !/\.(png|jpe?g|gif|webp)$/i.test(path)) throw new Error('Unsupported file. Choose PNG, JPEG, GIF, WebP, MOV or MP4. Convert HEIC to PNG or JPEG first.')
    this.prune()
    if (this.drafts.size + this.reserved >= MAX_DRAFTS) throw new Error('Too many pending attachments. Remove some or wait for queued messages.')
    this.reserved++
    try {
      const selected = await turn.prepare({ path, workspace, kind }, screen)
      if (this.closed) throw new Error('Attachment store closed')
      const item = { id: crypto.randomUUID().replaceAll('-', ''), kind, name: basename(path) } as const
      this.drafts.set(item.id, { ...item, selected, expires: this.now() + HOUR, ...(screen ? { screen: true as const } : {}) })
      return { ...item, ...(kind === 'image' ? { preview: selected.frames[0]!.image.imageUrl } : {}) }
    } finally { this.reserved--; turn.close() }
  }

  discard(id: unknown): boolean { return typeof id === 'string' && this.drafts.delete(id) }

  /** True only for exactly one unexpired image the Desktop host captured itself. */
  screenOnly(ids: unknown): boolean {
    if (!Array.isArray(ids) || ids.length !== 1 || typeof ids[0] !== 'string') return false
    const draft = this.drafts.get(ids[0])
    return draft?.screen === true && draft.expires > this.now()
  }

  forMessage(message: string): SupervisorAttachment[] {
    return this.db.query<SupervisorAttachment, [string]>('SELECT id, name, kind FROM local_attachments WHERE message = ? ORDER BY rowid').all(message)
  }

  async preview(id: unknown): Promise<string | null> {
    if (typeof id !== 'string' || !ID.test(id)) return null
    const row = this.db.query<{ digest: string }, [string]>("SELECT digest FROM local_attachments WHERE id = ? AND kind = 'image'").get(id)
    if (!row) return null
    try {
      this.checkDirectory()
      const name = id + '.jpg', file = lstatSync(join(this.directory, name))
      if (file.mtimeMs <= this.now() - PREVIEW_AGE || file.size > MEDIA_IMAGE_BYTES || (file.mode & 0o777) !== 0o600) return null
      const source = new AnchoredWorkspaceFiles(this.directory), parts = []
      for (let offset = 0; offset < file.size; offset += 65536) parts.push((await source.read(name, offset, 65536)).bytes)
      const image = mediaImage(Buffer.concat(parts))
      return image.sha256 === row.digest ? image.imageUrl : null
    } catch { return null } // Expired, removed or replaced. Keep the name in history.
  }

  async submit(ids: unknown, turn: Turn, enqueue: (message: string, media: MediaTurn) => void, messageId?: string, signal?: AbortSignal): Promise<string> {
    if (!Array.isArray(ids) || !ids.length || ids.length > MEDIA_FRAMES || new Set(ids).size !== ids.length) {
      throw new Error('Choose 1 to 4 distinct attachments per message.')
    }
    const items = ids.map((id: unknown) => {
      const draft = typeof id === 'string' && this.drafts.get(id)
      if (!draft || draft.expires <= this.now()) throw new Error('Attachment missing or expired. Remove it and attach the file again.')
      return draft
    })
    for (const item of items) this.drafts.delete(item.id)
    this.reserved += items.length
    const message = messageId ?? crypto.randomUUID(), created: string[] = []
    try {
      let extra = MEDIA_FRAMES - items.length, videos = items.filter(i => i.kind === 'video').length
      for (const { selected, kind } of items) {
        signal?.throwIfAborted()
        const { frames } = selected
        const count = kind === 'image' ? 1 : Math.min(frames.length, 1 + Math.ceil(extra / videos--))
        extra -= count - 1
        await turn.attach({ ...selected, frames: Array.from({ length: count }, (_, i) => frames[Math.floor(i * frames.length / count)]!) }, signal)
        signal?.throwIfAborted()
        if (this.closed) throw new Error('Attachment store closed')
      }
      const images = items.filter(i => i.kind === 'image')
      if (images.length) {
        mkdirSync(this.directory, { recursive: true, mode: 0o700 })
        this.prune(images.length)
        for (const item of images) {
          const path = join(this.directory, item.id + '.jpg')
          writeFileSync(path, Buffer.from(item.selected.frames[0]!.image.imageUrl.slice(JPEG_PREFIX.length), 'base64'), { flag: 'wx', mode: 0o600 })
          created.push(path)
        }
      }
      const insert = this.db.query('INSERT INTO local_attachments (id, message, name, kind, digest) VALUES (?,?,?,?,?)')
      for (const item of items) insert.run(item.id, message, item.name, item.kind, item.kind === 'image' ? item.selected.frames[0]!.image.sha256 : null)
      // The FIFO owns these slots until the runner closes this exact turn.
      const count = items.length
      enqueue(message, {
        view: turn.view, drain: turn.drain, authorizeImages: turn.authorizeImages,
        close: () => { turn.close(); this.reserved -= count },
      })
      return message
    } catch (error) {
      this.reserved -= items.length
      // Ordinary failures allow retry. A revoked submission must never
      // resurrect a single-use screenshot after its owner discarded it.
      if (!signal?.aborted && !this.closed) for (const item of items) this.drafts.set(item.id, item)
      for (const path of created) unlinkSync(path)
      if (!this.closed) {
        const remove = this.db.query('DELETE FROM local_attachments WHERE id = ? AND message = ?')
        for (const item of items) remove.run(item.id, message)
      }
      throw error
    }
  }
}
