// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { closeSync, openSync, readSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, isAbsolute, resolve } from 'node:path'

export const MAX_IMAGE_ATTACHMENT_BYTES = 10 * 1024 * 1024
export const MAX_IMAGE_ATTACHMENTS_TOTAL_BYTES = 20 * 1024 * 1024

export interface LoadedImageAttachment { readonly data: string; readonly mediaType: string; readonly name: string; readonly path: string; readonly size: number }
export interface AttachmentDisplayItem { readonly mediaType?: string; readonly name: string; readonly size?: number }

export class ImageAttachmentError extends Error {
  constructor(message: string) { super(message); this.name = 'ImageAttachmentError' }
}

export function sniffAttachmentMediaType(bytes: Uint8Array): string | undefined {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return 'image/png'
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return 'image/jpeg'
  if (bytes.length >= 6) {
    const h6 = String.fromCharCode(...bytes.slice(0, 6))
    if (h6 === 'GIF87a' || h6 === 'GIF89a') return 'image/gif'
  }
  if (bytes.length >= 12 && String.fromCharCode(...bytes.slice(0, 4)) === 'RIFF' && String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP') return 'image/webp'
  return undefined
}

const stripQuotes = (s: string) => (s.length >= 2 && ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) ? s.slice(1, -1) : s)

export function resolveAttachmentPath(input: string, cwd: string): string {
  let value = stripQuotes(input.trim())
  if (value === '~') value = homedir()
  else if (value.startsWith('~/')) value = resolve(homedir(), value.slice(2))
  return isAbsolute(value) ? resolve(value) : resolve(cwd, value)
}

export async function loadImageAttachment(path: string): Promise<LoadedImageAttachment> {
  const file = Bun.file(path)
  if (!(await file.exists())) throw new ImageAttachmentError(`image not found: ${path}`)
  if (file.size > MAX_IMAGE_ATTACHMENT_BYTES) throw new ImageAttachmentError(`${basename(path)} is ${formatBytes(file.size)} — the per-image limit is ${formatBytes(MAX_IMAGE_ATTACHMENT_BYTES)}`)
  const bytes = new Uint8Array(await file.arrayBuffer())
  if (!bytes.byteLength) throw new ImageAttachmentError(`${basename(path)} is empty`)
  if (bytes.byteLength > MAX_IMAGE_ATTACHMENT_BYTES) throw new ImageAttachmentError(`${basename(path)} is ${formatBytes(bytes.byteLength)} — the per-image limit is ${formatBytes(MAX_IMAGE_ATTACHMENT_BYTES)}`)
  const mediaType = sniffAttachmentMediaType(bytes)
  if (!mediaType) throw new ImageAttachmentError(`${basename(path)} is not a png, jpeg, gif, or webp image`)
  return { data: Buffer.from(bytes).toString('base64'), mediaType, name: basename(path), path, size: bytes.byteLength }
}

export const formatBytes = (value: number): string =>
  value >= 1024 * 1024 ? `${(value / (1024 * 1024)).toFixed(1)}MB` : `${Math.max(1, Math.round(value / 1024))}KB`

export const formatAttachmentBytes = (value: number): string =>
  value >= 1024 * 1024 ? `${(value / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.round(value / 1024))} KB`

const IMAGE_EXTENSION_RE = /\.(?:png|jpe?g|gif|webp)$/i
const GENERATED_CLIPBOARD_NAME_RE = /^(?:rex-clipboard|clipboard|pasted-image|image)-[0-9a-f-]{8,}\.[a-z0-9]+$/i

export const isGeneratedClipboardName = (name: string): boolean => GENERATED_CLIPBOARD_NAME_RE.test(name.trim())

export function formatAttachmentSummary(items: readonly AttachmentDisplayItem[]): string {
  const count = items.length, noun = count === 1 ? 'image' : 'images'
  const totalBytes = items.reduce((sum, i) => sum + (i.size ?? 0), 0), details: string[] = []
  if (count === 1 && items[0]?.name && !isGeneratedClipboardName(items[0].name)) details.push(items[0].name)
  if (totalBytes > 0) details.push(formatAttachmentBytes(totalBytes))
  return details.length ? `${count} ${noun} (${details.join(' · ')})` : `${count} ${noun}`
}

function normalizeDroppedPathToken(raw: string): string {
  let value = stripQuotes(raw.trim())
  if (/^file:\/\//i.test(value)) {
    try {
      value = decodeURIComponent(new URL(value).pathname)
      if (/^\/[A-Za-z]:\//.test(value)) value = value.slice(1)
    } catch { value = value.replace(/^file:\/\//i, '') }
  } else if (!/^[A-Za-z]:\\/.test(value)) {
    value = value.replace(/\\([ ()[\]{}'"&;$`#~!?*])/g, '$1')
  }
  return value.trim()
}

function splitDroppedPathTokens(raw: string): string[] {
  const tokens: string[] = []
  let current = '', quote: '"' | "'" | null = null, escaped = false
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i]!
    if (escaped) { current += `\\${ch}`; escaped = false; continue }
    if (quote) { current += ch; if (ch === quote) quote = null; continue }
    if (ch === '\\' && i + 1 < raw.length && !/^[A-Za-z]:\\/.test(current)) { escaped = true; continue }
    if (ch === '"' || ch === "'") { quote = ch; current += ch; continue }
    if (/\s/.test(ch)) { if (current) { tokens.push(current); current = '' }; continue }
    current += ch
  }
  if (escaped) current += '\\'
  if (current) tokens.push(current)
  return tokens
}

const pathExists = (p: string): boolean => { try { statSync(p); return true } catch { return false } }

export function parseDroppedPaths(raw: string, cwd: string): string[] {
  const trimmed = raw.trim()
  if (!trimmed) return []
  if (!trimmed.includes('\n')) {
    const single = normalizeDroppedPathToken(trimmed)
    if (single) {
      const resolved = resolveAttachmentPath(single, cwd)
      if (pathExists(resolved)) return [resolved]
    }
  }
  const lines = trimmed.split(/\r?\n/).map(l => l.trim()).filter(Boolean)
  if (lines.length > 1) {
    const resolved = lines.map(normalizeDroppedPathToken).filter(Boolean).map(t => resolveAttachmentPath(t, cwd))
    if (resolved.length && resolved.every(pathExists)) return resolved
  }
  return splitDroppedPathTokens(trimmed).map(normalizeDroppedPathToken).filter(Boolean).map(t => resolveAttachmentPath(t, cwd))
}

const imageSniffCache = new Map<string, { mtimeMs: number; size: number; isImage: boolean }>()

export function isImageFilePath(path: string): boolean {
  try {
    const st = statSync(path)
    if (!st.isFile() || st.size <= 0) { imageSniffCache.delete(path); return false }
    if (IMAGE_EXTENSION_RE.test(path)) return true
    const hit = imageSniffCache.get(path)
    if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size) return hit.isImage
    const fd = openSync(path, 'r')
    try {
      const header = new Uint8Array(12), read = readSync(fd, header, 0, header.length, 0)
      const isImage = read >= 3 && Boolean(sniffAttachmentMediaType(header.subarray(0, read)))
      if (imageSniffCache.size >= 128) imageSniffCache.delete(imageSniffCache.keys().next().value!)
      imageSniffCache.set(path, { mtimeMs: st.mtimeMs, size: st.size, isImage })
      return isImage
    } finally { closeSync(fd) }
  } catch {
    imageSniffCache.delete(path)
    return false
  }
}
