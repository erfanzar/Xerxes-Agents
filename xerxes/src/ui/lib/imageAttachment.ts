// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { closeSync, existsSync, openSync, readSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, isAbsolute, resolve } from 'node:path'

/**
 * Client-side image attachment loader for the TUI `/image` command.
 *
 * The daemon re-validates every attachment at the `turn.submit` boundary
 * (xerxes/src/daemon/images.ts); this loader exists so the user gets an
 * immediate, specific error before anything is queued as pending. The magic
 * byte table mirrors core/multimodal.ts — the UI bundle is rooted at src/ui
 * and cannot import runtime internals, so the small sniffer is kept local.
 */

export const MAX_IMAGE_ATTACHMENT_BYTES = 10 * 1024 * 1024
export const MAX_IMAGE_ATTACHMENTS_TOTAL_BYTES = 20 * 1024 * 1024

export interface LoadedImageAttachment {
  /** Canonical base64 of the file bytes. */
  readonly data: string
  /** Magic-byte-sniffed mime, never extension-derived. */
  readonly mediaType: string
  readonly name: string
  readonly path: string
  readonly size: number
}

export class ImageAttachmentError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ImageAttachmentError'
  }
}

/** Identify png/jpeg/gif/webp payloads from magic bytes; undefined otherwise. */
export function sniffAttachmentMediaType(bytes: Uint8Array): string | undefined {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return 'image/png'
  }

  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'image/jpeg'
  }

  const head6 = bytes.length >= 6 ? String.fromCharCode(...bytes.slice(0, 6)) : ''

  if (head6 === 'GIF87a' || head6 === 'GIF89a') {
    return 'image/gif'
  }

  if (
    bytes.length >= 12 &&
    String.fromCharCode(...bytes.slice(0, 4)) === 'RIFF' &&
    String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP'
  ) {
    return 'image/webp'
  }

  return undefined
}

/**
 * Resolve a user-typed path the same way other TUI file flows do: surrounding
 * quotes stripped, `~` expanded, relative paths anchored at the session cwd.
 * No sandboxing is applied beyond resolution — attaching an explicit,
 * user-named file is the same trust decision as `@`-mentioning one.
 */
export function resolveAttachmentPath(input: string, cwd: string): string {
  let value = input.trim()

  if (
    (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
    (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
  ) {
    value = value.slice(1, -1)
  }

  if (value === '~') {
    value = homedir()
  } else if (value.startsWith('~/')) {
    value = resolve(homedir(), value.slice(2))
  }

  return isAbsolute(value) ? resolve(value) : resolve(cwd, value)
}

/** Read one image file into a validated, provider-ready attachment. */
export async function loadImageAttachment(path: string): Promise<LoadedImageAttachment> {
  const file = Bun.file(path)

  if (!(await file.exists())) {
    throw new ImageAttachmentError(`image not found: ${path}`)
  }

  if (file.size > MAX_IMAGE_ATTACHMENT_BYTES) {
    throw new ImageAttachmentError(
      `${basename(path)} is ${formatBytes(file.size)} — the per-image limit is ${formatBytes(MAX_IMAGE_ATTACHMENT_BYTES)}`
    )
  }

  const bytes = new Uint8Array(await file.arrayBuffer())

  if (!bytes.byteLength) {
    throw new ImageAttachmentError(`${basename(path)} is empty`)
  }

  if (bytes.byteLength > MAX_IMAGE_ATTACHMENT_BYTES) {
    throw new ImageAttachmentError(
      `${basename(path)} is ${formatBytes(bytes.byteLength)} — the per-image limit is ${formatBytes(MAX_IMAGE_ATTACHMENT_BYTES)}`
    )
  }

  const mediaType = sniffAttachmentMediaType(bytes)

  if (!mediaType) {
    throw new ImageAttachmentError(`${basename(path)} is not a png, jpeg, gif, or webp image`)
  }

  return {
    data: Buffer.from(bytes).toString('base64'),
    mediaType,
    name: basename(path),
    path,
    size: bytes.byteLength
  }
}

export function formatBytes(value: number): string {
  if (value >= 1024 * 1024) {
    return `${(value / (1024 * 1024)).toFixed(1)}MB`
  }

  return `${Math.max(1, Math.round(value / 1024))}KB`
}

/** Human-readable attachment size with a space (`244 KB`, `1.4 MB`), matching AGY. */
export function formatAttachmentBytes(value: number): string {
  if (value >= 1024 * 1024) {
    return `${(value / (1024 * 1024)).toFixed(1)} MB`
  }

  return `${Math.max(1, Math.round(value / 1024))} KB`
}

const IMAGE_EXTENSION_RE = /\.(?:png|jpe?g|gif|webp)$/i
const GENERATED_CLIPBOARD_NAME_RE = /^(?:rex-clipboard|clipboard|pasted-image|image)-[0-9a-f-]{8,}\.[a-z0-9]+$/i

export function isGeneratedClipboardName(name: string): boolean {
  return GENERATED_CLIPBOARD_NAME_RE.test(name.trim())
}

export interface AttachmentDisplayItem {
  readonly mediaType?: string
  readonly name: string
  readonly size?: number
}

/** Concise AGY-style attachment summary, e.g. `1 image (244 KB)` or `2 images (512 KB)`. */
export function formatAttachmentSummary(items: readonly AttachmentDisplayItem[]): string {
  const count = items.length
  const noun = count === 1 ? 'image' : 'images'
  const totalBytes = items.reduce((sum, item) => sum + (item.size ?? 0), 0)
  const details: string[] = []

  if (count === 1 && items[0]?.name && !isGeneratedClipboardName(items[0].name)) {
    details.push(items[0].name)
  }

  if (totalBytes > 0) {
    details.push(formatAttachmentBytes(totalBytes))
  }

  return details.length ? `${count} ${noun} (${details.join(' · ')})` : `${count} ${noun}`
}

function unescapeShellPath(raw: string): string {
  // Unescape POSIX shell backslash-escaped spaces/metacharacters produced by
  // terminal drag-and-drop (e.g. `/tmp/My\ Shot.png`), without mangling
  // Windows drive paths like `C:\Pictures\image.png`.
  if (/^[A-Za-z]:\\/.test(raw)) {
    return raw
  }

  return raw.replace(/\\([ ()[\]{}'"&;$`#~!?*])/g, '$1')
}

function normalizeDroppedPathToken(raw: string): string {
  let value = raw.trim()

  if (
    (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
    (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
  ) {
    value = value.slice(1, -1)
  }

  if (/^file:\/\//i.test(value)) {
    try {
      const parsed = new URL(value)
      value = decodeURIComponent(parsed.pathname)
      if (/^\/[A-Za-z]:\//.test(value)) {
        value = value.slice(1)
      }
    } catch {
      value = value.replace(/^file:\/\//i, '')
    }
  } else {
    value = unescapeShellPath(value)
  }

  return value.trim()
}

function splitDroppedPathTokens(raw: string): string[] {
  const tokens: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let escaped = false

  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i]!

    if (escaped) {
      current += `\\${ch}`
      escaped = false
      continue
    }

    if (quote) {
      if (ch === quote) {
        current += ch
        quote = null
      } else {
        current += ch
      }
      continue
    }

    if (ch === '\\' && i + 1 < raw.length && !/^[A-Za-z]:\\/.test(current)) {
      escaped = true
      continue
    }

    if (ch === '"' || ch === "'") {
      quote = ch
      current += ch
      continue
    }

    if (/\s/.test(ch)) {
      if (current) {
        tokens.push(current)
        current = ''
      }
      continue
    }

    current += ch
  }

  if (escaped) {
    current += '\\'
  }
  if (current) {
    tokens.push(current)
  }

  return tokens
}

/**
 * Parse one or more dropped/pasted file paths (single path with spaces, quoted
 * path, `file://` URI, shell-escaped path, or multi-file drop) into resolved
 * filesystem paths.
 */
export function parseDroppedPaths(raw: string, cwd: string): string[] {
  const trimmed = raw.trim()
  if (!trimmed) {
    return []
  }

  // Fast path: a single line that resolves directly as one existing file (covers
  // unquoted paths with spaces like `/tmp/My Pictures/shot.png`).
  if (!trimmed.includes('\n')) {
    const single = normalizeDroppedPathToken(trimmed)
    if (single) {
      const resolvedSingle = resolveAttachmentPath(single, cwd)
      if (existsSync(resolvedSingle)) {
        return [resolvedSingle]
      }
    }
  }

  const lines = trimmed
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)

  if (lines.length > 1) {
    const resolvedLines = lines
      .map(line => normalizeDroppedPathToken(line))
      .filter(Boolean)
      .map(token => resolveAttachmentPath(token, cwd))
    if (resolvedLines.length && resolvedLines.every(path => existsSync(path))) {
      return resolvedLines
    }
  }

  const tokens = splitDroppedPathTokens(trimmed)
    .map(token => normalizeDroppedPathToken(token))
    .filter(Boolean)

  return tokens.map(token => resolveAttachmentPath(token, cwd))
}

/**
 * True when `path` is an existing regular image file (extension or 12-byte
 * magic-byte check) without loading huge non-image files into memory.
 */
export function isImageFilePath(path: string): boolean {
  try {
    if (!existsSync(path)) {
      return false
    }
    const stat = statSync(path)
    if (!stat.isFile() || stat.size <= 0) {
      return false
    }
    if (IMAGE_EXTENSION_RE.test(path)) {
      return true
    }
    const fd = openSync(path, 'r')
    try {
      const header = new Uint8Array(12)
      const bytesRead = readSync(fd, header, 0, header.length, 0)
      return bytesRead >= 3 && Boolean(sniffAttachmentMediaType(header.subarray(0, bytesRead)))
    } finally {
      closeSync(fd)
    }
  } catch {
    return false
  }
}
