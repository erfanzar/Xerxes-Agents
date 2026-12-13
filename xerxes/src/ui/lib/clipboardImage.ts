// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { execFile } from 'node:child_process'
import { readdirSync, unlinkSync } from 'node:fs'
import { chmod, mkdir, readdir, stat, unlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'

import { ImageAttachmentError, loadImageAttachment, type LoadedImageAttachment } from './imageAttachment.js'

export const CLIPBOARD_PASTE_KEEP = 20
const DIMENSION_HEAD_B64_CHARS = Math.ceil((256 * 1024) / 3) * 4

export interface ClipboardImageRunResult { readonly stderr?: string; readonly stdout?: string }
export type ClipboardImageRunner = (cmd: string, args: readonly string[]) => Promise<ClipboardImageRunResult>
export type ClipboardImageRead =
  | { kind: 'image'; attachment: LoadedImageAttachment; height?: number; width?: number }
  | { kind: 'no-image' }
  | { kind: 'not-image' }
  | { kind: 'too-large'; size: number }
  | { kind: 'unsupported'; platform: NodeJS.Platform }
  | { kind: 'error'; message: string }

export interface ReadClipboardImageOptions {
  readonly keep?: number
  readonly now?: () => number
  readonly platform?: NodeJS.Platform
  readonly run?: ClipboardImageRunner
  readonly sessionId?: null | string
  readonly tmpBase?: string
}

const execFileAsync = promisify(execFile)
const defaultRunner: ClipboardImageRunner = async (cmd, args) => {
  const { stderr, stdout } = await execFileAsync(cmd, [...args], { maxBuffer: 1024 * 1024, windowsHide: true })
  return { stderr, stdout }
}

const OSASCRIPT_PNG_TO_FILE = [
  'on run argv',
  '  set outPath to item 1 of argv',
  '  set pngData to the clipboard as «class PNGf»',
  '  set fp to open for access (POSIX file outPath) with write permission',
  '  write pngData to fp',
  '  close access fp',
  'end run',
].join('\n')

let pasteCounter = 0
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const pasteDirName = (sessionId: null | string | undefined): string =>
  `xerxes-clipboard-${(sessionId || 'shared').replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 48) || 'shared'}`

export const clipboardPasteDir = (sessionId: null | string | undefined, tmpBase: string = tmpdir()): string =>
  join(tmpBase, pasteDirName(sessionId))

export function sweepPasteFiles(dir: string, keep: number): void {
  let names: string[]
  try { names = readdirSync(dir).filter(n => n.startsWith('paste-')).sort() } catch { return }
  const excess = names.length - Math.max(0, keep)
  for (let i = 0; i < excess; i += 1) { try { unlinkSync(join(dir, names[i]!)) } catch { /* retry next sweep */ } }
}

async function sweepPasteFilesAsync(dir: string, keep: number): Promise<void> {
  let names: string[]
  try { names = (await readdir(dir)).filter(n => n.startsWith('paste-')).sort() } catch { return }
  const excess = names.length - Math.max(0, keep)
  if (excess > 0) await Promise.all(names.slice(0, excess).map(n => unlink(join(dir, n)).catch(() => undefined)))
}

async function fileSizeOf(path: string): Promise<number> {
  try { return (await stat(path)).size } catch { return 0 }
}

export function sniffImageDimensions(bytes: Uint8Array, mediaType: string): { height: number; width: number } | undefined {
  if (!bytes.length) return undefined
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (mediaType === 'image/png' && bytes.length >= 24) return { height: view.getUint32(20), width: view.getUint32(16) }
  if (mediaType === 'image/gif' && bytes.length >= 10) return { height: view.getUint16(8, true), width: view.getUint16(6, true) }
  if (mediaType === 'image/jpeg') {
    for (let offset = 2; offset + 9 < bytes.length && bytes[offset] === 0xff;) {
      const marker = bytes[offset + 1]!
      if (marker === 0x01 || marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) { offset += 2; continue }
      const length = view.getUint16(offset + 2)
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return { height: view.getUint16(offset + 5), width: view.getUint16(offset + 7) }
      }
      offset += 2 + length
    }
    return undefined
  }
  if (mediaType === 'image/webp' && bytes.length >= 30 && String.fromCharCode(...bytes.slice(12, 16)) === 'VP8X') {
    return { width: 1 + (bytes[24]! | (bytes[25]! << 8) | (bytes[26]! << 16)), height: 1 + (bytes[27]! | (bytes[28]! << 8) | (bytes[29]! << 16)) }
  }
  return undefined
}

export async function readClipboardImage(options: ReadClipboardImageOptions = {}): Promise<ClipboardImageRead> {
  const platform = options.platform ?? process.platform
  if (platform !== 'darwin') return { kind: 'unsupported', platform }
  const run = options.run ?? defaultRunner, keep = options.keep ?? CLIPBOARD_PASTE_KEEP, now = options.now ?? Date.now
  const dir = clipboardPasteDir(options.sessionId, options.tmpBase ?? tmpdir())
  try {
    await mkdir(dir, { mode: 0o700, recursive: true })
    await chmod(dir, 0o700)
  } catch (error) {
    return { kind: 'error', message: `could not create the clipboard temp directory: ${errMsg(error)}` }
  }
  const target = join(dir, `paste-${now()}-${process.pid}-${pasteCounter++}.png`)
  let wrote = false
  try { await run('pngpaste', [target]); wrote = (await fileSizeOf(target)) > 0 } catch { wrote = false }
  if (!wrote) {
    await unlink(target).catch(() => undefined)
    try { await run('osascript', ['-e', OSASCRIPT_PNG_TO_FILE, target]); wrote = (await fileSizeOf(target)) > 0 } catch { wrote = false }
  }
  if (!wrote) { await unlink(target).catch(() => undefined); return { kind: 'no-image' } }
  try {
    const attachment = await loadImageAttachment(target)
    await sweepPasteFilesAsync(dir, keep)
    const head = Buffer.from(attachment.data.slice(0, DIMENSION_HEAD_B64_CHARS), 'base64')
    const dimensions = sniffImageDimensions(new Uint8Array(head.buffer, head.byteOffset, head.byteLength), attachment.mediaType)
    return { kind: 'image', attachment, ...(dimensions ?? {}) }
  } catch (error) {
    const size = await fileSizeOf(target)
    await unlink(target).catch(() => undefined)
    if (error instanceof ImageAttachmentError) {
      if (/per-image limit/.test(error.message)) return { kind: 'too-large', size }
      if (/not a png, jpeg, gif, or webp image/.test(error.message)) return { kind: 'not-image' }
      return { kind: 'no-image' }
    }
    return { kind: 'error', message: errMsg(error) }
  }
}
