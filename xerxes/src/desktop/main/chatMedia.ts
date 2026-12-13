// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Reads validated chat images as data URLs for Electron main and VS Code host. */

import { readFile, realpath, stat } from 'node:fs/promises'
import { isAbsolute, relative, resolve, sep } from 'node:path'

import { sniffImageMediaType } from '../../core/multimodal.js'
import {
  CHAT_IMAGE_MAX_BYTES, UNSUPPORTED_IMAGE, chatImageDataUrl, chatImageTypeOf, checkChatImagePath, fileUrlPath,
  type ChatImageRequest, type ChatImageResult,
} from '../chatMediaShared.js'

const fail = (error: string): ChatImageResult => ({ ok: false, error })
const SVG_ROOT = /<svg[\s>]/i
const AGY_BRAIN_IMAGE_PATH_RE = /(?:^|[\\/])\.gemini[\\/]antigravity(?:-cli)?[\\/]brain[\\/][A-Za-z0-9][A-Za-z0-9._-]{0,127}[\\/]([A-Za-z0-9][A-Za-z0-9._ -]{0,200}\.(?:png|jpe?g|gif|webp|svg))$/i

function fileSystemReason(error: unknown): string {
  const code = typeof error === 'object' && error !== null && 'code' in error ? error.code : undefined
  if (code === 'ENOENT' || code === 'ENOTDIR') return 'the file does not exist'
  if (code === 'EACCES' || code === 'EPERM') return 'permission to read the file was denied'
  return code === 'ELOOP' ? 'the path loops through symlinks' : 'the file could not be read'
}

const escapes = (root: string, target: string): boolean => {
  const inside = relative(root, target)
  return !inside || isAbsolute(inside) || inside.split(sep)[0] === '..'
}

const requestedPath = (value: string): string | undefined => (/^file:/i.test(value) ? fileUrlPath(value) : value)

export async function readLocalChatImage(value: string, workspace: string | null): Promise<ChatImageResult> {
  const checked = checkChatImagePath(value)
  if ('error' in checked) return fail(checked.error)
  const path = requestedPath(value)
  if (path === undefined) return fail('only file URLs on this computer can be shown')
  let root: string | undefined, target: string
  if (isAbsolute(path)) target = resolve(path)
  else {
    if (!workspace || !isAbsolute(workspace)) return fail('a relative image path needs an open workspace')
    root = resolve(workspace); target = resolve(root, path)
    if (escapes(root, target)) return fail('a relative image path must stay inside the workspace')
  }
  let real: string
  try {
    real = await realpath(target)
    if (root !== undefined && escapes(await realpath(root), real)) return fail('a relative image path must stay inside the workspace')
  } catch (error) { return fail(fileSystemReason(error)) }
  const named = chatImageTypeOf(real)
  if (!named) return fail(UNSUPPORTED_IMAGE)
  let bytes: Buffer
  try {
    const info = await stat(real)
    if (!info.isFile()) return fail('the path is not a regular file')
    if (info.size > CHAT_IMAGE_MAX_BYTES) return fail('the image is larger than 10 MB')
    if (info.size === 0) return fail('the image file is empty')
    bytes = await readFile(real)
  } catch (error) { return fail(fileSystemReason(error)) }
  if (bytes.length > CHAT_IMAGE_MAX_BYTES) return fail('the image is larger than 10 MB')
  if (named === 'image/svg+xml') {
    let text: string
    try { text = new TextDecoder('utf-8', { fatal: true }).decode(bytes) } catch { return fail('the SVG file is not UTF-8 text') }
    return SVG_ROOT.test(text) ? { ok: true, url: `data:image/svg+xml;base64,${bytes.toString('base64')}` } : fail('the file is not an SVG image')
  }
  const sniffed = sniffImageMediaType(bytes)
  return sniffed ? { ok: true, url: `data:${sniffed};base64,${bytes.toString('base64')}` } : fail('the file is not a PNG, JPEG, GIF or WebP image')
}

export type RuntimeCall = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>

function agyBrainImageArtifactIdOf(path: string): string | undefined {
  const filename = AGY_BRAIN_IMAGE_PATH_RE.exec(path.trim())?.[1]?.trim()
  return !filename || filename.includes('..') || filename.includes('/') || filename.includes('\\') ? undefined : `agy:${filename}`
}

export async function readRemoteChatImage(request: ChatImageRequest, call: RuntimeCall): Promise<ChatImageResult> {
  const checked = checkChatImagePath(request.path)
  if ('error' in checked) return fail(checked.error)
  const path = requestedPath(request.path)
  if (path === undefined) return fail('only file URLs on the workspace host can be shown')
  const agyArtifactId = agyBrainImageArtifactIdOf(path)
  if (agyArtifactId) {
    try {
      const res = await call('artifacts.read', { id: agyArtifactId, ...(request.sessionKey ? { session_key: request.sessionKey } : {}) })
      const art = res.ok === true && typeof res.artifact === 'object' && res.artifact !== null && !Array.isArray(res.artifact) ? (res.artifact as Record<string, unknown>) : null
      if (art?.kind === 'image' && typeof art.content === 'string') {
        const checkedUrl = chatImageDataUrl(art.content)
        if (checkedUrl.ok) return checkedUrl
      }
    } catch {}
  }
  if (chatImageTypeOf(path) !== 'image/svg+xml') return fail('the SSH workspace runtime sends text files only, so only SVG images from it can be shown')
  let result: Record<string, unknown>
  try {
    result = await call('workspace.filePreview', { path, ...(request.sessionKey ? { session_key: request.sessionKey } : {}) })
  } catch (error) {
    return fail((error instanceof Error ? error.message : String(error)).replace(/^rpc -?\d+: /, '').slice(0, 300) || 'the runtime could not read the file')
  }
  if (result.ok !== true || typeof result.content !== 'string') {
    return fail(typeof result.error === 'string' && result.error ? result.error.slice(0, 300) : 'the runtime could not read the file')
  }
  if (result.truncated === true) return fail('the SVG is larger than the 128 KB the runtime sends')
  if (!SVG_ROOT.test(result.content)) return fail('the file is not an SVG image')
  return { ok: true, url: `data:image/svg+xml;base64,${Buffer.from(result.content, 'utf8').toString('base64')}` }
}
