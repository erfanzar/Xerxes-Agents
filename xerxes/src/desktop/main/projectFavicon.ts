// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { open, readFile, realpath, stat } from 'node:fs/promises'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'

import { sniffImageMediaType } from '../../core/multimodal.js'
import { PROJECT_ICON_MAX_DATA_BYTES, asProjectIconDataUrl } from '../chatMediaShared.js'
import { setBoundedMapEntry } from './perfHygiene.js'

const MAX_CANDIDATE_BYTES = 6 * 1024 * 1024, RESIZE_THRESHOLD_BYTES = 48 * 1024, SOURCE_SCAN_BYTES = 128 * 1024
const POSITIVE_TTL_MS = 10 * 60_000, NEGATIVE_TTL_MS = 60_000, CACHE_CAPACITY = 512

const FAVICON_CANDIDATES = [
  'favicon.svg', 'favicon.ico', 'favicon.png', 'public/favicon.svg', 'public/favicon.ico', 'public/favicon.png',
  'app/favicon.ico', 'app/favicon.png', 'app/icon.svg', 'app/icon.png', 'app/icon.ico',
  'src/favicon.svg', 'src/favicon.ico', 'src/favicon.png', 'src/app/favicon.ico', 'src/app/icon.svg', 'src/app/icon.png',
  'assets/logo-128.png', 'assets/icon.svg', 'assets/icon.png', 'assets/logo.svg', 'assets/logo.png', 'assets/logo.webp',
  'docs/assets/logo.svg', 'docs/assets/logo.png', 'docs/public/favicon.svg', 'docs/public/favicon.png', 'docs/public/logo.png',
  'images/logo.svg', 'images/logo.png', 'static/favicon.svg', 'static/favicon.png', 'static/favicon.ico', '.idea/icon.svg',
] as const
const ICON_SOURCE_FILES = ['index.html', 'public/index.html', 'src/index.html', 'app/routes/__root.tsx', 'src/routes/__root.tsx', 'app/root.tsx', 'src/root.tsx'] as const
const FALLBACK_CANDIDATES = ['web/favicon.png', 'logo.svg', 'logo.png', 'icon.svg', 'icon.png'] as const
const ICON_MIME_BY_EXT: Readonly<Record<string, string>> = {
  svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', gif: 'image/gif', ico: 'image/x-icon',
}

const HTML_LINK_RE = /<link\b[^<>]*>/gi, HTML_ICON_REL_RE = /\brel=["'](?:icon|shortcut icon|apple-touch-icon)["']/i
const HTML_ICON_HREF_RE = /\bhref=["']([^"'?#]+)/i, OBJECT_ICON_REL_RE = /\brel\s*:\s*["'](?:icon|shortcut icon)["']/i
const OBJECT_ICON_HREF_RE = /\bhref\s*:\s*["']([^"'?#]+)/i, SVG_ROOT_RE = /<svg[\s>]/i

const escapes = (root: string, target: string): boolean => {
  const inside = relative(root, target)
  return !inside || isAbsolute(inside) || inside.split(sep)[0] === '..'
}
const mimeFromExtension = (filePath: string): string | undefined => ICON_MIME_BY_EXT[/\.([A-Za-z0-9]{1,5})$/.exec(filePath)?.[1]?.toLowerCase() ?? '']
const isIcoBytes = (b: Buffer): boolean => b.length >= 6 && b[0] === 0 && b[1] === 0 && b[2] === 1 && b[3] === 0

export function extractDeclaredIconHref(source: string): string | null {
  for (const [tag] of source.matchAll(HTML_LINK_RE)) {
    if (HTML_ICON_REL_RE.test(tag)) { const m = tag.match(HTML_ICON_HREF_RE); if (m?.[1]) return m[1] }
  }
  for (const chunk of source.split('}')) {
    if (OBJECT_ICON_REL_RE.test(chunk)) { const m = chunk.match(OBJECT_ICON_HREF_RE); if (m?.[1]) return m[1] }
  }
  return null
}

async function resolveContainedFile(realRoot: string, relativePath: string): Promise<string | null> {
  if (!relativePath || /[\x00-\x1f\x7f]/.test(relativePath) || /^(?:https?|data):/i.test(relativePath)) return null
  const clean = relativePath.trim().replace(/^\/+/, '')
  if (!clean) return null
  const candidate = resolve(realRoot, clean)
  if (escapes(realRoot, candidate)) return null
  try {
    const realTarget = await realpath(candidate)
    if (escapes(realRoot, realTarget)) return null
    const info = await stat(realTarget)
    return info.isFile() && info.size > 0 && info.size <= MAX_CANDIDATE_BYTES ? realTarget : null
  } catch { return null }
}

async function readHeadText(filePath: string): Promise<string | null> {
  try {
    const handle = await open(filePath, 'r')
    try {
      const buf = Buffer.alloc(SOURCE_SCAN_BYTES), { bytesRead } = await handle.read(buf, 0, SOURCE_SCAN_BYTES, 0)
      return bytesRead > 0 ? buf.subarray(0, bytesRead).toString('utf8') : null
    } finally { await handle.close() }
  } catch { return null }
}

export async function findProjectIconPath(cwd: string): Promise<string | null> {
  if (!cwd || !isAbsolute(cwd) || /[\x00-\x1f\x7f]/.test(cwd)) return null
  let realRoot: string
  try { if (!(await stat(cwd)).isDirectory()) return null; realRoot = await realpath(cwd) } catch { return null }
  const probe = async (candidates: readonly string[]): Promise<string | null> => {
    for (const c of candidates) { const hit = await resolveContainedFile(realRoot, c); if (hit && mimeFromExtension(hit)) return hit }
    return null
  }
  const direct = await probe(FAVICON_CANDIDATES)
  if (direct) return direct
  for (const sourceFile of ICON_SOURCE_FILES) {
    const resolved = await resolveContainedFile(realRoot, sourceFile)
    const href = resolved ? extractDeclaredIconHref((await readHeadText(resolved)) ?? '') : null
    if (!href) continue
    const clean = href.trim().replace(/^\/+/, '')
    const hit = await probe([join('public', clean), clean])
    if (hit) return hit
  }
  return probe(FALLBACK_CANDIDATES)
}

async function encodeIconFile(filePath: string, resizeToPng?: (bytes: Buffer) => Buffer | null): Promise<string | null> {
  const namedMime = mimeFromExtension(filePath)
  if (!namedMime) return null
  let bytes: Buffer
  try { bytes = await readFile(filePath) } catch { return null }
  if (bytes.length === 0 || bytes.length > MAX_CANDIDATE_BYTES) return null
  if (namedMime === 'image/svg+xml') {
    if (bytes.length > PROJECT_ICON_MAX_DATA_BYTES) return null
    try { if (!SVG_ROOT_RE.test(new TextDecoder('utf-8', { fatal: true }).decode(bytes))) return null } catch { return null }
    return asProjectIconDataUrl(`data:image/svg+xml;base64,${bytes.toString('base64')}`)
  }
  if (namedMime === 'image/x-icon' && isIcoBytes(bytes) && bytes.length <= PROJECT_ICON_MAX_DATA_BYTES) {
    return asProjectIconDataUrl(`data:image/x-icon;base64,${bytes.toString('base64')}`)
  }
  const sniffed = sniffImageMediaType(bytes)
  if (!sniffed) return null
  if (resizeToPng && (bytes.length > RESIZE_THRESHOLD_BYTES || bytes.length > PROJECT_ICON_MAX_DATA_BYTES)) {
    try {
      const resized = resizeToPng(bytes)
      if (resized && resized.length > 0 && resized.length <= PROJECT_ICON_MAX_DATA_BYTES) return asProjectIconDataUrl(`data:image/png;base64,${resized.toString('base64')}`)
    } catch { /* fall through to raw encoding */ }
  }
  return bytes.length <= PROJECT_ICON_MAX_DATA_BYTES ? asProjectIconDataUrl(`data:${sniffed};base64,${bytes.toString('base64')}`) : null
}

const iconCache = new Map<string, { readonly url: string | null; readonly expiresAt: number }>()
export function clearProjectIconCacheForTests(): void { iconCache.clear() }

export async function resolveProjectIconDataUrl(cwd: string, resizeToPng?: (bytes: Buffer) => Buffer | null): Promise<string | null> {
  if (!cwd || !isAbsolute(cwd) || /[\x00-\x1f\x7f]/.test(cwd)) return null
  const now = Date.now(), cached = iconCache.get(cwd)
  if (cached && cached.expiresAt > now) return cached.url
  const iconPath = await findProjectIconPath(cwd)
  const url = iconPath ? await encodeIconFile(iconPath, resizeToPng) : null
  setBoundedMapEntry(iconCache, cwd, { url, expiresAt: now + (url ? POSITIVE_TTL_MS : NEGATIVE_TTL_MS) }, CACHE_CAPACITY)
  return url
}
