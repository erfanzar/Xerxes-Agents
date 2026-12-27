// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { lstat, realpath, stat } from 'node:fs/promises'
import { dirname, extname, isAbsolute, relative, resolve } from 'node:path'

import { sniffImageMediaType } from '../core/multimodal.js'
import { OfficeZipEntryTooLargeError, UnsupportedOfficeZipError } from '../skills/powerpoint/errors.js'
import { openOfficeZip } from '../skills/powerpoint/zip.js'
import { readDelimited } from './previews/delimited.js'
import { PREVIEW_FILE_LIMITS } from './previews/limits.js'
import { opensWith, readPaper, readSlides, readThumbnail, type QuickLookOptions } from './previews/quickLook.js'
import { readSlideText } from './previews/slideText.js'
import { readWorkbook, WorkbookFormatError } from './previews/spreadsheet.js'
import { defaultSpaceAfter, DocumentFormatError, readWordDocument } from './previews/wordDocument.js'
import { XmlTooComplexError } from './previews/xmlTree.js'

const MAX_BYTES = 128 * 1024
const PREVIEW_LIMIT_MSG = 'File preview is limited to the selected workspace'
const EDIT_LIMIT_MSG = 'File editing is limited to the selected workspace'
const UTF8_FATAL = new TextDecoder('utf-8', { fatal: true }), LATIN1 = new TextDecoder('latin1'), ENCODER = new TextEncoder()

export const PREVIEW_KINDS = ['table', 'image', 'pdf', 'sheet', 'document', 'html', 'slides', 'page'] as const
export type PreviewKind = (typeof PREVIEW_KINDS)[number]
export interface PreviewOptions { readonly kinds: ReadonlySet<PreviewKind>; readonly sheet: number; readonly quickLook?: QuickLookOptions }
export type PreviewUnavailableReason = 'too_large' | 'unsupported' | 'unreadable' | 'missing'
export interface ResolvedPreviewPath { readonly file: string; readonly local: string; readonly readOnly: boolean }
export interface PreviewAccessPolicy { readonly allowGlobalRead?: boolean; readonly blockedExternalRoots?: readonly string[] }

const EXTENSION_KINDS: Readonly<Record<string, PreviewKind>> = {
  '.csv': 'table', '.tsv': 'table', '.tab': 'table',
  '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.gif': 'image', '.webp': 'image', '.svg': 'image',
  '.pdf': 'pdf', '.xlsx': 'sheet', '.xlsm': 'sheet', '.docx': 'document', '.docm': 'document',
  '.doc': 'page', '.pptx': 'slides', '.pptm': 'slides', '.ppsx': 'slides', '.ppt': 'slides',
  '.html': 'html', '.htm': 'html', '.xhtml': 'html',
}
const KIND_LABELS: Readonly<Record<PreviewKind, string>> = {
  table: 'tables', image: 'images', pdf: 'PDFs', sheet: 'workbooks', document: 'documents', html: 'web pages', slides: 'presentations', page: 'documents',
}
const SENSITIVE_SYSTEM_PATHS: ReadonlySet<string> = new Set([
  '/etc/passwd', '/etc/shadow', '/etc/master.passwd', '/etc/sudoers',
  '/private/etc/passwd', '/private/etc/shadow', '/private/etc/master.passwd', '/private/etc/sudoers',
])
const SENSITIVE_EXTERNAL_DIR_SEGMENTS: ReadonlySet<string> = new Set([
  '.ssh', '.gnupg', '.aws', '.kube', '.docker', 'credentials', 'credential', 'secrets', 'secret', 'keychain', 'provider-accounts',
])
const SENSITIVE_SYSTEM_GENERATED_SEGMENTS: ReadonlySet<string> = new Set([
  'credentials', 'credential', 'secrets', 'secret', 'tokens', 'token', 'auth', 'oauth', 'keys', 'key', 'keychain', 'cookies', 'cookie', 'session_tokens',
])
const SENSITIVE_EXTERNAL_BASENAMES: ReadonlySet<string> = new Set([
  '.env', '.netrc', '.npmrc', '.pypirc', '.credentials.json', 'antigravity-oauth-token', 'auth.json', 'credentials.json',
  'env.json', 'profiles.json', 'secrets.json', 'token.json', 'tokens.json', 'oauth_creds.json', 'application_default_credentials.json',
  'id_rsa', 'id_ed25519', 'id_ecdsa', 'id_dsa',
])
const SENSITIVE_EXTERNAL_EXTENSIONS: ReadonlySet<string> = new Set(['.pem', '.key', '.p12', '.pfx', '.jks', '.keystore'])

const versionOf = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex')
const b64 = (bytes: Uint8Array): string => Buffer.from(bytes).toString('base64')
const unavailable = (path: string, size: number, reason: PreviewUnavailableReason, error: string) => ({ ok: false as const, path, reason, error, size })
const tryUtf8 = (bytes: Uint8Array): string | undefined => { try { return UTF8_FATAL.decode(bytes) } catch { return undefined } }

export function previewOptionsOf(params: Readonly<Record<string, unknown>>): PreviewOptions | undefined {
  const { kinds, sheet } = params
  if (sheet !== undefined && sheet !== null && (typeof sheet !== 'number' || !Number.isSafeInteger(sheet) || sheet < 0 || sheet > 4095)) {
    throw new TypeError('sheet must be a sheet index from 0 to 4095')
  }
  if (kinds === undefined || kinds === null) return undefined
  if (!Array.isArray(kinds) || kinds.length > 16 || kinds.some(k => typeof k !== 'string' || k.length > 32)) {
    throw new TypeError('kinds must be a list of at most 16 preview kind names')
  }
  return { kinds: new Set(kinds.filter((k): k is PreviewKind => (PREVIEW_KINDS as readonly string[]).includes(k))), sheet: typeof sheet === 'number' ? sheet : 0 }
}

function relativeIfContained(root: string, target: string): string | undefined {
  const rel = relative(root, target)
  if (!rel || rel === '.' || isAbsolute(rel)) return undefined
  const segs = rel.split(/[\\/]+/)
  return segs.length === 0 || segs[0] === '..' || segs.includes('..') ? undefined : rel
}

function isSensitiveExternalRelativePath(relPath: string): boolean {
  const segs = relPath.split(/[\\/]+/).filter(Boolean).map(s => s.toLowerCase())
  if (!segs.length) return true
  let inSysGen = false
  for (let i = 0; i < segs.length; i += 1) {
    const seg = segs[i]!, isLast = i === segs.length - 1
    if (seg === '.system_generated') { inSysGen = true; continue }
    if ((inSysGen && SENSITIVE_SYSTEM_GENERATED_SEGMENTS.has(seg)) || (!isLast && SENSITIVE_EXTERNAL_DIR_SEGMENTS.has(seg))) return true
    if (isLast && (
      SENSITIVE_EXTERNAL_BASENAMES.has(seg) || seg.startsWith('.env.') || seg.startsWith('antigravity-oauth-token')
      || seg === 'provider-accounts' || SENSITIVE_EXTERNAL_EXTENSIONS.has(extname(seg))
    )) return true
  }
  return false
}

function isSensitiveGlobalPath(canonicalPath: string): boolean {
  const n = canonicalPath.replaceAll('\\', '/').toLowerCase()
  return SENSITIVE_SYSTEM_PATHS.has(n) || /(?:^|\/)etc\/(?:passwd|shadow|master\.passwd|sudoers)$/.test(n)
    || /(?:^|\/)\.gemini\/antigravity(?:-cli)?(?:\/|$)/.test(n) || isSensitiveExternalRelativePath(n.replace(/^\/+/, ''))
}

function assertValidPath(path: unknown): asserts path is string {
  if (typeof path !== 'string' || !path || path.length > 4096 || path.includes('\0')) throw new TypeError('Choose a valid workspace file path')
}

async function resolveRootLists(roots: readonly string[] | undefined, requireDir: boolean): Promise<{ canonical: string[]; raw: string[] }> {
  const canonical: string[] = [], raw: string[] = []
  for (const r of roots ?? []) {
    if (typeof r !== 'string' || !r.trim() || r.includes('\0')) continue
    const norm = resolve(r)
    raw.push(norm)
    try {
      const real = await realpath(norm)
      if ((!requireDir || (await stat(real)).isDirectory()) && !canonical.includes(real)) canonical.push(real)
    } catch { if (!requireDir && !canonical.includes(norm)) canonical.push(norm) }
  }
  return { canonical, raw }
}

export async function resolvePreviewPath(
  cwd: string, path: unknown, allowedReadRoots?: readonly string[], policy?: PreviewAccessPolicy,
): Promise<ResolvedPreviewPath> {
  assertValidPath(path)
  const rawWs = resolve(cwd), root = await realpath(rawWs), rawIsAbs = isAbsolute(path), candidate = resolve(root, path)
  const allowGlobal = policy?.allowGlobalRead === true && rawIsAbs && !path.split(/[\\/]+/).includes('..')
  const allowed = rawIsAbs ? await resolveRootLists(allowedReadRoots, true) : { canonical: [], raw: [] }
  const blocked = allowGlobal ? await resolveRootLists(policy?.blockedExternalRoots, false) : { canonical: [], raw: [] }
  const blockedAll = [...blocked.canonical, ...blocked.raw], allowedAll = [...allowed.canonical, ...allowed.raw]
  const inBlocked = (t: string) => blockedAll.some(b => t === b || relativeIfContained(b, t) !== undefined)

  let file: string
  try {
    file = await realpath(candidate)
  } catch (error) {
    const lexInWs = relativeIfContained(root, candidate) !== undefined || relativeIfContained(rawWs, candidate) !== undefined
    const lexInAllowed = rawIsAbs && allowedAll.some(a => { const rel = relativeIfContained(a, candidate); return rel !== undefined && !isSensitiveExternalRelativePath(rel) })
    const lexGlobal = allowGlobal && !inBlocked(candidate) && !isSensitiveGlobalPath(candidate)
    if (!lexInWs && !lexInAllowed && !lexGlobal) throw new Error(PREVIEW_LIMIT_MSG)
    try {
      if ((await lstat(candidate)).isSymbolicLink() && !lexGlobal) throw new Error(PREVIEW_LIMIT_MSG)
    } catch (lstatErr) {
      if (lstatErr instanceof Error && lstatErr.message === PREVIEW_LIMIT_MSG) throw lstatErr
      try {
        const rp = await realpath(dirname(candidate))
        const pWs = rp === root || relativeIfContained(root, rp) !== undefined
        const pAllowed = rawIsAbs && allowed.canonical.some(a => rp === a || ((rel => rel !== undefined && !isSensitiveExternalRelativePath(`${rel}/_`))(relativeIfContained(a, rp))))
        const pGlobal = allowGlobal && !inBlocked(rp) && !isSensitiveGlobalPath(rp)
        if (!pWs && !pAllowed && !pGlobal) throw new Error(PREVIEW_LIMIT_MSG)
      } catch (parentErr) { if (parentErr instanceof Error && parentErr.message === PREVIEW_LIMIT_MSG) throw parentErr }
    }
    throw error
  }

  const assertFile = async () => { if (!(await stat(file)).isFile()) throw new Error('Choose a regular file to preview') }
  const local = relativeIfContained(root, file)
  if (local !== undefined) { await assertFile(); return { file, local, readOnly: false } }
  if (!rawIsAbs) throw new Error(PREVIEW_LIMIT_MSG)
  for (const a of allowed.canonical) {
    const rel = relativeIfContained(a, file)
    if (rel === undefined) continue
    if (isSensitiveExternalRelativePath(rel)) throw new Error(PREVIEW_LIMIT_MSG)
    await assertFile(); return { file, local: file, readOnly: true }
  }
  if (allowGlobal && !inBlocked(candidate) && !inBlocked(file) && !isSensitiveGlobalPath(file)) {
    await assertFile(); return { file, local: file, readOnly: true }
  }
  throw new Error(PREVIEW_LIMIT_MSG)
}

async function workspaceFileForEdit(cwd: string, path: unknown): Promise<{ file: string; local: string }> {
  assertValidPath(path)
  const rawWs = resolve(cwd), root = await realpath(rawWs), candidate = resolve(root, path)
  let file: string
  try { file = await realpath(candidate) }
  catch (error) {
    if (relativeIfContained(root, candidate) === undefined && relativeIfContained(rawWs, candidate) === undefined) throw new Error(EDIT_LIMIT_MSG)
    throw error
  }
  const local = relativeIfContained(root, file)
  if (local === undefined) throw new Error(EDIT_LIMIT_MSG)
  if (!(await stat(file)).isFile()) throw new Error('Choose a regular file to edit')
  return { file, local }
}

class NotTextError extends Error {}

async function textPreview(file: string, local: string, readOnly = false) {
  const blob = Bun.file(file), truncated = blob.size > MAX_BYTES
  const bytes = new Uint8Array(await blob.slice(0, MAX_BYTES).arrayBuffer())
  let content: string
  try { content = new TextDecoder('utf-8', { fatal: true }).decode(bytes, { stream: truncated }) }
  catch { throw new NotTextError('This file is not UTF-8 text and cannot be previewed') }
  if (content.includes('\0')) throw new NotTextError('This binary file cannot be previewed as text')
  return { ok: true as const, path: local, content, truncated, ...(readOnly ? { read_only: true as const } : {}), ...(truncated || readOnly ? {} : { version: versionOf(bytes) }) }
}

export async function previewWorkspaceFile(cwd: string, path: unknown, allowedReadRoots?: readonly string[], policy?: PreviewAccessPolicy) {
  const { file, local, readOnly } = await resolvePreviewPath(cwd, path, allowedReadRoots, policy)
  try { return await textPreview(file, local, readOnly) }
  catch (error) { throw error instanceof NotTextError ? new Error(error.message) : error }
}

export async function previewWorkspaceFileRich(
  cwd: string, path: unknown, options: PreviewOptions, allowedReadRoots?: readonly string[], policy?: PreviewAccessPolicy,
) {
  const { file, local, readOnly } = await resolvePreviewPath(cwd, path, allowedReadRoots, policy)
  const size = (await stat(file)).size, ext = extname(local).toLowerCase(), kind = EXTENSION_KINDS[ext]
  if (kind === undefined || !options.kinds.has(kind)) {
    try { return { ...(await textPreview(file, local, readOnly)), kind: 'text' as const, size } }
    catch (error) {
      if (!(error instanceof NotTextError)) throw error
      return unavailable(local, size, 'unsupported', 'This kind of file has no preview here. Open it in its default app to see it.')
    }
  }
  const limit = PREVIEW_FILE_LIMITS[kind]
  const tooLarge = (n: number) => ({ ...unavailable(local, n, 'too_large', `This file is ${formatBytes(n)}. Previews of ${KIND_LABELS[kind]} are limited to ${formatBytes(limit)}.`), limit })
  if (size > limit) return tooLarge(size)
  if (kind === 'page' || (kind === 'document' && options.kinds.has('page'))) {
    const page = await paperPreview(file, kind, options)
    if (page) return { ok: true as const, path: local, size, ...(readOnly ? { read_only: true as const } : {}), kind: 'page' as const, ...page }
    if (kind === 'page') return unavailable(local, size, 'unreadable', 'This document cannot be shown here. Open the file in its default app to read it.')
  }
  if (kind === 'slides') return slidesPreview({ ok: true as const, path: local, size, ...(readOnly ? { read_only: true as const } : {}) }, file, options)
  const bytes = new Uint8Array(await Bun.file(file).slice(0, limit + 1).arrayBuffer())
  if (bytes.byteLength > limit) return tooLarge(bytes.byteLength)
  const base = { ok: true as const, path: local, size: bytes.byteLength, ...(readOnly ? { read_only: true as const } : {}) }
  switch (kind) {
    case 'html': {
      const content = tryUtf8(bytes)
      if (content === undefined) return unavailable(local, size, 'unreadable', 'This web page is not UTF-8 text, so it cannot be shown here.')
      return { ...base, kind, content, truncated: false, ...(!readOnly && bytes.byteLength <= MAX_BYTES ? { version: versionOf(bytes) } : {}) }
    }
    case 'image': {
      if (ext === '.svg') {
        const text = tryUtf8(bytes)
        if (text === undefined) return unavailable(local, size, 'unreadable', 'This SVG file is not UTF-8 text.')
        return /<svg[\s>]/i.test(text) ? { ...base, kind, media_type: 'image/svg+xml', data: b64(bytes) } : unavailable(local, size, 'unreadable', 'This file is not an SVG image.')
      }
      const mediaType = sniffImageMediaType(bytes)
      return mediaType ? { ...base, kind, media_type: mediaType, data: b64(bytes) } : unavailable(local, size, 'unreadable', 'This file is not a PNG, JPEG, GIF or WebP image.')
    }
    case 'pdf':
      return LATIN1.decode(bytes.subarray(0, 1024)).includes('%PDF-')
        ? { ...base, kind, media_type: 'application/pdf', data: b64(bytes) }
        : unavailable(local, size, 'unreadable', 'This file is not a PDF document.')
    case 'table': {
      const t = readDelimited(bytes, local)
      return { ...base, kind, delimiter: t.delimiter, encoding: t.encoding, header: t.header, rows: t.rows, total_rows: t.totalRows, total_columns: t.totalColumns, truncated: t.truncated }
    }
    case 'sheet':
    case 'document': {
      const noun = kind === 'sheet' ? 'workbook' : 'document'
      if (bytes[0] === 0xd0 && bytes[1] === 0xcf && bytes[2] === 0x11 && bytes[3] === 0xe0) {
        return unavailable(local, bytes.byteLength, 'unreadable', `This ${noun} is password-protected or saved in the old binary Office format, so it cannot be previewed.`)
      }
      try {
        const zip = openOfficeZip(bytes)
        if (kind === 'sheet') {
          const wb = await readWorkbook(zip, options.sheet)
          return { ...base, kind, sheets: wb.sheets, sheet: wb.sheet, rows: wb.rows, total_rows: wb.totalRows, total_columns: wb.totalColumns, truncated: wb.truncated, ...(wb.notice ? { notice: wb.notice } : {}) }
        }
        const doc = readWordDocument(zip)
        return { ...base, kind, blocks: doc.blocks, truncated: doc.truncated }
      } catch (error) {
        if (error instanceof OfficeZipEntryTooLargeError || error instanceof XmlTooComplexError) {
          return unavailable(local, bytes.byteLength, 'too_large', `This ${noun} holds more content than a preview reads. Open it in its default app to see it.`)
        }
        if (error instanceof UnsupportedOfficeZipError || error instanceof WorkbookFormatError || error instanceof DocumentFormatError) {
          return unavailable(local, bytes.byteLength, 'unreadable', `This ${noun} could not be read: ${error.message}.`)
        }
        throw error
      }
    }
  }
}

/** A Word file as its pages look, where the computer can draw them. The caller falls back to its text. */
async function paperPreview(file: string, kind: PreviewKind, options: PreviewOptions) {
  let spaceAfter = 0
  if (kind === 'document') { try { spaceAfter = defaultSpaceAfter(openOfficeZip(new Uint8Array(await Bun.file(file).arrayBuffer()))) } catch { return undefined } }
  return readPaper(file, spaceAfter, options.quickLook)
}

/** The slides as they look where the computer can draw them, else their words, else a plain reason. */
async function slidesPreview(base: { readonly ok: true; readonly path: string; readonly size: number }, file: string, options: PreviewOptions) {
  const deck = await readSlides(file, options.quickLook)
  if (deck) return { ...base, kind: 'slides' as const, width: deck.width, height: deck.height, css: deck.css, slides: deck.slides, images: deck.images, total_slides: deck.totalSlides }
  const unreadable = unavailable(base.path, base.size, 'unreadable', 'These slides cannot be shown here. Open the file in its default app to see them.')
  if (!options.kinds.has('document') || base.size > PREVIEW_FILE_LIMITS.document) return unreadable
  try {
    const { blocks, truncated } = readSlideText(openOfficeZip(new Uint8Array(await Bun.file(file).arrayBuffer())))
    return { ...base, kind: 'document' as const, blocks, truncated, note: 'These are the words on the slides. Open the file in its default app to see how they look.' }
  } catch { return unreadable }
}

const THUMBNAIL_PIXELS = 720, thumbnails = new Map<string, { readonly data: string; readonly media_type: string } | null>()

/** A small picture of a file for its card, and the app that opens it. Kept in memory until the file changes. */
export async function thumbnailWorkspaceFile(cwd: string, path: unknown, allowedReadRoots?: readonly string[], policy?: PreviewAccessPolicy, quickLook?: QuickLookOptions) {
  let resolved: ResolvedPreviewPath
  try { resolved = await resolvePreviewPath(cwd, path, allowedReadRoots, policy) }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; return { ...unavailable(String(path), 0, 'missing', 'This file was moved or deleted.') } }
  const { file, local } = resolved, info = await stat(file), key = `${file}\0${info.mtimeMs}\0${info.size}`
  let picture = thumbnails.get(key)
  if (picture === undefined) {
    const drawn = await readThumbnail(file, THUMBNAIL_PIXELS, quickLook)
    const bytes = drawn ?? (EXTENSION_KINDS[extname(file).toLowerCase()] === 'image' && info.size <= 2 * 1024 * 1024 ? new Uint8Array(await Bun.file(file).arrayBuffer()) : undefined)
    const type = bytes && sniffImageMediaType(bytes)
    picture = bytes && type ? { data: b64(bytes), media_type: type } : null
    thumbnails.set(key, picture)
    if (thumbnails.size > 60) thumbnails.delete(thumbnails.keys().next().value!)
  }
  const app = await opensWith(file, quickLook)
  return { ok: true as const, path: local, size: info.size, modified_at: Math.round(info.mtimeMs), ...(picture ? { kind: 'image' as const, ...picture } : {}), ...(app ? { opens_with: app } : {}) }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB']
  let value = bytes / 1024, unit = 0
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1 }
  return `${value >= 10 || Number.isInteger(value) ? Math.round(value) : value.toFixed(1)} ${units[unit]}`
}

export async function writeWorkspaceFile(cwd: string, path: unknown, content: unknown, baseVersion: unknown) {
  if (typeof content !== 'string') throw new TypeError('content must be text')
  if (typeof baseVersion !== 'string' || !/^[0-9a-f]{64}$/.test(baseVersion)) throw new TypeError('base_version must be the version the file was opened at')
  const encoded = ENCODER.encode(content)
  if (encoded.byteLength > MAX_BYTES) throw new Error('Files over 128 KiB cannot be edited here')
  if (content.includes('\0')) throw new Error('Text files cannot contain NUL characters')
  const { file, local } = await workspaceFileForEdit(cwd, path)
  if (versionOf(new Uint8Array(await Bun.file(file).arrayBuffer())) !== baseVersion) {
    return { ok: false as const, conflict: true, path: local, error: 'This file changed on disk since you opened it. Reload it to see the new version, then edit again.' }
  }
  await Bun.write(file, encoded)
  return { ok: true as const, path: local, version: versionOf(encoded) }
}
