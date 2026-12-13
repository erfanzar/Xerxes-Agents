// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pure shared media & external-link validation for preload, hosts, and renderer. */

export const OPEN_EXTERNAL_CHANNEL = 'desktop:open-external'
export const IMAGE_DATA_CHANNEL = 'desktop:image-data'
export const PROJECT_ICON_CHANNEL = 'desktop:project-icon'
export const PROJECT_ICON_MAX_DATA_BYTES = 512 * 1024
export const CHAT_IMAGE_MAX_BYTES = 10 * 1024 * 1024
export const CHAT_IMAGE_PATH_MAX_LENGTH = 4096
export const EXTERNAL_URL_MAX_LENGTH = 2048
export const UNSUPPORTED_IMAGE = 'only PNG, JPEG, GIF, WebP and SVG images can be shown'

export type ChatImageResult = { readonly ok: true; readonly url: string } | { readonly ok: false; readonly error: string }
export interface ChatImageRequest { readonly path: string; readonly cwd?: string; readonly sessionKey?: string }
export interface ChatImageRequestWire { readonly path: string; readonly cwd?: string; readonly session_key?: string }

const PROJECT_ICON_DATA_URL = /^data:(image\/(?:png|jpeg|gif|webp|svg\+xml|x-icon|vnd\.microsoft\.icon));base64,([A-Za-z0-9+/]*={0,2})$/i
const DATA_URL = /^data:(image\/(?:png|jpeg|gif|webp|svg\+xml));base64,([A-Za-z0-9+/]*={0,2})$/i
const IMAGE_TYPES: Readonly<Record<string, string>> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', svg: 'image/svg+xml',
}
const plainText = (v: string, max: number): boolean => v.length > 0 && v.length <= max && !/[\x00-\x1f\x7f]/.test(v)

export function asProjectIconDataUrl(value: unknown): string | null {
  if (typeof value !== 'string' || !value) return null
  const m = PROJECT_ICON_DATA_URL.exec(value), data = m?.[2] ?? ''
  if (!m?.[1] || !data || data.length % 4 !== 0 || Math.floor((data.length * 3) / 4) > PROJECT_ICON_MAX_DATA_BYTES) return null
  return `data:${m[1].toLowerCase()};base64,${data}`
}

export function chatImageTypeOf(path: string): string | undefined {
  const m = /\.([A-Za-z0-9]{1,5})$/.exec(path)
  return m?.[1] ? IMAGE_TYPES[m[1].toLowerCase()] : undefined
}

export function checkChatImagePath(value: unknown): { readonly path: string } | { readonly error: string } {
  if (typeof value !== 'string' || !value) return { error: 'no image path was given' }
  if (value.length > CHAT_IMAGE_PATH_MAX_LENGTH) return { error: 'the image path is too long' }
  if (/[\x00-\x1f\x7f]/.test(value)) return { error: 'the image path contains control characters' }
  return chatImageTypeOf(value) ? { path: value } : { error: UNSUPPORTED_IMAGE }
}

export function chatImageDataUrl(value: string): ChatImageResult {
  const m = DATA_URL.exec(value)
  if (!m?.[1]) return { ok: false, error: /^data:image\//i.test(value) ? 'only base64 PNG, JPEG, GIF, WebP and SVG data URLs can be shown' : 'not an image data URL' }
  const data = m[2] ?? ''
  if (!data || data.length % 4 !== 0) return { ok: false, error: 'the image data is not valid base64' }
  if (Math.floor((data.length * 3) / 4) > CHAT_IMAGE_MAX_BYTES) return { ok: false, error: 'the image is larger than 10 MB' }
  return { ok: true, url: `data:${m[1].toLowerCase()};base64,${data}` }
}

export function asChatImageResult(value: unknown): ChatImageResult {
  if (typeof value === 'object' && value !== null && 'ok' in value) {
    if (value.ok === true && 'url' in value && typeof value.url === 'string') return chatImageDataUrl(value.url)
    if (value.ok === false && 'error' in value && typeof value.error === 'string' && value.error) return { ok: false, error: value.error.slice(0, 300) }
  }
  return { ok: false, error: 'the app returned no image' }
}

export const chatImageWire = (r: ChatImageRequest): ChatImageRequestWire => ({
  path: r.path, ...(r.cwd ? { cwd: r.cwd } : {}), ...(r.sessionKey ? { session_key: r.sessionKey } : {}),
})

export function chatImageRequestOf(value: unknown): ChatImageRequest | { readonly error: string } {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return { error: 'the image request is malformed' }
  const r = value as Record<string, unknown>
  for (const k of Object.keys(r)) if (k !== 'path' && k !== 'cwd' && k !== 'session_key') return { error: 'the image request is malformed' }
  if (typeof r.path !== 'string' || !plainText(r.path, CHAT_IMAGE_PATH_MAX_LENGTH)) return { error: typeof r.path === 'string' && r.path ? 'the image path is not valid' : 'no image path was given' }
  if (r.cwd !== undefined && r.cwd !== null && (typeof r.cwd !== 'string' || !plainText(r.cwd, CHAT_IMAGE_PATH_MAX_LENGTH) || !isAbsolutePath(r.cwd))) return { error: 'the task folder is not an absolute path' }
  if (r.session_key !== undefined && r.session_key !== null && (typeof r.session_key !== 'string' || !plainText(r.session_key, 256))) return { error: 'the session key is not valid' }
  return { path: r.path, ...(typeof r.cwd === 'string' ? { cwd: r.cwd } : {}), ...(typeof r.session_key === 'string' ? { sessionKey: r.session_key } : {}) }
}

export const isAbsolutePath = (path: string): boolean => path.startsWith('/') || path.startsWith('\\\\') || /^[A-Za-z]:[\\/]/.test(path)

export function fileUrlPath(value: string): string | undefined {
  if (!/^file:/i.test(value)) return undefined
  let url: URL
  try { url = new URL(value) } catch { return undefined }
  if (url.protocol !== 'file:' || (url.hostname && url.hostname !== 'localhost')) return undefined
  let path: string
  try { path = decodeURIComponent(url.pathname) } catch { return undefined }
  return !path || path.includes('\0') ? undefined : (/^\/[A-Za-z]:\//.test(path) ? path.slice(1) : path)
}

export function externalUrlOf(value: unknown): string | undefined {
  if (typeof value !== 'string' || !value || value.length > EXTERNAL_URL_MAX_LENGTH || /[\s\x00-\x1f\x7f]/.test(value)) return undefined
  let url: URL
  try { url = new URL(value) } catch { return undefined }
  const valid = url.protocol === 'http:' || url.protocol === 'https:' ? Boolean(url.hostname) : url.protocol === 'mailto:' ? Boolean(url.pathname) : false
  return valid && url.href.length <= EXTERNAL_URL_MAX_LENGTH ? url.href : undefined
}
