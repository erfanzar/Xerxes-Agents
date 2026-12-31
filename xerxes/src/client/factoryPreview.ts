// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const FACTORY_PREVIEW_VIEWPORT = Object.freeze({ width: 1280, height: 900 })
export const FACTORY_PREVIEW_JOURNEYS = {
  passed: 'Static HTML rendered with visible pixel variation and no horizontal overflow',
  failed: 'Static HTML rendered a uniform image or overflowed the viewport horizontally',
  unsupported: 'Only standalone, script-free HTML without external resources is supported',
  unavailable: 'Capture not verified. Requires isolated Chrome for Testing on macOS or Chromium headless shell on Linux',
  timeout: 'Isolated browser timed out before the layout could be verified',
} as const

/** Local-only result. A PNG is the only displayable payload, never a page, file or URL. */
export interface FactoryPreviewEvidence {
  readonly reviewId: string
  readonly path: string
  readonly status: 'passed' | 'failed' | 'unavailable'
  readonly journey: string
  readonly viewport: { readonly width: number; readonly height: number }
  readonly pngBase64?: string
}

const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
export function isFactoryPreviewPath(path: unknown): path is string {
  return typeof path === 'string' && path.length <= 1024 && !/[\\:\p{Cc}\p{Cf}]/u.test(path)
    && path.split('/').every(part => !!part.trim() && !part.startsWith('.'))
}

// The daemon verifies the raster. On replay accept only its bounded, normalized
// IHDR-IDAT-IEND envelope, not arbitrary MIME types, metadata or other dimensions.
function normalizedPng(value: unknown): value is string {
  if (typeof value !== 'string' || value.length < 76 || value.length > 349_528 || value.length % 4 !== 0
    || !/^[a-zA-Z0-9+/]+={0,2}$/.test(value)) return false
  let bytes: string
  try { bytes = atob(value) } catch { return false }
  const uint = (i: number) => bytes.charCodeAt(i) * 0x1000000 + bytes.charCodeAt(i + 1) * 65536 + bytes.charCodeAt(i + 2) * 256 + bytes.charCodeAt(i + 3)
  return bytes.length <= 256 * 1024 && bytes.startsWith('\x89PNG\r\n\x1a\n\0\0\0\rIHDR')
    && uint(16) === FACTORY_PREVIEW_VIEWPORT.width && uint(20) === FACTORY_PREVIEW_VIEWPORT.height
    && /^\x08[\x02\x06]\0\0\0/.test(bytes.slice(24, 29)) && bytes.slice(37, 41) === 'IDAT'
    && uint(33) > 0 && uint(33) + 57 === bytes.length && bytes.endsWith('\0\0\0\0IEND\xaeB`\x82')
}

export function parseFactoryPreviewEvidence(value: unknown): FactoryPreviewEvidence | undefined {
  if (!record(value) || Object.keys(value).some(k => !['reviewId', 'path', 'status', 'journey', 'viewport', 'pngBase64'].includes(k))) return
  const { reviewId, path, status, journey, viewport, pngBase64 } = value
  if (typeof reviewId !== 'string' || !/^[a-f0-9]{64}$/.test(reviewId) || !isFactoryPreviewPath(path)
    || !record(viewport) || Object.keys(viewport).length !== 2 || viewport.width !== FACTORY_PREVIEW_VIEWPORT.width
    || viewport.height !== FACTORY_PREVIEW_VIEWPORT.height || typeof journey !== 'string') return
  const base = { reviewId, path, journey, viewport: FACTORY_PREVIEW_VIEWPORT }
  const messages = FACTORY_PREVIEW_JOURNEYS
  if (status === 'passed' && journey === messages.passed && /\.html?$/i.test(path) && normalizedPng(pngBase64)) return { ...base, status, pngBase64 }
  if (pngBase64 !== undefined) return
  if (status === 'failed' && journey === messages.failed && /\.html?$/i.test(path)) return { ...base, status }
  if (status === 'unavailable' && (journey === messages.unsupported || journey === messages.unavailable || journey === messages.timeout)) return { ...base, status }
}
