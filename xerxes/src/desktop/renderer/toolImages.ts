// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Extracts up to 8 bounded images (data URLs, MCP/Anthropic blocks, saved files, image reads) from a ToolItem. */

import { isPlainObject } from '../../client/wireSchema.js'
import { chatImageTypeOf } from '../chatMediaShared.js'
import type { ToolItem } from './types.js'

export interface ToolImage { readonly src: string; readonly alt: string }

const MAX_TOOL_IMAGES = 8, MAX_DEPTH = 8, MAX_NODES = 4000
const BARE_DATA_IMAGE = /data:image\/(?:png|jpeg|gif|webp|svg\+xml);base64,[A-Za-z0-9+/]+={0,2}/gi
const IMAGE_READERS = new Set(['readfile', 'read', 'read_file', 'view_image', 'viewimage'])
const cache = new WeakMap<object, readonly ToolImage[]>()

const baseName = (p: string): string => p.split(/[\\/]/).filter(Boolean).at(-1) ?? p
const toDataUrl = (mime: string, raw: string): string => (raw.startsWith('data:') ? raw : `data:${mime};base64,${raw.replaceAll(/\s/g, '')}`)

function parseJson(text: string): unknown {
  const t = text.trim()
  if (!t.startsWith('{') && !t.startsWith('[')) return undefined
  try { return JSON.parse(t) as unknown } catch { return undefined }
}

const mediaTypeOf = (row: Record<string, unknown>): string | undefined => {
  for (const k of ['mime_type', 'mimeType', 'media_type', 'mediaType']) {
    const v = row[k]
    if (typeof v === 'string' && v.toLowerCase().startsWith('image/')) return v.toLowerCase()
  }
  return undefined
}

export function toolImagesOf(item: Pick<ToolItem, 'name' | 'input' | 'output' | 'contentBlocks'>): readonly ToolImage[] {
  const cached = cache.get(item)
  if (cached) return cached
  const out: ToolImage[] = [], seen = new Set<string>()
  const tool = item.name.split(/[.:]/).pop() ?? item.name
  const add = (src: string, alt: string): void => { if (out.length < MAX_TOOL_IMAGES && !seen.has(src)) { seen.add(src); out.push({ src, alt }) } }

  if (IMAGE_READERS.has(tool.toLowerCase())) {
    const args = parseJson(item.input)
    const p = isPlainObject(args) ? (typeof args.file_path === 'string' ? args.file_path : typeof args.path === 'string' ? args.path : '') : ''
    if (p && chatImageTypeOf(p)) add(p, baseName(p))
  }

  const label = `Image from ${tool || 'the tool'}`
  if (Array.isArray(item.contentBlocks)) {
    for (const b of item.contentBlocks) {
      if (out.length >= MAX_TOOL_IMAGES) break
      if (b.type === 'image' && b.data && b.mime_type.toLowerCase().startsWith('image/')) {
        add(toDataUrl(b.mime_type.toLowerCase(), b.data), b.uri ? baseName(b.uri) : label)
      } else if (b.type === 'resource' && b.blob && b.mime_type?.toLowerCase().startsWith('image/')) {
        add(toDataUrl(b.mime_type.toLowerCase(), b.blob), baseName(b.uri))
      }
    }
  }

  let nodes = 0
  const walk = (v: unknown, depth: number): void => {
    if (out.length >= MAX_TOOL_IMAGES || depth > MAX_DEPTH || ++nodes > MAX_NODES) return
    if (typeof v === 'string') { if (v.startsWith('data:image/')) add(v.replaceAll(/\s/g, ''), label); return }
    if (Array.isArray(v)) { for (const e of v) walk(e, depth + 1); return }
    if (!isPlainObject(v)) return
    const src = isPlainObject(v.source) ? v.source : v, media = mediaTypeOf(src)
    if (media && typeof src.data === 'string' && src.data && (v.type === 'image' || src.type === 'base64')) add(toDataUrl(media, src.data), label)
    if (typeof v.path === 'string' && chatImageTypeOf(v.path) && mediaTypeOf(v)) add(v.path, baseName(v.path))
    for (const [k, e] of Object.entries(v)) if (k !== 'data' || !media) walk(e, depth + 1)
  }
  const res = parseJson(item.output)
  if (res === undefined) for (const m of item.output.matchAll(BARE_DATA_IMAGE)) add(m[0], label)
  else walk(res, 0)

  cache.set(item, out)
  return out
}
