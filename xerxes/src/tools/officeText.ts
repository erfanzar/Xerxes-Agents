// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { extname } from 'node:path'

import { UnsupportedOfficeZipError } from '../skills/powerpoint/errors.js'
import { readOfficeZip } from '../skills/powerpoint/zip.js'

export type OfficeTextKind = 'docx' | 'pptx'
export const BINARY_SNIFF_BYTES = 8000

const UTF8_DECODER = new TextDecoder()
const XML_ENTITIES: Readonly<Record<string, string>> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }
const EXCEL_HINT = 'is an Excel workbook; read it with XlsxReader, or convert it to CSV with XlsxConvert'
const LEGACY_HINT = 'is a legacy Office binary; convert it to .docx, .pptx or .xlsx first'
const IMAGE_HINT = 'is an image; look at it with ViewImage (load that tool with ToolSearchTool if it is not in your tool list). Do not open it in an app'
const BINARY_HINTS: Readonly<Record<string, string>> = {
  '.png': IMAGE_HINT, '.jpg': IMAGE_HINT, '.jpeg': IMAGE_HINT, '.gif': IMAGE_HINT, '.webp': IMAGE_HINT,
  '.xlsx': EXCEL_HINT, '.xlsm': EXCEL_HINT, '.doc': LEGACY_HINT, '.ppt': LEGACY_HINT, '.xls': LEGACY_HINT,
  '.pdf': 'is a PDF; ReadFile has no PDF text extraction, so use a PDF tool or skill if one is listed, or say it cannot be read here',
}

export function officeTextKind(path: string): OfficeTextKind | undefined {
  const ext = extname(path).toLowerCase()
  return ext === '.docx' || ext === '.docm' ? 'docx' : ext === '.pptx' || ext === '.pptm' ? 'pptx' : undefined
}

export const looksBinary = (sample: Uint8Array): boolean => sample.subarray(0, BINARY_SNIFF_BYTES).includes(0)
export const binaryFileHint = (path: string): string => BINARY_HINTS[extname(path).toLowerCase()] ?? 'is a binary file; ReadFile returns text only'

export function extractOfficeText(bytes: Uint8Array, kind: OfficeTextKind): string {
  const files = readOfficeZip(bytes)
  if (kind === 'docx') {
    const body = files.get('word/document.xml')
    if (body === undefined) throw new UnsupportedOfficeZipError('word/document.xml is missing')
    return tidy(stripTags(UTF8_DECODER.decode(body)
      .replace(/<w:(instrText|delText)\b[^>]*>[\s\S]*?<\/w:\1>/gu, '')
      .replace(/<w:tab\/>/gu, '\t').replace(/<w:(?:br|cr)\b[^>]*\/>/gu, '\n')
      .replace(/<\/w:p>/gu, '\n').replace(/<\/w:tc>/gu, '\t').replace(/<\/w:tr>/gu, '\n')))
  }
  const slides = [...files.keys()]
    .map(name => ({ name, num: /^ppt\/slides\/slide(\d+)\.xml$/u.exec(name)?.[1] }))
    .filter((entry): entry is { name: string; num: string } => entry.num !== undefined)
    .sort((a, b) => Number(a.num) - Number(b.num))
  if (slides.length === 0) throw new UnsupportedOfficeZipError('the presentation has no slides')
  return slides.map(s => `--- Slide ${s.num} ---\n${tidy(stripTags(UTF8_DECODER.decode(files.get(s.name)!).replace(/<a:br\b[^>]*\/>/gu, '\n').replace(/<\/a:p>/gu, '\n')))}`).join('\n\n')
}

const stripTags = (xml: string): string => xml.replace(/<[^>]*>/gu, '').replace(/&(#x[0-9a-fA-F]+|#\d+|lt|gt|amp|quot|apos);/gu, (whole, entity: string) => {
  const mapped = XML_ENTITIES[entity]
  if (mapped !== undefined) return mapped
  const code = entity[1] === 'x' ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10)
  return Number.isInteger(code) && code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : whole
})
const tidy = (text: string): string => text.split('\n').map(l => l.replace(/[\t ]+$/u, '')).join('\n').replace(/\n{3,}/gu, '\n\n').trim()
