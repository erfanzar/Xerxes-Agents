// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, requiredText } from '../../core/parse.js'
import type {
  DocumentJsonObject, OcrConversionPort, OcrConvertedDocument,
  OcrDocumentDiskSpacePort, OcrDocumentFilesystemPort, OcrDocumentPage,
} from './types.js'

export const MARKER_MINIMUM_FREE_BYTES = 5 * 1024 ** 3
export type MarkerOutputFormat = 'json' | 'markdown'
export interface MarkerExtractionOptions { readonly outputDirectory?: string; readonly outputFormat?: MarkerOutputFormat; readonly useLlm?: boolean }
export interface WrittenMarkerImage { readonly name: string; readonly path: string }
export interface MarkerExtraction { readonly images: readonly WrittenMarkerImage[]; readonly markdown: string; readonly metadata: DocumentJsonObject; readonly pages: readonly OcrDocumentPage[] }
export interface MarkerDiskSpaceCheck { readonly freeBytes: number; readonly freeGigabytes: number; readonly meetsRequirement: boolean; readonly minimumBytes: number; readonly path: string }

const UNSAFE_IMAGE_NAME_RE = /[/\\\0]|^[A-Za-z]:/

export class MarkerDiskSpaceError extends Error {
  readonly check: MarkerDiskSpaceCheck
  constructor(check: MarkerDiskSpaceCheck) { super(formatMarkerDiskSpaceCheck(check)); this.name = 'MarkerDiskSpaceError'; this.check = check }
}

export class MarkerExtractionError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'MarkerExtractionError' }
}

export async function checkMarkerDiskSpace(diskSpace: OcrDocumentDiskSpacePort, path: string): Promise<MarkerDiskSpaceCheck> {
  const normalizedPath = requiredText(path, 'path')
  const freeBytes = await diskSpace.freeBytes(normalizedPath)
  if (!Number.isFinite(freeBytes) || freeBytes < 0) throw new MarkerExtractionError('disk-space adapter returned an invalid free-byte count')
  return { freeBytes, freeGigabytes: freeBytes / 1024 ** 3, meetsRequirement: freeBytes >= MARKER_MINIMUM_FREE_BYTES, minimumBytes: MARKER_MINIMUM_FREE_BYTES, path: normalizedPath }
}

export async function assertMarkerDiskSpace(diskSpace: OcrDocumentDiskSpacePort, path: string): Promise<MarkerDiskSpaceCheck> {
  const check = await checkMarkerDiskSpace(diskSpace, path)
  if (!check.meetsRequirement) throw new MarkerDiskSpaceError(check)
  return check
}

export function formatMarkerDiskSpaceCheck(check: MarkerDiskSpaceCheck): string {
  const free = check.freeGigabytes.toFixed(1)
  return check.meetsRequirement
    ? `✓ ${free}GB free — sufficient for marker-pdf`
    : `⚠️  Only ${free}GB free. marker-pdf needs ~5GB for PyTorch + models.\nUse a text-based PDF extractor or free up disk space.`
}

export async function extractMarkerDocument(
  path: string,
  converter: OcrConversionPort,
  options: MarkerExtractionOptions = {},
  filesystem?: OcrDocumentFilesystemPort,
): Promise<MarkerExtraction> {
  const normalizedPath = requiredText(path, 'path')
  const outputFormat = options.outputFormat ?? 'markdown'
  if (outputFormat !== 'markdown' && outputFormat !== 'json') throw new TypeError('outputFormat must be "markdown" or "json"')
  if (options.outputDirectory !== undefined && filesystem === undefined) {
    throw new MarkerExtractionError('an outputDirectory requires an explicit filesystem adapter')
  }
  const rendered = await converter.convert({ path: normalizedPath, useLlm: options.useLlm ?? false })
  validateConvertedDocument(rendered)
  const extraction: MarkerExtraction = { images: [], markdown: rendered.markdown, metadata: rendered.metadata ?? {}, pages: rendered.pages ?? [] }
  if (options.outputDirectory === undefined || filesystem === undefined || !rendered.images) return extraction

  const outputDirectory = requiredText(options.outputDirectory, 'outputDirectory')
  await filesystem.ensureDirectory(outputDirectory)
  const images: WrittenMarkerImage[] = []
  for (const [name, bytes] of Object.entries(rendered.images)) {
    if (!name.trim() || name === '.' || name === '..' || UNSAFE_IMAGE_NAME_RE.test(name)) {
      throw new MarkerExtractionError(`OCR converter returned an unsafe image name: ${JSON.stringify(name)}`)
    }
    if (!(bytes instanceof Uint8Array)) throw new MarkerExtractionError(`OCR converter returned invalid image data for ${name}`)
    const outputPath = filesystem.join(outputDirectory, name)
    await filesystem.writeFile(outputPath, bytes)
    images.push({ name, path: outputPath })
  }
  return { ...extraction, images }
}

export function formatMarkerExtraction(extraction: MarkerExtraction, outputFormat: MarkerOutputFormat = 'markdown'): string {
  if (outputFormat === 'markdown') return extraction.markdown
  if (outputFormat !== 'json') throw new TypeError('outputFormat must be "markdown" or "json"')
  return JSON.stringify({ markdown: extraction.markdown, metadata: extraction.metadata }, null, 2)
}

function validateConvertedDocument(doc: OcrConvertedDocument): void {
  if (!doc || typeof doc !== 'object') throw new MarkerExtractionError('OCR converter returned no document')
  if (typeof doc.markdown !== 'string') throw new MarkerExtractionError('OCR converter returned non-text markdown')
  if (doc.metadata !== undefined && !isRecord(doc.metadata)) throw new MarkerExtractionError('OCR converter returned invalid metadata')
  if (doc.pages !== undefined) {
    if (!Array.isArray(doc.pages)) throw new MarkerExtractionError('OCR converter returned invalid pages')
    for (const p of doc.pages) {
      if (!p || typeof p !== 'object') throw new MarkerExtractionError('OCR converter returned an invalid page')
      if (!Number.isSafeInteger(p.pageNumber) || p.pageNumber < 1) throw new MarkerExtractionError('OCR converter returned a page with an invalid pageNumber')
      if (typeof p.markdown !== 'string') throw new MarkerExtractionError(`OCR converter returned non-text markdown for page ${p.pageNumber}`)
      if (p.text !== undefined && typeof p.text !== 'string') throw new MarkerExtractionError(`OCR converter returned non-text content for page ${p.pageNumber}`)
      if (p.metadata !== undefined && !isRecord(p.metadata)) throw new MarkerExtractionError(`OCR converter returned invalid metadata for page ${p.pageNumber}`)
    }
  }
  if (doc.images !== undefined && !isRecord(doc.images)) throw new MarkerExtractionError('OCR converter returned invalid images')
}
