// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, extname, join } from 'node:path'

import { isAlreadyExistsError, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalString, requiredString } from './inputs.js'
import { preparePdfHtml, type PdfHtmlPorts, type PdfSourceKind } from './pdfHtml.js'
import { createMacOSPdfRenderer, type PdfRenderPort } from './pdfRender.js'
import { sBool, sEnum, sNum, sStr, toolDef } from './schemaKit.js'

export interface PdfToolOptions {
  /** Resolve a workspace path to write. Called again after the folder exists, so a swapped-in symlink is caught. */
  readonly resolvePath: (candidate: string) => Promise<string>
  /** Resolve a path to read (source_path and images). Defaults to resolvePath. */
  readonly resolveReadable?: (candidate: string) => Promise<string>
  /** Host OS (`process.platform` values). Only darwin can render. */
  readonly platform: string
  readonly renderer?: PdfRenderPort
  readonly markdownToHtml?: PdfHtmlPorts['markdownToHtml']
  /** Folder for the private scratch directory each render uses. Defaults to the OS temp folder. */
  readonly tempRoot?: string
  readonly pageBreakToken?: () => string
}

export const PAGE_SIZES: Readonly<Record<string, readonly [number, number]>> = Object.freeze({ letter: [612, 792], a4: [595.28, 841.89], legal: [612, 1008] })
export const DEFAULT_PDF_MARGIN = 54
export const MAX_PDF_PAGES = 500
export const MAX_PDF_SOURCE_CHARS = 4_000_000
const MIN_MARGIN = 18, MAX_MARGIN = 144
const SOURCE_KINDS: Readonly<Record<string, PdfSourceKind>> = {
  '.md': 'markdown', '.markdown': 'markdown', '.html': 'html', '.htm': 'html', '.xhtml': 'html', '.txt': 'text', '.text': 'text',
}

export const PDF_WRITER_DEFINITION: ToolDefinition = toolDef(
  'PdfWriter',
  'Make a PDF file from Markdown or HTML, with real fonts, tables, images and page numbers. Use it whenever a PDF is wanted: never install PDF libraries or write PDF bytes yourself. Give exactly one of markdown (simplest), html, or source_path (an existing .md, .html or .txt file). Works only on macOS, where it needs nothing installed. Simple HTML and CSS render best: headings, paragraphs, lists, tables, bold and italic, colours, fonts and borders; no JavaScript runs, and flexbox, grid and positioned layouts are ignored. Images must be workspace files, data: URLs or inline <svg>; remote images and stylesheets are never fetched, and the reply lists anything left out. For a page break write a line \\pagebreak in Markdown, or <div style="page-break-after: always"></div>. Refuses an existing file unless overwrite=true.',
  {
    path: sStr('Workspace-relative output path ending in .pdf.'),
    markdown: sStr('Markdown to lay out: headings, lists, GitHub tables, task lists, code blocks, images.'),
    html: sStr('An HTML document or fragment. Inline <style> and style attributes apply.'),
    source_path: sStr('An existing workspace .md, .markdown, .html, .htm or .txt file. Its relative image paths are read from its folder.'),
    title: sStr('PDF title. Default: the HTML <title>, else the first top-level heading, else the file name.'),
    page_size: sEnum(Object.keys(PAGE_SIZES), 'Paper size.', { default: 'letter' }),
    orientation: sEnum(['portrait', 'landscape'], 'Landscape suits wide tables.', { default: 'portrait' }),
    margin: sNum(`Margin on every side in points (72 = 1 inch), ${MIN_MARGIN} to ${MAX_MARGIN}.`, { default: DEFAULT_PDF_MARGIN }),
    page_numbers: sBool('Print "page / total" at the foot of each page when there is more than one page.', { default: true }),
    overwrite: sBool('Allow replacing an existing file.', { default: false }),
  },
  ['path'],
)

const PDF_WRITER_GUIDANCE = 'For a PDF, call PdfWriter with Markdown (or HTML). Do not install PDF packages (reportlab, fpdf, weasyprint) or hand-build PDF bytes.'
const PDF_WRITER_CAPS = Object.freeze({ concurrencySafe: false, defer: true, destructive: true, interruptBehavior: 'cancel', openWorld: false, readOnly: false } as const)

/** Register PdfWriter. It is registered on every host, so other hosts get a clear refusal instead of improvised installs. */
export function registerPdfTools(registry: ToolRegistry, options: PdfToolOptions): void {
  registry.register(PDF_WRITER_DEFINITION, (inputs, _context, signal) => writePdf(inputs, options, signal), 'default', PDF_WRITER_CAPS, PDF_WRITER_GUIDANCE)
}

export interface PdfSource { readonly kind: PdfSourceKind; readonly text: string; readonly baseDir?: string }

export async function writePdf(inputs: JsonObject, options: PdfToolOptions, signal?: AbortSignal): Promise<JsonObject> {
  if (options.platform !== 'darwin') {
    throw new Error(`PdfWriter works only on macOS, and this host is ${options.platform}. Write the document as .html or .md with WriteFile instead, and tell the user to open it in a browser and print it to PDF. Do not install PDF libraries.`)
  }
  const path = requiredString(inputs, 'path')
  if (extname(path).toLowerCase() !== '.pdf') throw new ValidationError('path', 'must end in .pdf', path)
  const pageSize = (optionalString(inputs, 'page_size') ?? 'letter').toLowerCase(), paper = PAGE_SIZES[pageSize]
  if (paper === undefined) throw new ValidationError('page_size', `must be one of ${Object.keys(PAGE_SIZES).join(', ')}`, pageSize)
  const orientation = (optionalString(inputs, 'orientation') ?? 'portrait').toLowerCase()
  if (orientation !== 'portrait' && orientation !== 'landscape') throw new ValidationError('orientation', 'must be portrait or landscape', orientation)
  const margin = inputs['margin'] ?? DEFAULT_PDF_MARGIN
  if (typeof margin !== 'number' || !Number.isFinite(margin) || margin < MIN_MARGIN || margin > MAX_MARGIN) throw new ValidationError('margin', `must be a number of points from ${MIN_MARGIN} to ${MAX_MARGIN}`, margin)
  const overwrite = optionalBoolean(inputs, 'overwrite', false), pageNumbers = optionalBoolean(inputs, 'page_numbers', true)
  const explicitTitle = optionalString(inputs, 'title')?.trim()

  const target = await options.resolvePath(path)
  if (!overwrite && await exists(target)) throw new ValidationError('path', 'already exists; pass overwrite=true to replace it', path)
  const source = await readDocumentSource(inputs, options)
  const token = (options.pageBreakToken ?? randomToken)()
  const resolveReadable = options.resolveReadable ?? options.resolvePath
  const prepared = await preparePdfHtml(
    { kind: source.kind, text: source.text, pageBreakMarker: token, ...(source.baseDir === undefined ? {} : { baseDir: source.baseDir }) },
    { resolveReadable, ...(options.markdownToHtml === undefined ? {} : { markdownToHtml: options.markdownToHtml }) },
  )
  const title = explicitTitle || prepared.title || basename(path, extname(path))
  const [width, height] = orientation === 'landscape' ? [paper[1], paper[0]] : paper
  const renderer = options.renderer ?? createMacOSPdfRenderer()
  const scratch = await mkdtemp(join(options.tempRoot ?? tmpdir(), 'xerxes-pdf-'))
  try {
    const htmlPath = join(scratch, 'document.html'), pdfPath = join(scratch, 'document.pdf')
    await writeFile(htmlPath, prepared.html, 'utf8')
    const rendered = await renderer.render({
      htmlPath, pdfPath, pageWidth: width, pageHeight: height, margin, title, pageBreakMarker: token, maxPages: MAX_PDF_PAGES, pageNumbers,
    }, signal)
    const bytes = await readRendered(pdfPath)
    if (signal?.aborted) throw new Error('PDF rendering was cancelled')
    await writeOutput(path, target, bytes, overwrite, options)
    return {
      success: true, file_path: path, pages: rendered.pages, bytes: bytes.byteLength, title, page_size: pageSize, orientation,
      images: rendered.images, ...(prepared.warnings.length ? { warnings: [...prepared.warnings] } : {}),
    }
  } finally {
    await rm(scratch, { recursive: true, force: true })
  }
}

export async function readDocumentSource(inputs: JsonObject, options: Pick<PdfToolOptions, 'resolvePath' | 'resolveReadable'>): Promise<PdfSource> {
  const given = (['markdown', 'html', 'source_path'] as const).filter(k => inputs[k] !== undefined && inputs[k] !== null)
  if (given.length !== 1) throw new ValidationError('markdown', `give exactly one of markdown, html or source_path (got ${given.length ? given.join(', ') : 'none'})`)
  const key = given[0]!
  if (key !== 'source_path') {
    const text = optionalString(inputs, key) ?? ''
    if (!text.trim()) throw new ValidationError(key, 'is empty', text)
    if (text.length > MAX_PDF_SOURCE_CHARS) throw new ValidationError(key, `must be at most ${MAX_PDF_SOURCE_CHARS} characters`)
    return { kind: key, text }
  }
  const sourcePath = requiredString(inputs, 'source_path'), kind = SOURCE_KINDS[extname(sourcePath).toLowerCase()]
  if (kind === undefined) throw new ValidationError('source_path', `must be a ${Object.keys(SOURCE_KINDS).join(', ')} file`, sourcePath)
  const resolved = await (options.resolveReadable ?? options.resolvePath)(sourcePath)
  let size: number
  try {
    const info = await stat(resolved)
    if (!info.isFile()) throw new ValidationError('source_path', 'is not a file', sourcePath)
    size = info.size
  } catch (error) {
    if (isMissingFileError(error)) throw new ValidationError('source_path', 'does not exist', sourcePath)
    throw error
  }
  if (size > MAX_PDF_SOURCE_CHARS) throw new ValidationError('source_path', `is larger than ${MAX_PDF_SOURCE_CHARS} bytes`, sourcePath)
  const text = (await readFile(resolved, 'utf8')).replace(/^\uFEFF/u, '')
  if (!text.trim()) throw new ValidationError('source_path', 'is empty', sourcePath)
  return { kind, text, baseDir: dirname(sourcePath) }
}

async function readRendered(pdfPath: string): Promise<Uint8Array> {
  let bytes: Uint8Array
  try { bytes = new Uint8Array(await readFile(pdfPath)) } catch (error) {
    if (isMissingFileError(error)) throw new Error('the PDF renderer finished without writing a file')
    throw error
  }
  if (bytes.byteLength < 8 || new TextDecoder().decode(bytes.subarray(0, 5)) !== '%PDF-') throw new Error('the PDF renderer wrote a file that is not a PDF')
  return bytes
}

async function writeOutput(path: string, target: string, bytes: Uint8Array, overwrite: boolean, options: PdfToolOptions): Promise<void> {
  await mkdir(dirname(target), { recursive: true })
  const checked = await options.resolvePath(path)
  if (overwrite) { await writeFile(checked, bytes); return }
  try { await writeFile(checked, bytes, { flag: 'wx' }) }
  catch (error) { if (isAlreadyExistsError(error)) throw new ValidationError('path', 'already exists; pass overwrite=true to replace it', path); throw error }
}

async function exists(path: string): Promise<boolean> {
  try { await stat(path); return true } catch (error) { if (isMissingFileError(error)) return false; throw error }
}

const randomToken = (): string => `XERXESPAGEBREAK${crypto.randomUUID().replaceAll('-', '').slice(0, 16).toUpperCase()}`
