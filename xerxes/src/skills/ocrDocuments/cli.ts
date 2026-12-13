// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { errorMessage, isRecord } from '../../core/parse.js'
import { bunOcrDocumentFilesystem } from './files.js'
import { checkMarkerDiskSpace, extractMarkerDocument, formatMarkerDiskSpaceCheck, formatMarkerExtraction, type MarkerOutputFormat } from './marker.js'
import { formatPdfMetadata, formatPdfTableExtraction, formatPdfTextExtraction, parsePdfPageSelection, PdfDocumentExtractor } from './pymupdf.js'
import type { OcrConversionPort, OcrDocumentDiskSpacePort, OcrDocumentFilesystemPort, PdfTextConversionPort } from './types.js'

export const OCR_DOCUMENTS_CLI_USAGE = `Usage: xerxes skill ocr-and-documents [--adapter <module>] <pymupdf|marker> [arguments]

Commands:
  pymupdf <document.pdf> [--markdown | --tables | --images [directory] | --metadata] [--pages <zero-based-page|start-end>]
  marker --check [--path <directory>]
  marker <document.pdf> [--json] [--output-dir <directory>] [--use-llm]

The legacy spelling --output_dir is accepted for marker image output.

Every operational command needs an explicit adapter selected by the caller:
  xerxes skill ocr-and-documents --adapter ./ocr-documents.adapter.ts pymupdf document.pdf --markdown

The adapter must export a ready Bun-native PDF/OCR conversion port. Xerxes never
uses PyMuPDF, marker-pdf, Python, or a subprocess as a fallback.`

export interface OcrDocumentsCliAdapter {
  readonly diskSpace?: OcrDocumentDiskSpacePort
  readonly filesystem?: OcrDocumentFilesystemPort
  readonly markerConverter?: OcrConversionPort
  readonly pdfConverter?: PdfTextConversionPort
}

export interface OcrDocumentsCliDependencies extends OcrDocumentsCliAdapter {
  readonly loadAdapter?: (path: string) => OcrDocumentsCliAdapter | Promise<OcrDocumentsCliAdapter>
  readonly writeLine?: (line: string) => void | Promise<void>
  readonly writeDiagnostic?: (line: string) => void | Promise<void>
}

class UsageError extends Error { constructor(m: string) { super(m); this.name = 'OcrDocumentsCliUsageError' } }
class ConfigError extends Error { constructor(m: string) { super(m); this.name = 'OcrDocumentsCliConfigurationError' } }

const ADAPTER_KEYS = new Set(['pdfConverter', 'markerConverter', 'diskSpace', 'filesystem'])
const isHelp = (v: string): boolean => v === '--help' || v === '-h' || v === 'help'
const displayDir = (p: string): string => (p.endsWith('/') ? p : `${p}/`)
const reqArg = (v: string | undefined, name: string): string => {
  if (typeof v !== 'string' || !v.trim()) throw new UsageError(`${name} requires a non-empty value`)
  return v.trim()
}

export async function runOcrDocumentsCli(args: readonly string[], dependencies: OcrDocumentsCliDependencies = {}): Promise<number> {
  const writeLine = dependencies.writeLine ?? (line => console.log(line))
  const writeDiag = dependencies.writeDiagnostic ?? (line => console.error(line))
  try {
    const { adapterPath, command } = extractAdapterArgs(args)
    const active = adapterPath === undefined ? dependencies : await mergeAdapter(adapterPath, dependencies)
    const [service, ...rest] = command
    if (service === undefined || isHelp(service)) { await writeLine(OCR_DOCUMENTS_CLI_USAGE); return 0 }
    if (service === 'pymupdf') return await runPymupdf(rest, active, writeLine)
    if (service === 'marker') return await runMarker(rest, active, writeLine, writeDiag)
    throw new UsageError(`Unknown OCR/document command: ${service}`)
  } catch (error) {
    const message = errorMessage(error)
    if (error instanceof UsageError) { await writeLine(`${message}\n\n${OCR_DOCUMENTS_CLI_USAGE}`); return 2 }
    if (error instanceof ConfigError) {
      await writeLine(`${message}\n\nSelect an explicit adapter with \`xerxes skill ocr-and-documents --adapter ./ocr-documents.adapter.ts …\`.`)
      return 2
    }
    await writeLine(`OCR/document command failed: ${message}`)
    return 1
  }
}

export const main = (args: readonly string[] = process.argv.slice(2)): Promise<number> => runOcrDocumentsCli(args)

export async function loadOcrDocumentsCliAdapter(path: string): Promise<OcrDocumentsCliAdapter> {
  const text = reqArg(path, '--adapter')
  const url = text.startsWith('file:') ? new URL(text) : pathToFileURL(resolve(text))
  if (url.protocol !== 'file:') throw new ConfigError('--adapter must be a local file path or file: URL')
  let loaded: Record<string, unknown>
  try { loaded = (await import(url.href)) as Record<string, unknown> } catch (error) {
    throw new ConfigError(`could not load explicit OCR/document adapter: ${errorMessage(error)}`)
  }
  const candidate = loaded.default ?? loaded.ocrDocumentsCliAdapter
  if (!isRecord(candidate)) throw new ConfigError('the explicit adapter must export an object as default or ocrDocumentsCliAdapter')
  for (const [name, value] of Object.entries(candidate)) {
    if (!ADAPTER_KEYS.has(name)) throw new ConfigError(`the explicit OCR/document adapter contains an unsupported property: ${name}`)
    if (!isRecord(value)) throw new ConfigError(`adapter.${name} must be an object implementing its documented port`)
  }
  return candidate as OcrDocumentsCliAdapter
}

async function runPymupdf(args: readonly string[], deps: OcrDocumentsCliDependencies, writeLine: (l: string) => void | Promise<void>): Promise<number> {
  if (args.some(isHelp)) {
    await writeLine('Usage: xerxes skill ocr-and-documents pymupdf <document.pdf> [--markdown | --tables | --images [directory] | --metadata] [--pages <zero-based-page|start-end>]')
    return 0
  }
  const cmd = parsePymupdf(args)
  const extractor = new PdfDocumentExtractor(requirePort(deps, 'pdfConverter', 'pymupdf commands require a caller-provided Bun-native pdfConverter'))
  if (cmd.mode === 'text') await writeLine(formatPdfTextExtraction(await extractor.extractText(cmd.path, cmd.pages)))
  else if (cmd.mode === 'markdown') await writeLine(await extractor.extractMarkdown(cmd.path, cmd.pages))
  else if (cmd.mode === 'tables') await writeLine(formatPdfTableExtraction(await extractor.extractTables(cmd.path)))
  else if (cmd.mode === 'metadata') await writeLine(formatPdfMetadata(await extractor.metadata(cmd.path)))
  else {
    const ex = await extractor.extractImages(cmd.path, cmd.imageDirectory ?? './images', deps.filesystem ?? bunOcrDocumentFilesystem)
    await writeLine(`Extracted ${ex.images.length} images to ${displayDir(ex.outputDirectory)}`)
  }
  return 0
}

async function runMarker(
  args: readonly string[],
  deps: OcrDocumentsCliDependencies,
  writeLine: (l: string) => void | Promise<void>,
  writeDiag: (l: string) => void | Promise<void>,
): Promise<number> {
  if (args.some(isHelp)) {
    await writeLine('Usage: xerxes skill ocr-and-documents marker --check [--path <directory>]\n       xerxes skill ocr-and-documents marker <document.pdf> [--json] [--output-dir <directory>] [--use-llm]')
    return 0
  }
  const cmd = parseMarker(args)
  if (cmd.mode === 'check') {
    const check = await checkMarkerDiskSpace(requirePort(deps, 'diskSpace', 'marker --check requires a caller-provided diskSpace adapter'), cmd.checkPath ?? '/')
    await writeLine(formatMarkerDiskSpaceCheck(check))
    return check.meetsRequirement ? 0 : 1
  }
  const ex = await extractMarkerDocument(
    cmd.path ?? '',
    requirePort(deps, 'markerConverter', 'marker commands require a caller-provided Bun-native markerConverter'),
    { ...(cmd.outputDirectory === undefined ? {} : { outputDirectory: cmd.outputDirectory }), outputFormat: cmd.outputFormat, useLlm: cmd.useLlm },
    cmd.outputDirectory === undefined ? undefined : (deps.filesystem ?? bunOcrDocumentFilesystem),
  )
  await writeLine(formatMarkerExtraction(ex, cmd.outputFormat))
  if (cmd.outputDirectory !== undefined && ex.images.length) await writeDiag(`Saved ${ex.images.length} image(s) to ${displayDir(cmd.outputDirectory)}`)
  return 0
}

function parsePymupdf(args: readonly string[]) {
  const [rawPath, ...rest] = args
  const path = reqArg(rawPath, 'pymupdf requires a document path')
  let imageDirectory: string | undefined, pages: readonly number[] | undefined, markdown = false, metadata = false, tables = false
  for (let i = 0; i < rest.length; i += 1) {
    const arg = rest[i]
    if (arg === undefined) continue
    if (arg === '--markdown') markdown = true
    else if (arg === '--tables') tables = true
    else if (arg === '--metadata') metadata = true
    else if (arg === '--images') {
      const next = rest[i + 1]
      imageDirectory = next !== undefined && !next.startsWith('--') ? reqArg(rest[++i], '--images') : './images'
    } else if (arg === '--pages') {
      try { pages = parsePdfPageSelection(reqArg(rest[++i], '--pages')) } catch (e) { throw new UsageError(errorMessage(e)) }
    } else throw new UsageError(`${arg.startsWith('-') ? 'Unknown pymupdf option' : 'Unexpected pymupdf argument'}: ${arg}`)
  }
  const mode = metadata ? 'metadata' : tables ? 'tables' : imageDirectory !== undefined ? 'images' : markdown ? 'markdown' : 'text'
  return { ...(imageDirectory === undefined ? {} : { imageDirectory }), mode, ...(pages === undefined ? {} : { pages }), path }
}

function parseMarker(args: readonly string[]) {
  if (!args.length) throw new UsageError('marker requires a document path or --check')
  let check = false, checkPath: string | undefined, outputDirectory: string | undefined, outputFormat: MarkerOutputFormat = 'markdown', path: string | undefined, useLlm = false
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (arg === '--check') check = true
    else if (arg === '--path') checkPath = reqArg(args[++i], '--path')
    else if (arg === '--json') outputFormat = 'json'
    else if (arg === '--output-dir' || arg === '--output_dir') outputDirectory = reqArg(args[++i], arg)
    else if (arg === '--use-llm' || arg === '--use_llm') useLlm = true
    else if (arg.startsWith('-')) throw new UsageError(`Unknown marker option: ${arg}`)
    else {
      if (path !== undefined) throw new UsageError('marker accepts exactly one document path')
      path = reqArg(arg, 'marker document path')
    }
  }
  if (check) {
    if (path !== undefined || outputDirectory !== undefined || outputFormat !== 'markdown' || useLlm) {
      throw new UsageError('marker --check accepts only an optional --path')
    }
    return { ...(checkPath === undefined ? {} : { checkPath }), mode: 'check' as const, outputFormat: 'markdown' as const, useLlm: false }
  }
  if (checkPath !== undefined) throw new UsageError('--path is only valid with marker --check')
  return { mode: 'extract' as const, ...(outputDirectory === undefined ? {} : { outputDirectory }), outputFormat, path: reqArg(path, 'marker requires a document path'), useLlm }
}

function requirePort<K extends keyof OcrDocumentsCliAdapter>(deps: OcrDocumentsCliDependencies, key: K, message: string): NonNullable<OcrDocumentsCliAdapter[K]> {
  const port = deps[key]
  if (port === undefined) throw new ConfigError(message)
  return port
}

async function mergeAdapter(adapterPath: string, deps: OcrDocumentsCliDependencies): Promise<OcrDocumentsCliDependencies> {
  const adapter = await (deps.loadAdapter ?? loadOcrDocumentsCliAdapter)(adapterPath)
  return {
    ...deps, ...adapter,
    ...(deps.loadAdapter === undefined ? {} : { loadAdapter: deps.loadAdapter }),
    ...(deps.writeLine === undefined ? {} : { writeLine: deps.writeLine }),
    ...(deps.writeDiagnostic === undefined ? {} : { writeDiagnostic: deps.writeDiagnostic }),
  }
}

function extractAdapterArgs(args: readonly string[]): { readonly adapterPath?: string; readonly command: readonly string[] } {
  const command: string[] = []
  let adapterPath: string | undefined
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === '--adapter') {
      if (adapterPath !== undefined) throw new UsageError('--adapter may only be provided once')
      adapterPath = reqArg(args[++i], '--adapter')
    } else if (arg !== undefined) command.push(arg)
  }
  return { ...(adapterPath === undefined ? {} : { adapterPath }), command }
}

if (import.meta.main) process.exitCode = await main()
