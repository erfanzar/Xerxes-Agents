// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { OfficePackageError } from '../skills/powerpoint/errors.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { ANCHOR_HINT, anchoredSpan, anchoredView } from './anchoredEdit.js'
import type { FileToolContext } from './fileState.js'
import { fileStateTracker, guardedCreateAsync, guardedWriteAsync, recordedAppendAsync, recordFileRead, withStaleNotice } from './fileState.js'
import { GitignoreMatcher } from './gitignore.js'
import { optionalBoolean, optionalInteger, optionalNullableInteger, optionalString, requireRange, requiredString, requiredText } from './inputs.js'
import { BINARY_SNIFF_BYTES, binaryFileHint, documentTextKind, extractOfficeText, looksBinary, type DocumentTextKind } from './officeText.js'
import { MAX_OCR_IMAGE_BYTES, isPictureFile, OcrError, readPictureText } from './ocrText.js'
import { PdfTextError, pdfTextView, readPdfText } from './pdfText.js'
import { isDirectory, isEnoent, pathExists, WorkspacePathError, WorkspacePathResolver } from './pathSafety.js'
import { sBool, sEnum, sInt, sStr, toolDef } from './schemaKit.js'
import { discoverRelatedTests } from './testDiscovery.js'

export const DEFAULT_READ_LINE_LIMIT = 400
export const DEFAULT_MAX_RESULTS = 500
export const DEFAULT_MAX_READ_FILE_BYTES = 262_144
export const MAX_WINDOWED_READ_FILE_BYTES = 33_554_432
export const MAX_READ_WINDOW_CHARS = 40_000
const MAX_GREP_FILE_BYTES = 8_388_608
const MAX_TOOL_RESULTS = 5_000
const SINGLE_READ_SNIFF_LIMIT = 65_536
const MAX_EDIT_DIAGNOSTIC_BYTES = 512_000
const MAX_DIAGNOSTIC_PREVIEW_LINES = 6
const MAX_DIAGNOSTIC_PREVIEW_LINE_CHARS = 160
const TRUNCATED_BY_MAX_CHARS_MARKER = '\n\n…[truncated by max_chars]…'
const UTF8_DECODER = new TextDecoder()

export function readSizeRefusal(size: number, wholeFile: boolean, names: { readonly tool: string; readonly window: string }): string | undefined {
  const wholeCeiling = resolveMaxReadFileBytes()
  if (wholeFile && size > wholeCeiling) {
    return `is ${size} bytes, over the ${wholeCeiling}-byte limit for a whole-file ${names.tool} read; read it in windows (${names.window}) or find the part you need with GrepTool`
  }
  if (size > Math.max(wholeCeiling, MAX_WINDOWED_READ_FILE_BYTES)) {
    return `is ${size} bytes, too large for ${names.tool}; find the part you need with GrepTool`
  }
  return undefined
}

export const READ_FILE_DEFINITION: ToolDefinition = toolDef(
  'ReadFile',
  `Read text lines from a workspace file. Supports UTF-8, extracted .pdf, .docx or .pptx text and, on macOS, the words in scanned PDFs and pictures. Other binary files are refused with a hint. file_path is workspace-relative; an absolute path inside the workspace also resolves, anything outside it is refused. Default output is the file text verbatim with no line-number prefix, so it can be pasted straight back into FileEditTool old_string. Defaults to ${DEFAULT_READ_LINE_LIMIT} lines from offset 0 and reports the offset to continue from; limit=-1 means a deliberate whole-file read. One call returns at most ${MAX_READ_WINDOW_CHARS} characters; a whole-file read (limit=-1) of a file over ${DEFAULT_MAX_READ_FILE_BYTES} bytes is refused, so read a large file in windows (any size up to ${MAX_WINDOWED_READ_FILE_BYTES} bytes). Both are errors, not truncation. A file with very long lines (minified bundles, single-line JSON, lockfiles) can exceed the character ceiling even at limit=1 because it is one line: locate what you need with GrepTool, or set max_chars to cap the return. A missing file is a normal recoverable outcome — confirm the path with GlobTool instead of retrying the same read. A directory is not readable here; use ListDir.`,
  {
    file_path: sStr('Workspace-relative file path.'),
    offset: sInt('Zero-based line offset.', { default: 0 }),
    limit: sInt('Lines; -1 for whole file.', { default: DEFAULT_READ_LINE_LIMIT }),
    max_chars: sInt('Character cap; -1 disables.'),
    anchors: sBool('Prefix line#hash| for FileEditTool (whole text only).'),
  },
  ['file_path'],
)

export const WRITE_FILE_DEFINITION: ToolDefinition = toolDef(
  'WriteFile',
  'Create one workspace file from complete UTF-8 content. content is the whole file, never a patch, so replacing an existing file requires overwrite=true and silently discards everything not repeated in content — for a change to a file that already exists, prefer FileEditTool. file_path is workspace-relative; an absolute path inside the workspace also resolves, anything outside it is refused. Missing parent directories are created unless create_dirs=false. The target must be a regular file: an existing directory at that path is an error, not an overwrite.',
  {
    file_path: sStr('Workspace-relative output path.'),
    content: sStr('Complete text content to write.'),
    overwrite: sBool('Allow replacing an existing regular file.', { default: false }),
    create_dirs: sBool('Create missing parent directories.', { default: true }),
  },
  ['file_path', 'content'],
)

export const APPEND_FILE_DEFINITION: ToolDefinition = toolDef(
  'AppendFile',
  'Append text to the end of a workspace file, creating the file and any missing parent directories when it does not exist. `newline` (default "\\n") is written AFTER `lines`, never before, so appending to a file whose last line has no trailing newline joins your text onto that line; read the tail first when that matters, and pass newline "" to write `lines` exactly. Nothing already in the file is changed or deduplicated, so repeating a call appends twice. The target must be a regular file inside the workspace; a directory, or a path that escapes the workspace, is refused.',
  {
    file_path: sStr('Workspace-relative output path.'),
    lines: sStr('Text to append; an empty string is allowed.'),
    newline: sStr('Suffix appended after lines.', { default: '\n' }),
  },
  ['file_path', 'lines'],
)

export const LIST_DIR_DEFINITION: ToolDefinition = toolDef(
  'ListDir',
  'List directory entries to get oriented in an unfamiliar tree; when you know the name pattern, GlobTool is more direct. By default it lists one level only: set recursive=true for descendants, bounded by max_depth (default 3). Names starting with a period are hidden unless show_hidden=true, so a missing .env or .github does not mean it is absent. Output stops at max_results, so a large tree comes back incomplete; narrow directory_path or use GlobTool instead of raising the cap. Symlinked directories are not followed.',
  {
    directory_path: sStr('Workspace-relative directory path.', { default: '.' }),
    extension_filter: sStr('Optional case-insensitive file extension filter.'),
    recursive: sBool('Include descendant entries.', { default: false }),
    max_depth: sInt('Maximum recursive directory depth.', { default: 3 }),
    show_hidden: sBool('Include names beginning with a period.', { default: false }),
    max_results: sInt('Maximum entries to return.', { default: DEFAULT_MAX_RESULTS }),
  },
)

export const GLOB_TOOL_DEFINITION: ToolDefinition = toolDef(
  'GlobTool',
  'Find paths by name pattern (Bun glob, e.g. `**/*.test.ts`, `src/**/index.ts`, `*.{json,yaml}`); use GrepTool to search contents. Returns sorted workspace-relative paths, directories included. In Git work trees, respects workspace-contained .gitignore files and .git/info/exclude by default; include_ignored=true bypasses ignore rules. Always skips .git directories. "... result limit reached" means an arbitrary subset: narrow the pattern rather than raising max_results.',
  {
    pattern: sStr('Glob pattern such as **/*.ts.'),
    path: sStr('Workspace-relative directory to search.', { default: '.' }),
    include_hidden: sBool('Allow glob matches beginning with a period.', { default: false }),
    include_ignored: sBool('Include paths excluded by Git ignore rules; .git directories stay excluded.', { default: false }),
    max_results: sInt('Maximum paths to return.', { default: DEFAULT_MAX_RESULTS }),
  },
  ['pattern'],
)

export const GREP_TOOL_DEFINITION: ToolDefinition = toolDef(
  'GrepTool',
  `Find where a symbol, string or error appears in file contents (JavaScript regex, matched per line; no multiline). Escape metacharacters for literal text (e.g. \`parseFrame\\(\`) and scope with path/glob (glob="src/**/*.ts"). In Git work trees, respects workspace-contained .gitignore files and .git/info/exclude by default; include_ignored=true bypasses ignore rules. Always skips .git directories. "... result limit reached" means incomplete. Dotfiles and binary files are skipped; files over ${MAX_GREP_FILE_BYTES} bytes (8 MiB) are skipped with a count and limit in the output.`,
  {
    pattern: sStr('JavaScript regular expression source.'),
    path: sStr('Workspace-relative directory or file to search.', { default: '.' }),
    glob: sStr('Optional glob filter, for example **/*.ts.'),
    output_mode: sEnum(['files_with_matches', 'count', 'content'], 'files_with_matches (default): paths only. content: path:line:text, with context for surrounding lines. count: path:n.', { default: 'files_with_matches' }),
    case_insensitive: sBool('Search without case sensitivity.', { default: false }),
    include_ignored: sBool('Include paths excluded by Git ignore rules; .git directories stay excluded.', { default: false }),
    context: sInt('Lines before and after each match; content mode only.', { default: 0 }),
    max_results: sInt('Maximum matching results to return.', { default: DEFAULT_MAX_RESULTS }),
  },
  ['pattern'],
)

export const FILE_EDIT_TOOL_DEFINITION: ToolDefinition = toolDef(
  'FileEditTool',
  'Edit a previously read workspace file. Use edit_mode=search_replace (default) or whole_file. Copy old_string from default ReadFile output. old_string must be unique unless replace_all=true, otherwise the edit is refused untouched. For several changes to one file pass edits=[{old_string,new_string,replace_all?}]: all are matched against the original file, must not overlap, and apply atomically (any failure applies none and names its index). Matching tries exact text, then folds curly quotes, non-breaking spaces and CRLF, then ignores per-line leading/trailing whitespace, applied only to a single unique match (replace_all is ignored there; indentation kept from the file); the result names the strategy. If old_string is absent but a full-line new_string appears exactly once, nothing changes and the result says already applied. new_string is inserted literally.',
  {
    file_path: sStr('Workspace-relative file path.'),
    old_string: sStr('Exact unique text unless replace_all.', { default: '' }),
    new_string: sStr('Replacement text or whole file.', { default: '' }),
    replace_all: sBool('Replace every occurrence.', { default: false }),
    edit_mode: sEnum(['search_replace', 'whole_file'], undefined, { default: 'search_replace' }),
    edits: { description: 'Batch [{old_string,new_string}]' },
    anchor: sStr('ReadFile tag or tag-tag + new_string only; inclusive lines, "" deletes.'),
  },
  ['file_path'],
)

export const FILE_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  READ_FILE_DEFINITION, WRITE_FILE_DEFINITION, APPEND_FILE_DEFINITION, LIST_DIR_DEFINITION,
  GLOB_TOOL_DEFINITION, GREP_TOOL_DEFINITION, FILE_EDIT_TOOL_DEFINITION,
]

const READ_ONLY_FILE_CAPABILITIES = Object.freeze({
  concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true,
} as const)

const FILE_WRITE_CAPABILITIES = Object.freeze({
  concurrencySafe: false, defer: false, destructive: true, interruptBehavior: 'block', openWorld: false, readOnly: false,
} as const)

const FILE_WRITE_GUIDANCE = 'Writes are checked against your last read: ReadFile a file before your first write to it, and re-read only if something outside this session may have changed it — a stale read is refused rather than silently overwriting newer work. Your own successful writes count as a fresh read, so edit the same file again without re-reading. The edit result is your evidence: do not re-read to confirm it, because a failed edit returns an error.'

export function registerFileTools(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(READ_FILE_DEFINITION, (inputs, ctx) => readFile(inputs, paths, ctx), 'default', READ_ONLY_FILE_CAPABILITIES)
  registry.register(WRITE_FILE_DEFINITION, (inputs, ctx) => writeFile(inputs, paths, ctx), 'default', FILE_WRITE_CAPABILITIES, FILE_WRITE_GUIDANCE)
  registry.register(APPEND_FILE_DEFINITION, (inputs, ctx) => appendFile(inputs, paths, ctx), 'default', FILE_WRITE_CAPABILITIES)
  registry.register(LIST_DIR_DEFINITION, inputs => listDirectory(inputs, paths), 'default', READ_ONLY_FILE_CAPABILITIES)
  registry.register(GLOB_TOOL_DEFINITION, inputs => globFiles(inputs, paths), 'default', READ_ONLY_FILE_CAPABILITIES)
  registry.register(GREP_TOOL_DEFINITION, inputs => grepFiles(inputs, paths), 'default', READ_ONLY_FILE_CAPABILITIES)
  registry.register(FILE_EDIT_TOOL_DEFINITION, (inputs, ctx) => editFile(inputs, paths, ctx), 'default', FILE_WRITE_CAPABILITIES, FILE_WRITE_GUIDANCE)
}

function anchorScope(path: string, context?: FileToolContext): string {
  if (!context?.sessionId) throw new ValidationError('anchor', 'requires a tracked session; use ordinary ReadFile and old_string instead', undefined)
  return JSON.stringify([context.sessionId, path])
}

export async function readFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const offset = requireRange(optionalNullableInteger(inputs, 'offset', 0), 'offset', 0, Number.MAX_SAFE_INTEGER)
  const limit = optionalNullableInteger(inputs, 'limit', DEFAULT_READ_LINE_LIMIT)
  if (limit !== -1) requireRange(limit, 'limit', 1, Number.MAX_SAFE_INTEGER)
  const maxChars = optionalNullableInteger(inputs, 'max_chars', -1)
  if (maxChars !== -1) requireRange(maxChars, 'max_chars', 0, Number.MAX_SAFE_INTEGER)

  const target = await paths.resolveReadable(filePath)
  const fileInfo = await requireRegularFileStats(target, filePath)
  const anchors = optionalBoolean(inputs, 'anchors', false)
  const documentKind = documentTextKind(target)
  // A document's size says little about its text, which has its own ceiling.
  const tooLarge = readSizeRefusal(fileInfo.size, anchors || (limit === -1 && documentKind !== 'pdf'), { tool: 'ReadFile', window: 'offset and limit' })
  if (tooLarge) throw new ValidationError('file_path', tooLarge, filePath)
  if (anchors && (offset !== 0 || documentKind !== undefined || fileInfo.size > 4 * MAX_READ_WINDOW_CHARS)) {
    throw new ValidationError('anchors', 'requires a complete small UTF-8 text file at offset=0; otherwise use ordinary reads', true)
  }
  if (documentKind !== undefined) return readOfficeDocument(target, filePath, documentKind, offset, limit, maxChars)
  if (isPictureFile(target)) return readPicture(target, filePath, fileInfo.size)

  let text: string
  const bunFile = Bun.file(target)
  if (anchors || fileInfo.size <= SINGLE_READ_SNIFF_LIMIT) {
    const bytes = new Uint8Array(await bunFile.arrayBuffer())
    if (looksBinary(bytes.subarray(0, BINARY_SNIFF_BYTES))) throw new ValidationError('file_path', binaryFileHint(target), filePath)
    // guardedWriteAsync reads UTF-8 including a possible BOM. Hash the identical snapshot.
    text = anchors ? new TextDecoder('utf-8', { ignoreBOM: true }).decode(bytes) : UTF8_DECODER.decode(bytes)
  } else {
    if (looksBinary(new Uint8Array(await bunFile.slice(0, BINARY_SNIFF_BYTES).arrayBuffer()))) {
      throw new ValidationError('file_path', binaryFileHint(target), filePath)
    }
    text = await bunFile.text()
  }

  const effectiveMaxChars = maxChars === -1 ? -1 : Math.min(maxChars, MAX_READ_WINDOW_CHARS)
  if (anchors) {
    const view = anchoredView(anchorScope(target, context), text, limit, effectiveMaxChars === -1 ? MAX_READ_WINDOW_CHARS : effectiveMaxChars)
    recordFileRead(context, target, text, { mtimeMs: fileInfo.mtimeMs, partialView: false, size: fileInfo.size })
    return view
  }
  if (limit === -1) {
    const whole = truncateCharacters(text, effectiveMaxChars)
    enforceReadWindowCeiling(whole, { charCap: 'max_chars', filePath, lineParameter: 'limit', toolName: 'ReadFile' })
    recordFileRead(context, target, text, { mtimeMs: fileInfo.mtimeMs, partialView: whole !== text, size: fileInfo.size })
    return whole
  }

  const lines = splitLines(text)
  if (offset >= lines.length && lines.length > 0) return `[ReadFile] Offset ${offset} is past end of file (${lines.length} lines).`
  const endOffset = Math.min(offset + limit, lines.length)
  const window = lines.slice(offset, endOffset).join('')
  const selected = truncateCharacters(window, effectiveMaxChars)
  enforceReadWindowCeiling(selected, { charCap: 'max_chars', filePath, lineParameter: 'limit', toolName: 'ReadFile' })
  recordFileRead(context, target, text, { mtimeMs: fileInfo.mtimeMs, partialView: offset > 0 || endOffset < lines.length || selected !== window, size: fileInfo.size })
  const notice = endOffset < lines.length
    ? `\n\n[ReadFile] Showing lines ${offset + 1}-${endOffset} of ${lines.length}. Continue with offset=${endOffset}, limit=${limit}. Use limit=-1 only when the whole file is intentionally required.`
    : ''
  return selected + notice
}

async function readPicture(target: string, filePath: string, size: number): Promise<string> {
  if (size > MAX_OCR_IMAGE_BYTES) throw new ValidationError('file_path', `is a picture larger than ${MAX_OCR_IMAGE_BYTES / 1_000_000} MB`, filePath)
  try {
    const text = await readPictureText(target)
    return text ? `[ReadFile] Words read from a picture; they may contain mistakes, so check names, dates and amounts that matter. This does not describe what the picture shows.\n\n${text}`
      : '[ReadFile] This picture has no readable words. ReadFile cannot describe what it shows.'
  } catch (error) {
    if (error instanceof OcrError) throw new ValidationError('file_path', `is a picture that ${error.message}`, filePath)
    throw error
  }
}

/** The last PDF read, so that paging through a long one does not extract it again for every window. */
let lastPdf: { readonly key: string; readonly view: { readonly text: string; readonly note: string } } | undefined
async function pdfDocument(target: string): Promise<{ readonly text: string; readonly note: string }> {
  const info = await stat(target), key = JSON.stringify([target, info.mtimeMs, info.size])
  if (lastPdf?.key !== key) lastPdf = { key, view: pdfTextView(await readPdfText(target)) }
  return lastPdf.view
}

async function readOfficeDocument(
  target: string,
  filePath: string,
  kind: DocumentTextKind,
  offset: number,
  limit: number,
  maxChars: number,
): Promise<string> {
  let text: string, note = ''
  try { ({ text, note } = kind === 'pdf' ? await pdfDocument(target) : { text: extractOfficeText(new Uint8Array(await Bun.file(target).arrayBuffer()), kind), note: '' }) } catch (error) {
    if (error instanceof PdfTextError) throw new ValidationError('file_path', error.message, filePath)
    if (error instanceof OfficePackageError) throw new ValidationError('file_path', `is not a readable .${kind} document: ${error.message}`, filePath)
    throw error
  }
  const header = `[ReadFile] Text extracted from a .${kind} document; formatting, images and comments are left out, and this view cannot be edited with FileEditTool.${note ? ` ${note}` : ''}\n\n`
  const effectiveMaxChars = maxChars === -1 ? -1 : Math.min(maxChars, MAX_READ_WINDOW_CHARS)
  const lines = splitLines(text)
  if (offset >= lines.length && lines.length > 0) return `[ReadFile] Offset ${offset} is past end of the extracted text (${lines.length} lines).`
  const endOffset = limit === -1 ? lines.length : Math.min(offset + limit, lines.length)
  const selected = truncateCharacters(lines.slice(offset, endOffset).join(''), effectiveMaxChars)
  enforceReadWindowCeiling(selected, { charCap: 'max_chars', filePath, lineParameter: 'limit', toolName: 'ReadFile' })
  const notice = endOffset < lines.length ? `\n\n[ReadFile] Showing lines ${offset + 1}-${endOffset} of ${lines.length}. Continue with offset=${endOffset}, limit=${limit}.` : ''
  return header + selected + notice
}

export interface ReadWindowContext {
  readonly charCap?: string
  readonly filePath: string
  readonly lineParameter: string
  readonly lineParameterBase?: number
  readonly toolName: string
}

export function enforceReadWindowCeiling(text: string, context: ReadWindowContext): void {
  if (text.length <= MAX_READ_WINDOW_CHARS) return
  const lineCount = Math.max(1, countNewlines(text) + (text.endsWith('\n') ? 0 : 1))
  const perLine = Math.ceil(text.length / lineCount)
  const charCapHint = context.charCap === undefined ? '' : `, or cap the return with ${context.charCap}`
  const remedy = perLine > MAX_READ_WINDOW_CHARS
    ? `single lines are longer than the whole ceiling, so this file is minified or generated: find what you need with GrepTool${charCapHint}`
    : `retry with ${context.lineParameter}=${(context.lineParameterBase ?? 0) + Math.max(1, Math.floor(MAX_READ_WINDOW_CHARS / perLine))} or smaller, or search the file with GrepTool instead${charCapHint}`
  throw new ValidationError('file_path', `selected ${text.length} characters across ${lineCount} line(s) averaging ${perLine} characters, exceeding the ${MAX_READ_WINDOW_CHARS}-character ${context.toolName} window ceiling; ${remedy}`, context.filePath)
}

let configuredMaxReadFileBytes: number | undefined

export function setMaxReadFileBytes(bytes: number | undefined): void {
  if (bytes !== undefined && (!Number.isInteger(bytes) || bytes < 1)) throw new ValidationError('max_read_file_bytes', 'must be a positive integer', bytes)
  configuredMaxReadFileBytes = bytes
}

export function resolveMaxReadFileBytes(environment: Readonly<Record<string, string | undefined>> = process.env): number {
  const raw = environment.XERXES_MAX_READ_FILE_BYTES
  const envVal = raw === undefined ? undefined : (() => { const n = Number.parseInt(raw.trim(), 10); return Number.isInteger(n) && n > 0 ? n : undefined })()
  return envVal ?? configuredMaxReadFileBytes ?? DEFAULT_MAX_READ_FILE_BYTES
}

export async function writeFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const content = requiredText(inputs, 'content')
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const createDirs = optionalBoolean(inputs, 'create_dirs', true)
  const target = await paths.resolve(filePath)
  const existing = await pathExists(target)
  if (existing && !overwrite) throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', filePath)
  if (existing) await requireRegularFileStats(target, filePath)
  if (createDirs) await mkdir(dirname(target), { recursive: true })
  else if (!(await isDirectory(dirname(target)))) throw new ValidationError('file_path', 'parent directory does not exist and create_dirs is false', filePath)

  const relativePath = await paths.relative(target)
  const checked = await paths.recheck(target)
  if (!existing) {
    await guardedCreateAsync({ absolutePath: checked, content, displayPath: filePath, sessionId: context?.sessionId })
    return `Wrote ${content.length} characters to ${relativePath} (created).`
  }
  await guardedWriteAsync({ absolutePath: checked, displayPath: filePath, mode: 'overwrite', sessionId: context?.sessionId, toolName: 'WriteFile', transform: () => content })
  return `Wrote ${content.length} characters to ${relativePath} (overwrote).`
}

export async function appendFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const lines = requiredText(inputs, 'lines')
  const newline = optionalString(inputs, 'newline') ?? '\n'
  if (newline.includes('\0')) throw new ValidationError('newline', 'must not contain a null byte', newline)
  const target = await paths.resolve(filePath)
  if (await pathExists(target)) await requireRegularFileStats(target, filePath)
  else await mkdir(dirname(target), { recursive: true })
  const relativePath = await paths.relative(target)
  const checked = await paths.recheck(target)
  await recordedAppendAsync({ absolutePath: checked, sessionId: context?.sessionId, text: lines + newline })
  return `Appended ${lines.length} characters to ${relativePath}.`
}

export async function listDirectory(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string[]> {
  const directoryPath = optionalString(inputs, 'directory_path') ?? '.'
  const extensionFilter = optionalString(inputs, 'extension_filter')?.toLowerCase()
  const recursive = optionalBoolean(inputs, 'recursive', false)
  const maxDepth = requireRange(optionalInteger(inputs, 'max_depth', 3), 'max_depth', 0, 100)
  const showHidden = optionalBoolean(inputs, 'show_hidden', false)
  const maxResults = requireRange(optionalInteger(inputs, 'max_results', DEFAULT_MAX_RESULTS), 'max_results', 1, MAX_TOOL_RESULTS)
  const target = await paths.resolve(directoryPath)
  if (!(await isDirectory(target))) throw new ValidationError('directory_path', 'must refer to an existing directory', directoryPath)

  const entries: string[] = []
  let truncated = false
  const collect = async (current: string, prefix: string, depth: number): Promise<void> => {
    const children = (await readdir(current, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))
    for (const child of children) {
      if (!showHidden && child.name.startsWith('.')) continue
      if (paths.isPrivatePath(join(current, child.name))) continue
      if (entries.length >= maxResults) { truncated = true; return }
      const childPath = prefix ? `${prefix}/${child.name}` : child.name
      if (child.isDirectory()) {
        entries.push(`${childPath}/`)
        if (recursive && depth < maxDepth) { await collect(join(current, child.name), childPath, depth + 1); if (truncated) return }
      } else if (!extensionFilter || child.name.toLowerCase().endsWith(extensionFilter)) {
        entries.push(child.isSymbolicLink() ? `${childPath}@` : childPath)
      }
    }
  }
  await collect(target, '', 0)
  if (truncated) entries.push(`... (${maxResults} result limit reached)`)
  return entries
}

export async function globFiles(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string[]> {
  const pattern = requiredString(inputs, 'pattern')
  validateGlobPattern(pattern)
  const directoryPath = optionalString(inputs, 'path') ?? '.'
  const includeHidden = optionalBoolean(inputs, 'include_hidden', false)
  const includeIgnored = optionalBoolean(inputs, 'include_ignored', false)
  const maxResults = requireRange(optionalInteger(inputs, 'max_results', DEFAULT_MAX_RESULTS), 'max_results', 1, MAX_TOOL_RESULTS)
  const target = await paths.resolve(directoryPath)
  if (!(await isDirectory(target))) throw new ValidationError('path', 'must refer to an existing directory', directoryPath)

  const matches: string[] = []
  let truncated = false
  for await (const match of searchMatches(target, pattern, paths, includeIgnored, includeHidden)) {
    if (matches.length >= maxResults) { truncated = true; break }
    matches.push((await paths.relative(match)).replaceAll('\\', '/'))
  }
  matches.sort((a, b) => a.localeCompare(b))
  if (truncated) matches.push(`... (${maxResults} result limit reached)`)
  return matches
}

export async function grepFiles(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const pattern = requiredString(inputs, 'pattern')
  const directoryPath = optionalString(inputs, 'path') ?? '.'
  const globPattern = optionalString(inputs, 'glob') ?? '**/*'
  validateGlobPattern(globPattern)
  const outputMode = optionalString(inputs, 'output_mode') ?? 'files_with_matches'
  if (outputMode !== 'files_with_matches' && outputMode !== 'count' && outputMode !== 'content') {
    throw new ValidationError('output_mode', 'must be files_with_matches, count, or content', outputMode)
  }
  const caseInsensitive = optionalBoolean(inputs, 'case_insensitive', false)
  const includeIgnored = optionalBoolean(inputs, 'include_ignored', false)
  const context = requireRange(optionalInteger(inputs, 'context', 0), 'context', 0, 100)
  const maxResults = requireRange(optionalInteger(inputs, 'max_results', DEFAULT_MAX_RESULTS), 'max_results', 1, MAX_TOOL_RESULTS)
  const target = await paths.resolve(directoryPath)
  let targetStats
  try { targetStats = await stat(target) } catch (error) {
    if (!isEnoent(error)) throw error
  }
  if (!targetStats || (!targetStats.isDirectory() && !targetStats.isFile())) {
    throw new ValidationError('path', 'must refer to an existing file or directory', directoryPath)
  }

  let expression: RegExp
  try { expression = new RegExp(pattern, caseInsensitive ? 'i' : '') } catch (error) {
    throw new ValidationError('pattern', `must be a valid JavaScript regular expression: ${errorMessage(error)}`, pattern)
  }

  const files = await grepCandidates(target, targetStats.isFile(), globPattern, paths, includeIgnored)
  const results: string[] = []
  let truncated = false, skippedForSize = 0

  for (const file of files) {
    if (results.length >= maxResults) { truncated = true; break }
    let fileStats
    try { fileStats = await stat(file) } catch (error) { if (isEnoent(error)) continue; throw error }
    if (!fileStats.isFile()) continue
    if (fileStats.size > MAX_GREP_FILE_BYTES) { skippedForSize += 1; continue }
    const text = await Bun.file(file).text()
    if (text.includes('\0')) continue
    const lines = splitLines(text).map(line => (line.endsWith('\n') ? line.slice(0, -1) : line))
    const matchingLines: number[] = []
    for (let i = 0; i < lines.length; i += 1) if (expression.test(lines[i]!)) matchingLines.push(i)
    if (!matchingLines.length) continue

    const relativePath = (await paths.relative(file)).replaceAll('\\', '/')
    if (outputMode === 'files_with_matches') { results.push(relativePath); continue }
    if (outputMode === 'count') { results.push(`${relativePath}:${matchingLines.length}`); continue }

    const displayed = new Set<number>()
    for (const matchIdx of matchingLines) {
      for (let i = Math.max(0, matchIdx - context); i < Math.min(lines.length, matchIdx + context + 1); i += 1) {
        if (displayed.has(i)) continue
        if (results.length >= maxResults) { truncated = true; break }
        displayed.add(i)
        results.push(`${relativePath}:${i + 1}:${lines[i] ?? ''}`)
      }
      if (truncated) break
    }
    if (truncated) break
  }

  if (!results.length) results.push('No matches found.')
  if (truncated) results.push(`... (${maxResults} result limit reached)`)
  if (skippedForSize > 0) results.push(`[GrepTool] Skipped ${skippedForSize} file${skippedForSize === 1 ? '' : 's'} exceeding the ${MAX_GREP_FILE_BYTES}-byte (8 MiB) per-file limit.`)
  return results.join('\n')
}

export async function editFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const oldString = optionalString(inputs, 'old_string') ?? ''
  const newString = optionalString(inputs, 'new_string') ?? ''
  const replaceAll = optionalBoolean(inputs, 'replace_all', false)
  const editMode = optionalString(inputs, 'edit_mode') ?? 'search_replace'
  if (editMode !== 'search_replace' && editMode !== 'whole_file') throw new ValidationError('edit_mode', 'must be search_replace or whole_file', editMode)
  const anchor = optionalString(inputs, 'anchor')
  const batch = normalizeEditBatch(inputs.edits)
  if (anchor !== undefined) {
    const extra = Object.keys(inputs).some(key => !['file_path', 'anchor', 'new_string', 'edit_mode', 'replace_all'].includes(key))
    if (extra || editMode !== 'search_replace' || replaceAll) {
      throw new ValidationError('anchor', 'pass only file_path, anchor and new_string; do not combine edit strategies', anchor)
    }
    requiredText(inputs, 'new_string')
  } else if (batch !== undefined) {
    if (editMode !== 'search_replace') throw new ValidationError('edits', 'only works with edit_mode=search_replace', editMode)
    if (oldString || newString) throw new ValidationError('edits', 'pass either edits or old_string/new_string, not both', undefined)
  } else {
    if (editMode === 'whole_file' && !newString) throw new ValidationError('new_string', 'must not be empty in whole_file mode', newString)
    if (editMode === 'search_replace') {
      if (!oldString) throw new ValidationError('old_string', 'must not be empty in search_replace mode', oldString)
      if (oldString === newString) throw new ValidationError('new_string', 'must differ from old_string', newString)
    }
  }

  const target = await paths.resolve(filePath)
  await requireRegularFileStats(target, filePath)
  const relativePath = await paths.relative(target)
  const checked = await paths.recheck(target)

  if (editMode === 'whole_file') {
    await guardedWriteAsync({ absolutePath: checked, displayPath: filePath, mode: 'overwrite', sessionId: context?.sessionId, toolName: 'FileEditTool', transform: () => newString })
    const related = discoverRelatedTests(paths.root, [relativePath])
    return `Replaced entire file ${relativePath}.${related.hint ? `\n${related.hint}` : ''}`
  }

  const priorRead = context?.sessionId ? fileStateTracker.peek(context.sessionId, checked) : undefined
  const specs: readonly EditSpec[] = batch ?? [{ oldString, newString, replaceAll }]
  let plans: readonly EditPlan[] = []
  const written = await guardedWriteAsync({
    absolutePath: checked, displayPath: filePath, mode: 'targeted', sessionId: context?.sessionId, toolName: 'FileEditTool',
    transform: content => {
      if (anchor !== undefined) {
        // Check under the path lock, even when ordinary freshness enforcement is off.
        const scope = anchorScope(checked, context)
        const tracked = context?.sessionId ? fileStateTracker.peek(context.sessionId, checked) : undefined
        if (!tracked || tracked.partialView || tracked.snapshot !== content) {
          throw new ValidationError('anchor', `missing, partial or stale read. ${ANCHOR_HINT}`, anchor)
        }
        const { range, span } = anchoredSpan(scope, content, anchor, newString)
        plans = [{ kind: 'replace', matchedOn: `anchor at ${range}`, spans: [span], typographyKept: false }]
      } else {
        const fresh = priorRead !== undefined && !priorRead.partialView && priorRead.snapshot === content
        plans = planEdits(content, specs, fresh, batch !== undefined)
      }
      return applyEditPlans(content, plans)
    },
  })
  const summary = batch === undefined ? describeSingleEdit(plans[0], relativePath) : describeEditBatch(plans, relativePath)
  const related = written.changed ? discoverRelatedTests(paths.root, [relativePath]) : { hint: undefined }
  return withStaleNotice(written.staleNotice, related.hint ? `${summary}\n${related.hint}` : summary)
}

interface EditSpec { readonly newString: string; readonly oldString: string; readonly replaceAll: boolean }
interface EditSpan { readonly end: number; readonly start: number; readonly text: string }
type EditPlan =
  | { readonly kind: 'replace'; readonly matchedOn: string | undefined; readonly spans: readonly EditSpan[]; readonly typographyKept: boolean }
  | { readonly kind: 'already_applied'; readonly line: number }
interface EditLabel { readonly field: string; readonly prefix: string }

const SINGLE_EDIT_LABEL: EditLabel = { field: 'old_string', prefix: '' }
const EDIT_SHAPE = 'an array of {old_string, new_string, replace_all?} objects'
/** A new_string shorter than this must span a full line before it may be reported as "already applied". */
const MIN_ALREADY_APPLIED_CHARS = 20

/**
 * 1-based line where new_string already sits, only when that is unambiguous:
 * it appears exactly once, is not a fragment of old_string, and either spans a
 * full line or is at least MIN_ALREADY_APPLIED_CHARS long. A false positive tells
 * the model not to retry a real edit, so anything weaker is a normal not-found.
 */
function alreadyAppliedAt(content: string, spec: EditSpec): number | undefined {
  const trimmed = spec.newString.trim()
  if (!trimmed || spec.oldString.includes(spec.newString) || spec.oldString.includes(trimmed)) return undefined
  const found = indicesOf(content, spec.newString)
  if (found.length !== 1) return undefined
  // Measure the line span without new_string's own trailing whitespace/newline.
  const at = found[0]!, end = at + spec.newString.replace(/\s+$/u, '').length
  const lineStart = content.lastIndexOf('\n', at - 1) + 1
  const nextNewline = content.indexOf('\n', end)
  const lineEnd = nextNewline === -1 ? content.length : nextNewline
  const spansLine = trimmed.includes('\n')
    || (!content.slice(lineStart, at).trim() && !content.slice(end, lineEnd).trim())
  if (!spansLine && trimmed.length < MIN_ALREADY_APPLIED_CHARS) return undefined
  return countNewlines(content.slice(0, at)) + 1
}

/** Accept `edits` as an array, a single object, or the JSON text of either; `undefined` means "not a batch". */
function normalizeEditBatch(raw: unknown): EditSpec[] | undefined {
  if (raw === undefined || raw === null) return undefined
  let value: unknown = raw
  if (typeof raw === 'string') {
    try { value = JSON.parse(raw) as unknown } catch {
      throw new ValidationError('edits', `must be ${EDIT_SHAPE}; the string given is not valid JSON`, raw.slice(0, 200))
    }
  }
  const list = Array.isArray(value) ? value : isRecord(value) ? [value] : undefined
  if (!list) throw new ValidationError('edits', `must be ${EDIT_SHAPE}, got ${value === null ? 'null' : typeof value}`, raw)
  if (!list.length) throw new ValidationError('edits', 'must contain at least one edit', raw)
  return list.map((item: unknown, i): EditSpec => {
    const at = `edits[${i}]`
    if (!isRecord(item)) throw new ValidationError(at, 'must be an object with old_string and new_string', item)
    if ('anchor' in item) throw new ValidationError(at, 'anchor is only supported outside edits', undefined)
    const o = item.old_string, n = item.new_string, ra = item.replace_all ?? false
    if (typeof o !== 'string' || !o) throw new ValidationError(`${at}.old_string`, 'must be a non-empty string', o)
    if (typeof n !== 'string') throw new ValidationError(`${at}.new_string`, 'must be a string (use "" to delete the text)', n)
    if (o === n) throw new ValidationError(`${at}.new_string`, 'must differ from old_string', n)
    const replaceAll = ra === 'true' ? true : ra === 'false' ? false : ra
    if (typeof replaceAll !== 'boolean') throw new ValidationError(`${at}.replace_all`, 'must be a boolean', ra)
    return { oldString: o, newString: n, replaceAll }
  })
}

/** Plan every edit against the ORIGINAL content; a batch fails as a whole on any error or overlap. */
function planEdits(content: string, specs: readonly EditSpec[], fresh: boolean, batched: boolean): EditPlan[] {
  const plans = specs.map((spec, i) => planEdit(content, spec, fresh, batched
    ? { field: `edits[${i}].old_string`, prefix: `edit ${i} of ${specs.length} failed, so no edits were applied — ` }
    : SINGLE_EDIT_LABEL))
  if (batched) {
    const tagged = plans.flatMap((p, i) => p.kind === 'replace' ? p.spans.map(s => ({ ...s, index: i })) : [])
      .sort((a, b) => a.start - b.start || a.end - b.end)
    for (let k = 1; k < tagged.length; k += 1) {
      const prev = tagged[k - 1]!, cur = tagged[k]!
      if (cur.start < prev.end) {
        const line = countNewlines(content.slice(0, cur.start)) + 1
        throw new ValidationError('edits', `edits ${prev.index} and ${cur.index} overlap in the original file (near line ${line}), so no edits were applied; merge them into one edit or make them disjoint`, undefined)
      }
    }
  }
  return plans
}

function applyEditPlans(content: string, plans: readonly EditPlan[]): string {
  const spans = plans.flatMap(p => p.kind === 'replace' ? p.spans : []).sort((a, b) => a.start - b.start)
  let out = '', cursor = 0
  for (const s of spans) { out += content.slice(cursor, s.start) + s.text; cursor = s.end }
  return out + content.slice(cursor)
}

/** Strategy ladder: exact → folded quotes/spaces/CRLF → line-trimmed whitespace (unique only) → already applied → diagnostic. */
function planEdit(content: string, spec: EditSpec, fresh: boolean, label: EditLabel): EditPlan {
  const fail = (message: string): never => {
    const hint = content.length > 0 && content.length < MAX_READ_WINDOW_CHARS ? `\n${ANCHOR_HINT}` : ''
    throw new ValidationError(label.field, label.prefix + message + hint, spec.oldString)
  }
  const ambiguous = (n: number): never => fail(`appears ${n} times; provide more context or set replace_all=true`)

  const exact = indicesOf(content, spec.oldString)
  if (exact.length) {
    if (exact.length > 1 && !spec.replaceAll) ambiguous(exact.length)
    const chosen = spec.replaceAll ? exact : exact.slice(0, 1)
    return { kind: 'replace', matchedOn: undefined, typographyKept: false, spans: chosen.map(i => ({ start: i, end: i + spec.oldString.length, text: spec.newString })) }
  }

  const forgiving = forgivingMatch(content, spec.oldString)
  if (forgiving) {
    if (forgiving.indices.length > 1 && !spec.replaceAll) ambiguous(forgiving.indices.length)
    const chosen = spec.replaceAll ? forgiving.indices : forgiving.indices.slice(0, 1)
    return {
      kind: 'replace', matchedOn: forgiving.matchedOn, typographyKept: true,
      spans: chosen.map(i => ({ start: i, end: i + forgiving.needleLength, text: adaptReplacement(spec.newString, content.slice(i, i + forgiving.needleLength), forgiving.crlf) })),
    }
  }

  const loose = whitespaceTolerantMatch(content, spec.oldString, spec.newString)
  if (loose.kind === 'unique') {
    const range = loose.first === loose.last ? `line ${loose.first}` : `lines ${loose.first}-${loose.last}`
    return { kind: 'replace', matchedOn: `line-trimmed whitespace at ${range} (indentation kept from the file)`, typographyKept: false, spans: [loose.span] }
  }

  const applied = alreadyAppliedAt(content, spec)
  if (applied !== undefined) return { kind: 'already_applied', line: applied }

  const note = loose.kind === 'ambiguous'
    ? `\nWhitespace-tolerant matching found ${loose.count} locations, so nothing was applied.`
    : loose.kind === 'indent_mismatch' ? `\nIt was not applied automatically because old_string's relative indentation differs from the file.` : ''
  return fail(diagnoseMissingSpan(content, spec.oldString, fresh) + note)
}

function describeSingleEdit(plan: EditPlan | undefined, relativePath: string): string {
  if (plan === undefined) return `Applied 0 replacement(s) to ${relativePath}.`
  if (plan.kind === 'already_applied') {
    return `No change made to ${relativePath}: old_string was not found, but new_string already appears exactly once (line ${plan.line}), so this edit looks already applied. Do not retry it.`
  }
  const n = plan.spans.length
  if (plan.matchedOn === undefined) return `Applied ${n} replacement(s) to ${relativePath}.`
  return plan.typographyKept
    ? `Applied ${n} replacement(s) to ${relativePath} after matching on ${plan.matchedOn}; the file keeps its original characters.`
    : `Applied ${n} replacement(s) to ${relativePath} after matching on ${plan.matchedOn}.`
}

function describeEditBatch(plans: readonly EditPlan[], relativePath: string): string {
  const changed = plans.filter(p => p.kind === 'replace')
  const parts = plans.map((p, i) => p.kind === 'already_applied'
    ? `edit ${i} already applied (new_string found at line ${p.line}), no change`
    : `edit ${i} ${p.matchedOn === undefined ? 'exact' : `matched on ${p.matchedOn}`} (${p.spans.length} replacement(s))`)
  if (!changed.length) return `No change made to ${relativePath}: every edit looks already applied (${parts.join('; ')}).`
  const total = changed.reduce((sum, p) => sum + (p.kind === 'replace' ? p.spans.length : 0), 0)
  return `Applied ${changed.length} of ${plans.length} edit(s) (${total} replacement(s)) to ${relativePath} atomically: ${parts.join('; ')}.`
}

type WhitespaceMatch =
  | { readonly kind: 'none' }
  | { readonly kind: 'ambiguous'; readonly count: number }
  | { readonly kind: 'indent_mismatch' }
  | { readonly kind: 'unique'; readonly first: number; readonly last: number; readonly span: EditSpan }

const indentOf = (line: string): string => /^[ \t]*/.exec(line)?.[0] ?? ''

/** Match old_string line by line ignoring leading/trailing whitespace; usable only when exactly one location matches. */
function whitespaceTolerantMatch(content: string, oldString: string, newString: string): WhitespaceMatch {
  if (content.length > MAX_EDIT_DIAGNOSTIC_BYTES) return { kind: 'none' }
  const norm = oldString.replaceAll('\r\n', '\n')
  const oldLines = norm.split('\n')
  const trailingNewline = norm.endsWith('\n') && oldLines.length > 1
  if (trailingNewline) oldLines.pop()
  const trimmed = oldLines.map(l => l.trim())
  if (!trimmed.some(Boolean)) return { kind: 'none' }
  const lines: { readonly start: number; readonly text: string }[] = []
  let pos = 0
  for (const raw of content.split('\n')) { lines.push({ start: pos, text: raw.endsWith('\r') ? raw.slice(0, -1) : raw }); pos += raw.length + 1 }
  const len = trimmed.length, starts: number[] = []
  for (let s = 0; s <= lines.length - len; s += 1) {
    let ok = true
    for (let o = 0; o < len; o += 1) if (lines[s + o]!.text.trim() !== trimmed[o]) { ok = false; break }
    if (ok) starts.push(s)
  }
  if (!starts.length) return { kind: 'none' }
  if (starts.length > 1) return { kind: 'ambiguous', count: starts.length }
  const s = starts[0]!, matched = lines.slice(s, s + len)
  let replacement = reindent(newString.replaceAll('\r\n', '\n'), oldLines, matched.map(l => l.text))
  if (replacement === undefined) return { kind: 'indent_mismatch' }
  const last = matched[len - 1]!
  const start = matched[0]!.start
  let end = last.start + last.text.length
  if (trailingNewline) {
    if (replacement.endsWith('\n')) replacement = replacement.slice(0, -1)
    else if (end < content.length) end += content[end] === '\r' ? 2 : 1
  }
  const crlf = content.includes('\r\n') && !/(^|[^\r])\n/.test(content)
  if (crlf) replacement = replacement.replaceAll('\n', '\r\n')
  return { kind: 'unique', first: s + 1, last: s + len, span: { start, end, text: replacement } }
}

/** Shift new_string's indentation by the old→file delta; `undefined` when old_string's relative indentation is inconsistent with the file. */
function reindent(newText: string, oldLines: readonly string[], fileLines: readonly string[]): string | undefined {
  const anchor = oldLines.findIndex(l => l.trim())
  const oldBase = indentOf(oldLines[anchor] ?? ''), fileBase = indentOf(fileLines[anchor] ?? '')
  for (let i = 0; i < oldLines.length; i += 1) {
    const line = oldLines[i]!
    if (!line.trim()) continue
    const oi = indentOf(line)
    if (!oi.startsWith(oldBase) || indentOf(fileLines[i] ?? '') !== fileBase + oi.slice(oldBase.length)) return undefined
  }
  if (oldBase === fileBase) return newText
  return newText.split('\n').map(l => (!l.trim() ? l : l.startsWith(oldBase) ? fileBase + l.slice(oldBase.length) : l)).join('\n')
}

const INVISIBLE_FOLDS: ReadonlyMap<string, string> = new Map([
  ...['‘', '’', '‚', '‛'].map(c => [c, "'"] as const),
  ...['“', '”', '„', '‟'].map(c => [c, '"'] as const),
  ...['\u00a0', '\u2002', '\u2003', '\u2004', '\u2005', '\u2006', '\u2007', '\u2008', '\u2009', '\u200a', '\u202f', '\u205f', '\u3000'].map(c => [c, ' '] as const),
])

interface ForgivingMatch { readonly crlf: boolean; readonly indices: readonly number[]; readonly matchedOn: string; readonly needleLength: number }

function forgivingMatch(content: string, oldString: string): ForgivingMatch | undefined {
  const crlf = content.includes('\r\n') && !/(^|[^\r])\n/.test(content)
  const crlfNeedle = crlf && oldString.includes('\n') && !oldString.includes('\r\n') ? oldString.replaceAll('\n', '\r\n') : undefined
  const attempts = crlfNeedle === undefined
    ? [{ matchedOn: 'normalized quotes and spaces', needle: oldString, exact: false }]
    : [
        { matchedOn: 'CRLF line endings', needle: crlfNeedle, exact: true },
        { matchedOn: 'CRLF line endings and normalized quotes and spaces', needle: crlfNeedle, exact: false },
      ]

  for (const attempt of attempts) {
    const indices = attempt.exact ? indicesOf(content, attempt.needle) : foldedIndicesOf(content, attempt.needle)
    if (indices.length) return { crlf, indices, matchedOn: attempt.matchedOn, needleLength: attempt.needle.length }
  }
  return undefined
}

function diagnoseMissingSpan(content: string, oldString: string, hasFreshWholeRead: boolean): string {
  const norm = oldString.replaceAll('\r\n', '\n')
  const rawLines = norm.split('\n')
  if (norm.endsWith('\n') && rawLines.length > 1) rawLines.pop()
  if (rawLines.some(l => /^\s*\d+\s*\|\s/.test(l))) {
    const stripped = rawLines.map(l => l.replace(/^\s*\d+\s*\|\s?/, '')).join('\n')
    if (stripped.trim() && content.replaceAll('\r\n', '\n').includes(stripped)) {
      return 'was not found exactly; old_string includes "N | " line-number prefixes — strip the prefixes and pass only verbatim file text'
    }
  }
  if (content.length <= MAX_EDIT_DIAGNOSTIC_BYTES) {
    const trimmed = rawLines.map(l => l.trim())
    if (trimmed.some(Boolean)) {
      const contentLines = content.replaceAll('\r\n', '\n').split('\n'), len = trimmed.length, starts: number[] = []
      for (let s = 0; s <= contentLines.length - len; s += 1) {
        let ok = true
        for (let o = 0; o < len; o += 1) if ((contentLines[s + o] ?? '').trim() !== trimmed[o]) { ok = false; break }
        if (ok) starts.push(s)
      }
      const first = starts[0]
      if (first !== undefined) {
        const rangeLabel = len === 1 ? `line ${first + 1}` : `lines ${first + 1}-${first + len}`
        const preview = contentLines.slice(first, Math.min(first + len, first + MAX_DIAGNOSTIC_PREVIEW_LINES))
          .map(l => (l.length <= MAX_DIAGNOSTIC_PREVIEW_LINE_CHARS ? l : `${l.slice(0, MAX_DIAGNOSTIC_PREVIEW_LINE_CHARS)}…`)).join('\n')
        return `was not found exactly, but matches ${rangeLabel}${starts.length > 1 ? ` (${starts.length} occurrences)` : ''} when leading/trailing whitespace is ignored; copy the exact indentation on disk:\n${preview}`
      }
    }
  }
  return hasFreshWholeRead
    ? 'was not found exactly in the current file (your last ReadFile is still current — check exact spelling and surrounding lines instead of re-reading)'
    : 'was not found exactly; re-read the file before retrying'
}

function foldedIndicesOf(content: string, needle: string): number[] {
  const foldedNeedle = foldInvisibles(needle)
  if (foldedNeedle === needle && ![...content].some(c => INVISIBLE_FOLDS.has(c))) return []
  return indicesOf(foldInvisibles(content), foldedNeedle)
}

function indicesOf(haystack: string, needle: string): number[] {
  const found: number[] = []
  for (let i = haystack.indexOf(needle); i !== -1; i = haystack.indexOf(needle, i + needle.length)) found.push(i)
  return found
}

function adaptReplacement(replacement: string, span: string, crlf: boolean): string {
  const adjusted = crlf ? replacement.replaceAll('\r\n', '\n').replaceAll('\n', '\r\n') : replacement
  const originals = new Map<string, string[]>()
  for (const ch of span) {
    const folded = INVISIBLE_FOLDS.get(ch)
    if (folded !== undefined) { const list = originals.get(folded); if (list) list.push(ch); else originals.set(folded, [ch]) }
  }
  if (!originals.size) return adjusted
  const chars = [...adjusted], counts = new Map<string, number>(), cursors = new Map<string, number>()
  for (const ch of chars) {
    const f = INVISIBLE_FOLDS.get(ch) ?? ch
    if (originals.has(f)) counts.set(f, (counts.get(f) ?? 0) + 1)
  }
  let out = ''
  for (const ch of chars) {
    const f = INVISIBLE_FOLDS.get(ch) ?? ch, seq = originals.get(f)
    if (!seq || counts.get(f) !== seq.length) { out += ch; continue }
    const idx = cursors.get(f) ?? 0
    cursors.set(f, idx + 1)
    out += seq[idx] ?? ch
  }
  return out
}

const foldInvisibles = (text: string): string => [...text].map(c => INVISIBLE_FOLDS.get(c) ?? c).join('')
const splitLines = (text: string): string[] => text.match(/[^\n]*\n|[^\n]+$/g) ?? []

function countNewlines(text: string): number {
  let total = 0
  for (let i = text.indexOf('\n'); i !== -1; i = text.indexOf('\n', i + 1)) total += 1
  return total
}

function truncateCharacters(text: string, maxChars: number): string {
  if (maxChars === -1 || text.length <= maxChars) return text
  const sliceLen = Math.min(maxChars, MAX_READ_WINDOW_CHARS - TRUNCATED_BY_MAX_CHARS_MARKER.length)
  return `${text.slice(0, sliceLen)}${TRUNCATED_BY_MAX_CHARS_MARKER}`
}

async function requireRegularFileStats(target: string, originalPath: string) {
  try {
    const info = await stat(target)
    if (info.isFile()) return info
  } catch (error) {
    if (!isEnoent(error)) throw error
  }
  throw new ValidationError('file_path', 'must refer to an existing regular file', originalPath)
}

async function resolveScannedPath(paths: WorkspacePathResolver, candidate: string): Promise<string | undefined> {
  try { return await paths.resolve(candidate) } catch (error) {
    if (error instanceof WorkspacePathError) return undefined
    throw error
  }
}

async function grepCandidates(directoryOrFile: string, singleFile: boolean, pattern: string, paths: WorkspacePathResolver, includeIgnored: boolean): Promise<string[]> {
  if (singleFile) {
    if (await isGitMetadata(directoryOrFile, paths)) return []
    const matcher = includeIgnored ? undefined : await GitignoreMatcher.create(dirname(directoryOrFile), paths)
    return await matcher?.isIgnored(directoryOrFile, false) ? [] : [directoryOrFile]
  }
  const files: string[] = []
  for await (const match of searchMatches(directoryOrFile, pattern, paths, includeIgnored, false, true)) files.push(match)
  return files.sort((a, b) => a.localeCompare(b))
}

async function* searchMatches(
  target: string,
  pattern: string,
  paths: WorkspacePathResolver,
  includeIgnored: boolean,
  includeHidden: boolean,
  onlyFiles = false,
): AsyncGenerator<string> {
  if (await isGitMetadata(target, paths)) return
  const matcher = includeIgnored ? undefined : await GitignoreMatcher.create(target, paths)
  if (!matcher) {
    const glob = new Bun.Glob(pattern)
    for await (const match of glob.scan({ cwd: target, dot: includeHidden, followSymlinks: false, onlyFiles })) {
      if (match.replaceAll('\\', '/').split('/').includes('.git')) continue
      const resolved = await resolveScannedPath(paths, join(target, match))
      if (resolved && !(await isGitMetadata(resolved, paths))) yield resolved
    }
    return
  }
  if (await matcher.isIgnored(target, true)) return
  const normalized = pattern.replace(/^(?:\.\/)+/, ''), dirsOnly = normalized.endsWith('/')
  const matchPattern = dirsOnly ? normalized.slice(0, -1).replace(/(^|\/)\*\*$/, '$1*') : normalized
  const glob = new Bun.Glob(matchPattern), segments = matchPattern.split('/'), recursive = matchPattern.includes('**')
  const literalPrefix: string[] = []
  for (const seg of segments) { if (/[?*{[!\\]/.test(seg)) break; literalPrefix.push(seg) }
  const dotSegments = !includeHidden && segments.some(s => s.startsWith('.'))
    ? segments.map(s => new Bun.Glob(s)) : undefined
  const literalLeaf = !recursive && !/[?*{[!\\]/.test(segments.at(-1) ?? '')

  const walk = async function* (dir: string, prefix: string): AsyncGenerator<string> {
    let dotEntries: Set<string> | undefined
    for (const child of await readdir(dir, { withFileTypes: true })) {
      // Returning a resolved alias could expose a hidden or ignored target under a visible name.
      if (child.name === '.git' || child.isSymbolicLink()) continue
      const rel = prefix ? `${prefix}/${child.name}` : child.name, parts = rel.split('/')
      if (literalPrefix.some((p, idx) => idx < parts.length && parts[idx] !== p)) continue
      if (!includeHidden && child.name.startsWith('.') && !dotSegments) continue
      const positions = dotSegments && parts.some(p => p.startsWith('.'))
        ? dotGlobPositions(parts, segments, dotSegments) : undefined
      if (positions?.size === 0) continue
      if (positions && child.name.startsWith('.') && !(literalLeaf && parts.length === segments.length)) {
        // Bun versions differ on explicit dots during enumeration (a literal leaf is a direct lookup).
        // Ask the native scanner only about this directory, never descend into pruned trees.
        if (!dotEntries) {
          dotEntries = new Set<string>()
          for await (const name of new Bun.Glob('.*').scan({ cwd: dir, dot: false, onlyFiles: false, followSymlinks: false })) dotEntries.add(name)
        }
        if (!dotEntries.has(child.name)) continue
      }
      const candidate = join(dir, child.name), isDir = child.isDirectory()
      if (await matcher.isIgnored(candidate, isDir)) continue
      const resolved = await resolveScannedPath(paths, candidate)
      if (!resolved || await isGitMetadata(resolved, paths)) continue
      if ((!onlyFiles || !isDir) && (!dirsOnly || isDir) && (!positions || positions.has(segments.length)) && glob.match(rel)) yield resolved
      if (isDir && (recursive || normalized.includes('{') || parts.length < segments.length)) yield* walk(resolved, rel)
    }
  }
  yield* walk(target, '')
}

// Glob.match lacks scan's dot filter. Track possible next segments so ** can
// skip visible ancestors but cannot absorb a hidden name meant for a different segment.
function dotGlobPositions(parts: string[], segments: string[], globs: Bun.Glob[]): Set<number> {
  let positions = new Set([0])
  for (const part of parts) {
    const next = new Set<number>(), hidden = part.startsWith('.')
    for (const i of positions) {
      if (segments[i] === '**') {
        positions.add(i + 1) // zero components; Set iteration visits added positions
        if (!hidden) { next.add(i); next.add(i + 1) }
      } else if ((!hidden || segments[i]?.startsWith('.')) && globs[i]?.match(part)) next.add(i + 1)
    }
    positions = next
  }
  return positions
}

async function isGitMetadata(candidate: string, paths: WorkspacePathResolver): Promise<boolean> {
  return (await paths.relative(candidate)).replaceAll('\\', '/').split('/').includes('.git')
}

function validateGlobPattern(pattern: string): void {
  if (pattern.includes('\0') || pattern.startsWith('/') || pattern.startsWith('\\') || pattern.split(/[\\/]/).includes('..')) {
    throw new ValidationError('pattern', 'must be workspace-relative and must not contain parent traversal', pattern)
  }
}
