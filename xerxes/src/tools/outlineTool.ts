// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir, stat } from 'node:fs/promises'
import { extname, join } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { GitignoreMatcher } from './gitignore.js'
import { optionalBoolean, optionalInteger, requireRange, requiredString } from './inputs.js'
import { BINARY_SNIFF_BYTES, looksBinary } from './officeText.js'
import { WorkspacePathError, type WorkspacePathResolver } from './pathSafety.js'
import { sBool, sInt, sStr, toolDef } from './schemaKit.js'

export type OutlineLanguage = 'typescript' | 'javascript' | 'python' | 'go' | 'rust' | 'unknown'
export type OutlineSymbolKind =
  | 'export' | 'class' | 'interface' | 'type' | 'enum' | 'struct' | 'trait' | 'impl'
  | 'module' | 'function' | 'method' | 'constant' | 'variable' | 'property'

export interface OutlineSymbol {
  readonly name: string; readonly kind: OutlineSymbolKind; readonly signature: string
  readonly startLine: number; readonly endLine: number; readonly exported: boolean
  readonly children?: readonly OutlineSymbol[]
}
export interface OutlineImportSummary { readonly count: number; readonly startLine: number; readonly endLine: number; readonly modules: readonly string[] }
export interface FileOutline { readonly filePath: string; readonly language: OutlineLanguage; readonly lineCount: number; readonly imports?: OutlineImportSummary; readonly symbols: readonly OutlineSymbol[] }
export interface ExtractOutlineOptions { readonly includeImports?: boolean; readonly exportedOnly?: boolean; readonly maxDepth?: number }

const DEFAULT_MAX_DEPTH = 2
const DEFAULT_MAX_FILES = 10
const MAX_BATCH_FILES = 25
const MAX_OUTLINE_FILE_BYTES = 16 * 1024 * 1024
const MAX_SIGNATURE_CHARS = 120
const READ_ONLY_OUTLINE_CAPABILITIES = Object.freeze({ concurrencySafe: true, defer: false, destructive: false, openWorld: false, readOnly: true } as const)

const EXT_TO_LANG: Readonly<Record<string, Exclude<OutlineLanguage, 'unknown'>>> = {
  '.ts': 'typescript', '.tsx': 'typescript', '.mts': 'typescript', '.cts': 'typescript',
  '.js': 'javascript', '.jsx': 'javascript', '.mjs': 'javascript', '.cjs': 'javascript',
  '.py': 'python', '.pyi': 'python', '.go': 'go', '.rs': 'rust',
}

export const FILE_OUTLINE_TOOL_DEFINITION: ToolDefinition = toolDef(
  'FileOutlineTool',
  'Extract a compact structural symbol outline with 1-based [startLine-endLine] spans from a workspace file, directory, or glob batch (up to max_files, default 10) without spawning external processes. Supports TypeScript/TSX/JS/JSX, Python, Go, and Rust (classes, structs, traits, impls, interfaces, methods, functions, type aliases, enums, constants, and imports/exports). Use this first on large files to locate exact symbol line spans before calling ReadFile(offset, limit).',
  {
    file_path: sStr('Workspace-relative file path, directory path, or glob pattern (for example src/foo.ts or src/**/*.ts).', { minLength: 1 }),
    include_imports: sBool('Include summarized import/use spans at the top of each file.', { default: true }),
    exported_only: sBool('Show only exported/public declarations.', { default: false }),
    max_depth: sInt('Maximum symbol nesting depth (1 = top-level only, 2 = classes/impls and their members).', { minimum: 1, maximum: 8, default: DEFAULT_MAX_DEPTH }),
    max_files: sInt('Maximum files outlined when file_path is a directory or glob.', { minimum: 1, maximum: MAX_BATCH_FILES, default: DEFAULT_MAX_FILES }),
  },
  ['file_path'],
)

export function registerFileOutlineTool(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(FILE_OUTLINE_TOOL_DEFINITION, inputs => outlineFile(inputs, paths), 'default', READ_ONLY_OUTLINE_CAPABILITIES)
}

export async function outlineFile(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const includeImports = optionalBoolean(inputs, 'include_imports', true)
  const exportedOnly = optionalBoolean(inputs, 'exported_only', false)
  const maxDepth = requireRange(optionalInteger(inputs, 'max_depth', DEFAULT_MAX_DEPTH), 'max_depth', 1, 8)
  const maxFiles = requireRange(optionalInteger(inputs, 'max_files', DEFAULT_MAX_FILES), 'max_files', 1, MAX_BATCH_FILES)
  const resolvedTargets = await collectOutlineTargets(filePath, maxFiles, paths)
  if (resolvedTargets.files.length === 0) return `[FileOutlineTool] No supported source files matched "${filePath}".`

  const sections: string[] = []
  for (const target of resolvedTargets.files) {
    const info = await stat(target.absolutePath)
    if (info.size > MAX_OUTLINE_FILE_BYTES) {
      sections.push(`# ${target.displayPath} (skipped: ${info.size} bytes exceeds ${MAX_OUTLINE_FILE_BYTES}-byte limit)`)
      continue
    }
    const sniff = new Uint8Array(await Bun.file(target.absolutePath).slice(0, BINARY_SNIFF_BYTES).arrayBuffer())
    if (looksBinary(sniff)) { sections.push(`# ${target.displayPath} (skipped: binary file)`); continue }
    const content = await Bun.file(target.absolutePath).text()
    sections.push(formatFileOutline(extractFileOutline(target.displayPath, content, { includeImports, exportedOnly, maxDepth }), { includeImports }))
  }
  if (resolvedTargets.truncated) sections.push(`... (showing first ${maxFiles} files; narrow file_path or raise max_files up to ${MAX_BATCH_FILES})`)
  return sections.join('\n\n')
}

export function detectOutlineLanguage(filePath: string): OutlineLanguage {
  return EXT_TO_LANG[extname(filePath.toLowerCase())] ?? 'unknown'
}

export function extractFileOutline(filePath: string, content: string, options: ExtractOutlineOptions = {}): FileOutline {
  const includeImports = options.includeImports ?? true
  const exportedOnly = options.exportedOnly ?? false
  const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH
  const normalized = content.replaceAll('\r\n', '\n')
  const rawLines = normalized === '' ? [] : (normalized.endsWith('\n') ? normalized.slice(0, -1).split('\n') : normalized.split('\n'))
  const language = detectOutlineLanguage(filePath)
  const extracted = rawLines.length === 0 ? { symbols: [] }
    : language === 'typescript' || language === 'javascript' ? extractTsJsOutline(rawLines, normalized)
    : language === 'python' ? extractPythonOutline(rawLines, normalized)
    : language === 'go' ? extractGoOutline(rawLines, normalized)
    : language === 'rust' ? extractRustOutline(rawLines, normalized)
    : { symbols: [] }
  return {
    filePath, language, lineCount: rawLines.length,
    ...(includeImports && extracted.imports !== undefined ? { imports: extracted.imports } : {}),
    symbols: filterAndTrimSymbols(extracted.symbols, exportedOnly, maxDepth, 1),
  }
}

export function formatFileOutline(outline: FileOutline, options: { readonly includeImports?: boolean } = {}): string {
  const out = [`# ${outline.filePath} (${outline.language}, ${outline.lineCount} line${outline.lineCount === 1 ? '' : 's'})`]
  if ((options.includeImports ?? true) && outline.imports && outline.imports.count > 0) {
    const preview = outline.imports.modules.slice(0, 8)
    const rest = outline.imports.modules.length - preview.length
    const modList = preview.length > 0 ? `: ${preview.join(', ')}${rest > 0 ? `, +${rest} more` : ''}` : ''
    out.push(`imports [${outline.imports.startLine}-${outline.imports.endLine}] (${outline.imports.count})${modList}`)
  }
  if (outline.symbols.length === 0) { out.push('(no matching symbols)'); return out.join('\n') }
  const render = (items: readonly OutlineSymbol[], indent: string): void => {
    for (const sym of items) {
      out.push(`${indent}[${sym.startLine}-${sym.endLine}] ${sym.exported ? 'export ' : ''}${sym.kind} ${sym.signature}`)
      if (sym.children && sym.children.length > 0) render(sym.children, `${indent}  `)
    }
  }
  render(outline.symbols, '')
  return out.join('\n')
}

function filterAndTrimSymbols(symbols: readonly OutlineSymbol[], exportedOnly: boolean, maxDepth: number, depth: number): readonly OutlineSymbol[] {
  const result: OutlineSymbol[] = []
  for (const sym of symbols) {
    const childFilter = exportedOnly && sym.kind !== 'class' && sym.kind !== 'interface' && sym.kind !== 'trait'
    const children = sym.children && depth < maxDepth ? filterAndTrimSymbols(sym.children, childFilter, maxDepth, depth + 1) : undefined
    if (exportedOnly && !sym.exported) {
      if (sym.kind === 'impl' && children && children.length > 0) result.push(makeSymbol(sym.name, sym.kind, sym.signature, sym.startLine, sym.endLine, sym.exported, children))
      continue
    }
    result.push(makeSymbol(sym.name, sym.kind, sym.signature, sym.startLine, sym.endLine, sym.exported, children))
  }
  return result
}

const makeSymbol = (
  name: string, kind: OutlineSymbolKind, signature: string, startLine: number, endLine: number, exported: boolean, children?: readonly OutlineSymbol[],
): OutlineSymbol => ({ name, kind, signature, startLine, endLine, exported, ...(children && children.length > 0 ? { children } : {}) })

interface BraceToken { readonly openOffset: number; readonly closeOffset: number; readonly openLine: number; readonly closeLine: number; readonly depth: number }
interface BraceScanIndex {
  readonly lineStartBraceDepth: readonly number[]; readonly lineStartParenDepth: readonly number[]
  readonly lineStartInCommentOrString: readonly boolean[]; readonly scrubbedLines: readonly string[]
  readonly bracesByLine: ReadonlyMap<number, readonly BraceToken[]>; readonly parensByLine: ReadonlyMap<number, readonly BraceToken[]>
}
type ExtractedOutline = { readonly imports?: OutlineImportSummary; readonly symbols: readonly OutlineSymbol[] }

class ImportTracker {
  private count = 0
  private startLine = Number.POSITIVE_INFINITY
  private endLine = 0
  private readonly modules: string[] = []
  add(startLine: number, endLine: number, mods: readonly string[], countDelta = 1): void {
    this.count += countDelta; this.startLine = Math.min(this.startLine, startLine); this.endLine = Math.max(this.endLine, endLine)
    for (const m of mods) if (m && !this.modules.includes(m)) this.modules.push(m)
  }
  toResult(symbols: readonly OutlineSymbol[]): ExtractedOutline {
    return { ...(this.count > 0 ? { imports: { count: this.count, startLine: this.startLine, endLine: this.endLine, modules: this.modules } } : {}), symbols }
  }
}

function indexTokensByLine(tokens: BraceToken[]): ReadonlyMap<number, readonly BraceToken[]> {
  tokens.sort((a, b) => a.openOffset - b.openOffset)
  const map = new Map<number, BraceToken[]>()
  for (const t of tokens) { const list = map.get(t.openLine); if (list) list.push(t); else map.set(t.openLine, [t]) }
  return map
}

const firstBrace = (scan: BraceScanIndex, line1: number, depth: number): BraceToken | undefined => scan.bracesByLine.get(line1)?.find(b => b.depth === depth)
const firstParen = (scan: BraceScanIndex, line1: number, depth = 0): BraceToken | undefined => scan.parensByLine.get(line1)?.find(p => p.depth === depth)

function scanBraceLanguage(text: string, lineCount: number, mode: 'js' | 'go' | 'rust'): BraceScanIndex {
  const lineStartBraceDepth = new Array<number>(lineCount).fill(0)
  const lineStartParenDepth = new Array<number>(lineCount).fill(0)
  const lineStartInCommentOrString = new Array<boolean>(lineCount).fill(false)
  const scrubbedChars = text.split('')
  const braceStack: Array<{ readonly offset: number; readonly line: number; readonly depth: number }> = []
  const parenStack: Array<{ readonly offset: number; readonly line: number; readonly depth: number }> = []
  const templateBraceTargets: number[] = []
  const braces: BraceToken[] = [], parens: BraceToken[] = []
  let line = 1, i = 0
  const len = text.length

  const markLine = (inLiteral: boolean): void => {
    line += 1
    if (line - 1 < lineCount) {
      lineStartBraceDepth[line - 1] = braceStack.length
      lineStartParenDepth[line - 1] = parenStack.length
      lineStartInCommentOrString[line - 1] = inLiteral
    }
  }
  const scrub = (pos: number): void => { if (scrubbedChars[pos] !== '\n') scrubbedChars[pos] = ' ' }
  const skipEscape = (): void => { scrub(i); if (i + 1 < len && text[i + 1] !== '\n') { scrub(i + 1); i += 2 } else i += 1 }
  const scanJsTemplateBody = (): void => {
    while (i < len) {
      if (text[i] === '\n') { markLine(true); i += 1; continue }
      if (text[i] === '\\') { skipEscape(); continue }
      if (text[i] === '$' && text[i + 1] === '{') {
        scrub(i); scrub(i + 1); templateBraceTargets.push(braceStack.length)
        braceStack.push({ offset: i + 1, line, depth: braceStack.length }); i += 2; return
      }
      if (text[i] === '`') { scrub(i); i += 1; return }
      scrub(i); i += 1
    }
  }
  const scanQuoted = (quote: '"' | '\'', multiline: boolean): void => {
    i += 1
    while (i < len && (multiline || text[i] !== '\n')) {
      if (text[i] === '\n') { markLine(true); i += 1; continue }
      if (text[i] === '\\') { skipEscape(); continue }
      if (text[i] === quote) { i += 1; break }
      scrub(i); i += 1
    }
  }

  while (i < len) {
    const ch = text[i]!, next = text[i + 1]
    if (ch === '\n') { markLine(false); i += 1; continue }
    if (ch === '/' && next === '/') { while (i < len && text[i] !== '\n') { scrub(i); i += 1 }; continue }
    if (ch === '/' && next === '*') {
      scrub(i); scrub(i + 1); i += 2; let depth = 1
      while (i < len && depth > 0) {
        if (text[i] === '\n') { markLine(true); i += 1 }
        else if (mode === 'rust' && text[i] === '/' && text[i + 1] === '*') { depth += 1; scrub(i); scrub(i + 1); i += 2 }
        else if (text[i] === '*' && text[i + 1] === '/') { depth -= 1; scrub(i); scrub(i + 1); i += 2 }
        else { scrub(i); i += 1 }
      }
      continue
    }
    if (mode === 'rust' && (ch === 'r' || (ch === 'b' && next === 'r'))) {
      const rStart = ch === 'b' ? i + 1 : i
      if (rStart === 0 || !/[A-Za-z0-9_]/.test(text[rStart - 1]!)) {
        let hashes = 0, cursor = rStart + 1
        while (cursor < len && text[cursor] === '#') { hashes += 1; cursor += 1 }
        if (cursor < len && text[cursor] === '"') {
          for (let k = i; k <= cursor; k += 1) scrub(k)
          i = cursor + 1
          while (i < len) {
            if (text[i] === '\n') { markLine(true); i += 1; continue }
            if (text[i] === '"') {
              let close = 0
              while (close < hashes && text[i + 1 + close] === '#') close += 1
              if (close === hashes) { for (let k = 0; k <= hashes; k += 1) scrub(i + k); i += hashes + 1; break }
            }
            scrub(i); i += 1
          }
          continue
        }
      }
    }
    if (ch === '"') { scanQuoted('"', true); continue }
    if (ch === '\'') {
      if (mode === 'rust') {
        const m = text.slice(i).match(/^'(?:\\(?:x[\da-fA-F]{2}|u\{[\da-fA-F_]+\}|.)|[^'\\\n])'/)
        if (m) { for (let k = 1; k < m[0].length - 1; k += 1) scrub(i + k); i += m[0].length } else i += 1
      } else scanQuoted('\'', false)
      continue
    }
    if (ch === '`' && (mode === 'go' || mode === 'js')) {
      scrub(i); i += 1
      if (mode === 'go') {
        while (i < len) { if (text[i] === '\n') { markLine(true); i += 1; continue }; scrub(i); if (text[i] === '`') { i += 1; break }; i += 1 }
      } else scanJsTemplateBody()
      continue
    }
    if (mode === 'js' && ch === '/' && next !== '/' && next !== '*' && isLikelyRegexStart(scrubbedChars, i)) {
      const end = scanJsRegexSameLine(text, i)
      if (end > i) { for (let k = i; k < end; k += 1) scrub(k); i = end; continue }
    }
    if (ch === '{') { braceStack.push({ offset: i, line, depth: braceStack.length }); i += 1; continue }
    if (ch === '}') {
      const opened = braceStack.pop()
      if (opened !== undefined) {
        braces.push({ openOffset: opened.offset, closeOffset: i, openLine: opened.line, closeLine: line, depth: opened.depth })
        if (mode === 'js' && templateBraceTargets.at(-1) === braceStack.length) { templateBraceTargets.pop(); scrub(i); i += 1; scanJsTemplateBody(); continue }
      }
      i += 1; continue
    }
    if (ch === '(') { parenStack.push({ offset: i, line, depth: parenStack.length }); i += 1; continue }
    if (ch === ')') {
      const opened = parenStack.pop()
      if (opened !== undefined) parens.push({ openOffset: opened.offset, closeOffset: i, openLine: opened.line, closeLine: line, depth: opened.depth })
      i += 1; continue
    }
    i += 1
  }

  const scrubbedText = scrubbedChars.join('')
  const scrubbedLines = lineCount === 0 ? [] : (scrubbedText.endsWith('\n') ? scrubbedText.slice(0, -1).split('\n') : scrubbedText.split('\n'))
  return { lineStartBraceDepth, lineStartParenDepth, lineStartInCommentOrString, scrubbedLines, bracesByLine: indexTokensByLine(braces), parensByLine: indexTokensByLine(parens) }
}

const REGEX_KEYWORDS = new Set(['return', 'case', 'throw', 'typeof', 'void', 'in', 'of'])

function isLikelyRegexStart(scrubbed: readonly string[], slashPos: number): boolean {
  let cursor = slashPos - 1
  while (cursor >= 0 && (scrubbed[cursor] === ' ' || scrubbed[cursor] === '\t' || scrubbed[cursor] === '\n')) cursor -= 1
  if (cursor < 0 || '=([,;:!&|?+-*~^%<>/{'.includes(scrubbed[cursor]!)) return true
  let wordStart = cursor
  while (wordStart > 0 && /[A-Za-z0-9_$]/.test(scrubbed[wordStart - 1]!)) wordStart -= 1
  return REGEX_KEYWORDS.has(scrubbed.slice(wordStart, cursor + 1).join(''))
}

function scanJsRegexSameLine(text: string, startSlash: number): number {
  let i = startSlash + 1, inClass = false
  if (i >= text.length || text[i] === '\n' || text[i] === ' ') return -1
  while (i < text.length && text[i] !== '\n') {
    const ch = text[i]!
    if (ch === '\\') { if (i + 1 >= text.length || text[i + 1] === '\n') return -1; i += 2; continue }
    if (ch === '[') inClass = true
    else if (ch === ']' && inClass) inClass = false
    else if (ch === '/' && !inClass) { i += 1; while (i < text.length && /[dgimsuvy]/.test(text[i]!)) i += 1; return i }
    i += 1
  }
  return -1
}

function findBlockEndLine(scan: BraceScanIndex, fromLine1: number, depth: number, maxSearchLines = 40): { readonly bodyBrace?: BraceToken; readonly endLine: number } {
  const maxLine = Math.min(scan.scrubbedLines.length, fromLine1 + maxSearchLines)
  let semicolonLine: number | undefined
  for (let ln = fromLine1; ln <= maxLine; ln += 1) {
    const brace = firstBrace(scan, ln, depth)
    if (brace !== undefined) return { bodyBrace: brace, endLine: brace.closeLine }
    const scrubbed = scan.scrubbedLines[ln - 1] ?? ''
    if (scrubbed.includes(';') && (scan.lineStartParenDepth[ln - 1] ?? 0) === 0) { semicolonLine = ln; break }
    const paren = firstParen(scan, ln, 0)
    if (paren !== undefined && paren.closeLine > ln) {
      for (let l = paren.closeLine; l <= paren.closeLine + 3; l += 1) {
        const after = firstBrace(scan, l, depth)
        if (after !== undefined) return { bodyBrace: after, endLine: after.closeLine }
      }
    }
    if (ln > fromLine1 && scrubbed.trim() === '' && (scan.lineStartParenDepth[ln - 1] ?? 0) === 0) return { endLine: ln - 1 }
  }
  return { endLine: semicolonLine ?? fromLine1 }
}

function walkBraceScope(
  scan: BraceScanIndex, startIdx: number, endIdx: number, braceDepth: number, requireZeroParen: boolean,
  visit: (lineIdx: number, scrubbed: string) => number | undefined,
): void {
  let lineIdx = startIdx
  while (lineIdx < endIdx) {
    if (scan.lineStartInCommentOrString[lineIdx] || (scan.lineStartBraceDepth[lineIdx] ?? 0) !== braceDepth || (requireZeroParen && (scan.lineStartParenDepth[lineIdx] ?? 0) !== 0)) {
      lineIdx += 1; continue
    }
    const scrubbed = (scan.scrubbedLines[lineIdx] ?? '').trim()
    if (!scrubbed) { lineIdx += 1; continue }
    const nextIdx = visit(lineIdx, scrubbed)
    if (nextIdx === -1) break
    lineIdx = nextIdx ?? (lineIdx + 1)
  }
}

function skipLeadingPrefix(
  scan: BraceScanIndex, startIdx: number, endExcl: number, prefix: string, skipParens: boolean, onLine?: (s: string) => void,
): { readonly idx: number; readonly startLine?: number } {
  let idx = startIdx
  if (!(scan.scrubbedLines[idx] ?? '').trim().startsWith(prefix)) return { idx }
  const startLine = idx + 1
  while (idx < endExcl) {
    const s = (scan.scrubbedLines[idx] ?? '').trim()
    if (!s.startsWith(prefix)) break
    onLine?.(s)
    const paren = skipParens ? firstParen(scan, idx + 1, 0) : undefined
    idx = paren ? paren.closeLine : idx + 1
  }
  return { idx, startLine }
}

interface BlockRule {
  readonly kind: OutlineSymbolKind; readonly pattern: RegExp; readonly maxSearch?: number
  readonly nameOf?: (m: RegExpMatchArray) => string; readonly sigOf: (header: string, name: string) => string
  readonly children?: (rawLines: readonly string[], scan: BraceScanIndex, brace: BraceToken) => OutlineSymbol[]
}

function tryBlockRules(
  rules: readonly BlockRule[], text: string, rawLines: readonly string[], scan: BraceScanIndex,
  declLine1: number, startLine: number, exported: boolean, symbols: OutlineSymbol[],
): number | undefined {
  for (const rule of rules) {
    const match = text.match(rule.pattern)
    if (!match?.[1]) continue
    const name = rule.nameOf ? rule.nameOf(match) : match[1]
    const block = findBlockEndLine(scan, declLine1, 0, rule.maxSearch)
    const header = extractHeaderBeforeBrace(rawLines, declLine1, block.bodyBrace?.openLine ?? block.endLine)
    const children = block.bodyBrace && rule.children ? rule.children(rawLines, scan, block.bodyBrace) : undefined
    symbols.push(makeSymbol(name, rule.kind, compactSignature(rule.sigOf(header, name)), startLine, block.endLine, exported, children))
    return block.endLine
  }
  return undefined
}

const TS_BLOCK_RULES: readonly BlockRule[] = [
  { kind: 'class', pattern: /^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)/, sigOf: h => h.replace(/^export\s+/, '').replace(/^(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?class\s+/, ''), children: (r, s, b) => extractTsClassMembers(r, s, b.openLine, b.closeLine, 1) },
  { kind: 'interface', pattern: /^(?:export\s+)?(?:default\s+)?(?:declare\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)/, sigOf: h => h.replace(/^export\s+/, '').replace(/^(?:default\s+)?(?:declare\s+)?interface\s+/, ''), children: (r, s, b) => extractTsInterfaceMembers(r, s, b.openLine, b.closeLine, 1) },
  { kind: 'enum', pattern: /^(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)/, sigOf: (h, name) => h.replace(/^export\s+/, '').replace(/^const\s+enum\s+/, '').replace(/^enum\s+/, '') || name },
  { kind: 'function', pattern: /^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)/, sigOf: h => h.replace(/^export\s+/, '').replace(/^default\s+/, '').replace(/^declare\s+/, '').replace(/^(async\s+)?function(\s*\*)?\s+/, '$1') },
  { kind: 'module', pattern: /^(?:export\s+)?(?:declare\s+)?(?:namespace|module)\s+([A-Za-z_$][A-Za-z0-9_$]*)/, sigOf: (_h, name) => name },
]

function extractTsJsOutline(rawLines: readonly string[], fullText: string): ExtractedOutline {
  const scan = scanBraceLanguage(fullText, rawLines.length, 'js')
  const symbols: OutlineSymbol[] = [], imports = new ImportTracker()
  walkBraceScope(scan, 0, rawLines.length, 0, true, lineIndex => {
    const { idx, startLine: decStart } = skipLeadingPrefix(scan, lineIndex, rawLines.length, '@', true)
    if (idx >= rawLines.length) return -1
    const cur = (scan.scrubbedLines[idx] ?? '').trim(), declLine1 = idx + 1, startLine = decStart ?? declLine1

    if (/^import\b/.test(cur)) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      const slice = rawLines.slice(declLine1 - 1, endLine).join(' ')
      const spec = slice.match(/\bfrom\s*['"]([^'"]+)['"]/) ?? slice.match(/^import\s*['"]([^'"]+)['"]/)
      imports.add(declLine1, endLine, spec?.[1] ? [spec[1]] : [])
      return endLine
    }
    if (/^export\s+(?:type\s+)?(?:\*|\{)/.test(cur)) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      symbols.push(makeSymbol('re-export', 'export', compactSignature(rawLines.slice(declLine1 - 1, endLine).join(' ').replace(/^export\s+/, '')), declLine1, endLine, true))
      return endLine
    }
    const exported = /^export\b/.test(cur)
    const blockNext = tryBlockRules(TS_BLOCK_RULES, cur, rawLines, scan, declLine1, startLine, exported, symbols)
    if (blockNext !== undefined) return blockNext

    const typeMatch = cur.match(/^(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<|=)/)
    if (typeMatch?.[1]) {
      const endLine = findTsTypeAliasEndLine(rawLines, scan, declLine1)
      symbols.push(makeSymbol(typeMatch[1], 'type', compactSignature((rawLines[idx] ?? '').trim().replace(/^export\s+/, '').replace(/^declare\s+/, '').replace(/^type\s+/, '')), startLine, endLine, exported))
      return endLine
    }
    const varMatch = cur.match(/^(?:export\s+)?(?:declare\s+)?(const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)/)
    if (varMatch?.[1] && varMatch[2]) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      const span = scan.scrubbedLines.slice(declLine1 - 1, Math.min(endLine, declLine1 + 4)).join(' ')
      const isFn = /=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=>/.test(span) || /=\s*(?:async\s+)?function\b/.test(span)
      const kind: OutlineSymbolKind = isFn ? 'function' : varMatch[1] === 'const' ? 'constant' : 'variable'
      symbols.push(makeSymbol(varMatch[2], kind, compactSignature(rawLines[declLine1 - 1]!.trim().replace(/^export\s+/, '').replace(/^(?:const|let|var)\s+/, '')), startLine, endLine, exported))
      return endLine
    }
    return idx + 1
  })
  return imports.toResult(symbols)
}

const TS_CONTROL_KW = new Set(['if', 'for', 'while', 'switch', 'catch'])

function extractTsClassMembers(rawLines: readonly string[], scan: BraceScanIndex, openLine1: number, closeLine1: number, depth: number): OutlineSymbol[] {
  const members: OutlineSymbol[] = []
  walkBraceScope(scan, openLine1, closeLine1 - 1, depth, true, (lineIdx, scrubbed) => {
    if (scrubbed === '}' || scrubbed === ';') return lineIdx + 1
    const { idx, startLine: decStart } = skipLeadingPrefix(scan, lineIdx, closeLine1 - 1, '@', false)
    if (idx >= closeLine1 - 1) return -1
    const cur = (scan.scrubbedLines[idx] ?? '').trim(), line1 = idx + 1, startLine = decStart ?? line1
    const isPrivate = /^(?:private\b|#)/.test(cur) || /\bprivate\s+/.test(cur)

    const methodMatch = cur.match(/^(?:(?:public|protected|private|readonly|static|abstract|override|async)\s+)*(?:(get|set)\s+)?(\*?\s*#?[A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(/)
    if (methodMatch?.[2] && !TS_CONTROL_KW.has(methodMatch[2].trim())) {
      const rawName = methodMatch[2].replace(/^\*\s*/, '').trim()
      const block = findBlockEndLine(scan, line1, depth)
      const endLine = Math.min(closeLine1 - 1, Math.max(line1, block.endLine))
      const sig = extractHeaderBeforeBrace(rawLines, line1, block.bodyBrace?.openLine ?? endLine)
      members.push(makeSymbol(`${methodMatch[1] ? `${methodMatch[1]} ` : ''}${rawName}`.trim(), 'method', compactSignature(sig), startLine, endLine, !isPrivate && !rawName.startsWith('#')))
      return endLine
    }
    const arrowMatch = cur.match(/^(?:(?:public|protected|private|readonly|static|override)\s+)*(#?[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=>/)
    if (arrowMatch?.[1]) {
      const endLine = Math.min(closeLine1 - 1, findStatementEndLine(rawLines, scan, line1, depth))
      members.push(makeSymbol(arrowMatch[1], 'method', compactSignature((rawLines[line1 - 1] ?? '').trim()), startLine, endLine, !isPrivate && !arrowMatch[1].startsWith('#')))
      return endLine
    }
    return idx + 1
  })
  return members
}

function extractTsInterfaceMembers(rawLines: readonly string[], scan: BraceScanIndex, openLine1: number, closeLine1: number, depth: number): OutlineSymbol[] {
  const members: OutlineSymbol[] = []
  walkBraceScope(scan, openLine1, closeLine1 - 1, depth, false, (lineIdx, scrubbed) => {
    if (scrubbed === '}') return lineIdx + 1
    const m = scrubbed.match(/^(?:readonly\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\??\s*(?:<[^>]*>)?\s*\(/)
    if (!m?.[1]) return lineIdx + 1
    const line1 = lineIdx + 1, endLine = Math.min(closeLine1 - 1, findStatementEndLine(rawLines, scan, line1, depth))
    members.push(makeSymbol(m[1], 'method', compactSignature((rawLines[lineIdx] ?? '').trim().replace(/[;,]$/, '')), line1, endLine, true))
    return endLine
  })
  return members
}

interface PythonLineInfo { readonly indent: number; readonly scrubbed: string; readonly inTripleStringStart: boolean; readonly parenDepthStart: number }

function scanPythonLines(rawLines: readonly string[]): readonly PythonLineInfo[] {
  const infos: PythonLineInfo[] = []
  let inTriple: '"""' | '\'\'\'' | undefined, parenDepth = 0
  for (const raw of rawLines) {
    const inTripleStart = inTriple !== undefined, parenStart = parenDepth, chars = raw.split('')
    let i = 0
    const consumeDelim = (delim: string): boolean => {
      while (i < raw.length) {
        if (raw[i] === '\\') { chars[i] = ' '; if (i + 1 < raw.length) chars[i + 1] = ' '; i += 2; continue }
        if (raw.startsWith(delim, i)) { for (let k = 0; k < delim.length; k += 1) chars[i + k] = ' '; i += delim.length; return true }
        chars[i] = ' '; i += 1
      }
      return false
    }
    while (i < raw.length) {
      if (inTriple !== undefined) { if (consumeDelim(inTriple)) inTriple = undefined; continue }
      const ch = raw[i]!
      if (ch === '#') { while (i < raw.length) { chars[i] = ' '; i += 1 }; break }
      if (raw.startsWith('"""', i) || raw.startsWith('\'\'\'', i)) {
        const delim = raw.slice(i, i + 3) as '"""' | '\'\'\''
        chars[i] = chars[i + 1] = chars[i + 2] = ' '; i += 3
        if (!consumeDelim(delim)) inTriple = delim
        continue
      }
      if (ch === '"' || ch === '\'') { chars[i] = ' '; i += 1; consumeDelim(ch); continue }
      if (ch === '(' || ch === '[' || ch === '{') parenDepth += 1
      else if ((ch === ')' || ch === ']' || ch === '}') && parenDepth > 0) parenDepth -= 1
      i += 1
    }
    let indent = 0
    for (let k = 0; k < raw.length && (raw[k] === ' ' || raw[k] === '\t'); k += 1) indent += raw[k] === ' ' ? 1 : 4
    infos.push({ indent, scrubbed: chars.join(''), inTripleStringStart: inTripleStart, parenDepthStart: parenStart })
  }
  return infos
}

function extractPythonOutline(rawLines: readonly string[], fullText: string): ExtractedOutline {
  const infos = scanPythonLines(rawLines)
  const dunderAllMatch = fullText.match(/^[ \t]*__all__\s*=\s*[[(]([\s\S]*?)[\])]/m)
  const dunderNames = new Set<string>()
  if (dunderAllMatch?.[1]) for (const m of dunderAllMatch[1].matchAll(/['"]([A-Za-z_][A-Za-z0-9_]*)['"]/g)) if (m[1]) dunderNames.add(m[1])
  const explicitAll = dunderNames.size > 0 ? dunderNames : undefined
  const isPublic = (name: string): boolean => (explicitAll !== undefined ? explicitAll.has(name) : !name.startsWith('_'))
  const imports = new ImportTracker()
  const extendParens = (startIdx: number, limit: number): number => { let e = startIdx; while (e + 1 < limit && infos[e + 1]!.parenDepthStart > 0) e += 1; return e }

  for (let idx = 0; idx < rawLines.length; idx += 1) {
    const info = infos[idx]!
    if (info.inTripleStringStart || info.parenDepthStart > 0 || info.indent !== 0) continue
    const trimmed = info.scrubbed.trim()
    const fromMatch = trimmed.match(/^from\s+([A-Za-z0-9_.]+)\s+import\b/)
    const impMatch = trimmed.match(/^import\s+([A-Za-z0-9_.,\s]+)/)
    if (!fromMatch?.[1] && !impMatch?.[1]) continue
    const endIdx = extendParens(idx, rawLines.length)
    const mods = fromMatch?.[1] ? [fromMatch[1]] : impMatch![1]!.split(',').map(p => p.trim().split(/\s+as\s+/)[0]?.trim() ?? '').filter(Boolean)
    imports.add(idx + 1, endIdx + 1, mods)
    idx = endIdx
  }

  const parseSuite = (startIdx: number, endExcl: number, expectedIndent: number | undefined, insideClass: boolean): OutlineSymbol[] => {
    const items: OutlineSymbol[] = []
    let idx = startIdx, suiteIndent = expectedIndent
    while (idx < endExcl) {
      const info = infos[idx]!
      if (info.inTripleStringStart || info.parenDepthStart > 0) { idx += 1; continue }
      const trimmed = info.scrubbed.trim()
      if (!trimmed) { idx += 1; continue }
      if (suiteIndent === undefined) suiteIndent = info.indent
      if (info.indent !== suiteIndent) { idx += 1; continue }

      let decStart1: number | undefined
      if (trimmed.startsWith('@')) {
        decStart1 = idx + 1
        while (idx < endExcl) {
          const d = infos[idx]!, dt = d.scrubbed.trim()
          if (!d.inTripleStringStart && d.parenDepthStart === 0 && dt !== '' && !dt.startsWith('@')) break
          idx += 1
        }
        if (idx >= endExcl) break
      }
      const declInfo = infos[idx]!
      if (declInfo.indent !== suiteIndent) continue
      const declTrim = declInfo.scrubbed.trim()
      const classMatch = declTrim.match(/^class\s+([A-Za-z_][A-Za-z0-9_]*)/)
      const defMatch = !classMatch ? declTrim.match(/^(async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)/) : null
      if (classMatch?.[1] || defMatch?.[2]) {
        const isClass = Boolean(classMatch?.[1]), name = (classMatch?.[1] ?? defMatch?.[2])!
        const headerEndIdx = extendParens(idx, endExcl)
        const suiteEndIdx = findPythonSuiteEndIdx(rawLines, infos, headerEndIdx + 1, endExcl, suiteIndent)
        const joined = rawLines.slice(idx, headerEndIdx + 1).map(l => l.replace(/#.*$/, '').trim()).join(' ').replace(/:\s*$/, '')
        const sig = isClass ? joined.replace(/^class\s+/, '') : joined.replace(/^(?:async\s+)?def\s+/, defMatch?.[1] ? 'async ' : '')
        const children = suiteEndIdx > headerEndIdx ? parseSuite(headerEndIdx + 1, suiteEndIdx + 1, undefined, isClass) : []
        const exported = isClass ? isPublic(name) : insideClass ? (!name.startsWith('_') || (name.startsWith('__') && name.endsWith('__'))) : isPublic(name)
        items.push(makeSymbol(name, isClass ? 'class' : insideClass ? 'method' : 'function', compactSignature(sig), decStart1 ?? (idx + 1), Math.max(headerEndIdx + 1, suiteEndIdx + 1), exported, children))
        idx = Math.max(idx + 1, suiteEndIdx + 1); continue
      }
      if (suiteIndent === 0 && !insideClass) {
        const pyType = declTrim.match(/^type\s+([A-Za-z_][A-Za-z0-9_]*)\s*[=[[]/)
        const pyConst = !pyType ? declTrim.match(/^([A-Z][A-Z0-9_]*)\s*(?::[^=]+)?=/) : null
        const matchedName = pyType?.[1] ?? pyConst?.[1]
        if (matchedName) {
          const stmtEnd = extendParens(idx, endExcl), rawLine = rawLines[idx]!.trim()
          items.push(makeSymbol(matchedName, pyType ? 'type' : 'constant', compactSignature(pyType ? rawLine.replace(/^type\s+/, '') : rawLine), idx + 1, stmtEnd + 1, isPublic(matchedName)))
          idx = stmtEnd + 1; continue
        }
      }
      idx += 1
    }
    return items
  }
  return imports.toResult(parseSuite(0, rawLines.length, 0, false))
}

function findPythonSuiteEndIdx(rawLines: readonly string[], infos: readonly PythonLineInfo[], bodyStartIdx: number, limit: number, declIndent: number): number {
  let last = bodyStartIdx - 1
  for (let idx = bodyStartIdx; idx < limit; idx += 1) {
    const info = infos[idx]!
    if (info.inTripleStringStart || info.parenDepthStart > 0) { last = idx; continue }
    const rawTrimmed = rawLines[idx]!.trim()
    if (rawTrimmed === '' || rawTrimmed.startsWith('#')) continue
    if (info.indent <= declIndent) break
    last = idx
  }
  return last
}

function extractGoOutline(rawLines: readonly string[], fullText: string): ExtractedOutline {
  const scan = scanBraceLanguage(fullText, rawLines.length, 'go')
  const topSymbols: OutlineSymbol[] = [], structMethods = new Map<string, OutlineSymbol[]>(), structIndices = new Map<string, number>()
  const imports = new ImportTracker()
  const isExported = (name: string): boolean => /^[A-Z]/.test(name)

  walkBraceScope(scan, 0, rawLines.length, 0, true, (lineIndex, scrubbed) => {
    const rawLine = (rawLines[lineIndex] ?? '').trim(), line1 = lineIndex + 1
    if (scrubbed.startsWith('package ')) return lineIndex + 1

    if (/^import\b/.test(scrubbed)) {
      const endLine = firstParen(scan, line1, 0)?.closeLine ?? line1, mods: string[] = []
      for (let ln = line1; ln <= endLine; ln += 1) { const m = rawLines[ln - 1]!.match(/"([^"]+)"/); if (m?.[1]) mods.push(m[1]) }
      imports.add(line1, endLine, mods, mods.length); return endLine
    }
    if (/^type\b/.test(scrubbed)) {
      const parenGroup = firstParen(scan, line1, 0)
      if (parenGroup && /^type\s*\(/.test(scrubbed)) {
        for (let inner = line1; inner < parenGroup.closeLine - 1; inner += 1) {
          const m = (scan.scrubbedLines[inner] ?? '').trim().match(/^([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)?/)
          if (!m?.[1]) continue
          const kind: OutlineSymbolKind = m[2] === 'struct' ? 'struct' : m[2] === 'interface' ? 'interface' : 'type'
          const endInner = firstBrace(scan, inner + 1, 0)?.closeLine ?? (inner + 1)
          if (kind === 'struct') structIndices.set(m[1], topSymbols.length)
          topSymbols.push(makeSymbol(m[1], kind, compactSignature((rawLines[inner] ?? '').trim().replace(/\{.*$/, '')), inner + 1, endInner, isExported(m[1])))
          inner = endInner - 1
        }
        return parenGroup.closeLine
      }
      const m = scrubbed.match(/^type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*(=?\s*struct\b|=?\s*interface\b)?/)
      if (m?.[1]) {
        const rhs = (m[2] ?? '').replace(/^=\s*/, ''), kind: OutlineSymbolKind = rhs === 'struct' ? 'struct' : rhs === 'interface' ? 'interface' : 'type'
        const block = findBlockEndLine(scan, line1, 0, 5)
        const sig = extractHeaderBeforeBrace(rawLines, line1, block.bodyBrace?.openLine ?? block.endLine).replace(/^type\s+/, '').replace(/\s*=?\s*(?:struct|interface)$/, '')
        const children = kind === 'interface' && block.bodyBrace ? extractGoInterfaceMethods(rawLines, scan, block.bodyBrace.openLine, block.bodyBrace.closeLine) : undefined
        if (kind === 'struct') structIndices.set(m[1], topSymbols.length)
        topSymbols.push(makeSymbol(m[1], kind, compactSignature(sig), line1, block.endLine, isExported(m[1]), children))
        return block.endLine
      }
    }
    const recvMatch = /^func\s*\(/.test(scrubbed) ? rawLine.match(/^func\s*\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\*?\s*([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\s*\)\s*([A-Za-z_][A-Za-z0-9_]*)/) : null
    if (recvMatch?.[1] && recvMatch[2]) {
      const block = findBlockEndLine(scan, line1, 0)
      const sig = extractHeaderBeforeBrace(rawLines, line1, block.bodyBrace?.openLine ?? block.endLine).replace(/^func\s*/, '')
      const sym = makeSymbol(`${recvMatch[1]}.${recvMatch[2]}`, 'method', compactSignature(sig), line1, block.endLine, isExported(recvMatch[2]))
      if (structIndices.has(recvMatch[1])) { const list = structMethods.get(recvMatch[1]) ?? []; list.push(sym); structMethods.set(recvMatch[1], list) } else topSymbols.push(sym)
      return block.endLine
    }
    const fnMatch = scrubbed.match(/^func\s+([A-Za-z_][A-Za-z0-9_]*)/)
    if (fnMatch?.[1]) {
      const block = findBlockEndLine(scan, line1, 0)
      const sig = extractHeaderBeforeBrace(rawLines, line1, block.bodyBrace?.openLine ?? block.endLine).replace(/^func\s+/, '')
      topSymbols.push(makeSymbol(fnMatch[1], 'function', compactSignature(sig), line1, block.endLine, isExported(fnMatch[1])))
      return block.endLine
    }
    const cvMatch = scrubbed.match(/^(const|var)\b/)
    if (cvMatch?.[1]) {
      const kind: OutlineSymbolKind = cvMatch[1] === 'const' ? 'constant' : 'variable', paren = firstParen(scan, line1, 0)
      if (paren && /^(?:const|var)\s*\(/.test(scrubbed)) {
        for (let inner = line1; inner < paren.closeLine - 1; inner += 1) {
          const nm = (scan.scrubbedLines[inner] ?? '').trim().match(/^([A-Za-z_][A-Za-z0-9_]*)\b/)
          if (nm?.[1] && nm[1] !== 'iota') topSymbols.push(makeSymbol(nm[1], kind, compactSignature((rawLines[inner] ?? '').trim()), inner + 1, inner + 1, isExported(nm[1])))
        }
        return paren.closeLine
      }
      const single = scrubbed.match(/^(?:const|var)\s+([A-Za-z_][A-Za-z0-9_]*)/)
      if (single?.[1]) {
        const endLine = firstBrace(scan, line1, 0)?.closeLine ?? line1
        topSymbols.push(makeSymbol(single[1], kind, compactSignature(rawLine.replace(/^(?:const|var)\s+/, '')), line1, endLine, isExported(single[1])))
        return endLine
      }
    }
    return lineIndex + 1
  })

  for (const [structName, methods] of structMethods) {
    const idx = structIndices.get(structName)
    if (idx !== undefined && topSymbols[idx] !== undefined) topSymbols[idx] = { ...topSymbols[idx]!, children: [...(topSymbols[idx]!.children ?? []), ...methods] }
    else topSymbols.push(...methods)
  }
  return imports.toResult(topSymbols)
}

function extractGoInterfaceMethods(rawLines: readonly string[], scan: BraceScanIndex, openLine1: number, closeLine1: number): OutlineSymbol[] {
  const methods: OutlineSymbol[] = []
  for (let idx = openLine1; idx < closeLine1 - 1; idx += 1) {
    const scrubbed = (scan.scrubbedLines[idx] ?? '').trim()
    if (!scrubbed || scrubbed === '}') continue
    const m = scrubbed.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*\(/)
    if (m?.[1]) methods.push(makeSymbol(m[1], 'method', compactSignature((rawLines[idx] ?? '').trim()), idx + 1, idx + 1, /^[A-Z]/.test(m[1])))
  }
  return methods
}

const RS_VIS_RE = /^pub(?:\s*\([^)]*\))?\s+/
const RS_FN_RE = /^(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern(?:\s+"[^"]*")?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)/

const RUST_BLOCK_RULES: readonly BlockRule[] = [
  { kind: 'struct', pattern: /^struct\s+([A-Za-z_][A-Za-z0-9_]*)/, maxSearch: 12, sigOf: h => h.replace(RS_VIS_RE, '').replace(/^struct\s+/, '') },
  { kind: 'enum', pattern: /^enum\s+([A-Za-z_][A-Za-z0-9_]*)/, maxSearch: 12, sigOf: h => h.replace(RS_VIS_RE, '').replace(/^enum\s+/, '') },
  { kind: 'trait', pattern: /^(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)/, maxSearch: 16, sigOf: h => h.replace(RS_VIS_RE, '').replace(/^(?:unsafe\s+)?trait\s+/, ''), children: (r, s, b) => extractRustImplOrTraitMembers(r, s, b.openLine, b.closeLine, 1, true) },
  { kind: 'function', pattern: RS_FN_RE, maxSearch: 20, sigOf: h => h.replace(RS_VIS_RE, '').replace(/\bfn\s+/, '') },
  { kind: 'module', pattern: /^mod\s+([A-Za-z_][A-Za-z0-9_]*)/, maxSearch: 5, sigOf: (_h, name) => name },
  { kind: 'function', pattern: /^macro_rules!\s*([A-Za-z_][A-Za-z0-9_]*)/, maxSearch: 5, nameOf: m => `${m[1]}!`, sigOf: (_h, name) => `macro_rules! ${name.slice(0, -1)}` },
]

function extractRustOutline(rawLines: readonly string[], fullText: string): ExtractedOutline {
  const scan = scanBraceLanguage(fullText, rawLines.length, 'rust')
  const symbols: OutlineSymbol[] = [], imports = new ImportTracker()
  walkBraceScope(scan, 0, rawLines.length, 0, true, lineIndex => {
    let macroExported = false
    const { idx, startLine: attrStart } = skipLeadingPrefix(scan, lineIndex, rawLines.length, '#[', false, s => { if (s.includes('macro_export')) macroExported = true })
    if (idx >= rawLines.length) return -1
    const cur = (scan.scrubbedLines[idx] ?? '').trim(), declLine1 = idx + 1, startLine = attrStart ?? declLine1

    const useMatch = cur.match(/^(pub(?:\([^)]*\))?\s+)?use\s+(.+)$/)
    if (useMatch) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      const spec = rawLines.slice(declLine1 - 1, endLine).join(' ').replace(/^(?:pub(?:\([^)]*\))?\s+)?use\s+/, '').replace(/;\s*$/, '').trim()
      if (useMatch[1]) symbols.push(makeSymbol('pub use', 'export', compactSignature(spec), declLine1, endLine, true))
      else imports.add(declLine1, endLine, [spec.split('::{')[0]?.trim() ?? spec])
      return endLine
    }
    const exported = /^pub\b/.test(cur) || macroExported, stripped = cur.replace(RS_VIS_RE, '')

    if (/^(?:unsafe\s+)?impl\b/.test(stripped)) {
      const block = findBlockEndLine(scan, declLine1, 0, 16)
      const header = extractHeaderBeforeBrace(rawLines, declLine1, block.bodyBrace?.openLine ?? block.endLine).replace(/^(?:unsafe\s+)?impl\s*/, '')
      const isTraitImpl = /\bfor\b/.test(header)
      const children = block.bodyBrace ? extractRustImplOrTraitMembers(rawLines, scan, block.bodyBrace.openLine, block.bodyBrace.closeLine, 1, isTraitImpl) : []
      const sig = compactSignature(header)
      symbols.push(makeSymbol(sig, 'impl', sig, startLine, block.endLine, isTraitImpl || children.some(c => c.exported), children))
      return block.endLine
    }
    const blockNext = tryBlockRules(RUST_BLOCK_RULES, stripped, rawLines, scan, declLine1, startLine, exported, symbols)
    if (blockNext !== undefined) return blockNext

    const typeMatch = stripped.match(/^type\s+([A-Za-z_][A-Za-z0-9_]*)/)
    if (typeMatch?.[1]) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      symbols.push(makeSymbol(typeMatch[1], 'type', compactSignature(rawLines.slice(declLine1 - 1, endLine).join(' ').replace(RS_VIS_RE, '').replace(/^type\s+/, '').replace(/;\s*$/, '')), startLine, endLine, exported))
      return endLine
    }
    const constMatch = stripped.match(/^(const|static)\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)/)
    if (constMatch?.[2]) {
      const endLine = findStatementEndLine(rawLines, scan, declLine1, 0)
      symbols.push(makeSymbol(constMatch[2], 'constant', compactSignature(rawLines[declLine1 - 1]!.trim().replace(RS_VIS_RE, '').replace(/^(?:const|static)\s+/, '').replace(/;\s*$/, '')), startLine, endLine, exported))
      return endLine
    }
    return idx + 1
  })
  return imports.toResult(symbols)
}

function extractRustImplOrTraitMembers(
  rawLines: readonly string[], scan: BraceScanIndex, openLine1: number, closeLine1: number, depth: number, defaultExported: boolean,
): OutlineSymbol[] {
  const members: OutlineSymbol[] = []
  walkBraceScope(scan, openLine1, closeLine1 - 1, depth, true, (lineIdx, scrubbed) => {
    if (scrubbed === '}') return lineIdx + 1
    const { idx, startLine: attrStart } = skipLeadingPrefix(scan, lineIdx, closeLine1 - 1, '#[', false)
    if (idx >= closeLine1 - 1) return -1
    const cur = (scan.scrubbedLines[idx] ?? '').trim(), line1 = idx + 1
    const fnMatch = cur.replace(RS_VIS_RE, '').match(RS_FN_RE)
    if (!fnMatch?.[1]) return idx + 1
    const block = findBlockEndLine(scan, line1, depth, 16), endLine = Math.min(closeLine1 - 1, Math.max(line1, block.endLine))
    const sig = extractHeaderBeforeBrace(rawLines, line1, block.bodyBrace?.openLine ?? endLine).replace(RS_VIS_RE, '').replace(/\bfn\s+/, '')
    members.push(makeSymbol(fnMatch[1], 'method', compactSignature(sig), attrStart ?? line1, endLine, defaultExported || /^pub\b/.test(cur)))
    return endLine
  })
  return members
}

function findStatementEndLine(rawLines: readonly string[], scan: BraceScanIndex, fromLine1: number, baseBraceDepth: number): number {
  let endLine = fromLine1
  const limit = Math.min(rawLines.length, fromLine1 + 500)
  for (let ln = fromLine1; ln <= limit; ln += 1) {
    if (ln > fromLine1 && (scan.scrubbedLines[ln - 1] ?? '').trim() === '') return ln - 1
    endLine = ln
    const brace = firstBrace(scan, ln, baseBraceDepth)
    if (brace !== undefined && brace.closeLine > endLine) { endLine = brace.closeLine; ln = endLine }
    const paren = firstParen(scan, ln, 0)
    if (paren !== undefined && paren.closeLine > endLine) { endLine = paren.closeLine; ln = endLine }
    const scrubbedAtEnd = (scan.scrubbedLines[endLine - 1] ?? '').trim()
    if (scrubbedAtEnd.endsWith(';') || !/[=,|+&(]$|=>$/.test(scrubbedAtEnd)) return endLine
  }
  return endLine
}

function findTsTypeAliasEndLine(rawLines: readonly string[], scan: BraceScanIndex, fromLine1: number): number {
  let endLine = findStatementEndLine(rawLines, scan, fromLine1, 0)
  while (endLine < rawLines.length) {
    if ((scan.scrubbedLines[endLine - 1] ?? '').trim().endsWith(';')) break
    const nextScrub = (scan.scrubbedLines[endLine] ?? '').trim()
    if (!nextScrub.startsWith('|') && !nextScrub.startsWith('&') && !nextScrub.startsWith('?')) break
    endLine = firstBrace(scan, endLine + 1, 0)?.closeLine ?? (endLine + 1)
  }
  return endLine
}

function extractHeaderBeforeBrace(rawLines: readonly string[], startLine1: number, braceLine1: number): string {
  const joined = rawLines.slice(startLine1 - 1, Math.max(startLine1, braceLine1)).map(l => l.replace(/\/\/.*$/, '').trim()).join(' ')
  const braceIdx = joined.indexOf('{')
  return (braceIdx >= 0 ? joined.slice(0, braceIdx) : joined).replace(/;\s*$/, '').trim()
}

function compactSignature(raw: string): string {
  const collapsed = raw.replace(/\s+/g, ' ').trim()
  return collapsed.length <= MAX_SIGNATURE_CHARS ? collapsed : `${collapsed.slice(0, MAX_SIGNATURE_CHARS - 1)}…`
}

interface OutlineTargetFile { readonly absolutePath: string; readonly displayPath: string }

async function tryResolveInside(paths: WorkspacePathResolver, target: string): Promise<string | undefined> {
  try { return await paths.resolve(target) } catch (e) { if (e instanceof WorkspacePathError) return undefined; throw e }
}

async function collectOutlineTargets(
  filePath: string, maxFiles: number, paths: WorkspacePathResolver,
): Promise<{ readonly files: readonly OutlineTargetFile[]; readonly truncated: boolean }> {
  if (/[*?[{]/.test(filePath)) {
    if (filePath.includes('\0') || filePath.startsWith('/') || filePath.startsWith('\\') || filePath.split(/[\\/]/).includes('..')) {
      throw new ValidationError('file_path', 'glob pattern must be workspace-relative and must not contain parent traversal', filePath)
    }
    const root = await paths.resolve('.'), matcher = await GitignoreMatcher.create(root, paths), matches: OutlineTargetFile[] = []
    for await (const rel of new Bun.Glob(filePath).scan({ cwd: root, dot: false, followSymlinks: false, onlyFiles: true })) {
      const parts = rel.replaceAll('\\', '/').split('/')
      if (parts.includes('.git') || parts.includes('node_modules') || !(extname(rel.toLowerCase()) in EXT_TO_LANG)) continue
      const resolved = await tryResolveInside(paths, join(root, rel))
      if (!resolved || (matcher && await matcher.isIgnored(resolved, false))) continue
      matches.push({ absolutePath: resolved, displayPath: (await paths.relative(resolved)).replaceAll('\\', '/') })
    }
    matches.sort((a, b) => a.displayPath.localeCompare(b.displayPath))
    return { files: matches.slice(0, maxFiles), truncated: matches.length > maxFiles }
  }

  const resolved = await paths.resolveReadable(filePath)
  let info
  try { info = await stat(resolved) } catch (error) {
    if (isMissingFileError(error)) throw new ValidationError('file_path', 'must refer to an existing file, directory, or glob pattern', filePath)
    throw error
  }
  if (info.isFile()) {
    let displayPath = filePath.replaceAll('\\', '/')
    try { displayPath = (await paths.relative(resolved)).replaceAll('\\', '/') } catch { /* external read-only root */ }
    return { files: [{ absolutePath: resolved, displayPath }], truncated: false }
  }
  if (!info.isDirectory()) throw new ValidationError('file_path', 'must refer to a regular file or directory', filePath)

  const matcher = await GitignoreMatcher.create(resolved, paths), collected: OutlineTargetFile[] = []
  let truncated = false
  const walk = async (dir: string): Promise<void> => {
    for (const entry of (await readdir(dir, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.name.startsWith('.') || entry.name === 'node_modules' || entry.isSymbolicLink()) continue
      const candidate = join(dir, entry.name), isDir = entry.isDirectory()
      if (matcher && await matcher.isIgnored(candidate, isDir)) continue
      const checked = await tryResolveInside(paths, candidate)
      if (!checked) continue
      if (isDir) { await walk(checked); if (truncated) return }
      else if (entry.isFile() && extname(entry.name.toLowerCase()) in EXT_TO_LANG) {
        if (collected.length >= maxFiles) { truncated = true; return }
        collected.push({ absolutePath: checked, displayPath: (await paths.relative(checked)).replaceAll('\\', '/') })
      }
    }
  }
  await walk(resolved)
  return { files: collected, truncated }
}
