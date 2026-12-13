// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { basename, extname } from 'node:path'
import * as ts from 'typescript'

import { errorMessage, parseFileArguments, readUtf8Text, writeTextFile, type WriteOptions } from './io.js'
import { applySourceEdits, type SourceEdit } from './pythonSource.js'

const SOURCE_EXTENSIONS = new Set(['.cts', '.mts', '.ts', '.tsx'])
const VOID_RETURN_TYPES = new Set(['never', 'Promise<void>', 'PromiseLike<void>', 'void'])
const NAME_PATTERNS: readonly [string, string][] = [
  ['get', 'Retrieve the '], ['set', 'Set the '], ['is', 'Check whether '], ['has', 'Check whether '],
  ['can', 'Determine whether '], ['should', 'Determine whether '], ['find', 'Find '], ['search', 'Search for '],
  ['create', 'Create '], ['build', 'Build '], ['make', 'Make '], ['generate', 'Generate '], ['compute', 'Compute '],
  ['calculate', 'Calculate '], ['process', 'Process '], ['handle', 'Handle '], ['parse', 'Parse '], ['format', 'Format '],
  ['convert', 'Convert '], ['validate', 'Validate '], ['check', 'Check '], ['load', 'Load '], ['save', 'Save '],
  ['delete', 'Delete '], ['remove', 'Remove '], ['add', 'Add '], ['update', 'Update '], ['clear', 'Clear '], ['reset', 'Reset '],
]

export interface JSDocGenerationOptions { includeModuleDocumentation?: boolean }
export interface JSDocGenerationResult { changed: boolean; declarationsDocumented: number; moduleDocumented: boolean; text: string; valid: boolean }
export interface JSDocGenerationFileResult extends JSDocGenerationResult { path: string }
export interface JSDocFileGenerationOptions extends JSDocGenerationOptions, WriteOptions {}
export interface SourceDocumentationFilePort { readText(path: string): Promise<string>; writeText(path: string, text: string, options: WriteOptions): Promise<void> }

const nativeFilePort: SourceDocumentationFilePort = { readText: readUtf8Text, writeText: writeTextFile }
const cap = (s: string): string => (s ? `${s[0]!.toUpperCase()}${s.slice(1)}` : s)
const asyncDesc = (d: string, o: { asynchronous?: boolean }): string => (o.asynchronous === true && d ? `Asynchronously ${d[0]!.toLowerCase()}${d.slice(1)}` : d)
const invalidRes = (text: string): JSDocGenerationResult => ({ changed: false, declarationsDocumented: 0, moduleDocumented: false, text, valid: false })
const isJSDoc = (s: string, r: ts.CommentRange): boolean => s.slice(r.pos, r.end).startsWith('/**')
const lineStartAt = (s: string, pos: number): number => { const i = s.lastIndexOf('\n', Math.max(0, pos - 1)) + 1; return i === 0 && s.startsWith('\uFEFF') ? 1 : i }
const indentAt = (s: string, pos: number): string => s.slice(lineStartAt(s, pos), pos).match(/^[\t ]*/u)?.[0] ?? ''
const propName = (n: ts.PropertyName | undefined): string | undefined =>
  n && (ts.isIdentifier(n) || ts.isStringLiteral(n) || ts.isNumericLiteral(n)) ? n.text : undefined

export const humanizeName = (name: string): string =>
  name.replace(/([a-z\d])([A-Z])/gu, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/gu, '$1 $2').replace(/[-_$]+/gu, ' ').trim().replace(/\s+/gu, ' ').toLowerCase()

export function describeFromName(name: string, options: { asynchronous?: boolean; property?: 'get' | 'set' } = {}): string {
  const h = humanizeName(name)
  if (options.property === 'get') return `Return the ${h}.`
  if (options.property === 'set') return `Set the ${h}.`
  for (const [prefix, verb] of NAME_PATTERNS) {
    const rem = name.startsWith(`${prefix}_`) ? name.slice(prefix.length + 1)
      : name.startsWith(prefix) && name.length > prefix.length && /[A-Z]/u.test(name[prefix.length]!) ? name.slice(prefix.length) : undefined
    if (rem !== undefined) return asyncDesc(`${verb}${humanizeName(rem)}.`, options)
  }
  if (name === 'constructor' || name === 'init' || name === '__init__') return asyncDesc('Initialize the instance.', options)
  if (name.startsWith('__') && name.endsWith('__')) return asyncDesc(`Special method for ${humanizeName(name.slice(2, -2))}.`, options)
  if (name.startsWith('_')) return asyncDesc(`Internal helper to ${h}.`, options)
  return asyncDesc(`${cap(h)}.`, options)
}

export function generateJSDoc(source: string, fileName = 'module.ts', options: JSDocGenerationOptions = {}): JSDocGenerationResult {
  if (!isSyntacticallyValid(source, fileName)) return invalidRes(source)
  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true, extname(fileName).toLowerCase() === '.tsx' ? ts.ScriptKind.TSX : ts.ScriptKind.TS)
  const eol = source.includes('\r\n') ? '\r\n' : '\n', insertions = new Map<number, string[]>()
  const add = (pos: number, text: string) => { const list = insertions.get(pos); if (list) list.push(text); else insertions.set(pos, [text]) }
  let declarationsDocumented = 0, moduleDocumented = false

  const firstStmt = sf.statements[0]
  if (options.includeModuleDocumentation !== false && firstStmt && !(ts.getLeadingCommentRanges(source, firstStmt.getFullStart()) ?? []).some(r => isJSDoc(source, r) && /@module\b/u.test(source.slice(r.pos, r.end)))) {
    const firstJSDoc = (ts.getLeadingCommentRanges(source, firstStmt.getFullStart()) ?? []).find(r => isJSDoc(source, r))
    const pos = firstJSDoc?.pos ?? firstStmt.getStart(sf)
    add(pos, formatJSDoc(moduleDocLines(sf, fileName), indentAt(source, pos), eol))
    moduleDocumented = true
  }

  const visit = (node: ts.Node): void => {
    const lines = docLinesForNode(node, sf)
    if (lines && !(ts.getLeadingCommentRanges(source, node.getFullStart()) ?? []).some(r => isJSDoc(source, r))) {
      const start = node.getStart(sf)
      add(lineStartAt(source, start), formatJSDoc(lines, indentAt(source, start), eol))
      declarationsDocumented += 1
    }
    ts.forEachChild(node, visit)
  }
  sf.forEachChild(visit)
  if (!insertions.size) return { changed: false, declarationsDocumented: 0, moduleDocumented: false, text: source, valid: true }
  const edits: SourceEdit[] = [...insertions.entries()].map(([start, texts]) => ({ end: start, replacement: texts.join(''), start }))
  const text = applySourceEdits(source, edits)
  return isSyntacticallyValid(text, fileName) ? { changed: text !== source, declarationsDocumented, moduleDocumented, text, valid: true } : invalidRes(source)
}

export async function generateJSDocForFiles(paths: readonly string[], options: JSDocFileGenerationOptions = {}, filePort: SourceDocumentationFilePort = nativeFilePort): Promise<JSDocGenerationFileResult[]> {
  const results: JSDocGenerationFileResult[] = []
  for (const path of paths) {
    if (!SOURCE_EXTENSIONS.has(extname(path).toLowerCase())) throw new Error(`Expected a TypeScript source file (.ts, .tsx, .mts, or .cts): ${path}`)
    const result = generateJSDoc(await filePort.readText(path), path, options)
    if (result.changed && options.dryRun !== true) await filePort.writeText(path, result.text, options)
    results.push({ ...result, path })
  }
  return results
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const parsed = parseFileArguments(args, 'Usage: bun generateJSDoc.ts [--dry-run] [--no-atomic] <file1.ts> [file2.ts ...]')
    if (!parsed) return 0
    if (!parsed.paths.length) throw new Error('At least one TypeScript source path is required.')
    let total = 0
    for (const r of await generateJSDocForFiles(parsed.paths, parsed)) {
      if (!r.valid) console.log(`  SKIP (syntax error): ${r.path}`)
      else if (r.changed) { total += 1; console.log(`  ${parsed.dryRun ? 'WOULD PROCESS' : 'PROCESSED'}: ${r.path}`) }
    }
    console.log(`\nTotal files ${parsed.dryRun ? 'that would be modified' : 'modified'}: ${total}`)
    return 0
  } catch (e) { console.error(`generate-jsdoc: ${errorMessage(e)}`); return 1 }
}
if (import.meta.main) process.exitCode = await main()

function docLinesForNode(node: ts.Node, sf: ts.SourceFile): readonly string[] | undefined {
  if (ts.isFunctionDeclaration(node)) return node.name ? fnDocLines(node, node.name.text, sf) : undefined
  if (ts.isMethodDeclaration(node) || ts.isMethodSignature(node)) { const n = propName(node.name); return n ? fnDocLines(node, n, sf) : undefined }
  if (ts.isGetAccessorDeclaration(node)) { const n = propName(node.name); return n ? fnDocLines(node, n, sf, { property: 'get' }) : undefined }
  if (ts.isSetAccessorDeclaration(node)) { const n = propName(node.name); return n ? fnDocLines(node, n, sf, { property: 'set' }) : undefined }
  if (ts.isConstructorDeclaration(node)) return fnDocLines(node, 'constructor', sf, { includeReturns: false })
  if (ts.isClassDeclaration(node) || ts.isInterfaceDeclaration(node)) {
    if (!node.name) return undefined
    const lines = [`${cap(humanizeName(node.name.text))}.`], heritage: string[] = []
    for (const cl of node.heritageClauses ?? []) {
      const tag = cl.token === ts.SyntaxKind.ExtendsKeyword ? '@extends' : '@implements'
      for (const t of cl.types) heritage.push(`${tag} ${t.getText(sf)}`)
    }
    if (heritage.length) lines.push('', ...heritage)
    return lines
  }
  if (ts.isTypeAliasDeclaration(node) || ts.isEnumDeclaration(node)) return [`${cap(humanizeName(node.name.text))}.`]
  if (ts.isPropertyDeclaration(node) || ts.isPropertySignature(node)) { const n = propName(node.name); return n ? [`The ${humanizeName(n)}.`] : undefined }
  if (ts.isVariableStatement(node) && node.declarationList.declarations.length === 1) {
    const d = node.declarationList.declarations[0]!
    if (ts.isIdentifier(d.name) && d.initializer && (ts.isArrowFunction(d.initializer) || ts.isFunctionExpression(d.initializer))) return fnDocLines(d.initializer, d.name.text, sf)
  }
  return undefined
}

function fnDocLines(decl: ts.SignatureDeclaration, name: string, sf: ts.SourceFile, opts: { includeReturns?: boolean; property?: 'get' | 'set' } = {}): string[] {
  const asynchronous = ts.canHaveModifiers(decl) && (ts.getModifiers(decl)?.some(m => m.kind === ts.SyntaxKind.AsyncKeyword) ?? false)
  const lines = [describeFromName(name, opts.property === undefined ? { asynchronous } : { asynchronous, property: opts.property })]
  const params = decl.parameters.flatMap(p => {
    if (!ts.isIdentifier(p.name) || p.name.text === 'this') return []
    if (p.dotDotDotToken) return [`@param ${p.name.text} - Additional positional arguments.`]
    const kind = p.questionToken || p.initializer ? 'Optional input' : 'Input'
    return [`@param ${p.name.text} - ${kind}: ${humanizeName(p.name.text)}.${p.initializer ? ` Defaults to ${p.initializer.getText()}.` : ''}`]
  })
  const includeReturns = opts.includeReturns !== false && opts.property !== 'set' && returnsValue(decl, sf)
  if (params.length || includeReturns) lines.push('')
  lines.push(...params)
  if (includeReturns) lines.push(asynchronous ? '@returns Resolves with the result of the operation.' : '@returns Result of the operation.')
  return lines
}

function returnsValue(decl: ts.SignatureDeclaration, sf: ts.SourceFile): boolean {
  const ann = decl.type?.getText(sf).replace(/\s+/gu, '')
  if (ann !== undefined) return !VOID_RETURN_TYPES.has(ann)
  const body = (decl as ts.FunctionLikeDeclarationBase).body
  if (!body) return false
  if (!ts.isBlock(body)) return true
  let found = false
  const walk = (n: ts.Node): void => {
    if (found || (n !== body && ts.isFunctionLike(n))) return
    if (ts.isReturnStatement(n) && n.expression) { found = true; return }
    ts.forEachChild(n, walk)
  }
  ts.forEachChild(body, walk)
  return found
}

function moduleDocLines(sf: ts.SourceFile, fileName: string): string[] {
  const modName = basename(fileName).replace(/\.(?:cts|mts|ts|tsx)$/iu, ''), exports: string[] = []
  for (const s of sf.statements) {
    if (!ts.canHaveModifiers(s) || !ts.getModifiers(s)?.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) continue
    if (ts.isVariableStatement(s)) { for (const d of s.declarationList.declarations) if (ts.isIdentifier(d.name)) exports.push(d.name.text) }
    else if ((ts.isClassDeclaration(s) || ts.isEnumDeclaration(s) || ts.isFunctionDeclaration(s) || ts.isInterfaceDeclaration(s) || ts.isTypeAliasDeclaration(s)) && s.name) exports.push(s.name.text)
  }
  const lines = [`${cap(humanizeName(modName))} module for Xerxes.`, '', `@module ${modName}`]
  if (exports.length) lines.push(`@remarks Exports: ${(exports.length <= 10 ? exports : [...exports.slice(0, 10), `... and ${exports.length - 10} more`]).join(', ')}.`)
  return lines
}

function isSyntacticallyValid(source: string, fileName: string): boolean {
  const out = ts.transpileModule(source, { compilerOptions: { jsx: ts.JsxEmit.Preserve, module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ESNext }, fileName, reportDiagnostics: true })
  return !(out.diagnostics ?? []).some(d => d.category === ts.DiagnosticCategory.Error)
}

const formatJSDoc = (lines: readonly string[], indent: string, eol: string): string =>
  [`${indent}/**`, ...lines.map(l => (l === '' ? `${indent} *` : `${indent} * ${l}`)), `${indent} */`, ''].join(eol)
