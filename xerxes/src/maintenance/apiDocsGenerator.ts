// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readdir, rm, rmdir, stat, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

import { atomicWriteText, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { readUtf8Text } from './io.js'

export const API_DOCS_MANIFEST_FILE = '.xerxes-typescript-api-docs.json'
export const API_DOCS_MANIFEST_VERSION = 1
export const API_DOCS_GENERATOR_NAME = 'xerxes-typescript-api-docs'
export const DEFAULT_TYPESCRIPT_PACKAGE_NAME = '@xerxes/runtime'

const PACKAGE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const DEFAULT_SOURCE_DIR = join(PACKAGE_ROOT, 'src')
const DEFAULT_OUTPUT_DIR = resolve(PACKAGE_ROOT, '../docs/typescript-api')
const SKIPPED_DIRS = new Set(['.git', '.cache', '.turbo', 'coverage', 'dist', 'node_modules'])
const SOURCE_SUFFIXES = ['.d.mts', '.d.cts', '.d.ts', '.tsx', '.mts', '.cts', '.ts'] as const

export type ApiDocsChangeKind = 'created' | 'deleted' | 'unchanged' | 'updated'
export type TypeScriptExportKind = 'class' | 'const' | 'default' | 'enum' | 'function' | 'interface' | 'namespace' | 're-export' | 'type' | 'variable'
export interface TypeScriptModule { readonly absolutePath: string; readonly documentationPath: string; readonly moduleName: string; readonly packagePath: string; readonly relativePath: string; readonly sourceRelativePath: string }
export interface TypeScriptApiSymbol { readonly declaration: string; readonly documentation?: string; readonly kind: TypeScriptExportKind; readonly name: string }
export interface DocumentedTypeScriptModule extends TypeScriptModule { readonly exports: readonly TypeScriptApiSymbol[] }
export interface TypeScriptApiDocsOptions { readonly atomic?: boolean; readonly clean?: boolean; readonly dryRun?: boolean; readonly outputDirectory: string; readonly packageName?: string; readonly sourceDirectory: string }
export interface ApiDocsChange { readonly action: ApiDocsChangeKind; readonly path: string }
export interface TypeScriptApiDocsResult { readonly changed: boolean; readonly changes: readonly ApiDocsChange[]; readonly dryRun: boolean; readonly modules: readonly DocumentedTypeScriptModule[]; readonly outputDirectory: string }
export interface TypeScriptFormatterPort { format(paths: readonly string[], options: { readonly fix: boolean }): Promise<void> }
export interface TypeScriptFormattingResult { readonly paths: readonly string[] }

interface NormalizedOptions { readonly atomic: boolean; readonly clean: boolean; readonly dryRun: boolean; readonly outputDirectory: string; readonly packageName: string; readonly sourceDirectory: string }
interface ApiDocsManifest { readonly files: readonly string[]; readonly generator: typeof API_DOCS_GENERATOR_NAME; readonly packageName: string; readonly version: typeof API_DOCS_MANIFEST_VERSION }
interface PackagePage { readonly childPackages: readonly string[]; readonly modulePaths: readonly string[]; readonly packagePath: string }

export class ApiDocsGenerationError extends Error {
  constructor(message: string) { super(message); this.name = 'ApiDocsGenerationError' }
}

const compareText = (a: string, b: string): number => (a === b ? 0 : a < b ? -1 : 1)
const toPosix = (p: string): string => p.split(sep).join('/')
const isSafeRel = (p: string): boolean => Boolean(p) && p !== '.' && !isAbsolute(p) && p.split(/[\\/]/u).every(s => s !== '' && s !== '.' && s !== '..')
const isNested = (parent: string, cand: string): boolean => { const d = relative(parent, cand); return d === '' || (d !== '..' && !d.startsWith(`..${sep}`) && !isAbsolute(d)) }
const normalizePkg = (name: string): string => { const n = name.trim().replace(/\/+$/u, ''); if (!n) throw new ApiDocsGenerationError('packageName must not be empty.'); return n }
const isSourceFile = (name: string): boolean => { const l = name.toLowerCase(); return !/\.d\.[mc]?ts$/.test(l) && /\.(?:[mc]?ts|tsx)$/.test(l) }

async function safeStat(path: string) {
  try { return await stat(path) } catch (e) { if (isMissingFileError(e)) return undefined; throw e }
}

export async function discoverTypeScriptModules(sourceDirectory: string, packageName = DEFAULT_TYPESCRIPT_PACKAGE_NAME): Promise<TypeScriptModule[]> {
  const root = resolve(sourceDirectory)
  if (!(await safeStat(root))?.isDirectory()) throw new ApiDocsGenerationError(`TypeScript source directory does not exist: ${root}`)
  const pkg = normalizePkg(packageName), paths: string[] = []
  await collectSourceFiles(root, paths)
  return paths.sort(compareText).map(absolutePath => {
    const sourceRelativePath = toPosix(relative(root, absolutePath))
    const suffix = SOURCE_SUFFIXES.find(s => sourceRelativePath.toLowerCase().endsWith(s))
    if (!suffix) throw new ApiDocsGenerationError(`Unsupported TypeScript source suffix: ${sourceRelativePath}`)
    const relativePath = sourceRelativePath.slice(0, -suffix.length)
    const slash = relativePath.lastIndexOf('/'), packagePath = slash === -1 ? '' : relativePath.slice(0, slash)
    const withoutIdx = relativePath === 'index' ? '' : relativePath.endsWith('/index') ? relativePath.slice(0, -6) : relativePath
    return {
      absolutePath, packagePath, relativePath, sourceRelativePath,
      documentationPath: relativePath === 'index' || relativePath.endsWith('/index') ? `${relativePath}.api.md` : `${relativePath}.md`,
      moduleName: withoutIdx ? `${pkg}/${withoutIdx}` : pkg,
    }
  })
}

export function extractTypeScriptExports(source: string, sourcePath = 'module.ts'): TypeScriptApiSymbol[] {
  const sf = ts.createSourceFile(sourcePath, source, ts.ScriptTarget.Latest, true, sourcePath.toLowerCase().endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS)
  const diags = (sf as ts.SourceFile & { readonly parseDiagnostics: readonly ts.Diagnostic[] }).parseDiagnostics
  if (diags.length) throw new ApiDocsGenerationError(`Cannot document syntactically invalid TypeScript source (${sourcePath}): ${diags.map(d => ts.flattenDiagnosticMessageText(d.messageText, ' ')).join('; ')}`)
  const symbols: TypeScriptApiSymbol[] = []
  for (const stmt of sf.statements) collectExportedStatement(symbols, stmt, sf)
  return symbols.sort((a, b) => compareText(a.name, b.name) || compareText(a.kind, b.kind) || compareText(a.declaration, b.declaration))
}

export async function documentTypeScriptModule(module: TypeScriptModule): Promise<DocumentedTypeScriptModule> {
  return { ...module, exports: extractTypeScriptExports(await readUtf8Text(module.absolutePath), module.sourceRelativePath) }
}

export async function generateTypeScriptApiDocs(options: TypeScriptApiDocsOptions): Promise<TypeScriptApiDocsResult> {
  const norm: NormalizedOptions = {
    atomic: options.atomic ?? true, clean: options.clean ?? true, dryRun: options.dryRun ?? false,
    outputDirectory: resolve(options.outputDirectory), packageName: normalizePkg(options.packageName ?? DEFAULT_TYPESCRIPT_PACKAGE_NAME),
    sourceDirectory: resolve(options.sourceDirectory),
  }
  if (isNested(norm.sourceDirectory, norm.outputDirectory) || isNested(norm.outputDirectory, norm.sourceDirectory)) {
    throw new ApiDocsGenerationError('sourceDirectory and outputDirectory must not overlap.')
  }
  const modules = await discoverTypeScriptModules(norm.sourceDirectory, norm.packageName)
  if (!modules.length) throw new ApiDocsGenerationError(`No TypeScript modules found below: ${norm.sourceDirectory}`)

  const documentedModules: DocumentedTypeScriptModule[] = []
  for (let i = 0; i < modules.length; i += 32) {
    documentedModules.push(...(await Promise.all(modules.slice(i, i + 32).map(documentTypeScriptModule))))
  }

  const pages = buildDocumentationPages(documentedModules, norm.packageName)
  const manifest = await readManifest(norm.outputDirectory)
  try {
    if ((await readdir(norm.outputDirectory)).length > 0 && manifest === undefined) {
      throw new ApiDocsGenerationError(`Refusing to write into non-empty documentation directory without a valid manifest: ${norm.outputDirectory}`)
    }
  } catch (e) { if (!isMissingFileError(e)) throw e }

  const currentPaths = [...pages.keys()].sort(compareText), currentSet = new Set(currentPaths), prevPaths = manifest?.files ?? []
  const stalePaths = norm.clean ? prevPaths.filter(p => !currentSet.has(p)).sort(compareText) : []
  const manifestFiles = norm.clean ? currentPaths : [...new Set([...prevPaths, ...currentPaths])].sort(compareText)
  const manifestText = `${JSON.stringify({ files: manifestFiles, generator: API_DOCS_GENERATOR_NAME, packageName: norm.packageName, version: API_DOCS_MANIFEST_VERSION }, null, 2)}\n`
  const changes: ApiDocsChange[] = [], ensuredDirs = new Set<string>()

  for (const stale of stalePaths) {
    const p = outputPath(norm.outputDirectory, stale), s = await safeStat(p)
    if (!s) continue
    if (!s.isFile()) throw new ApiDocsGenerationError(`Generated documentation path is no longer a file: ${p}`)
    if (!norm.dryRun) { await rm(p); await removeEmptyParents(dirname(p), norm.outputDirectory) }
    changes.push({ action: 'deleted', path: p })
  }

  const targets: Array<readonly [string, string]> = [...currentPaths.map(p => [p, pages.get(p)!] as const), [API_DOCS_MANIFEST_FILE, manifestText]]
  for (let i = 0; i < targets.length; i += 16) {
    changes.push(...(await Promise.all(targets.slice(i, i + 16).map(([rel, body]) => writeGeneratedFile(norm.outputDirectory, rel, body, norm, ensuredDirs)))))
  }
  return {
    changed: changes.some(c => c.action !== 'unchanged'), changes: changes.sort((a, b) => compareText(a.path, b.path)),
    dryRun: norm.dryRun, modules: documentedModules, outputDirectory: norm.outputDirectory,
  }
}

export async function formatTypeScriptSources(sourceDirectory: string, formatter: TypeScriptFormatterPort, fix = true): Promise<TypeScriptFormattingResult> {
  const paths = (await discoverTypeScriptModules(sourceDirectory)).map(m => m.absolutePath)
  await formatter.format(paths, { fix })
  return { paths }
}

export function renderModulePage(module: DocumentedTypeScriptModule): string {
  const lines = ['<!-- Generated by Xerxes TypeScript API documentation. Do not edit directly. -->', '', `# ${module.moduleName}`, '', `Source: \`${module.sourceRelativePath}\``, '', '## Exports', '']
  if (!module.exports.length) { lines.push('_This module does not declare public exports._', ''); return lines.join('\n') }
  for (const sym of module.exports) {
    lines.push(`### \`${sym.name}\` (${sym.kind})`, '')
    if (sym.documentation !== undefined) lines.push(sym.documentation, '')
    const longest = (sym.declaration.match(/`+/gu) ?? []).reduce((m, s) => Math.max(m, s.length), 0)
    const fence = '`'.repeat(Math.max(3, longest + 1))
    lines.push(`${fence}ts`, sym.declaration, fence, '')
  }
  return lines.join('\n')
}

export function renderPackageIndex(page: PackagePage, modules: readonly DocumentedTypeScriptModule[], packageName: string): string {
  const title = page.packagePath ? `${packageName}/${page.packagePath} package` : `${packageName} API Reference`
  const lines = ['<!-- Generated by Xerxes TypeScript API documentation. Do not edit directly. -->', '', `# ${title}`, '']
  const relLink = (target: string) => toPosix(relative(page.packagePath || '.', target)) || './'
  if (page.childPackages.length) {
    lines.push('## Packages', '')
    for (const child of page.childPackages) lines.push(`- [\`${child.slice(child.lastIndexOf('/') + 1)}\`](${relLink(`${child}/index.md`)})`)
    lines.push('')
  }
  if (page.modulePaths.length) {
    lines.push('## Modules', '')
    const byPath = new Map(modules.map(m => [m.documentationPath, m]))
    for (const mp of page.modulePaths) {
      const m = byPath.get(mp)
      if (!m) throw new ApiDocsGenerationError(`Package index references unknown module: ${mp}`)
      lines.push(`- [\`${m.moduleName}\`](${relLink(m.documentationPath)})`)
    }
    lines.push('')
  }
  if (!page.childPackages.length && !page.modulePaths.length) lines.push('_No TypeScript modules were discovered in this package._', '')
  return lines.join('\n')
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const parsed = parseArguments(args)
    if (!parsed) return 0
    const res = await generateTypeScriptApiDocs(parsed)
    console.log(`${res.dryRun ? 'Would update' : 'Updated'} TypeScript API docs for ${res.modules.length} modules.`)
    for (const c of res.changes) if (c.action !== 'unchanged') console.log(`  ${c.action.toUpperCase()}: ${relative(res.outputDirectory, c.path) || c.path}`)
    return 0
  } catch (e) { console.error(`typescript-api-docs: ${errorMessage(e)}`); return 1 }
}
if (import.meta.main) process.exitCode = await main()

function buildDocumentationPages(modules: readonly DocumentedTypeScriptModule[], packageName: string): Map<string, string> {
  const pages = new Map<string, string>()
  const add = (p: string, c: string) => {
    if (!isSafeRel(p)) throw new ApiDocsGenerationError(`Unsafe documentation path: ${p}`)
    if (pages.has(p)) throw new ApiDocsGenerationError(`Duplicate documentation path: ${p}`)
    pages.set(p, c)
  }
  for (const m of modules) add(m.documentationPath, renderModulePage(m))
  const children = new Map<string, Set<string>>(), modPaths = new Map<string, Set<string>>(), pkgs = new Set<string>([''])
  for (const m of modules) {
    pkgs.add(m.packagePath)
    let mp = modPaths.get(m.packagePath); if (!mp) { mp = new Set(); modPaths.set(m.packagePath, mp) }
    mp.add(m.documentationPath)
    const segs = m.packagePath ? m.packagePath.split('/') : []
    for (let i = 0; i < segs.length; i += 1) {
      const pkg = segs.slice(0, i + 1).join('/'), parent = segs.slice(0, i).join('/')
      pkgs.add(pkg)
      let ch = children.get(parent); if (!ch) { ch = new Set(); children.set(parent, ch) }
      ch.add(pkg)
    }
  }
  for (const packagePath of [...pkgs].sort(compareText)) {
    const page: PackagePage = { childPackages: [...(children.get(packagePath) ?? [])].sort(compareText), modulePaths: [...(modPaths.get(packagePath) ?? [])].sort(compareText), packagePath }
    add(packagePath ? `${packagePath}/index.md` : 'index.md', renderPackageIndex(page, modules, packageName))
  }
  return pages
}

function collectExportedStatement(symbols: TypeScriptApiSymbol[], stmt: ts.Statement, sf: ts.SourceFile): void {
  const push = (name: string, kind: TypeScriptExportKind) => {
    const leading = sf.text.slice(stmt.getFullStart(), stmt.getStart(sf)), m = /\/\*\*([\s\S]*?)\*\/\s*$/u.exec(leading)
    const doc = m?.[1]?.split(/\r?\n/u).map(l => l.replace(/^\s*\* ?/u, '').trimEnd()).join('\n').trim() || undefined
    symbols.push({ declaration: stmt.getText(sf).trim(), ...(doc === undefined ? {} : { documentation: doc }), kind, name })
  }
  if (ts.isExportDeclaration(stmt)) {
    const cl = stmt.exportClause
    if (!cl) push('*', 're-export')
    else if (ts.isNamespaceExport(cl)) push(cl.name.text, 're-export')
    else for (const el of cl.elements) push(el.name.text, 're-export')
    return
  }
  if (ts.isExportAssignment(stmt)) { push(stmt.isExportEquals ? 'export =' : 'default', 'default'); return }
  const mods = (stmt as { readonly modifiers?: ts.NodeArray<ts.ModifierLike> }).modifiers
  if (!mods?.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) return
  const expName = (s: { readonly name?: ts.DeclarationName }) => (mods.some(m => m.kind === ts.SyntaxKind.DefaultKeyword) ? 'default' : s.name?.getText() ?? 'default')
  if (ts.isVariableStatement(stmt)) {
    const kind: TypeScriptExportKind = (stmt.declarationList.flags & ts.NodeFlags.Const) !== 0 ? 'const' : 'variable'
    for (const d of stmt.declarationList.declarations) push(d.name.getText(sf), kind)
  } else if (ts.isFunctionDeclaration(stmt)) push(expName(stmt), 'function')
  else if (ts.isClassDeclaration(stmt)) push(expName(stmt), 'class')
  else if (ts.isInterfaceDeclaration(stmt)) push(expName(stmt), 'interface')
  else if (ts.isTypeAliasDeclaration(stmt)) push(expName(stmt), 'type')
  else if (ts.isEnumDeclaration(stmt)) push(expName(stmt), 'enum')
  else if (ts.isModuleDeclaration(stmt) || ts.isImportEqualsDeclaration(stmt)) push(expName(stmt), 'namespace')
}

async function collectSourceFiles(dir: string, paths: string[]): Promise<void> {
  const entries = (await readdir(dir, { withFileTypes: true })).sort((a, b) => compareText(a.name, b.name))
  for (const e of entries) {
    const p = join(dir, e.name)
    if (e.isDirectory()) { if (!SKIPPED_DIRS.has(e.name)) await collectSourceFiles(p, paths) }
    else if (e.isFile() && isSourceFile(e.name)) paths.push(p)
  }
}

async function readManifest(outDir: string): Promise<ApiDocsManifest | undefined> {
  const path = outputPath(outDir, API_DOCS_MANIFEST_FILE)
  let raw: string
  try { raw = await readUtf8Text(path) } catch (e) { if (isMissingFileError(e)) return undefined; throw e }
  let parsed: unknown
  try { parsed = JSON.parse(raw) } catch { throw new ApiDocsGenerationError(`Documentation manifest is not valid JSON: ${path}`) }
  if (!isRecord(parsed) || parsed.generator !== API_DOCS_GENERATOR_NAME || parsed.version !== API_DOCS_MANIFEST_VERSION
    || typeof parsed.packageName !== 'string' || !Array.isArray(parsed.files) || !parsed.files.every(f => typeof f === 'string' && isSafeRel(f))) {
    throw new ApiDocsGenerationError(`Documentation manifest has an unsupported shape: ${path}`)
  }
  return parsed as unknown as ApiDocsManifest
}

async function writeGeneratedFile(outDir: string, rel: string, content: string, opts: NormalizedOptions, ensuredDirs: Set<string>): Promise<ApiDocsChange> {
  const path = outputPath(outDir, rel)
  let existing: string | undefined
  try { existing = await readUtf8Text(path) } catch (e) { if (!isMissingFileError(e)) throw e }
  const action: ApiDocsChangeKind = existing === undefined ? 'created' : existing === content ? 'unchanged' : 'updated'
  if (action === 'unchanged' || opts.dryRun) return { action, path }
  const dir = dirname(path)
  if (!ensuredDirs.has(dir)) { await mkdir(dir, { recursive: true }); ensuredDirs.add(dir) }
  if (!opts.atomic) { await writeFile(path, content, 'utf8'); return { action, path } }
  const mode = (await safeStat(path))?.mode
  await atomicWriteText(path, content, { mode: mode === undefined ? 0o644 : mode & 0o777 })
  return { action, path }
}

async function removeEmptyParents(dir: string, outDir: string): Promise<void> {
  let cur = dir
  while (cur !== outDir) {
    if ((await readdir(cur)).length > 0) return
    await rmdir(cur)
    const parent = dirname(cur)
    if (parent === cur) return
    cur = parent
  }
}

function outputPath(outDir: string, rel: string): string {
  if (!isSafeRel(rel)) throw new ApiDocsGenerationError(`Unsafe documentation path: ${rel}`)
  const p = resolve(outDir, rel), r = relative(outDir, p)
  if (r === '..' || r.startsWith(`..${sep}`) || isAbsolute(r)) throw new ApiDocsGenerationError(`Documentation path escapes output directory: ${rel}`)
  return p
}

function parseArguments(args: readonly string[]): TypeScriptApiDocsOptions | undefined {
  let atomic = true, clean = true, dryRun = false
  let outputDirectory = DEFAULT_OUTPUT_DIR, packageName = DEFAULT_TYPESCRIPT_PACKAGE_NAME, sourceDirectory = DEFAULT_SOURCE_DIR
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--help' || arg === '-h') {
      console.log('Usage: bun apiDocsGenerator.ts [--source <directory>] [--output <directory>] [--package <name>]\n       [--dry-run] [--no-clean] [--no-atomic]\n\nThis command generates Markdown API docs only. Formatting is an injected application boundary:\nuse formatTypeScriptSources(sourceDirectory, formatter) when a formatter adapter is available.')
      return undefined
    }
    if (arg === '--dry-run') dryRun = true
    else if (arg === '--no-clean') clean = false
    else if (arg === '--no-atomic') atomic = false
    else if (arg === '--source' || arg === '--output' || arg === '--package') {
      const v = args[++i]; if (v === undefined) throw new ApiDocsGenerationError(`${arg} requires a value.`)
      if (arg === '--source') sourceDirectory = v; else if (arg === '--output') outputDirectory = v; else packageName = v
    } else if (arg === '--format') {
      throw new ApiDocsGenerationError('--format is not available in the standalone generator; inject a TypeScriptFormatterPort with formatTypeScriptSources().')
    } else throw new ApiDocsGenerationError(`Unknown option: ${arg}`)
  }
  return { atomic, clean, dryRun, outputDirectory, packageName, sourceDirectory }
}
