// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, posix, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

import { isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { generateTypeScriptApiDocs } from '../maintenance/apiDocsGenerator.js'

export const BUN_DOCS_CONFIG_FILENAME = 'bun-docs.json'
export const BUN_DOCS_MANIFEST_FILENAME = '.xerxes-bun-docs.json'
export const BUN_DOCS_BUILD_REPORT_FILENAME = 'build-report.json'
export const BUN_DOCS_GENERATOR_NAME = 'xerxes-bun-docs'
export const BUN_DOCS_MANIFEST_VERSION = 1

const PACKAGE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const DEFAULT_CONFIG_PATH = join(resolve(PACKAGE_ROOT, '..'), 'docs', BUN_DOCS_CONFIG_FILENAME)
const IGNORED_DIRS = new Set(['.git', '_build', '_bun', '_static', 'node_modules', 'typescript-api'])
const CONFIG_KEYS = new Set(['outputDirectory', 'sourceDirectory', 'staticDirectory', 'title', 'typescriptApi', 'version'])
const START_ORDER = new Map([['index.html', 0], ['configuration-guide.md', 1], ['goal-mode.md', 2], ['BUN_BUILD.md', 3]])
const REPORT_RE = /(?:\b\d{4}-\d{2}-\d{2}\b|audit|report|benchmark|parity|plan|evidence|roadmap|repair|matrix|survives)/iu
const DEFAULT_DESC = 'Xerxes documentation for the Bun-native TypeScript agent runtime.'

export type BunDocsChangeKind = 'created' | 'deleted' | 'unchanged' | 'updated'
export type BunDocsDiagnosticLevel = 'warning'
export type BunDocsSourceKind = 'markdown' | 'typescript-api'
export interface BunDocsDiagnostic { readonly code: string; readonly level: BunDocsDiagnosticLevel; readonly line?: number; readonly message: string; readonly source: string }
export interface BunDocsChange { readonly action: BunDocsChangeKind; readonly path: string }
export interface BunDocsDocument { readonly kind: BunDocsSourceKind; readonly outputPath: string; readonly sourcePath: string; readonly title: string }
export interface BunDocsBuildOptions {
  readonly apiPackageName?: string; readonly apiSourceDirectory?: string; readonly configPath?: string
  readonly dryRun?: boolean; readonly outputDirectory?: string; readonly sourceDirectory?: string; readonly title?: string
}
export interface BunDocsBuildResult {
  readonly changed: boolean; readonly changes: readonly BunDocsChange[]; readonly diagnostics: readonly BunDocsDiagnostic[]
  readonly documents: readonly BunDocsDocument[]; readonly dryRun: boolean; readonly outputDirectory: string; readonly typeScriptApiModules: number
}
export interface ResolvedBunDocsConfiguration {
  readonly apiOutputDirectory: string; readonly apiPackageName: string; readonly apiSourceDirectory: string
  readonly configPath: string; readonly outputDirectory: string; readonly sourceDirectory: string
  readonly staticDirectory?: string; readonly title: string
}
interface RawConfig {
  readonly outputDirectory: string; readonly sourceDirectory: string; readonly staticDirectory?: string; readonly title: string
  readonly typescriptApi: { readonly outputDirectory: string; readonly packageName: string; readonly sourceDirectory: string }; readonly version: number
}
interface SourceDocument extends BunDocsDocument { readonly content: string }
interface OwnedManifest { readonly files: readonly string[]; readonly generator: typeof BUN_DOCS_GENERATOR_NAME; readonly version: typeof BUN_DOCS_MANIFEST_VERSION }
interface RenderedOutput { readonly bytes?: Uint8Array; readonly text?: string }
interface NavBuckets {
  readonly startDocs: readonly SourceDocument[]; readonly guideDocs: readonly SourceDocument[]
  readonly apiDocs: readonly SourceDocument[]; readonly reportDocs: readonly SourceDocument[]; readonly reportPaths: ReadonlySet<string>
}

export class BunDocsBuildError extends Error {
  constructor(message: string) { super(message); this.name = 'BunDocsBuildError' }
}

const compareText = (a: string, b: string): number => a.localeCompare(b, 'en')
const compareDocs = (a: SourceDocument, b: SourceDocument): number => compareText(a.outputPath, b.outputPath)
const compareDiags = (a: BunDocsDiagnostic, b: BunDocsDiagnostic): number => compareText(`${a.source}:${a.line ?? 0}:${a.code}`, `${b.source}:${b.line ?? 0}:${b.code}`)
const toPosix = (p: string): string => p.split(sep).join('/')
const resolveOptPath = (base: string, value: string): string => (isAbsolute(value) ? resolve(value) : resolve(base, value))
const isPathInside = (p: string, parent: string): boolean => {
  const rel = relative(parent, p)
  return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
}

export async function resolveBunDocsConfiguration(options: BunDocsBuildOptions = {}): Promise<ResolvedBunDocsConfiguration> {
  const configPath = resolve(options.configPath ?? DEFAULT_CONFIG_PATH), configDir = dirname(configPath)
  const raw = await readConfiguration(configPath)
  const sourceDirectory = resolveOptPath(configDir, options.sourceDirectory ?? raw.sourceDirectory)
  const outputDirectory = options.outputDirectory === undefined ? resolveOptPath(configDir, raw.outputDirectory) : resolve(options.outputDirectory)
  const staticDirectory = raw.staticDirectory === undefined ? undefined : resolveOptPath(sourceDirectory, raw.staticDirectory)
  const apiSourceDirectory = options.apiSourceDirectory === undefined ? resolveOptPath(configDir, raw.typescriptApi.sourceDirectory) : resolve(options.apiSourceDirectory)
  const apiOutputDirectory = validateOutputDir(raw.typescriptApi.outputDirectory)
  if (sourceDirectory === outputDirectory) throw new BunDocsBuildError('Documentation source and output directories must be different.')
  if (isPathInside(sourceDirectory, outputDirectory)) throw new BunDocsBuildError(`Documentation output cannot contain its source directory: ${outputDirectory}`)
  return {
    apiOutputDirectory, apiPackageName: options.apiPackageName ?? raw.typescriptApi.packageName, apiSourceDirectory, configPath,
    outputDirectory, sourceDirectory, ...(staticDirectory === undefined ? {} : { staticDirectory }), title: options.title ?? raw.title,
  }
}

export async function buildBunDocsSite(options: BunDocsBuildOptions = {}): Promise<BunDocsBuildResult> {
  const cfg = await resolveBunDocsConfiguration(options), dryRun = options.dryRun ?? false
  const diagnostics: BunDocsDiagnostic[] = []
  const tempApiDir = await mkdtemp(join(tmpdir(), 'xerxes-bun-docs-api-'))
  let sourceDocs: SourceDocument[], apiDocs: SourceDocument[], staticOutputs: Map<string, RenderedOutput>, typeScriptApiModules = 0
  try {
    const [srcRes, apiRes, staticRes] = await Promise.all([
      discoverSourceDocuments(cfg, diagnostics),
      generateTypeScriptApiDocs({ clean: true, outputDirectory: tempApiDir, packageName: cfg.apiPackageName, sourceDirectory: cfg.apiSourceDirectory })
        .then(async r => ({ count: r.modules.length, docs: await discoverGeneratedApiDocuments(tempApiDir, cfg.apiOutputDirectory) })),
      collectStaticOutputs(cfg),
    ])
    sourceDocs = srcRes; typeScriptApiModules = apiRes.count; apiDocs = apiRes.docs; staticOutputs = staticRes
  } finally { await rm(tempApiDir, { force: true, recursive: true }) }

  const documents = [...sourceDocs, ...apiDocs].sort(compareDocs)
  const seenOut = new Set<string>()
  for (const d of documents) {
    if (seenOut.has(d.outputPath)) throw new BunDocsBuildError(`Multiple documentation sources produce ${d.outputPath}`)
    seenOut.add(d.outputPath)
  }

  const pageOutputs = new Map<string, RenderedOutput>([
    ['assets/xerxes-bun-docs.css', { text: DOCS_CSS }],
    ['assets/docs.js', { text: DOCS_JS }],
    ['assets/favicon.svg', { text: FAVICON_SVG }],
  ])
  for (const [p, out] of staticOutputs) pageOutputs.set(p, out)

  const stylePaths = [
    'assets/xerxes-bun-docs.css',
    ...[...staticOutputs.entries()].filter(([p, o]) => p.endsWith('.css') && ((o.bytes?.byteLength ?? 0) > 0 || (o.text?.length ?? 0) > 0)).map(([p]) => p).sort(compareText),
  ]
  const nav = buildNavBuckets(documents, cfg.apiOutputDirectory)
  const descriptions = documents.map(d => documentDescription(d.content))
  pageOutputs.set('assets/search-index.json', {
    text: `${JSON.stringify(documents.map((d, i) => ({ kind: d.kind, path: d.outputPath, summary: descriptions[i]!, title: d.title })), null, 2)}\n`,
  })
  for (let i = 0; i < documents.length; i += 1) {
    const doc = documents[i]!
    pageOutputs.set(doc.outputPath, { text: renderHtmlPage(doc.title, doc.outputPath, renderMarkdownBody(doc.content), nav, stylePaths, cfg.title, descriptions[i]!) })
  }
  pageOutputs.set('documentation-report.html', {
    text: renderHtmlPage('Native Bun documentation report', 'documentation-report.html', renderDocReport(diagnostics), nav, stylePaths, cfg.title, 'Deterministic build diagnostics reported by the native Bun documentation builder.'),
  })
  pageOutputs.set('sitemap.html', {
    text: renderHtmlPage('Documentation site map', 'sitemap.html', renderSitemap(documents, 'sitemap.html'), nav, stylePaths, cfg.title, 'Complete index of guides and generated TypeScript API pages.'),
  })
  pageOutputs.set(BUN_DOCS_BUILD_REPORT_FILENAME, {
    text: `${JSON.stringify({
      documents: documents.map(d => ({ kind: d.kind, output: d.outputPath, source: d.sourcePath, title: d.title })),
      generator: BUN_DOCS_GENERATOR_NAME, notices: diagnostics.slice().sort(compareDiags),
      typescriptApi: { modules: typeScriptApiModules, outputDirectory: cfg.apiOutputDirectory, packageName: cfg.apiPackageName },
      version: BUN_DOCS_MANIFEST_VERSION,
    }, null, 2)}\n`,
  })

  const manifest = await readOwnedManifest(cfg.outputDirectory)
  await assertOutputOwnership(cfg.outputDirectory, manifest)
  const currentPaths = [...pageOutputs.keys()].sort(compareText), currentSet = new Set(currentPaths)
  const changes: BunDocsChange[] = [], ensuredDirs = new Set<string>()

  for (const stale of (manifest?.files ?? []).filter(p => !currentSet.has(p)).sort(compareText)) {
    const full = ownedOutputPath(cfg.outputDirectory, stale)
    if ((await safeStat(full)) !== undefined) {
      if (!dryRun) await rm(full, { force: true })
      changes.push({ action: 'deleted', path: full })
    }
  }
  const writeTargets: Array<readonly [string, RenderedOutput]> = [
    ...currentPaths.map(p => [p, pageOutputs.get(p)!] as const),
    [BUN_DOCS_MANIFEST_FILENAME, { text: `${JSON.stringify({ files: currentPaths, generator: BUN_DOCS_GENERATOR_NAME, version: BUN_DOCS_MANIFEST_VERSION }, null, 2)}\n` }],
  ]
  for (let i = 0; i < writeTargets.length; i += 16) {
    const batch = await Promise.all(writeTargets.slice(i, i + 16).map(([p, out]) => writeOwnedOutput(cfg.outputDirectory, p, out, dryRun, ensuredDirs)))
    changes.push(...batch)
  }

  return {
    changed: changes.some(c => c.action !== 'unchanged'),
    changes: changes.sort((a, b) => compareText(a.path, b.path)),
    diagnostics: diagnostics.sort(compareDiags),
    documents: documents.map(({ kind, outputPath, sourcePath, title }) => ({ kind, outputPath, sourcePath, title })),
    dryRun, outputDirectory: cfg.outputDirectory, typeScriptApiModules,
  }
}

async function assertOutputOwnership(outDir: string, manifest: OwnedManifest | undefined): Promise<void> {
  const s = await safeStat(outDir)
  if (!s) return
  if (!s.isDirectory()) throw new BunDocsBuildError(`Documentation output is not a directory: ${outDir}`)
  if ((await readdir(outDir)).length > 0 && manifest === undefined) {
    throw new BunDocsBuildError(`Refusing to write a non-empty documentation output not owned by ${BUN_DOCS_GENERATOR_NAME}: ${outDir}`)
  }
}

async function collectFiles(dir: string, pred: (p: string) => boolean, ignore?: (p: string, name: string) => boolean, out: string[] = []): Promise<string[]> {
  const s = await safeStat(dir)
  if (!s?.isDirectory()) return out
  const entries = (await readdir(dir, { withFileTypes: true })).sort((a, b) => compareText(a.name, b.name))
  for (const e of entries) {
    const p = join(dir, e.name)
    if (e.isDirectory()) { if (!ignore?.(p, e.name)) await collectFiles(p, pred, ignore, out) }
    else if (e.isFile() && pred(p)) out.push(p)
  }
  return out
}

async function collectStaticOutputs(cfg: ResolvedBunDocsConfiguration): Promise<Map<string, RenderedOutput>> {
  const outputs = new Map<string, RenderedOutput>()
  if (!cfg.staticDirectory) return outputs
  const files = (await collectFiles(cfg.staticDirectory, () => true)).sort(compareText)
  const loaded = await Promise.all(files.map(async p => [toPosix(relative(cfg.staticDirectory!, p)), await readFile(p)] as const))
  for (const [rel, bytes] of loaded) outputs.set(`assets/${rel}`, { bytes })
  return outputs
}

function createDocument(relPath: string, kind: BunDocsSourceKind, content: string): SourceDocument {
  const ext = extname(relPath).toLowerCase(), h1 = content.match(/^#\s+(.+)$/mu)?.[1]
  return { content, kind, outputPath: `${relPath.slice(0, -ext.length)}.html`, sourcePath: relPath, title: h1 === undefined ? basename(relPath, ext) : plainText(h1) }
}

async function discoverGeneratedApiDocuments(dir: string, apiOutDir: string): Promise<SourceDocument[]> {
  const paths = (await collectFiles(dir, p => extname(p).toLowerCase() === '.md')).sort(compareText)
  return Promise.all(paths.map(async p => createDocument(`${apiOutDir}/${toPosix(relative(dir, p))}`, 'typescript-api', await readFile(p, 'utf8'))))
}

async function discoverSourceDocuments(cfg: ResolvedBunDocsConfiguration, diagnostics: BunDocsDiagnostic[]): Promise<SourceDocument[]> {
  const ignore = (p: string, name: string) => IGNORED_DIRS.has(name) || p === cfg.outputDirectory || p === cfg.staticDirectory
  const [mdPaths, nbPaths] = await Promise.all([
    collectFiles(cfg.sourceDirectory, p => extname(p).toLowerCase() === '.md', ignore),
    collectFiles(cfg.sourceDirectory, p => extname(p).toLowerCase() === '.ipynb'),
  ])
  for (const nb of nbPaths.sort(compareText)) {
    diagnostics.push({
      code: 'unsupported-jupyter-notebook', level: 'warning',
      message: 'Jupyter notebooks are preserved as source but are not executed or rendered by the native Bun builder.',
      source: toPosix(relative(cfg.sourceDirectory, nb)),
    })
  }
  return Promise.all(mdPaths.sort(compareText).map(async p => createDocument(toPosix(relative(cfg.sourceDirectory, p)), 'markdown', await readFile(p, 'utf8'))))
}

function buildNavBuckets(documents: readonly SourceDocument[], apiOutDir: string): NavBuckets {
  const topLevel = documents.filter(d => d.kind !== 'typescript-api' && !d.sourcePath.includes('/')).sort(compareDocs)
  const apiIndex = documents.find(d => d.outputPath === `${apiOutDir}/index.html`)
  const nav = apiIndex ? [...topLevel, apiIndex] : topLevel
  const startDocs = nav.filter(d => START_ORDER.has(d.outputPath) || START_ORDER.has(d.sourcePath))
    .sort((a, b) => (START_ORDER.get(a.outputPath) ?? START_ORDER.get(a.sourcePath) ?? 99) - (START_ORDER.get(b.outputPath) ?? START_ORDER.get(b.sourcePath) ?? 99))
  const startSet = new Set(startDocs.map(d => d.outputPath))
  const apiDocs = nav.filter(d => d.kind === 'typescript-api'), apiSet = new Set(apiDocs.map(d => d.outputPath))
  const reportDocs = nav.filter(d => !startSet.has(d.outputPath) && !apiSet.has(d.outputPath) && REPORT_RE.test(`${d.sourcePath} ${d.title}`))
  const reportPaths = new Set(reportDocs.map(d => d.outputPath))
  const guideDocs = nav.filter(d => !startSet.has(d.outputPath) && !apiSet.has(d.outputPath) && !reportPaths.has(d.outputPath))
  return { startDocs, guideDocs, apiDocs, reportDocs, reportPaths }
}

const escapeHtml = (v: string): string => v.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;')
const plainText = (v: string): string => v.replaceAll('`', '').replaceAll('*', '').replace(/\[([^\]]+)\]\([^)\s]+\)/gu, '$1').trim()
const relativeHref = (from: string, to: string): string => posix.relative(posix.dirname(from), to) || posix.basename(to)

function ownedOutputPath(outDir: string, outPath: string): string {
  if (!outPath || isAbsolute(outPath) || outPath.split(/[\\/]/u).includes('..')) throw new BunDocsBuildError(`Unsafe generated output path: ${outPath}`)
  const full = resolve(outDir, outPath)
  if (!isPathInside(full, outDir)) throw new BunDocsBuildError(`Generated output escapes documentation directory: ${outPath}`)
  return full
}

function documentDescription(content: string): string {
  let inFence = false
  for (const line of content.split(/\r?\n/u)) {
    if (line.trimStart().startsWith('```')) { inFence = !inFence; continue }
    if (inFence) continue
    const t = line.trim()
    if (!t || /^[#|*-]|^<!--|^\d+\.\s/u.test(t)) continue
    const text = plainText(t)
    if (text) return text.length > 160 ? `${text.slice(0, 157)}...` : text
  }
  return DEFAULT_DESC
}

function headingSlug(raw: string, used: Set<string>): string {
  const base = plainText(raw).toLowerCase().replace(/[^a-z0-9]+/gu, '-').replace(/^-+|-+$/gu, '') || 'section'
  let cand = base, n = 2
  while (used.has(cand)) cand = `${base}-${n++}`
  used.add(cand); return cand
}

async function readConfiguration(path: string): Promise<RawConfig> {
  let parsed: unknown
  try { parsed = JSON.parse(await readFile(path, 'utf8')) }
  catch (e) { throw new BunDocsBuildError(`Cannot read Bun docs configuration at ${path}: ${errorMessage(e)}`) }
  if (!isRecord(parsed)) throw new BunDocsBuildError(`Bun docs configuration must be a JSON object: ${path}`)
  for (const k of Object.keys(parsed)) if (!CONFIG_KEYS.has(k)) throw new BunDocsBuildError(`Unsupported Bun docs configuration key "${k}": ${path}`)
  if (parsed.version !== 1 || typeof parsed.title !== 'string' || typeof parsed.sourceDirectory !== 'string' || typeof parsed.outputDirectory !== 'string' || !isRecord(parsed.typescriptApi)) {
    throw new BunDocsBuildError(`Invalid Bun docs configuration: ${path}`)
  }
  const api = parsed.typescriptApi
  if (typeof api.sourceDirectory !== 'string' || typeof api.packageName !== 'string' || typeof api.outputDirectory !== 'string') {
    throw new BunDocsBuildError(`Invalid TypeScript API configuration: ${path}`)
  }
  return {
    outputDirectory: parsed.outputDirectory, sourceDirectory: parsed.sourceDirectory, title: parsed.title, version: parsed.version,
    ...(typeof parsed.staticDirectory === 'string' ? { staticDirectory: parsed.staticDirectory } : {}),
    typescriptApi: { outputDirectory: api.outputDirectory, packageName: api.packageName, sourceDirectory: api.sourceDirectory },
  }
}

async function readOwnedManifest(outDir: string): Promise<OwnedManifest | undefined> {
  const path = join(outDir, BUN_DOCS_MANIFEST_FILENAME)
  if (!(await safeStat(path))?.isFile()) return undefined
  let parsed: unknown
  try { parsed = JSON.parse(await readFile(path, 'utf8')) }
  catch (e) { throw new BunDocsBuildError(`Cannot read documentation output manifest: ${errorMessage(e)}`) }
  if (!isRecord(parsed) || parsed.generator !== BUN_DOCS_GENERATOR_NAME || parsed.version !== BUN_DOCS_MANIFEST_VERSION
    || !Array.isArray(parsed.files) || !parsed.files.every(p => typeof p === 'string')) {
    throw new BunDocsBuildError(`Invalid documentation output manifest: ${path}`)
  }
  return { files: [...parsed.files].sort(compareText), generator: BUN_DOCS_GENERATOR_NAME, version: BUN_DOCS_MANIFEST_VERSION }
}

function renderHtmlPage(title: string, outputPath: string, body: string, nav: NavBuckets, stylePaths: readonly string[], siteTitle: string, description = DEFAULT_DESC): string {
  const styles = stylePaths.map(p => `<link rel="stylesheet" href="${escapeHtml(relativeHref(outputPath, p))}">`).join('\n    ')
  const navLi = (item: { readonly outputPath: string; readonly title: string }) =>
    `<li><a href="${escapeHtml(relativeHref(outputPath, item.outputPath))}"${item.outputPath === outputPath ? ' aria-current="page"' : ''}>${escapeHtml(item.title)}</a></li>`
  const group = (heading: string, items: readonly { readonly outputPath: string; readonly title: string }[]) =>
    items.length ? `<div class="nav-group"><p class="nav-group__title">${heading}</p><ul>${items.map(navLi).join('')}</ul></div>` : ''
  const refItems = [...nav.apiDocs.map(d => ({ outputPath: d.outputPath, title: d.title })), { outputPath: 'sitemap.html', title: 'Site map' }, { outputPath: 'documentation-report.html', title: 'Build report' }]
  const reports = nav.reportDocs.length ? `<div class="nav-group"><details class="nav-group-fold"${nav.reportPaths.has(outputPath) ? ' open' : ''}><summary>Architecture notes &amp; reports (${nav.reportDocs.length})</summary><ul>${nav.reportDocs.map(navLi).join('')}</ul></details></div>` : ''
  const topLinks = [
    { outputPath: 'index.html', title: 'Docs' },
    ...(nav.apiDocs[0] ? [{ outputPath: nav.apiDocs[0].outputPath, title: 'API' }] : []),
    { outputPath: 'sitemap.html', title: 'Site map' },
  ].map(i => `<a href="${escapeHtml(relativeHref(outputPath, i.outputPath))}"${i.outputPath === outputPath ? ' aria-current="page"' : ''}>${escapeHtml(i.title)}</a>`).join('')
  const dir = posix.dirname(outputPath), rootPrefix = dir === '.' || dir === '' ? '' : `${dir.split('/').map(() => '..').join('/')}/`
  const pageTitle = `${title} · ${siteTitle}`
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="description" content="${escapeHtml(description)}">
  <meta name="theme-color" media="(prefers-color-scheme: light)" content="#f7f7f8">
  <meta name="theme-color" media="(prefers-color-scheme: dark)" content="#0c0d0f">
  <meta property="og:title" content="${escapeHtml(pageTitle)}">
  <meta property="og:description" content="${escapeHtml(description)}">
  <meta property="og:type" content="website">
  <meta name="twitter:card" content="summary">
  <title>${escapeHtml(pageTitle)}</title>
  <link rel="icon" type="image/svg+xml" href="${escapeHtml(relativeHref(outputPath, 'assets/favicon.svg'))}">
    ${styles}
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header class="site-header">
    <div class="site-header__inner">
      <a class="site-brand" href="${escapeHtml(relativeHref(outputPath, 'index.html'))}"><span class="site-brand__mark" aria-hidden="true">X</span><span>${escapeHtml(siteTitle)}</span></a>
      <div class="site-header__links">${topLinks}</div>
      <form class="site-search" role="search" data-docs-search data-index-url="${escapeHtml(relativeHref(outputPath, 'assets/search-index.json'))}" data-root-prefix="${escapeHtml(rootPrefix)}">
        <input type="search" aria-label="Search documentation" placeholder="Search docs (/)">
        <div id="docs-search-results" class="search-results" role="region" aria-label="Search results" hidden></div>
      </form>
      <button type="button" class="nav-toggle" data-nav-toggle aria-expanded="false" aria-controls="docs-sidebar">Menu</button>
    </div>
  </header>
  <div class="docs-shell">
    <aside id="docs-sidebar" class="docs-sidebar">
      <nav aria-label="Site">${group('Start here', nav.startDocs)}${group('Guides', nav.guideDocs)}${group('Reference', refItems)}${reports}</nav>
    </aside>
    <main id="main-content" class="docs-main" tabindex="-1">
      <article data-source="${escapeHtml(outputPath)}">
${body}
      </article>
    </main>
  </div>
  <footer class="site-footer">
    <div class="site-footer__inner">
      <span>Xerxes-Agents documentation. Licensed under the Apache License, Version 2.0. Generated deterministically by the native Bun documentation builder.</span>
      <span class="site-footer__links"><a href="${escapeHtml(relativeHref(outputPath, 'sitemap.html'))}">Site map</a><a href="${escapeHtml(relativeHref(outputPath, 'documentation-report.html'))}">Build report</a></span>
    </div>
  </footer>
  <script src="${escapeHtml(relativeHref(outputPath, 'assets/docs.js'))}" defer></script>
</body>
</html>
`
}

function renderInline(value: string): string {
  const codeTokens: string[] = []
  const escaped = escapeHtml(value.replace(/`([^`]+)`/gu, (_m, code: string) => {
    const token = `\u0000CODE${codeTokens.length}\u0000`
    codeTokens.push(`<code>${escapeHtml(code)}</code>`)
    return token
  }))
  return escaped
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/gu, (_m, label: string, href: string) => {
      const norm = href.replace(/\.md(?=#[^#]*$|$)/u, '.html'), lower = norm.toLowerCase()
      return `<a href="${lower.startsWith('javascript:') || lower.startsWith('data:') ? '#unsafe-link' : norm}">${label}</a>`
    })
    .replace(/\*\*([^*]+)\*\*/gu, '<strong>$1</strong>')
    .replace(/(?<![\w*/\\])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])/gu, '<em>$1</em>')
    .replace(/\u0000CODE(\d+)\u0000/gu, (_m, idx: string) => codeTokens[Number(idx)] ?? '')
}

const splitTableRow = (line: string): string[] => line.trim().replace(/^\|/u, '').replace(/\|$/u, '').split('|').map(c => c.trim())

function renderMarkdownBody(source: string): string {
  const lines = source.split(/\r?\n/u), output: string[] = [], paragraph: string[] = [], usedIds = new Set<string>()
  let list: { readonly items: string[]; readonly ordered: boolean } | undefined
  let fence: { readonly language: string; readonly lines: string[] } | undefined
  const flushP = () => { if (paragraph.length) { output.push(`<p>${renderInline(paragraph.join(' '))}</p>`); paragraph.length = 0 } }
  const flushL = () => {
    if (!list) return
    const tag = list.ordered ? 'ol' : 'ul'
    output.push(`<${tag}>${list.items.map(i => `<li>${renderInline(i)}</li>`).join('')}</${tag}>`)
    list = undefined
  }
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]!, f = line.match(/^```([^`]*)$/u)
    if (f) {
      flushP(); flushL()
      if (!fence) fence = { language: f[1]?.trim() ?? '', lines: [] }
      else {
        const cls = fence.language ? ` class="language-${escapeHtml(fence.language)}"` : ''
        output.push(`<pre><code${cls}>${escapeHtml(fence.lines.join('\n'))}</code></pre>`)
        fence = undefined
      }
      continue
    }
    if (fence) { fence.lines.push(line); continue }
    if (/^\s*<!--[\s\S]*-->\s*$/u.test(line)) { flushP(); flushL(); continue }
    if (line.trimStart().startsWith('|') && lines[i + 1] !== undefined && /^\s*\|?[\s:|-]*-{3,}[\s:|-]*\|?\s*$/u.test(lines[i + 1]!)) {
      flushP(); flushL()
      const headers = splitTableRow(line), rows: string[][] = []
      let r = i + 2
      while (r < lines.length && lines[r]!.trimStart().startsWith('|')) rows.push(splitTableRow(lines[r++]!))
      const head = `<thead><tr>${headers.map(c => `<th>${renderInline(c)}</th>`).join('')}</tr></thead>`
      const body = rows.length ? `<tbody>${rows.map(row => `<tr>${row.map(c => `<td>${renderInline(c)}</td>`).join('')}</tr>`).join('')}</tbody>` : ''
      output.push(`<div class="table-wrap" tabindex="0"><table>${head}${body}</table></div>`)
      i = r - 1; continue
    }
    const h = line.match(/^(#{1,6})\s+(.+)$/u)
    if (h) {
      flushP(); flushL()
      const lvl = h[1]!.length, txt = h[2] ?? '', idAttr = lvl === 2 ? ` id="${escapeHtml(headingSlug(txt, usedIds))}"` : ''
      output.push(`<h${lvl}${idAttr}>${renderInline(txt)}</h${lvl}>`); continue
    }
    if (/^\s*([-*_])\1\1+\s*$/u.test(line)) { flushP(); flushL(); output.push('<hr>'); continue }
    const ul = line.match(/^\s*[-*+]\s+(.+)$/u), ol = line.match(/^\s*\d+\.\s+(.+)$/u)
    if (ul || ol) {
      flushP(); const ordered = ol !== null
      if (!list || list.ordered !== ordered) { flushL(); list = { items: [], ordered } }
      list.items.push((ol ?? ul)![1] ?? ''); continue
    }
    const cont = line.match(/^\s{2,}(\S.*)$/u)
    if (list && cont && list.items.length > 0) { list.items[list.items.length - 1] += ` ${cont[1]}`; continue }
    if (!line.trim()) { flushP(); flushL(); continue }
    const q = line.match(/^>\s?(.+)$/u)
    if (q) { flushP(); flushL(); output.push(`<blockquote><p>${renderInline(q[1] ?? '')}</p></blockquote>`); continue }
    flushL(); paragraph.push(line.trim())
  }
  flushP(); flushL()
  if (fence) output.push(`<pre><code>${escapeHtml(fence.lines.join('\n'))}</code></pre>`)
  return output.join('\n')
}

function renderDocReport(diagnostics: readonly BunDocsDiagnostic[]): string {
  const items = diagnostics.length === 0 ? '<p>No build notices were reported.</p>'
    : `<ul>${diagnostics.slice().sort(compareDiags).map(n => `<li><code>${escapeHtml(n.source)}${n.line === undefined ? '' : `:${n.line}`}</code> — ${escapeHtml(n.message)}</li>`).join('')}</ul>`
  return ['<h1>Native Bun documentation report</h1>', '<p>The builder renders Markdown and generated TypeScript API pages deterministically.</p>', '<h2>Build notices</h2>', items].join('\n')
}

function renderSitemap(documents: readonly SourceDocument[], outputPath: string): string {
  const groups = new Map<string, SourceDocument[]>()
  for (const d of documents) {
    const g = d.kind === 'typescript-api' ? 'Native TypeScript API' : 'Documentation'
    let list = groups.get(g); if (!list) { list = []; groups.set(g, list) }
    list.push(d)
  }
  const sections = [...groups.entries()].sort(([a], [b]) => compareText(a, b)).map(([name, list]) =>
    [`<h2>${escapeHtml(name)}</h2>`, '<ul>',
      ...list.sort(compareDocs).map(d => `<li><a href="${escapeHtml(relativeHref(outputPath, d.outputPath))}">${escapeHtml(d.title)}</a> <code>${escapeHtml(d.sourcePath)}</code></li>`),
      '</ul>'].join('\n'))
  return ['<h1>Documentation site map</h1>', ...sections].join('\n')
}

function validateOutputDir(p: string): string {
  const n = p.replaceAll('\\', '/')
  if (!n || n.startsWith('/') || n.split('/').includes('..')) throw new BunDocsBuildError(`TypeScript API output directory must be a safe relative path: ${p}`)
  return n.replace(/\/$/u, '')
}

async function safeStat(path: string): Promise<Awaited<ReturnType<typeof stat>> | undefined> {
  try { return await stat(path) } catch (e) { if (isMissingFileError(e)) return undefined; throw e }
}

async function writeOwnedOutput(outDir: string, outPath: string, output: RenderedOutput, dryRun: boolean, ensuredDirs: Set<string>): Promise<BunDocsChange> {
  const path = ownedOutputPath(outDir, outPath)
  let previous: Buffer | undefined
  try { previous = await readFile(path) } catch (e) { if (!isMissingFileError(e)) throw e }
  const next = output.bytes ? Buffer.from(output.bytes.buffer, output.bytes.byteOffset, output.bytes.byteLength) : Buffer.from(output.text ?? '', 'utf8')
  if (previous !== undefined && previous.equals(next)) return { action: 'unchanged', path }
  if (!dryRun) {
    const dir = dirname(path)
    if (!ensuredDirs.has(dir)) { await mkdir(dir, { recursive: true }); ensuredDirs.add(dir) }
    await writeFile(path, next)
  }
  return { action: previous === undefined ? 'created' : 'updated', path }
}

const FAVICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">\n  <rect width="32" height="32" rx="7" fill="#0c0d0f"/>\n  <path d="M9 9l14 14M23 9L9 23" stroke="#60a5fa" stroke-width="3.2" stroke-linecap="round"/>\n</svg>\n`

const DOCS_JS = `(() => {
  const toggle = document.querySelector('[data-nav-toggle]'), sidebar = document.getElementById('docs-sidebar');
  if (toggle && sidebar) {
    const setOpen = (open) => { sidebar.classList.toggle('is-open', open); toggle.setAttribute('aria-expanded', open ? 'true' : 'false'); };
    toggle.addEventListener('click', () => setOpen(!sidebar.classList.contains('is-open')));
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && sidebar.classList.contains('is-open')) { setOpen(false); toggle.focus(); } });
  }
  const form = document.querySelector('[data-docs-search]'), input = form?.querySelector('input[type="search"]'), results = document.getElementById('docs-search-results');
  if (form && input && results) {
    let idx = null;
    const baseUrl = form.getAttribute('data-index-url') || 'assets/search-index.json', rootPrefix = form.getAttribute('data-root-prefix') || '';
    const load = () => (idx ||= fetch(baseUrl).then((r) => (r.ok ? r.json() : [])).catch(() => []));
    const render = (items, query) => {
      results.replaceChildren();
      if (!query) { results.hidden = true; return; }
      const q = query.toLowerCase(), hits = items.filter((i) => i.title.toLowerCase().includes(q) || i.summary.toLowerCase().includes(q) || i.path.toLowerCase().includes(q)).slice(0, 8);
      if (!hits.length) { const p = document.createElement('p'); p.className = 'search-empty'; p.textContent = 'No matching pages.'; results.appendChild(p); }
      else {
        const ul = document.createElement('ul');
        for (const h of hits) {
          const li = document.createElement('li'), a = document.createElement('a'), t = document.createElement('span'), p = document.createElement('span');
          a.href = rootPrefix + h.path; t.className = 'search-hit-title'; t.textContent = h.title; p.className = 'search-hit-path'; p.textContent = h.path;
          a.append(t, p); li.appendChild(a); ul.appendChild(li);
        }
        results.appendChild(ul);
      }
      results.hidden = false;
    };
    form.addEventListener('submit', (e) => e.preventDefault());
    input.addEventListener('input', () => { const q = input.value.trim(); if (!q) { results.hidden = true; return; } void load().then((items) => render(items, input.value.trim())); });
    document.addEventListener('click', (e) => { if (!form.contains(e.target)) results.hidden = true; });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !results.hidden) results.hidden = true;
      if (e.key === '/' && document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'TEXTAREA') { e.preventDefault(); input.focus(); }
    });
  }
  for (const pre of document.querySelectorAll('article pre')) {
    const code = pre.querySelector('code');
    if (!code || !navigator.clipboard) continue;
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'code-copy'; btn.textContent = 'Copy'; btn.setAttribute('aria-label', 'Copy code block');
    let timer;
    btn.addEventListener('click', () => {
      void navigator.clipboard.writeText(code.textContent || '').then(() => {
        btn.textContent = 'Copied'; clearTimeout(timer); timer = setTimeout(() => { btn.textContent = 'Copy'; }, 1600);
      }).catch(() => undefined);
    });
    pre.appendChild(btn);
  }
})();\n`

const DOCS_CSS = `:root { color-scheme: light dark; --bg: #f7f7f8; --surface: #ffffff; --surface-subtle: #eff1f4; --border: #dcdfe4; --border-strong: #c2c8d1; --text: #181a1f; --title: #0d0f12; --muted: #555c68; --accent: #1d4ed8; --accent-hover: #1e40af; --accent-soft: #1d4ed814; --visited: #1e40af; --warn: #b45309; --warn-bg: #fef3c7; --shadow-sm: 0 1px 2px #0000000f; --shadow-md: 0 8px 24px #00000018; --sans: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', system-ui, sans-serif; --mono: ui-monospace, 'SF Mono', Menlo, Consolas, monospace; --header-h: 56px; --sidebar-w: 268px; --r-sm: 6px; --r-md: 10px; }
@media (prefers-color-scheme: dark) { :root { --bg: #0c0d0f; --surface: #14161a; --surface-subtle: #1b1e24; --border: #ffffff17; --border-strong: #ffffff2b; --text: #dce0e6; --title: #f5f7fa; --muted: #98a1b0; --accent: #60a5fa; --accent-hover: #93c5fd; --accent-soft: #60a5fa1a; --visited: #93c5fd; --warn: #f59e0b; --warn-bg: #f59e0b1a; --shadow-sm: 0 1px 2px #00000059; --shadow-md: 0 12px 32px #00000080; } }
* { box-sizing: border-box; }
html { background: var(--bg); color: var(--text); font: 400 16px/1.65 var(--sans); -webkit-font-smoothing: antialiased; }
body { margin: 0; min-height: 100dvh; display: flex; flex-direction: column; overflow-x: clip; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
[tabindex='-1']:focus, [tabindex='-1']:focus-visible { outline: none; }
.skip-link { position: absolute; left: -9999px; top: 8px; z-index: 80; padding: 10px 14px; border-radius: var(--r-sm); background: var(--accent); color: #ffffff; font-weight: 600; text-decoration: none; }
.skip-link:focus { left: 12px; }
.site-header { position: sticky; top: 0; z-index: 40; min-height: var(--header-h); background: color-mix(in srgb, var(--bg) 90%, transparent); -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); }
.site-header__inner { max-width: 1320px; margin: 0 auto; padding: 10px 24px; display: flex; align-items: center; gap: 16px; }
.site-brand { display: inline-flex; align-items: center; gap: 10px; color: var(--title); font-size: 16px; font-weight: 700; letter-spacing: -0.02em; text-decoration: none; white-space: nowrap; }
.site-brand__mark { display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: var(--r-sm); background: var(--title); color: var(--bg); font: 700 13px/1 var(--mono); }
.site-header__links { display: flex; align-items: center; gap: 4px; margin-left: 8px; }
.site-header__links a { padding: 6px 10px; border-radius: var(--r-sm); color: var(--muted); font-size: 14px; font-weight: 500; text-decoration: none; transition: color 120ms, background-color 120ms; }
.site-header__links a:hover { color: var(--title); background: var(--surface-subtle); }
.site-header__links a[aria-current='page'] { color: var(--title); background: var(--accent-soft); font-weight: 600; }
.site-search { position: relative; margin-left: auto; width: min(320px, 100%); }
.site-search input { width: 100%; height: 36px; padding: 0 12px; border: 1px solid var(--border); border-radius: var(--r-sm); background: var(--surface); color: var(--title); font: 400 14px/1.2 var(--sans); }
.site-search input::placeholder { color: var(--muted); }
.site-search input:focus { border-color: var(--accent); }
.search-results { position: absolute; top: calc(100% + 6px); left: 0; right: 0; z-index: 50; max-height: 360px; overflow: auto; background: var(--surface); border: 1px solid var(--border-strong); border-radius: var(--r-md); box-shadow: var(--shadow-md); padding: 6px; }
.search-results ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; }
.search-results a { display: grid; gap: 2px; padding: 8px 10px; border-radius: var(--r-sm); text-decoration: none; color: var(--title); }
.search-results a:hover { background: var(--surface-subtle); }
.search-hit-title { font-size: 14px; font-weight: 600; }
.search-hit-path { font: 400 12px/1.3 var(--mono); color: var(--muted); }
.search-empty { margin: 0; padding: 10px; font-size: 13px; color: var(--muted); }
.nav-toggle { display: none; align-items: center; justify-content: center; min-height: 44px; min-width: 44px; padding: 0 12px; border: 1px solid var(--border); border-radius: var(--r-sm); background: var(--surface); color: var(--title); font: 500 14px/1 var(--sans); cursor: pointer; }
.docs-shell { flex: 1 1 auto; width: 100%; max-width: 1320px; margin: 0 auto; padding: 28px 24px 64px; display: grid; grid-template-columns: var(--sidebar-w) minmax(0, 1fr); gap: 48px; align-items: start; }
.docs-sidebar { position: sticky; top: calc(var(--header-h) + 20px); max-height: calc(100dvh - var(--header-h) - 40px); overflow-y: auto; padding-right: 12px; }
.nav-group { margin: 0 0 20px; }
.nav-group__title { margin: 0 0 8px; padding: 0 10px; font-size: 12px; font-weight: 600; color: var(--muted); }
.nav-group ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; }
.nav-group a { display: block; padding: 6px 10px; border-radius: var(--r-sm); color: var(--text); font-size: 14px; line-height: 1.35; text-decoration: none; overflow-wrap: anywhere; transition: background-color 120ms, color 120ms; }
.nav-group a:hover { background: var(--surface-subtle); color: var(--title); }
.nav-group a[aria-current='page'] { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
.nav-group-fold > summary { cursor: pointer; padding: 6px 10px; font-size: 13px; font-weight: 600; color: var(--muted); border-radius: var(--r-sm); list-style: none; }
.nav-group-fold > summary::-webkit-details-marker { display: none; }
.nav-group-fold > summary::before { content: '▸ '; }
.nav-group-fold[open] > summary::before { content: '▾ '; }
.nav-group-fold > summary:hover { background: var(--surface-subtle); color: var(--title); }
.docs-main { min-width: 0; }
article { max-width: 68ch; }
article h1, article h2, article h3, article h4 { color: var(--title); font-weight: 700; letter-spacing: -0.02em; line-height: 1.25; scroll-margin-top: calc(var(--header-h) + 20px); }
article h1 { font-size: clamp(1.75rem, 3vw, 2.25rem); margin: 0 0 16px; }
article h2 { font-size: 1.35rem; margin: 36px 0 12px; padding-top: 20px; border-top: 1px solid var(--border); }
article h3 { font-size: 1.08rem; margin: 24px 0 8px; }
article p { margin: 0 0 16px; }
article ul, article ol { margin: 0 0 16px; padding-left: 22px; }
article li { margin: 6px 0; }
article a { color: var(--accent); text-decoration: underline; text-underline-offset: 3px; text-decoration-thickness: 1px; }
article a:visited { color: var(--visited); }
article a:hover { color: var(--accent-hover); }
article hr { border: 0; border-top: 1px solid var(--border); margin: 28px 0; }
article blockquote { margin: 0 0 18px; padding: 10px 16px; border-left: 3px solid var(--accent); background: var(--surface-subtle); border-radius: 0 var(--r-sm) var(--r-sm) 0; color: var(--text); }
article blockquote p:last-child { margin-bottom: 0; }
code, pre { font-family: var(--mono); }
code { font-size: 0.875em; padding: 2px 6px; border-radius: 5px; background: var(--surface-subtle); border: 1px solid var(--border); color: var(--title); overflow-wrap: anywhere; }
pre { position: relative; margin: 0 0 20px; padding: 16px 68px 16px 18px; overflow-x: auto; border-radius: var(--r-md); background: var(--surface); border: 1px solid var(--border); box-shadow: var(--shadow-sm); line-height: 1.5; }
pre code { padding: 0; border: 0; background: transparent; font-size: 13.5px; color: var(--text); overflow-wrap: normal; }
.code-copy { position: absolute; top: 8px; right: 8px; padding: 4px 10px; border: 1px solid var(--border); border-radius: var(--r-sm); background: var(--surface-subtle); color: var(--text); font: 500 12px/1.2 var(--sans); cursor: pointer; }
.code-copy:hover { border-color: var(--border-strong); color: var(--title); }
.code-copy:active { transform: translateY(1px); }
.table-wrap { width: 100%; overflow-x: auto; margin: 0 0 20px; border: 1px solid var(--border); border-radius: var(--r-md); background: var(--surface); }
.table-wrap table { width: 100%; min-width: 540px; border-collapse: collapse; font-size: 14px; text-align: left; }
.table-wrap th, .table-wrap td { padding: 10px 14px; border-bottom: 1px solid var(--border); vertical-align: top; }
.table-wrap th { font-weight: 600; color: var(--title); background: var(--surface-subtle); white-space: nowrap; }
.table-wrap tr:last-child td { border-bottom: 0; }
.table-wrap td code { white-space: nowrap; }
.notice { border-left: 3px solid var(--warn); background: var(--warn-bg); border-radius: 0 var(--r-sm) var(--r-sm) 0; padding: 12px 16px; margin: 0 0 18px; }
.unresolved { color: var(--muted); }
.site-footer { border-top: 1px solid var(--border); background: var(--surface); color: var(--muted); font-size: 13px; }
.site-footer__inner { max-width: 1320px; margin: 0 auto; padding: 20px 24px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
.site-footer a { color: var(--muted); text-decoration: none; }
.site-footer a:hover { color: var(--title); text-decoration: underline; }
.site-footer__links { display: flex; flex-wrap: wrap; gap: 16px; }
@media (max-width: 960px) { .docs-shell { grid-template-columns: 1fr; gap: 24px; padding: 20px 16px 48px; } .nav-toggle { display: inline-flex; } .site-header__links { display: none; } .site-header__inner { padding: 8px 16px; gap: 10px; } .site-search { flex: 1 1 auto; width: auto; } .site-search input { height: 44px; font-size: 16px; } .docs-sidebar { display: none; position: static; max-height: none; padding: 14px; border: 1px solid var(--border); border-radius: var(--r-md); background: var(--surface); } .docs-sidebar.is-open { display: block; } .nav-group a, .nav-group-fold > summary { min-height: 44px; display: flex; align-items: center; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; scroll-behavior: auto !important; } .code-copy:active { transform: none !important; } }\n`
