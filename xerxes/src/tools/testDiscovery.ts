// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, readdirSync, realpathSync, statSync } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { readJsonSync } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'

export type TestRunnerKind = 'bun' | 'vitest' | 'jest' | 'pytest' | 'go' | 'cargo'
export interface DiscoverRelatedTestsOptions { readonly maxResults?: number }
export interface RelatedTestsResult {
  readonly relatedTests: readonly string[]; readonly runner?: TestRunnerKind; readonly runnerCommand?: string; readonly hint?: string
}

type LanguageFamily = 'js' | 'python' | 'go' | 'rust'
interface ParsedPackageJson {
  readonly scripts?: Readonly<Record<string, string>>; readonly dependencies?: Readonly<Record<string, string>>; readonly devDependencies?: Readonly<Record<string, string>>
}

const JS_SOURCE_EXTENSIONS = new Set(['.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.mjs', '.cjs'])
const JS_TEST_SUFFIXES = ['.test.ts', '.test.tsx', '.spec.ts', '.spec.tsx', '.test.js', '.test.jsx', '.spec.js', '.spec.jsx', '.test.mts', '.spec.mts', '.test.mjs', '.spec.mjs'] as const
const IGNORED_SCAN_DIRS = new Set(['.git', '.hg', '.svn', 'node_modules', 'dist', 'build', 'out', 'coverage', 'target', '.venv', 'venv', '__pycache__', '.next', '.turbo'])
const BUN_MARKERS = ['bun.lock', 'bun.lockb', 'bunfig.toml'] as const
const PKG_MARKERS: Readonly<Record<LanguageFamily, readonly string[]>> = {
  js: ['package.json', 'tsconfig.json', 'vitest.config.ts', 'bunfig.toml'],
  python: ['pyproject.toml', 'pytest.ini', 'setup.py', 'setup.cfg'],
  go: ['go.mod'], rust: ['Cargo.toml'],
}
const MAX_TEST_DIR_SCAN_FILES = 600
const DEFAULT_MAX_RELATED_TESTS = 8

export function discoverRelatedTests(workspaceRoot: string, changedFilePaths: readonly string[], options: DiscoverRelatedTestsOptions = {}): RelatedTestsResult {
  const maxResults = options.maxResults !== undefined && Number.isInteger(options.maxResults) && options.maxResults > 0 ? options.maxResults : DEFAULT_MAX_RELATED_TESTS
  const canonicalRoot = safeRealpath(resolve(workspaceRoot))
  if (!canonicalRoot || !isDirectorySync(canonicalRoot)) return { relatedTests: [] }

  const found = new Set<string>(), touchedFamilies = new Set<LanguageFamily>()
  const packageRoots = new Set<string>([canonicalRoot]), scanCache = new Map<string, readonly string[]>()

  for (const rawPath of changedFilePaths) {
    if (!rawPath.trim() || rawPath.includes('\0')) continue
    const relPosix = normalizeWorkspaceRelative(canonicalRoot, rawPath)
    if (!relPosix || isTestFilePath(relPosix)) continue
    const family = detectLanguageFamily(relPosix)
    if (!family) continue
    touchedFamilies.add(family)
    const pkgRoot = findNearestPackageRoot(canonicalRoot, relPosix, family)
    packageRoots.add(pkgRoot)
    for (const candidate of candidateTestPathsForSource(canonicalRoot, pkgRoot, relPosix, family, scanCache)) {
      if (found.size >= maxResults) break
      found.add(candidate)
    }
  }

  const relatedTests = [...found].sort((a, b) => a.localeCompare(b)).slice(0, maxResults)
  const primaryFamily = pickPrimaryFamily(relatedTests, touchedFamilies)
  const runnerInfo = primaryFamily === undefined ? undefined : detectTestRunner(canonicalRoot, [...packageRoots], primaryFamily, relatedTests)
  const hint = formatRelatedTestsLine(relatedTests, runnerInfo?.runnerCommand)
  return {
    relatedTests,
    ...(runnerInfo?.runner === undefined ? {} : { runner: runnerInfo.runner }),
    ...(runnerInfo?.runnerCommand === undefined ? {} : { runnerCommand: runnerInfo.runnerCommand }),
    ...(hint === undefined ? {} : { hint }),
  }
}

export const formatRelatedTestsHint = (result: RelatedTestsResult): string | undefined =>
  result.hint ?? formatRelatedTestsLine(result.relatedTests, result.runnerCommand)

const formatRelatedTestsLine = (relatedTests: readonly string[], runnerCommand: string | undefined): string | undefined =>
  relatedTests.length === 0 ? undefined : runnerCommand ? `[related_tests] ${relatedTests.join(', ')} (run: ${runnerCommand})` : `[related_tests] ${relatedTests.join(', ')}`

function detectLanguageFamily(relPosix: string): LanguageFamily | undefined {
  const lower = relPosix.toLowerCase()
  if (lower.endsWith('.d.ts') || lower.endsWith('.d.mts') || lower.endsWith('.d.cts')) return undefined
  const ext = extname(lower)
  return JS_SOURCE_EXTENSIONS.has(ext) ? 'js' : ext === '.py' ? 'python' : ext === '.go' ? 'go' : ext === '.rs' ? 'rust' : undefined
}

export function isTestFilePath(relPosix: string): boolean {
  const lower = relPosix.replaceAll('\\', '/').toLowerCase(), base = basename(lower), segments = lower.split('/')
  if (JS_TEST_SUFFIXES.some(s => lower.endsWith(s)) || segments.includes('__tests__') || lower.endsWith('_test.go')) return true
  if (lower.endsWith('.py') && (base.startsWith('test_') || base.endsWith('_test.py') || base === 'conftest.py')) return true
  return lower.endsWith('.rs') && (segments.includes('tests') || base.endsWith('_test.rs') || base === 'tests.rs')
}

function candidateTestPathsForSource(
  workspaceRoot: string, pkgRoot: string, relPosix: string, family: LanguageFamily, scanCache: Map<string, readonly string[]>,
): string[] {
  const pkgRelPrefix = toPosix(relative(workspaceRoot, pkgRoot))
  const relFromPkg = pkgRelPrefix && relPosix.startsWith(`${pkgRelPrefix}/`) ? relPosix.slice(pkgRelPrefix.length + 1) : relPosix
  const hits: string[] = [], seen = new Set<string>()
  const push = (baseDir: string, candidateRel: string): void => {
    const canonical = safeExistingRegularFileInside(workspaceRoot, resolve(baseDir, candidateRel))
    if (!canonical) return
    const wsRel = toPosix(relative(workspaceRoot, canonical))
    if (!wsRel || wsRel === relPosix || seen.has(wsRel)) return
    seen.add(wsRel); hits.push(wsRel)
  }

  for (const rootDir of pkgRoot === workspaceRoot ? [workspaceRoot] : [pkgRoot, workspaceRoot]) {
    const localRel = rootDir === pkgRoot ? relFromPkg : relPosix
    const dir = dirname(localRel) === '.' ? '' : dirname(localRel), stem = basename(localRel, extname(localRel))
    if (!stem) continue
    const stripped = stripSourcePrefix(dir)

    if (family === 'js' || family === 'python') {
      const isJs = family === 'js', testDirs = isJs ? ['test', 'tests'] : ['tests', 'test']
      const names = isJs
        ? JS_TEST_SUFFIXES.map(s => `${stem}${s}`)
        : (stem === '__init__' && dir ? [`test_${basename(dir)}.py`, `${basename(dir)}_test.py`] : [`test_${stem}.py`, `${stem}_test.py`])
      if (isJs && stem === 'index' && dir) {
        const parent = basename(dir)
        for (const s of JS_TEST_SUFFIXES) {
          push(rootDir, joinPosix(dir, '__tests__', `${parent}${s}`))
          for (const td of testDirs) push(rootDir, joinPosix(td, `${parent}${s}`))
        }
      }
      const mirrorSubdirs = [stripped, dir && dir !== stripped ? dir : '', isJs ? '' : stripFirstSegment(stripped || dir)].filter(Boolean)
      for (const name of names) {
        push(rootDir, joinPosix(dir, name))
        push(rootDir, joinPosix(dir, isJs ? '__tests__' : 'tests', name))
        for (const sub of mirrorSubdirs) for (const td of testDirs) push(rootDir, joinPosix(td, sub, name))
        for (const td of testDirs) push(rootDir, joinPosix(td, name))
      }
      if (stem !== (isJs ? 'index' : '__init__')) {
        const lowerTargets = new Set(names.map(n => n.toLowerCase()))
        for (const folder of isJs ? ['test', 'tests', '__tests__'] : ['tests', 'test']) {
          for (const entry of scanTestDirectory(workspaceRoot, join(rootDir, folder), scanCache)) {
            if (lowerTargets.has(basename(entry).toLowerCase())) push(workspaceRoot, entry)
          }
        }
      }
    } else if (family === 'go') {
      push(rootDir, joinPosix(dir, `${stem}_test.go`)); push(rootDir, joinPosix(dir, `${stem}_internal_test.go`))
      if (stripped) push(rootDir, joinPosix('test', stripped, `${stem}_test.go`))
      push(rootDir, joinPosix('test', `${stem}_test.go`))
    } else {
      const stems = (stem === 'lib' || stem === 'main' || stem === 'mod') && dir && dir !== 'src' ? [basename(dir), stem] : [stem]
      for (const cs of stems) {
        for (const name of [`${cs}.rs`, `test_${cs}.rs`, `${cs}_test.rs`]) push(rootDir, joinPosix('tests', name))
        if (stripped) for (const name of [`${cs}.rs`, `test_${cs}.rs`]) push(rootDir, joinPosix('tests', stripped, name))
        push(rootDir, joinPosix(dir, `${cs}_test.rs`)); push(rootDir, joinPosix(dir, cs, 'tests.rs'))
      }
      if (stem === 'lib' || stem === 'mod') push(rootDir, joinPosix(dir, 'tests.rs'))
    }
  }
  return hits
}

function scanTestDirectory(workspaceRoot: string, testDirAbs: string, cache: Map<string, readonly string[]>): readonly string[] {
  const cached = cache.get(testDirAbs)
  if (cached !== undefined) return cached
  const canonicalDir = safeRealpath(testDirAbs)
  if (!canonicalDir || !isWithinPath(workspaceRoot, canonicalDir) || !isDirectorySync(canonicalDir)) { cache.set(testDirAbs, []); return [] }
  const collected: string[] = [], queue: string[] = [canonicalDir]
  while (queue.length > 0 && collected.length < MAX_TEST_DIR_SCAN_FILES) {
    const current = queue.shift()!
    let entries
    try { entries = readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name)) } catch { continue }
    for (const entry of entries) {
      if (collected.length >= MAX_TEST_DIR_SCAN_FILES) break
      if (entry.name.startsWith('.') || IGNORED_SCAN_DIRS.has(entry.name) || entry.isSymbolicLink()) continue
      const childAbs = join(current, entry.name)
      if (entry.isDirectory()) queue.push(childAbs)
      else if (entry.isFile()) { const rel = toPosix(relative(workspaceRoot, childAbs)); if (rel && !rel.startsWith('..')) collected.push(rel) }
    }
  }
  cache.set(testDirAbs, collected)
  return collected
}

function pickPrimaryFamily(relatedTests: readonly string[], touchedFamilies: ReadonlySet<LanguageFamily>): LanguageFamily | undefined {
  const first = relatedTests[0]?.toLowerCase()
  if (first !== undefined) return first.endsWith('.go') ? 'go' : first.endsWith('.py') ? 'python' : first.endsWith('.rs') ? 'rust' : 'js'
  for (const pref of ['js', 'python', 'go', 'rust'] as const) if (touchedFamilies.has(pref)) return pref
  return undefined
}

function detectTestRunner(
  workspaceRoot: string, packageRoots: readonly string[], family: LanguageFamily, relatedTests: readonly string[],
): { readonly runner: TestRunnerKind; readonly runnerCommand: string } | undefined {
  const searchDirs = [...new Set([...packageRoots, workspaceRoot])]
  const argsSuffix = relatedTests.length > 0 ? ` ${relatedTests.join(' ')}` : ''
  const run = (runner: TestRunnerKind, runnerCommand: string) => ({ runner, runnerCommand })

  if (family === 'js') {
    for (const dir of searchDirs) {
      if (hasAnyFile(dir, ['vitest.config.ts', 'vitest.config.mts', 'vitest.config.js', 'vitest.config.mjs'])) return run('vitest', `vitest run${argsSuffix}`)
      const pkg = readPackageJson(dir)
      if (pkg) {
        const script = pkg.scripts?.test ?? ''
        if (/\bvitest\b/.test(script) || hasDep(pkg, 'vitest')) return run('vitest', `vitest run${argsSuffix}`)
        if (/\bbun\s+test\b/.test(script) || hasAnyFile(dir, BUN_MARKERS)) return run('bun', `bun test${argsSuffix}`)
        if (/\bjest\b/.test(script) || hasDep(pkg, 'jest') || hasAnyFile(dir, ['jest.config.js', 'jest.config.ts', 'jest.config.mjs', 'jest.config.cjs'])) return run('jest', `npx jest${argsSuffix}`)
        if (hasDep(pkg, '@types/bun') || hasDep(pkg, 'bun-types')) return run('bun', `bun test${argsSuffix}`)
      }
      if (hasAnyFile(dir, BUN_MARKERS)) return run('bun', `bun test${argsSuffix}`)
    }
    return run('bun', `bun test${argsSuffix}`)
  }
  if (family === 'python') {
    return searchDirs.some(d => hasAnyFile(d, ['pyproject.toml', 'pytest.ini', 'setup.cfg', 'tox.ini', 'conftest.py', 'requirements.txt', 'setup.py'])) || relatedTests.length > 0
      ? run('pytest', `pytest${argsSuffix}`) : undefined
  }
  if (family === 'go') {
    if (!searchDirs.some(d => hasAnyFile(d, ['go.mod', 'go.work'])) && relatedTests.length === 0) return undefined
    if (relatedTests.length === 0) return run('go', 'go test ./...')
    const pkgDirs = [...new Set(relatedTests.map(p => { const d = dirname(p); return d === '.' ? '.' : `./${d}` }))]
    return run('go', `go test ${pkgDirs.join(' ')}`)
  }
  if (!searchDirs.some(d => hasAnyFile(d, ['Cargo.toml'])) && relatedTests.length === 0) return undefined
  if (relatedTests.length === 1) {
    const single = relatedTests[0]!, segments = single.split('/')
    if (segments.indexOf('tests') === segments.length - 2) return run('cargo', `cargo test --test ${basename(single, '.rs')}`)
  }
  return run('cargo', 'cargo test')
}

function readPackageJson(dir: string): ParsedPackageJson | undefined {
  const pkgPath = join(dir, 'package.json')
  if (!isRegularFileSync(pkgPath)) return undefined
  const raw = readJsonSync(pkgPath)
  return isRecord(raw) ? (raw as ParsedPackageJson) : undefined
}
const hasDep = (pkg: ParsedPackageJson, name: string): boolean => Boolean(pkg.devDependencies?.[name] ?? pkg.dependencies?.[name])
const hasAnyFile = (dir: string, names: readonly string[]): boolean => names.some(n => existsSync(join(dir, n)))
function findNearestPackageRoot(workspaceRoot: string, relPosix: string, family: LanguageFamily): string {
  const markers = PKG_MARKERS[family]
  let current = dirname(resolve(workspaceRoot, relPosix))
  while (isWithinPath(workspaceRoot, current)) {
    if (hasAnyFile(current, markers)) return current
    const parent = dirname(current)
    if (current === workspaceRoot || parent === current) break
    current = parent
  }
  return workspaceRoot
}
const stripSourcePrefix = (dir: string): string => { const s = dir ? dir.split('/') : []; return s[0] === 'src' || s[0] === 'lib' || s[0] === 'app' ? s.slice(1).join('/') : dir }
const stripFirstSegment = (dir: string): string => { const i = dir.indexOf('/'); return i < 0 ? '' : dir.slice(i + 1) }
const joinPosix = (...parts: readonly string[]): string => parts.filter(Boolean).join('/')
function normalizeWorkspaceRelative(workspaceRoot: string, candidate: string): string | undefined {
  const lexical = isAbsolute(candidate) ? resolve(candidate) : resolve(workspaceRoot, candidate)
  if (!isWithinPath(workspaceRoot, lexical)) return undefined
  const rel = toPosix(relative(workspaceRoot, lexical))
  return !rel || rel === '.' || rel.startsWith('..') ? undefined : rel
}
function safeExistingRegularFileInside(workspaceRoot: string, candidateAbs: string): string | undefined {
  if (!isWithinPath(workspaceRoot, candidateAbs)) return undefined
  const canonical = safeRealpath(candidateAbs)
  return canonical && isWithinPath(workspaceRoot, canonical) && isRegularFileSync(canonical) ? canonical : undefined
}
const safeRealpath = (target: string): string | undefined => { try { return realpathSync.native(target) } catch { return undefined } }
const isRegularFileSync = (target: string): boolean => { try { return statSync(target).isFile() } catch { return false } }
const isDirectorySync = (target: string): boolean => { try { return statSync(target).isDirectory() } catch { return false } }
const isWithinPath = (root: string, candidate: string): boolean => { const r = relative(root, candidate); return r === '' || (!r.startsWith(`..${sep}`) && r !== '..' && !isAbsolute(r)) }
const toPosix = (value: string): string => (sep === '/' ? value : value.replaceAll('\\', '/'))
