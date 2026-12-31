// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants } from 'node:fs'
import { lstat, open, opendir, readlink, realpath } from 'node:fs/promises'
import { join, posix, relative, resolve, sep } from 'node:path'
import {
  FACTORY_COMMAND_LENGTH, FACTORY_MAX_CHECKS, FACTORY_MAX_EDITS, factoryArgv, pythonCheck, factoryProposalText, isFactoryProposal, isFactoryTitle, parseFactoryBrief,
  checkFolder, validateFactoryBrief, type FactoryBrief, type FactoryCheck, type FactoryEvidence, type FactoryRun, factoryPathKey, isFactoryEdit,
} from '../client/factory.js'
import { runGit } from '../core/git.js'
import { isRecord } from '../core/parse.js'
import type { AgentWorkspaceReview } from '../runtime/subagentWorktrees.js'
import { CHECK_PATH, checkExecutable, checkProblem, SYSTEM_SANDBOX_HOST } from '../security/commandSandbox.js'
import { redactString } from '../security/redact.js'
import { isEnoent } from '../tools/pathSafety.js'
import { ignoredTargets } from './factoryCarry.js'
import { factoryJson } from './factoryJson.js'
import { sanitizeTitle } from './titleGenerator.js'

export const editsFormat = `Existing tests, manifests, lockfiles, build scripts and runner settings are locked for the builder unless the owner approves them. Add "edits":["exact/path/one","exact/path/two"] to the JSON object with every existing one that the work must change, for example a manifest that needs a new feature flag or an existing test file that needs new cases or outdated expectations corrected. A new dependency, crate or version in Cargo.toml also changes Cargo.lock, so list both. Prefer new test files. Leave "edits" out when none are needed. New files need no entry, and that includes manifests and settings in a folder that does not exist yet. Never list folders, patterns, .git, .github, .env files or agent instructions. A new dependency that is not already installed cannot be downloaded.`

export const briefFormat = `Return just a JSON object {"title":"...","outcome":"...","scope":"...","constraints":"...","checks":[{"description":"user-visible result or invariant","command":"bun test"}]}. Give the task a specific plain-text title in the user's language (up to 5 words and 60 characters, no markup, secrets, personal details or paths). Use the project's actual offline test runner. Dependencies already installed in the project (node_modules, .venv, Cargo and Go packages) are available read-only. There are no setup scripts, installs or network. Checks see it read-only and may write only to the temporary folder (TMPDIR, or CARGO_TARGET_TMPDIR in Rust tests). Prefer focused tests. Omit constraints or leave them empty if none apply. Include 1–${FACTORY_MAX_CHECKS} unique checks, up to ${FACTORY_COMMAND_LENGTH} characters per command. No shell, operators, environment changes, installs, runner overrides, paths outside the project or inline scripts. Supported: bun/npm/pnpm/yarn test or run test/check/lint/verify/build/typecheck/validate/smoke (including script suffixes), vitest run, jest, cargo test/check/clippy [-p crate] (clippy may end with -- -D warnings), go test, make test/check, tsc --noEmit, swift build, swift test [--filter Name], a project in its own folder with swift test --package-path app, cargo test --manifest-path app/Cargo.toml, npm --prefix app test or run test, pnpm --dir app test, yarn --cwd app test or bun run --cwd app test (the option comes right after the action for swift, cargo and bun, and right after the program for the others), pytest [paths] [-k name] [-m marker] [-x] [-q], python -m pytest/unittest, ruff check [paths], mypy [paths], and uv run before pytest, ruff or mypy. Focus tests with relative paths or names. Quote arguments containing spaces, for example bun test 'tests/user controls.test.ts' -t 'moves focus' --only-failures. Use literal text for -t or --test-name-pattern, not regex. Only use scripts defined in package.json. Keep each field concise.`

// Inspect data only. Do not start a package manager, follow a manifest symlink,
// or run project setup just to probe a check.
async function packageScripts(root: string): Promise<Record<string, unknown> | undefined> {
  const file = await open(join(root, 'package.json'), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK).catch(error => {
    if (error?.code === 'ENOENT') return undefined
    throw new Error('Cannot safely read package.json in the isolated checkout.')
  })
  if (!file) return
  try {
    const info = await file.stat()
    if (!info.isFile() || info.nlink !== 1 || info.size > 1_048_576) throw new Error('Expected a regular package.json up to 1 MiB.')
    const manifest: unknown = JSON.parse(await file.readFile('utf8'))
    if (isRecord(manifest) && isRecord(manifest.scripts)) return manifest.scripts
  } finally { await file.close() }
}

// Before approval we have only the owner's working tree. An ignored
// package.json will not be present in the build or replay.
async function ignoredAtCapture(root: string, path: string): Promise<boolean> {
  const { exitCode } = await runGit(['-c', 'core.fsmonitor=false', 'check-ignore', '-q', '--', path], {
    cwd: root, env: { GIT_OPTIONAL_LOCKS: '0' }, allowNonZero: true, timeoutMs: 5000,
  })
  if (exitCode !== 0 && exitCode !== 1) throw new Error('Cannot check which files will be available in the isolated checkout.')
  return exitCode === 0
}

export async function unavailableFactoryCheck(root: string, brief: FactoryBrief, source: 'workspace' | 'checkout' = 'checkout'): Promise<string | undefined> {
  const known = new Map<string, Record<string, unknown>>()
  for (const { command } of brief.checks) {
    const argv = factoryArgv(command), placed = argv && checkFolder(argv), folder = placed?.folder ?? '', [runner, action, name] = placed?.argv ?? argv ?? []
    if (!argv || !runner) return 'Choose a supported offline verification command.'
    // The build creates this folder. Until then the check can only fail.
    if (folder && !await lstat(join(root, folder)).catch(() => undefined)) continue
    // The owner lets the build write this manifest, so what it lacks now is part of the work.
    const planned = (path: string) => factoryEdits(brief).some(edit => pathKey(edit) === pathKey(path))
    const problem = checkProblem(SYSTEM_SANDBOX_HOST, root, argv)
    if (problem && !(problem.manifest && planned(problem.manifest))) return problem.missing
    if (problem) continue
    if (runner === 'cargo' && !folder && !planned('Cargo.lock') && !await lstat(join(root, 'Cargo.lock')).catch(() => undefined)) {
      return 'This project has no Cargo.lock yet, and a check cannot create one. Run cargo generate-lockfile in it once, then try again.'
    }
    if (!['bun', 'npm', 'pnpm', 'yarn'].includes(runner) || (runner === 'bun' && action === 'test')) continue
    const manifest = folder ? `${folder}/package.json` : 'package.json'
    if (planned(manifest)) continue
    const scripts = known.get(folder) ?? (source === 'workspace' && await ignoredAtCapture(root, manifest) ? {} : await packageScripts(join(root, folder)) ?? {})
    known.set(folder, scripts)
    const key = action === 'run' ? name! : 'test'
    const script = scripts[key]
    if (typeof script !== 'string' || !script.trim()) return `No “${key}” script in the isolated checkout’s ${manifest}. Choose a defined script or a direct test command.`
    // Only diagnose a known, direct dependency. Unknown or compound scripts
    // still require an actual sandbox receipt, never a guess about success.
    const tool = /^\s*(vitest|jest|tsc|eslint|vite|mocha|tsx)(?:\s|$)/.exec(script)?.[1]
    if (tool && !Bun.which(tool, { PATH: CHECK_PATH })) {
      // Installed dependencies are copied into the build, so the owner's own copy counts before approval.
      if ((await Promise.all([folder, ''].map(at => Bun.file(join(root, at, 'node_modules/.bin', tool)).exists()))).some(Boolean)) continue
      return `${tool} is missing from the isolated checkout. Install the project’s dependencies, then try again.`
    }
  }
}

/** Only small files are read for the scripts they name. */
const GATE_READ_BYTES = 1_048_576
/** Beyond this much content, size and change times stand in for it. The builder's file tools always move them. */
const GATE_TOTAL_BYTES = 256 * GATE_READ_BYTES
const GATE_MAX_FILES = 8_192
const GATE_MAX_ENTRIES = 32_768
const GATE_MAX_DEPTH = 64
const GATE_MAX_PATH = 4_096
const SCAN_EXCLUDED = new Set(['.git', '.hg', '.svn', '.xerxes', 'node_modules', '.venv', 'venv', 'target', 'dist', 'coverage'])
const CONTROL_FILES = new Set([
  'package.json', 'bunfig.toml', 'bun.lock', 'bun.lockb', 'package-lock.json', 'npm-shrinkwrap.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml', 'yarn.lock',
  'makefile', 'gnumakefile', 'cargo.toml', 'cargo.lock', 'build.rs', 'rust-toolchain', 'rust-toolchain.toml', 'go.mod', 'go.sum', 'go.work', 'go.work.sum',
  '.npmrc', '.yarnrc', '.yarnrc.yml', '.babelrc', '.mocharc', '.swcrc', '.eslintrc', '.taprc',
  'pyproject.toml', 'setup.cfg', 'setup.py', 'pytest.ini', '.pytest.ini', 'pytest.toml', '.pytest.toml', 'tox.ini', 'uv.lock', 'conftest.py',
  'package.swift', 'package.resolved', 'mypy.ini', '.mypy.ini', 'ruff.toml', '.ruff.toml',
  // Python loads these names on its own, or in place of the runner.
  'sitecustomize.py', 'usercustomize.py', 'pytest.py', 'unittest.py',
])
const CONTROL_DIRS = new Set(['scripts', '.cargo', '.config'])
const TEST_DIR = /^(?:__tests__|tests?|specs?)$/
const TEST_SUPPORT = /^(?:__fixtures__|__mocks__|__snapshots__|fixtures|mocks|setup|support)$/
const PYTHON_TEST = /^(?:test_.*|.*_test|tests?)\.py$/
const JS_TEST = /(?:^|[._-])(?:test|spec)\.[cm]?[jt]sx?$/
const PROJECT_CONFIG = /^(?:tsconfig|jsconfig)(?:\..+)?\.json$|^(?:\.?(?:vitest|vite|jest|babel|eslint|mocha|tap|cypress|playwright|webpack|rollup|biome|swc))(?:(?:\.[\w-]+)*\.config\.|\.setup\.|rc\.|\.json$|\.ya?ml$)/
const SETUP_FILE = /^(?:test[-_.]?setup|setup[-_.]?tests|setup[-_.]?files|setup|preload|global[-_.]?(?:setup|teardown))\.[cm]?[jt]sx?$/

function isFactoryCheckControlName(name: string): boolean {
  const key = name.normalize('NFKC').toLowerCase().replace(/[. ]+$/, '')
  return CONTROL_FILES.has(key) || key === '.env' || key.startsWith('.env.') || PROJECT_CONFIG.test(key) || SETUP_FILE.test(key)
    || /\.(?:mk|config\.toml)$/.test(key)
}

/** Deny creation as well as edits to recognizable runner controls. */
export function isFactoryCheckControlPath(path: string): boolean {
  return path.split('/').some(part => CONTROL_DIRS.has(part.normalize('NFKC').toLowerCase().replace(/[. ]+$/, '')) || isFactoryCheckControlName(part))
}

const pathKey = (path: string): string => path.split('/').map(factoryPathKey).join('/')

/** The locked files this build may change. Cargo rewrites the lockfile of a manifest that
 * changed, and its workspace's, so approving the manifest approves those. */
export function factoryEdits({ edits = [] }: Pick<FactoryBrief, 'edits'>): string[] {
  return [...new Set(edits.flatMap(path => {
    const parts = path.split('/')
    return parts.at(-1) === 'Cargo.toml' ? [path, ...parts.map((_part, i) => [...parts.slice(0, i), 'Cargo.lock'].join('/'))] : [path]
  }))]
}

/** Every folder the project already had, including the owner's uncommitted ones when their tree is given.
 * Undefined when Git cannot say, and then nothing counts as new. */
export async function factoryFolders(root: string, tree = 'HEAD'): Promise<ReadonlySet<string> | undefined> {
  const { exitCode, stdout } = await runGit(['ls-tree', '-r', '-d', '--name-only', '-z', tree], { cwd: root, allowNonZero: true, timeoutMs: 30_000 })
  return exitCode === 0 ? new Set(stdout.split('\0').filter(Boolean).map(pathKey)) : undefined
}

/** A manifest or setting in a folder this build creates belongs to the new code. No
 * existing check reads it. Hidden folders are different: tools look for those by name. */
export function inNewFolder(path: string, folders: ReadonlySet<string> | undefined): boolean {
  const parts = pathKey(path).split('/')
  if (!folders || parts.some(part => part.startsWith('.'))) return false
  return parts.slice(0, -1).some((_part, i) => !folders.has(parts.slice(0, i + 1).join('/')))
}

function gateTestPath(path: string): boolean {
  const segments = path.toLowerCase().split('/')
  const name = segments.pop() ?? ''
  return JS_TEST.test(name) || PYTHON_TEST.test(name) || /(?:_test\.go|\.snap)$/.test(name) || segments.includes('__tests__')
    || (segments.some(part => TEST_DIR.test(part)) && (/\.(?:rs|py|swift|[cm]?[jt]sx?)$/.test(name) || segments.some(part => TEST_SUPPORT.test(part))))
}

function explicitCheckPaths(argv: readonly string[]): string[] {
  const placed = checkFolder(argv)
  if (placed) return explicitCheckPaths(placed.argv).map(path => `${placed.folder}/${path}`)
  const [runner, action, ...args] = argv, python = pythonCheck(argv)
  if (python) {
    if (python.tool !== 'pytest' && python.tool !== 'unittest') return []
    return python.args.flatMap((arg, index) => {
      if (arg.startsWith('-') || arg === '.' || arg === 'discover' || ['-k', '-m'].includes(python.args[index - 1] ?? '')) return []
      const path = arg.split('::')[0]!.replace(/^\.\//, '').replace(/\/$/, '')
      return [python.tool === 'unittest' && !path.endsWith('.py') && !path.includes('/') && !['-s', '-t'].includes(python.args[index - 1] ?? '') ? `${path.replaceAll('.', '/')}.py` : path]
    })
  }
  if (runner === 'make' || runner === 'tsc' || runner === 'swift') return []
  if (runner === 'cargo') {
    const index = args.indexOf('--test')
    return index === -1 ? [] : [`tests/${args[index + 1]}.rs`]
  }
  const targets = runner === 'jest' ? [action ?? '', ...args] : action === 'run' && runner !== 'vitest' ? args.slice(1) : args
  const paths: string[] = []
  for (let i = 0; i < targets.length; i++) {
    const value = targets[i]!
    if (['-t', '-run', '--test-name-pattern', '--testNamePattern', '--timeout'].includes(value)) { i++; continue }
    if (value.startsWith('-') || value === '.' || value === './...') continue
    paths.push(value.replace(/^\.\//, '').replace(/(?:\/\.\.\.|\/)$/, ''))
  }
  return paths
}

function gatePathParts(path: string): string[] {
  const parts = path.split('/')
  if (path.length > GATE_MAX_PATH || parts.length > GATE_MAX_DEPTH || /[\\:\0\r\n]/.test(path)
      || parts.some(part => !part || part === '.' || part === '..')) throw new Error('Invalid path in factory check inventory.')
  return parts
}

/** For a link, `real` is the file or folder of this checkout it leads to. One that leads elsewhere is only known by its address. */
async function gatePathKind(root: string, path: string): Promise<'directory' | 'file' | 'missing' | { readonly link: string; readonly real?: string }> {
  const parts = gatePathParts(path)
  let absolute = root
  for (const [index, part] of parts.entries()) {
    absolute = join(absolute, part)
    const info = await lstat(absolute).catch(error => { if (!isEnoent(error)) throw error })
    if (!info) return 'missing'
    if (info.isSymbolicLink()) {
      const real = await realpath(join(root, path)).catch(() => undefined), link = await readlink(absolute)
      return { link, ...(real?.startsWith(root + sep) ? { real: relative(root, real).split(sep).join('/') } : {}) }
    }
    if (!info.isDirectory()) {
      if (index !== parts.length - 1 || !info.isFile() || info.nlink !== 1) throw new Error('Factory check entrypoints must be regular files without aliases.')
      return 'file'
    }
  }
  return 'directory'
}

// Resolve obvious local entrypoints without running or interpreting shell code.
// Arbitrary interpolation, transitive imports and runner-specific config DSLs
// are deliberately not evaluated inside the host.
function literalGateReferences(path: string, bytes: Uint8Array): string[] {
  const name = posix.basename(path).toLowerCase()
  if (!['package.json', 'bunfig.toml', 'makefile', 'gnumakefile'].includes(name) && !name.endsWith('.mk')) return []
  const source = new TextDecoder().decode(bytes)
  const refs: string[] = []
  const add = (value: unknown) => {
    if (typeof value !== 'string' || !/^[\p{L}\p{N}_ ./-]+$/u.test(value) || posix.isAbsolute(value)) return
    const relative = posix.normalize(posix.join(posix.dirname(path), value))
    if (relative === '..' || relative.startsWith('../') || relative === '.') return
    refs.push(relative)
  }
  const scripts = new Map<string, string>()
  const commands = new Set<string>()
  if (name === 'bunfig.toml') {
    let data: unknown
    try { data = Bun.TOML.parse(source) } catch { return [] }
    if (isRecord(data)) {
      for (const config of [data, data.test]) {
        if (!isRecord(config)) continue
        const refs = config.preload
        for (const value of Array.isArray(refs) ? refs : [refs]) add(value)
      }
    }
  } else if (name === 'package.json') {
    let data: unknown
    try { data = JSON.parse(source) } catch { return [] }
    if (isRecord(data) && isRecord(data.scripts)) {
      for (const [key, value] of Object.entries(data.scripts)) {
        if (typeof value !== 'string') continue
        scripts.set(key, value)
        if (/^(?:pre|post)?(?:test|check|lint|verify|build|typecheck|validate|smoke)[-:\w.]*$/.test(key)) commands.add(value)
      }
    }
  } else {
    for (const line of source.split('\n')) if (line.startsWith('\t')) commands.add(line.replace(/^\t[@+\-]*/, ''))
  }
  for (const command of commands) {
    for (const match of command.matchAll(/(?:^|[;&|])\s*(?:(?:bun(?:x|\s+run)?|node|(?:ba|z|fi)?sh|tsx|ts-node|(?:npm|pnpm|yarn)\s+run)\s+)?(?:"([^"\n]+)"|'([^'\n]+)'|([^\s"';&|]+))/g)) {
      const value = match[1] ?? match[2] ?? match[3] ?? ''
      const script = scripts.get(value)
      if (script !== undefined) commands.add(script)
      if (/\.(?:[cm]?[jt]sx?|sh|bash|zsh|fish|cmd|bat|ps1)$/.test(value)) add(value)
    }
  }
  return refs
}

/** No runner or setup script is executed. Recheck with the initial protected
 * inventory: newly added regression tests may run, but newly added runner
 * controls and any change to an original entrypoint invalidate the digest.
 * This freezes entrypoints, not their transitive imports or code under test. */
export async function freezeFactoryChecks(root: string, brief: FactoryBrief, existingPaths?: readonly string[], tree?: string): Promise<{ protectedPaths: readonly string[]; digest: string }> {
  const validated = parseFactoryBrief(brief)
  if (!validated) throw new Error('Choose a supported offline verification command.')
  const recheck = existingPaths !== undefined
  if (recheck && (!Array.isArray(existingPaths) || existingPaths.length > GATE_MAX_FILES)) throw new Error('Invalid factory check inventory.')
  const originals = new Set(existingPaths)
  for (const path of originals) {
    if (typeof path !== 'string') throw new Error('Invalid path in factory check inventory.')
    gatePathParts(path)
  }
  const absolute = resolve(root)
  if (!(await lstat(absolute)).isDirectory()) throw new Error('Factory checks need a real checkout directory, not an alias.')
  const canonical = await realpath(absolute)
  const definitions = validated.checks.map(check => [check.description, factoryArgv(check.command)!] as const)
  // Files the owner unlocked are free to change, so they cannot be part of the fingerprint.
  const gateKey = pathKey
  const unlocked = new Set(factoryEdits(validated).map(gateKey)), folders = await factoryFolders(canonical, tree)
  const selected = new Set([...originals].filter(path => !unlocked.has(gateKey(path))))
  const add = (path: string) => {
    gatePathParts(path)
    if (unlocked.has(gateKey(path)) || (recheck && !originals.has(path) && inNewFolder(path, folders))) return
    selected.add(path)
    if (selected.size > GATE_MAX_FILES) throw new Error('Factory check inventory exceeds the file limit.')
  }
  for (const [, argv] of definitions) {
    for (const path of explicitCheckPaths(argv)) {
      const kind = await gatePathKind(canonical, path)
      if (!recheck && (kind === 'file' || typeof kind === 'object')) add(path)
    }
  }
  let scanned = 0
  const walk = async (prefix: string, depth: number, everything = false): Promise<void> => {
    if (depth >= GATE_MAX_DEPTH) throw new Error('Factory check inventory exceeds the directory depth limit.')
    const directory = join(canonical, prefix)
    if (await realpath(directory) !== directory) throw new Error('Factory check inventory cannot follow directory aliases.')
    for await (const entry of await opendir(directory)) {
      if (++scanned > GATE_MAX_ENTRIES) throw new Error('Factory check inventory exceeds the directory scan limit.')
      if (SCAN_EXCLUDED.has(entry.name.toLowerCase())) continue
      const path = prefix ? `${prefix}/${entry.name}` : entry.name
      const control = everything || isFactoryCheckControlPath(path)
      const test = gateTestPath(path)
      if (entry.isDirectory()) {
        if (isFactoryCheckControlName(entry.name)) add(path)
        await walk(path, depth + 1, everything)
      } else if (control || (!recheck && (test || (entry.isSymbolicLink() && TEST_DIR.test(entry.name.toLowerCase()))))) add(path)
    }
  }
  await walk('', 0)
  // An ignored lockfile is cargo's own. It is never part of the project or of the patch.
  for (const path of await ignoredTargets(canonical, [...selected].filter(path => path.split('/').at(-1) === 'Cargo.lock'), tree)) selected.delete(path)

  const hash = new Bun.CryptoHasher('sha256').update(JSON.stringify(['factory-checks-v1', definitions, ...(unlocked.size ? [[...unlocked].sort()] : [])]))
  const fingerprints = new Map<string, readonly unknown[]>()
  let bytes = 0
  for (const path of selected) {
    const kind = await gatePathKind(canonical, path)
    if (typeof kind === 'object') {
      fingerprints.set(path, [path, 'link', kind.link, kind.real ?? null])
      if (kind.real === undefined || recheck) continue
      // What the link leads to decides the check just as much.
      const target = await gatePathKind(canonical, kind.real)
      if (target === 'file') add(kind.real)
      else if (target === 'directory' && !kind.real.split('/').some(part => SCAN_EXCLUDED.has(part.toLowerCase()))) {
        // A linked test or settings folder is one under both names. A link to ordinary source is not.
        const name = path.split('/').at(-1)!.toLowerCase()
        await walk(kind.real, kind.real.split('/').length, TEST_DIR.test(name) || TEST_SUPPORT.test(name) || CONTROL_DIRS.has(name) || isFactoryCheckControlName(name))
      }
      continue
    }
    if (kind !== 'file') { fingerprints.set(path, [path, kind]); continue }
    const file = await open(join(canonical, path), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
    try {
      const info = await file.stat()
      if (!info.isFile() || info.nlink !== 1) throw new Error('Factory check entrypoints must be regular files without aliases.')
      if (bytes + info.size > GATE_TOTAL_BYTES) {
        fingerprints.set(path, [path, info.mode & 0o777, 'stat', info.size, info.mtimeMs, info.ctimeMs, info.ino])
        continue
      }
      // A small file is kept whole. A large one passes through in pieces.
      const small = info.size <= GATE_READ_BYTES, digest = new Bun.CryptoHasher('sha256'), buffer = new Uint8Array(small ? info.size + 1 : GATE_READ_BYTES)
      let count = 0
      while (count <= info.size) {
        const at = small ? count : 0
        const { bytesRead } = await file.read(buffer, at, buffer.length - at, count)
        if (bytesRead === 0) break
        digest.update(buffer.subarray(at, at + bytesRead))
        count += bytesRead
      }
      if (count !== info.size) throw new Error('Factory check entrypoint changed while being read.')
      bytes += count
      fingerprints.set(path, [path, info.mode & 0o777, digest.digest('hex')])
      if (small) for (const reference of literalGateReferences(path, buffer.subarray(0, count))) add(reference)
    } finally { await file.close() }
  }
  const protectedPaths = [...selected].sort()
  for (const path of protectedPaths) hash.update(JSON.stringify(fingerprints.get(path)))
  return { protectedPaths, digest: hash.digest('hex') }
}

function objectAnswer(text: string): unknown {
  const json = text.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '')
  try { return JSON.parse(json) } catch { return undefined }
}

const sensitiveAssignment = /(?:token|secret|authorization|cookie|(?:api|private)[_-]?key|password)["']?\s*[:=]|\bbearer\s+\S+/i

export function factoryTaskTitle(source: string): string | undefined {
  // Redact the whole input before clipping: a cut-off credential may no longer match.
  if (sensitiveAssignment.test(source)) return
  if (/(?:^|\s)(?:~?\/|[a-z]:\\)/i.test(source)) return
  const title = sanitizeTitle(redactString(source).replace(/[ \t]+/g, ' '))
  return isFactoryTitle(title) ? title : undefined
}

function proposalField(value: unknown, limit: number): string {
  if (!factoryProposalText(value, limit) || sensitiveAssignment.test(value)) return ''
  const safe = redactString(value)
  return safe.length <= limit ? safe : ''
}

/** What the agents may count on. Without this they plan checks that cannot start here. */
export function hostFacts(host = SYSTEM_SANDBOX_HOST): string {
  const has = (name: string) => checkExecutable(host, name) !== null
  const [here, missing] = [['bun', 'node', 'npm', 'pnpm', 'yarn', 'cargo', 'go', 'python3', 'uv', 'swift', 'make']].flatMap(all => [all.filter(has), all.filter(name => !has(name))]) as [string[], string[]]
  return [`Installed on this computer: ${here.join(', ')}.${missing.length ? ` Not installed: ${missing.join(', ')}.` : ''}`,
    host.platform === 'darwin' && has('swift') ? 'Swift checks use Apple’s command line tools: SwiftUI, AppKit, Charts and Swift Testing ("import Testing") work. XCTest, xcodebuild, asset catalogs and storyboards do not.' : ''].filter(Boolean).join(' ')
}

/** One command can prove several results. List it once with all of them. */
function mergeChecks(checks: unknown): unknown {
  if (!Array.isArray(checks)) return checks
  const merged: unknown[] = [], seen = new Map<string, number>()
  for (const check of checks) {
    const key = isRecord(check) && typeof check.command === 'string' && typeof check.description === 'string' ? check.command.trim().replace(/\s+/g, ' ') : ''
    const at = key ? seen.get(key) : undefined
    if (at === undefined) { if (key) seen.set(key, merged.length); merged.push(check); continue }
    const first = merged[at] as { description: string }, both = `${first.description.trim().replace(/[.;]$/, '')}; ${(check as { description: string }).description.trim()}`
    if (both.length > 600) { merged.push(check); continue }
    merged[at] = { ...first, description: both }
  }
  return merged
}

export function plannerProposal(text: string): { brief?: FactoryBrief; proposal?: FactoryBrief; title?: string; error?: string } {
  const raw = factoryJson(text)
  if (!isRecord(raw)) return { error: 'The planner did not return a JSON brief. Retry the planner.' }
  // An unusable entry only means that file stays locked. It is not a reason to lose the whole brief.
  const { edits: listed, ...fields } = raw
  const edits = Array.isArray(listed) ? [...new Set(listed.map(path => typeof path === 'string' ? path.trim().replace(/^\.\//, '') : path).filter(isFactoryEdit))].slice(0, FACTORY_MAX_EDITS) : []
  const answer: Record<string, unknown> = { ...fields, ...('checks' in fields ? { checks: mergeChecks(fields.checks) } : {}), ...(edits.length ? { edits } : {}) }
  const { brief, problem } = validateFactoryBrief(answer)
  const proposed = typeof answer.title === 'string' && answer.title.length <= 256 ? factoryTaskTitle(answer.title) : undefined
  if (brief) {
    const title = proposed ?? factoryTaskTitle(brief.outcome)
    return { brief, ...(title ? { title } : {}) }
  }
  // Never truncate a command or drop a bad row to produce an executable brief.
  // If sanitizing alone would make it valid (e.g. wrong-type constraints), retry instead.
  const checks = Array.isArray(answer.checks) && answer.checks.length <= FACTORY_MAX_CHECKS ? answer.checks : []
  const proposal = {
    outcome: proposalField(answer.outcome, 4000), scope: proposalField(answer.scope, 4000), constraints: proposalField(answer.constraints, 4000),
    checks: checks.map(item => ({
      description: proposalField(isRecord(item) ? item.description : undefined, 600),
      command: proposalField(isRecord(item) ? item.command : undefined, FACTORY_COMMAND_LENGTH),
    })),
    ...(edits.length ? { edits } : {}),
  }
  if (!isFactoryProposal(proposal)) return { error: `${problem.message}. Retry the planner.` }
  const title = proposed ?? factoryTaskTitle(proposal.outcome)
  return { proposal, error: problem.message, ...(title ? { title } : {}) }
}

export function plannerAnswer(text: string): { brief: FactoryBrief; title?: string } {
  const { brief, error, title } = plannerProposal(text)
  if (!brief) throw new Error(error)
  return { brief, ...(title ? { title } : {}) }
}

function ranNoTests(summary: string): boolean {
  // pytest and unittest succeed when every test was skipped or deselected.
  if (/^(?:=+ )?\d+ (?:skipped|deselected|warnings?)\b(?!.*\b(?:passed|failed|xfailed|xpassed|errors?)\b).* in [\d.]+s\b/m.test(summary)) return true
  const ran = /^Ran (\d+) tests? in /m.exec(summary)?.[1], skipped = /^OK \((?:.*, )?skipped=(\d+)/m.exec(summary)?.[1]
  if (ran !== undefined && ran === skipped) return true
  if (/^(?:warning: No matching test cases were run|.*\bTest run with 0 tests\b)/m.test(summary)
    && !/\bTest run with [1-9]\d* tests?\b|\bExecuted [1-9]\d* tests?\b/.test(summary)) return true
  // Go and Rust report each package or target separately, including empty ones.
  if (/\[no (?:test files|tests to run)\]/i.test(summary)
    && !/^ok\s+\S+\s+(?:\(cached\)|[\d.]+s)(?!.*\[no tests to run\])/m.test(summary)) return true
  if (/^(?:running 0 tests?\b|test result: ok\. 0 passed\b)/im.test(summary)
    && !/^test result: ok\. [1-9]\d* passed\b/im.test(summary)) return true
  return /\bno (?:matching )?tests? (?:files? )?(?:were )?(?:found|ran|collected|executed)\b|\b(?:ran|matched) 0 tests?\b|\bcollected 0 items?\b/i.test(summary)
    || /^\s*(?:no tests to run|0 (?:pass(?:ed|ing)?|tests? (?:passed|executed|collected))|[#ℹ] pass 0)\b/im.test(summary)
    || /^\s*(?:[#ℹ] )?tests(?: run)?:?\s+(?:0\b|\d+ skipped(?: \(\d+\)|, \d+ total)?\s*$)/im.test(summary)
}

// The sandbox says EPERM. "Permission denied" is what an ordinary failing test prints.
// Bun reports a refused listener as a port in use.
const LOCAL_REFUSED = /MTLCompilerService|Failed to start server\. Is port \d+ in use|(?:\b(?:bind|listen|connect)|127\.0\.0\.1|localhost|\[::1\])[^\n]{0,160}(?:operation not permitted|\bEPERM\b)|(?:\bEPERM\b|operation not permitted)[^\n]{0,160}(?:\b(?:bind|listen|connect)|127\.0\.0\.1|localhost|\[::1\])|\.(?:bind|listen|connect)\([^\n]*\n(?:[^\n]*\n){0,3}[^\n]*operation not permitted/i
/** A repair cannot fix a check that the isolated folder refused. The owner has to allow it. */
export function needsLocalAccess(check: Pick<FactoryEvidence, 'exitCode' | 'output'>): boolean {
  return check.exitCode !== 0 && LOCAL_REFUSED.test(check.output)
}

const clipOutput = (output: string): string => output.length > 12_000 ? `${output.slice(0, 5900)}\n…\n${output.slice(-5900)}` : output

/** Only the host executor callback can supply this receipt. Never parse an assistant's text as evidence. */
export class MissingReceipt extends Error {}
/** The sandboxed command did not finish on its own. Kept as a failed check, so the builder can fix it. */
export const CHECK_TIMED_OUT = 124
export function checkReceipt(check: FactoryCheck, results: readonly string[]): FactoryEvidence {
  const result = results.length === 1 ? objectAnswer(results[0]!) : undefined
  const argv = factoryArgv(check.command)
  if (!argv || !isRecord(result) || !Array.isArray(result.command) || JSON.stringify(result.command) !== JSON.stringify(argv)
    || result.cwd !== '.' || (result.sandbox !== 'seatbelt' && result.sandbox !== 'bubblewrap') || typeof result.timedOut !== 'boolean'
    || result.backgrounded || result.running || typeof result.exitCode !== 'number' || !Number.isSafeInteger(result.exitCode) || result.exitCode < 0
    || typeof result.stdout !== 'string' || typeof result.stderr !== 'string') {
    throw new MissingReceipt('The check did not run, so there is no result to use.')
  }
  const output = redactString([result.stdout, result.stderr].filter(Boolean).join('\n').replaceAll('\0', ''))
  const failed = (exitCode: number, note: string): FactoryEvidence => ({ ...check, exitCode, note, output: clipOutput(`${note}\n${output}`) })
  if (result.timedOut) return failed(CHECK_TIMED_OUT, 'The check ran out of time and was stopped. Make it finish on its own.')
  if (result.exitCode === 0) {
    const summary = output.replace(/\x1b\[[\d;]*m/g, '').trim()
    // A type checker can legitimately succeed in silence. Test runs must leave evidence.
    const [runner = '', action, script] = checkFolder(argv)?.argv ?? argv
    if (!summary && (['vitest', 'jest'].includes(runner) || ['pytest', 'unittest'].includes(pythonCheck(argv)?.tool ?? '') || action === 'test' || (action === 'run' && script?.startsWith('test')))) {
      return failed(1, 'The command finished without reporting any test, so it proves nothing.')
    }
    if (ranNoTests(summary)) return failed(1, 'The command finished but ran no tests. Add the tests this check is meant to run.')
  }
  return { ...check, exitCode: result.exitCode, output: clipOutput(output) }
}

/** Use only paths in real git headers; added lines inside hunks are untrusted source text. */
export async function changedFilePreview(review: AgentWorkspaceReview): Promise<FactoryRun['preview']> {
  const files = review.diff.split(/^diff --git /m).slice(1).map(part => /^\+\+\+ b\/(.+?)\t?$/m.exec(part.split(/^@@/m, 1)[0]!)?.[1])
    .filter((name): name is string => !!name && name.length <= 1024 && !/[\\:\0]/.test(name) && !name.split('/').some(s => !s || s === '..' || s.startsWith('.')))
  const path = files.find(name => /\.html?$/i.test(name)) ?? files[0]
  if (!path) return
  const absolute = join(review.path, path)
  if (await realpath(absolute) !== absolute) return
  const file = await open(absolute, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    const info = await file.stat()
    if (!info.isFile() || info.nlink !== 1 || info.size > 100_000) return
    const bytes = new Uint8Array(info.size)
    const { bytesRead } = await file.read(bytes)
    const content = new TextDecoder().decode(bytes.subarray(0, bytesRead))
    if (content.trim() && !content.includes('\0')) return { path, content }
  } finally { await file.close() }
}
