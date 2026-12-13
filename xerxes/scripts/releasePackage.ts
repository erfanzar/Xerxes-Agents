// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { access, chmod, copyFile, cp, lstat, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { errorMessage, REPO_ROOT } from './buildCommon.js'

export const RELEASE_PACKAGE_FORMAT = 2
export const RELEASE_PACKAGE_NAME = '@xsimurgh/xerxes-agents'
export const RELEASE_PACKAGE_MINIMUM_BUN_VERSION = '1.3.12'
export const RELEASE_REQUIRED_TUI_DEPENDENCIES = Object.freeze(['@opentui/core', '@opentui/react', 'react'] as const)

const RELEASE_PACKAGE_REPOSITORY = Object.freeze({ type: 'git', url: 'git+https://github.com/erfanzar/Xerxes-Agents.git' })
const RELEASE_PACKAGE_HOMEPAGE = 'https://github.com/erfanzar/Xerxes-Agents#readme'
const RELEASE_PACKAGE_BUGS = Object.freeze({ url: 'https://github.com/erfanzar/Xerxes-Agents/issues' })
const RELEASE_PACKAGE_KEYWORDS = Object.freeze([
  'ai', 'agent', 'coding-agent', 'multi-agent', 'developer-tools', 'llm', 'cli', 'bun', 'typescript', 'terminal', 'tui', 'opentui', 'mcp',
] as const)

const VERSION_PATTERN = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/u
const BUNDLED_SKILLS_DIRECTORY = 'skills'
const BUNDLED_AGENTS_DIRECTORY = 'bin/default'
const NON_REDISTRIBUTABLE_BUNDLED_SKILL_PREFIXES = Object.freeze([
  'creative-ideation', 'research/research-paper-writing/templates', 'training/axolotl', 'training/pytorch-fsdp', 'training/unsloth',
] as const)
const SOURCE_ARTIFACTS = Object.freeze([
  { destination: 'bin/xerxes.js', kind: 'file', source: 'xerxes/dist/cli.js' },
  { destination: 'ui/entry.js', kind: 'file', source: 'xerxes/dist/ui/entry.js' },
  { destination: 'LICENSE', kind: 'file', source: 'LICENSE' },
  { destination: 'README.md', kind: 'file', source: 'README.md' },
  { destination: BUNDLED_SKILLS_DIRECTORY, kind: 'directory', source: 'xerxes/dist/skills' },
  { destination: BUNDLED_AGENTS_DIRECTORY, kind: 'directory', source: 'xerxes/dist/default' },
] as const)
const REQUIRED_RELEASE_FILES = Object.freeze([
  'LICENSE', 'README.md', 'bin/xerxes', 'bin/xerxes-acp', 'bin/xerxes-agents', 'bin/xerxes.js', 'package.json', 'ui/entry.js',
] as const)
const LAUNCHER_SPECS: ReadonlyArray<readonly [string, string]> = [
  ['bin/xerxes', "#!/usr/bin/env bun\nimport './xerxes.js'\n"],
  ['bin/xerxes-agents', "#!/usr/bin/env bun\nimport './xerxes.js'\n"],
  ['bin/xerxes-acp', "#!/usr/bin/env bun\nprocess.argv.splice(2, 0, 'acp')\nawait import('./xerxes.js')\n"],
]

export interface PrepareReleasePackageOptions { readonly expectedVersion?: string; readonly outputDirectory: string; readonly repositoryRoot?: string }
export interface ValidateReleasePackageOptions { readonly archivePath?: string; readonly expectedVersion?: string; readonly packageDirectory: string }
export interface DryRunReleasePublishOptions { readonly archivePath: string; readonly expectedVersion?: string; readonly packageDirectory: string }
export interface ReleasePackageFile { readonly path: string; readonly sha256: string; readonly size: number }
export interface ReleasePackageReport { readonly files: readonly ReleasePackageFile[]; readonly packageDirectory: string; readonly version: string }
export interface ReleasePublishDryRunReport extends ReleasePackageReport { readonly output: string }
interface ReleasePackageManifest { readonly files: readonly ReleasePackageFile[]; readonly format: number; readonly name: string; readonly version: string }
interface ParsedCommand {
  readonly archivePath: string | undefined
  readonly expectedVersion: string | undefined
  readonly kind: 'check' | 'prepare' | 'publish-dry-run'
  readonly packageDirectory: string | undefined
  readonly outputDirectory: string | undefined
}
interface PackedArchiveFile { readonly mode: number; readonly path: string; readonly sha256: string; readonly size: number }

/** Prepare an installable Bun release package from already-built artifacts. */
export async function prepareReleasePackage(options: PrepareReleasePackageOptions): Promise<ReleasePackageReport> {
  const repositoryRoot = resolve(options.repositoryRoot ?? REPO_ROOT)
  const outputDirectory = resolve(options.outputDirectory)
  const version = await releaseVersion(repositoryRoot, options.expectedVersion)
  assertSafeOutputDirectory(repositoryRoot, outputDirectory)
  await ensureEmptyDirectory(outputDirectory)

  const bundledAssetFiles: string[] = []
  for (const artifact of SOURCE_ARTIFACTS) bundledAssetFiles.push(...await copyReleaseArtifact(repositoryRoot, outputDirectory, artifact))

  await Promise.all(LAUNCHER_SPECS.map(async ([rel, body]) => {
    const target = join(outputDirectory, rel)
    await writeFile(target, body, 'utf8')
    await chmod(target, 0o755)
  }))
  await writeJson(join(outputDirectory, 'package.json'), await packageMetadata(repositoryRoot, version))

  const files = (await Promise.all([...REQUIRED_RELEASE_FILES, ...bundledAssetFiles].map(p => describeReleaseFile(outputDirectory, p))))
    .sort((a, b) => a.path.localeCompare(b.path))
  await writeJson(join(outputDirectory, 'release-manifest.json'), {
    files: Object.freeze(files), format: RELEASE_PACKAGE_FORMAT, name: RELEASE_PACKAGE_NAME, version,
  } satisfies ReleasePackageManifest)

  return validateReleasePackage({ ...(options.expectedVersion === undefined ? {} : { expectedVersion: options.expectedVersion }), packageDirectory: outputDirectory })
}

/** Validate staged native release files and an optional packed Bun tarball. */
export async function validateReleasePackage(options: ValidateReleasePackageOptions): Promise<ReleasePackageReport> {
  const packageDirectory = resolve(options.packageDirectory)
  await assertDirectory(packageDirectory, `Release package directory does not exist: ${packageDirectory}`)

  const manifest = await readReleaseManifest(join(packageDirectory, 'release-manifest.json'))
  if (manifest.format !== RELEASE_PACKAGE_FORMAT) throw new Error(`Unsupported release manifest format: ${String(manifest.format)}`)
  if (manifest.name !== RELEASE_PACKAGE_NAME) throw new Error(`Unexpected release package name: ${manifest.name}`)
  assertVersion(manifest.version, 'Release manifest version')
  if (options.expectedVersion !== undefined && normalizeVersion(options.expectedVersion) !== manifest.version) {
    throw new Error(`Release manifest version ${manifest.version} does not match expected ${normalizeVersion(options.expectedVersion)}.`)
  }
  assertReleasePackageMetadata(await readJson(join(packageDirectory, 'package.json')), manifest.version)

  const expectedPaths = new Set<string>([
    ...REQUIRED_RELEASE_FILES,
    ...await bundledDirReleaseFiles(packageDirectory, BUNDLED_SKILLS_DIRECTORY, 'skill', assertBundledSkillFiles),
    ...await bundledDirReleaseFiles(packageDirectory, BUNDLED_AGENTS_DIRECTORY, 'agent', assertBundledAgentFiles),
  ])
  const manifestPaths = new Set<string>()
  for (const file of manifest.files) {
    assertSafePackagePath(file.path)
    if (!expectedPaths.has(file.path)) throw new Error(`Release manifest contains an unexpected file: ${file.path}`)
    if (manifestPaths.has(file.path)) throw new Error(`Release manifest contains duplicate file: ${file.path}`)
    manifestPaths.add(file.path)
    await assertRegularFile(join(packageDirectory, file.path), `Release package file is missing: ${file.path}`)
    const actual = await describeReleaseFile(packageDirectory, file.path)
    if (actual.sha256 !== file.sha256 || actual.size !== file.size) throw new Error(`Release package file integrity mismatch: ${file.path}`)
  }
  for (const expectedPath of expectedPaths) {
    if (!manifestPaths.has(expectedPath)) throw new Error(`Release manifest is missing required file: ${expectedPath}`)
  }
  for (const [rel] of LAUNCHER_SPECS) {
    if (((await stat(join(packageDirectory, rel))).mode & 0o111) === 0) throw new Error(`Release launcher must be executable: ${rel}`)
  }
  if (options.archivePath !== undefined) {
    await assertPackedArchive(options.archivePath, [...manifest.files, await describeReleaseFile(packageDirectory, 'release-manifest.json')])
  }
  return Object.freeze({ files: Object.freeze([...manifest.files]), packageDirectory, version: manifest.version })
}

/** Validate an exact release archive, then ask Bun to simulate publishing it. */
export async function dryRunReleasePublish(options: DryRunReleasePublishOptions): Promise<ReleasePublishDryRunReport> {
  const archivePath = resolve(options.archivePath)
  const report = await validateReleasePackage({
    archivePath, ...(options.expectedVersion === undefined ? {} : { expectedVersion: options.expectedVersion }), packageDirectory: options.packageDirectory,
  })
  const env: Record<string, string | undefined> = { ...process.env, NPM_CONFIG_DRY_RUN: 'true', NPM_CONFIG_TOKEN: 'xerxes-agents-dry-run-not-a-credential' }
  delete env.BUN_AUTH_TOKEN; delete env.NODE_AUTH_TOKEN; delete env.NPM_TOKEN
  const child = Bun.spawn([process.execPath, 'publish', '--dry-run', '--ignore-scripts', '--no-progress', archivePath], {
    cwd: report.packageDirectory, env, stderr: 'pipe', stdout: 'pipe',
  })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  const output = [stdout.trim(), stderr.trim()].filter(Boolean).join('\n')
  if (exitCode !== 0) throw new Error(`Bun publish dry-run failed with exit code ${exitCode}: ${output || 'no output'}`)
  return Object.freeze({ ...report, output })
}

export function parseReleasePackageCommand(args: readonly string[]): ParsedCommand | undefined {
  const [kind, ...rest] = args
  if (kind === '--help' || kind === '-h' || kind === undefined) return undefined
  if (kind !== 'prepare' && kind !== 'check' && kind !== 'publish-dry-run') throw new Error(`Unknown release package command: ${kind}`)
  let archivePath: string | undefined, expectedVersion: string | undefined, outputDirectory: string | undefined, packageDirectory: string | undefined
  for (let i = 0; i < rest.length; i += 1) {
    const arg = rest[i]
    if (arg === undefined) continue
    if (arg === '--help' || arg === '-h') return undefined
    const val = rest[++i]
    if (val === undefined || val.startsWith('--')) throw new Error(`Option ${arg} requires a value.`)
    if (arg === '--archive') archivePath = val
    else if (arg === '--expected-version') expectedVersion = val
    else if (arg === '--output') outputDirectory = val
    else if (arg === '--package') packageDirectory = val
    else throw new Error(`Unknown release package option: ${arg}`)
  }
  if (kind === 'prepare' && outputDirectory === undefined) throw new Error('prepare requires --output <directory>.')
  if (kind !== 'prepare' && packageDirectory === undefined) throw new Error(`${kind} requires --package <directory>.`)
  if (kind === 'publish-dry-run' && archivePath === undefined) throw new Error('publish-dry-run requires --archive <artifact.tgz>.')
  if (kind === 'prepare' && (archivePath !== undefined || packageDirectory !== undefined)) throw new Error('prepare only accepts --output and --expected-version.')
  if (kind !== 'prepare' && outputDirectory !== undefined) throw new Error(`${kind} only accepts --package, --archive, and --expected-version.`)
  return { archivePath, expectedVersion, kind, outputDirectory, packageDirectory }
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    const cmd = parseReleasePackageCommand(args)
    if (cmd === undefined) {
      console.log([
        'Usage:',
        '  bun releasePackage.ts prepare --output <directory> [--expected-version <version-or-vtag>]',
        '  bun releasePackage.ts check --package <directory> [--archive <artifact.tgz>] [--expected-version <version-or-vtag>]',
        '  bun releasePackage.ts publish-dry-run --package <directory> --archive <artifact.tgz> [--expected-version <version-or-vtag>]',
      ].join('\n'))
      return 0
    }
    const exp = cmd.expectedVersion === undefined ? {} : { expectedVersion: cmd.expectedVersion }
    if (cmd.kind === 'prepare') {
      const report = await prepareReleasePackage({ ...exp, outputDirectory: cmd.outputDirectory! })
      console.log(`Prepared ${RELEASE_PACKAGE_NAME}@${report.version} in ${report.packageDirectory}`)
    } else if (cmd.kind === 'publish-dry-run') {
      const report = await dryRunReleasePublish({ archivePath: cmd.archivePath!, ...exp, packageDirectory: cmd.packageDirectory! })
      if (report.output) console.log(report.output)
      console.log(`Dry-run verified ${RELEASE_PACKAGE_NAME}@${report.version} from ${cmd.archivePath}`)
    } else {
      const report = await validateReleasePackage({ ...(cmd.archivePath === undefined ? {} : { archivePath: cmd.archivePath }), ...exp, packageDirectory: cmd.packageDirectory! })
      console.log(`Validated ${RELEASE_PACKAGE_NAME}@${report.version} in ${report.packageDirectory}`)
    }
    return 0
  } catch (error) { console.error(`release-package: ${errorMessage(error)}`); return 1 }
}

async function releaseVersion(repositoryRoot: string, expectedVersion: string | undefined): Promise<string> {
  const versions = await Promise.all(['package.json', 'xerxes/package.json'].map(async p => {
    const v = recordString(assertRecord(await readJson(join(repositoryRoot, p)), `Package manifest ${p}`), 'version', `Package manifest ${p}`)
    assertVersion(v, `Package manifest ${p} version`)
    return v
  }))
  const version = versions[0]
  if (version === undefined || versions.some(c => c !== version)) throw new Error(`Native package versions must match before release: ${versions.join(', ')}`)
  if (expectedVersion !== undefined && normalizeVersion(expectedVersion) !== version) {
    throw new Error(`Package version ${version} does not match expected ${normalizeVersion(expectedVersion)}.`)
  }
  return version
}

async function packageMetadata(repositoryRoot: string, version: string): Promise<Readonly<Record<string, unknown>>> {
  const rtDeps = assertRecord(assertRecord(await readJson(join(repositoryRoot, 'xerxes/package.json')), 'Runtime package manifest').dependencies, 'Runtime package manifest dependencies')
  const dependencies: Record<string, string> = {}
  for (const name of RELEASE_REQUIRED_TUI_DEPENDENCIES) {
    const spec = recordString(rtDeps, name, 'Runtime package manifest dependencies').trim()
    if (!spec) throw new Error(`TUI dependency ${name} must not be empty.`)
    dependencies[name] = spec
  }
  return Object.freeze({
    bin: Object.freeze({ xerxes: './bin/xerxes', 'xerxes-agents': './bin/xerxes-agents', 'xerxes-acp': './bin/xerxes-acp' }),
    bugs: RELEASE_PACKAGE_BUGS,
    description: 'Bun-native coding agent with OpenTUI, persistent sessions, policy-controlled tools, MCP, and live multi-agent orchestration.',
    dependencies: Object.freeze(dependencies),
    engines: Object.freeze({ bun: `>=${RELEASE_PACKAGE_MINIMUM_BUN_VERSION}` }),
    files: Object.freeze(['bin', BUNDLED_SKILLS_DIRECTORY, 'ui', 'LICENSE', 'README.md', 'release-manifest.json']),
    homepage: RELEASE_PACKAGE_HOMEPAGE, keywords: RELEASE_PACKAGE_KEYWORDS, license: 'Apache-2.0', name: RELEASE_PACKAGE_NAME,
    private: false, publishConfig: Object.freeze({ access: 'public' }), repository: RELEASE_PACKAGE_REPOSITORY, type: 'module', version,
  })
}

async function copyReleaseArtifact(
  repositoryRoot: string,
  outputDirectory: string,
  artifact: { readonly destination: string; readonly kind: 'directory' | 'file'; readonly source: string },
): Promise<readonly string[]> {
  assertSafePackagePath(artifact.destination)
  const source = join(repositoryRoot, artifact.source), destination = join(outputDirectory, artifact.destination)
  const missingMsg = `Built release input is missing: ${artifact.source}. Run "bun run build" first.`
  if (artifact.kind === 'file') {
    await assertRegularFile(source, missingMsg)
    await mkdir(dirname(destination), { recursive: true })
    await copyFile(source, destination)
    return []
  }
  if (artifact.destination !== BUNDLED_SKILLS_DIRECTORY && artifact.destination !== BUNDLED_AGENTS_DIRECTORY) {
    throw new Error(`Unsupported release directory artifact: ${artifact.destination}`)
  }
  const sourceFiles = await regularDirectoryFiles(source, missingMsg)
  if (artifact.destination === BUNDLED_SKILLS_DIRECTORY) assertBundledSkillFiles(sourceFiles, `Built release input ${artifact.source}`)
  else assertBundledAgentFiles(sourceFiles, `Built release input ${artifact.source}`)
  await cp(source, destination, { recursive: true })
  const copiedFiles = await regularDirectoryFiles(destination, `Release package directory is missing: ${artifact.destination}`)
  if (sourceFiles.length !== copiedFiles.length || sourceFiles.some((p, i) => p !== copiedFiles[i])) {
    throw new Error(`Bundled asset copy is incomplete: ${artifact.source}`)
  }
  return sourceFiles.map(p => `${artifact.destination}/${p}`)
}

async function bundledDirReleaseFiles(
  packageDirectory: string,
  dir: string,
  kind: string,
  assertFn: (files: readonly string[], label: string) => void,
): Promise<readonly string[]> {
  const files = await regularDirectoryFiles(join(packageDirectory, dir), `Release package bundled ${kind} directory is missing: ${dir}`)
  assertFn(files, `Release package bundled ${kind}s`)
  return files.map(p => `${dir}/${p}`)
}

async function regularDirectoryFiles(directory: string, missingMessage: string): Promise<string[]> {
  await assertDirectory(directory, missingMessage)
  const files: string[] = []
  const walk = async (cur: string, prefix: string): Promise<void> => {
    for (const entry of await readdir(cur, { withFileTypes: true })) {
      const rel = prefix ? `${prefix}/${entry.name}` : entry.name
      assertSafePackagePath(rel)
      const full = join(cur, entry.name)
      const info = await lstat(full)
      if (info.isSymbolicLink() || (!info.isDirectory() && !info.isFile())) throw new Error(`${missingMessage}: ${rel}`)
      if (info.isDirectory()) await walk(full, rel)
      else files.push(rel)
    }
  }
  await walk(directory, '')
  return files.sort()
}

function assertBundledSkillFiles(files: readonly string[], label: string): void {
  const bad = files.find(p =>
    (p.startsWith('powerpoint/') && p !== 'powerpoint/SKILL.md')
    || NON_REDISTRIBUTABLE_BUNDLED_SKILL_PREFIXES.some(pre => p === pre || p.startsWith(`${pre}/`)))
  if (bad !== undefined) throw new Error(`${label} contains a non-redistributable bundled skill asset: ${bad}`)
  if (!files.some(p => p === 'SKILL.md' || p.endsWith('/SKILL.md'))) throw new Error(`${label} must contain at least one SKILL.md file.`)
}

function assertBundledAgentFiles(files: readonly string[], label: string): void {
  for (const req of ['agent.yaml', 'system.md']) if (!files.includes(req)) throw new Error(`${label} must contain ${req}.`)
  const bad = files.find(p => !p.endsWith('.yaml') && !p.endsWith('.md'))
  if (bad !== undefined) throw new Error(`${label} contains an unsupported asset: ${bad}`)
}

async function describeReleaseFile(packageDirectory: string, packagePath: string): Promise<ReleasePackageFile> {
  assertSafePackagePath(packagePath)
  const abs = join(packageDirectory, packagePath)
  await assertRegularFile(abs, `Release package file is missing: ${packagePath}`)
  return Object.freeze({ path: packagePath, sha256: createHash('sha256').update(await readFile(abs)).digest('hex'), size: (await stat(abs)).size })
}

async function readReleaseManifest(path: string): Promise<ReleasePackageManifest> {
  const record = assertRecord(await readJson(path), 'Release manifest')
  if (!Array.isArray(record.files)) throw new Error('Release manifest files must be an array.')
  const files = record.files.map((v, i) => {
    const f = assertRecord(v, `Release manifest file ${i}`)
    return Object.freeze({ path: recordString(f, 'path', `Release manifest file ${i}`), sha256: recordString(f, 'sha256', `Release manifest file ${i}`), size: recordNumber(f, 'size', `Release manifest file ${i}`) })
  })
  return Object.freeze({ files: Object.freeze(files), format: recordNumber(record, 'format', 'Release manifest'), name: recordString(record, 'name', 'Release manifest'), version: recordString(record, 'version', 'Release manifest') })
}

function assertReleasePackageMetadata(value: unknown, version: string): void {
  const m = assertRecord(value, 'Release package metadata')
  const check = (cond: boolean, msg: string) => { if (!cond) throw new Error(msg) }
  check(recordString(m, 'name', 'Release package metadata') === RELEASE_PACKAGE_NAME, 'Release package metadata has an unexpected name.')
  check(recordString(m, 'version', 'Release package metadata') === version, 'Release package metadata version does not match release manifest.')
  check(recordString(m, 'license', 'Release package metadata') === 'Apache-2.0', 'Release package metadata must declare Apache-2.0.')
  check(m.private === false, 'Release package metadata must be publishable.')
  check(recordString(m, 'type', 'Release package metadata') === 'module', 'Release package metadata type must be module.')
  check(Boolean(recordString(m, 'description', 'Release package metadata').trim()), 'Release package metadata description must not be empty.')
  const repo = assertRecord(m.repository, 'Release package metadata repository')
  check(recordString(repo, 'type', 'Release package metadata repository') === RELEASE_PACKAGE_REPOSITORY.type && recordString(repo, 'url', 'Release package metadata repository') === RELEASE_PACKAGE_REPOSITORY.url, 'Release package metadata repository is incorrect.')
  check(recordString(m, 'homepage', 'Release package metadata') === RELEASE_PACKAGE_HOMEPAGE, 'Release package metadata homepage is incorrect.')
  check(recordString(assertRecord(m.bugs, 'Release package metadata bugs'), 'url', 'Release package metadata bugs') === RELEASE_PACKAGE_BUGS.url, 'Release package metadata bugs URL is incorrect.')
  check(recordString(assertRecord(m.publishConfig, 'Release package metadata publishConfig'), 'access', 'Release package metadata publishConfig') === 'public', 'Release package metadata must publish with public access.')
  check(recordString(assertRecord(m.engines, 'Release package metadata engines'), 'bun', 'Release package metadata engines') === `>=${RELEASE_PACKAGE_MINIMUM_BUN_VERSION}`, `Release package metadata must require Bun >=${RELEASE_PACKAGE_MINIMUM_BUN_VERSION}.`)
  assertExactStringArray(m.keywords, RELEASE_PACKAGE_KEYWORDS, 'Release package metadata keywords')
  const deps = assertRecord(m.dependencies, 'Release package metadata dependencies')
  for (const name of RELEASE_REQUIRED_TUI_DEPENDENCIES) check(Boolean(recordString(deps, name, 'Release package metadata dependencies').trim()), `Release package runtime dependency ${name} must not be empty.`)
  assertExactStringArray(m.files, ['bin', BUNDLED_SKILLS_DIRECTORY, 'ui', 'LICENSE', 'README.md', 'release-manifest.json'], 'Release package metadata files')
  const bin = assertRecord(m.bin, 'Release package metadata bin')
  check(recordString(bin, 'xerxes', 'Release package metadata bin') === './bin/xerxes', 'Release package launcher must be ./bin/xerxes.')
  check(recordString(bin, 'xerxes-agents', 'Release package metadata bin') === './bin/xerxes-agents', 'Release package name launcher must be ./bin/xerxes-agents.')
  check(recordString(bin, 'xerxes-acp', 'Release package metadata bin') === './bin/xerxes-acp', 'Release package ACP launcher must be ./bin/xerxes-acp.')
}

function assertExactStringArray(value: unknown, expected: readonly string[], label: string): void {
  if (!Array.isArray(value) || value.length !== expected.length || value.some((e, i) => typeof e !== 'string' || e !== expected[i])) {
    throw new Error(`${label} is incorrect.`)
  }
}

async function assertPackedArchive(path: string, expectedFiles: readonly ReleasePackageFile[]): Promise<void> {
  if (!path.endsWith('.tgz')) throw new Error(`Release archive must use a .tgz extension: ${path}`)
  await assertRegularFile(path, `Packed release archive is missing: ${path}`)
  if ((await stat(path)).size === 0) throw new Error(`Packed release archive is empty: ${path}`)
  let tar: Uint8Array
  try { tar = Bun.gunzipSync(await readFile(path)) }
  catch (error) { throw new Error(`Packed release archive is not a valid gzip stream: ${errorMessage(error)}`) }
  const packedFiles = readPackedArchiveFiles(tar)
  const expectedByPath = new Map(expectedFiles.map(f => [f.path, f] as const))
  const packedByPath = new Map(packedFiles.map(f => [f.path, f] as const))
  for (const file of expectedFiles) {
    const packed = packedByPath.get(file.path)
    if (packed === undefined) throw new Error(`Packed release archive is missing required file: ${file.path}`)
    if (packed.size !== file.size || packed.sha256 !== file.sha256) throw new Error(`Packed release archive file integrity mismatch: ${file.path}`)
  }
  for (const file of packedFiles) if (!expectedByPath.has(file.path)) throw new Error(`Packed release archive contains unexpected file: ${file.path}`)
  for (const [launcher] of LAUNCHER_SPECS) {
    if (((packedByPath.get(launcher)?.mode ?? 0) & 0o111) === 0) throw new Error(`Packed release archive launcher must be executable: ${launcher}`)
  }
}

const TAR_BLOCK = 512
const TAR_TEXT = new TextDecoder()

function readPackedArchiveFiles(tar: Uint8Array): PackedArchiveFile[] {
  const files: PackedArchiveFile[] = []
  const seen = new Set<string>()
  let offset = 0, terminated = false, pendingPath: string | undefined

  while (offset + TAR_BLOCK <= tar.byteLength) {
    const header = tar.subarray(offset, offset + TAR_BLOCK)
    if (header.every(b => b === 0)) {
      terminated = true
      if (tar.subarray(offset).some(b => b !== 0)) throw new Error('Packed release archive contains data after its tar terminator.')
      break
    }
    assertTarHeaderChecksum(header)
    const name = tarText(header.subarray(0, 100)), prefix = tarText(header.subarray(345, 500))
    const headerPath = prefix ? `${prefix}/${name}` : name
    const size = tarHeaderNumber(header.subarray(124, 136), 'size')
    const mode = tarHeaderNumber(header.subarray(100, 108), 'mode')
    const type = header[156] ?? 0
    const bodyStart = offset + TAR_BLOCK, bodyEnd = bodyStart + size
    if (bodyEnd > tar.byteLength) throw new Error(`Packed release archive entry is truncated: ${headerPath}`)
    const body = tar.subarray(bodyStart, bodyEnd)
    offset = bodyStart + Math.ceil(size / TAR_BLOCK) * TAR_BLOCK

    if (type === 120 || type === 76) {
      if (pendingPath !== undefined) throw new Error('Packed release archive contains stacked path metadata.')
      pendingPath = type === 120 ? readPaxPath(body) : tarText(body).replace(/[\0\n]+$/gu, '')
      if (!pendingPath) throw new Error(type === 120 ? 'Packed release archive PAX metadata does not define a path.' : 'Packed release archive contains an empty GNU long path.')
      continue
    }
    const archivePath = pendingPath ?? headerPath
    pendingPath = undefined
    if (type === 53) { assertPackedArchivePath(archivePath, true); continue }
    if (type !== 0 && type !== 48) throw new Error(`Packed release archive contains unsupported entry type ${String.fromCharCode(type)}: ${archivePath}`)
    const pkgPath = assertPackedArchivePath(archivePath, false)
    if (seen.has(pkgPath)) throw new Error(`Packed release archive contains duplicate file: ${pkgPath}`)
    seen.add(pkgPath)
    files.push(Object.freeze({ mode, path: pkgPath, sha256: createHash('sha256').update(body).digest('hex'), size }))
  }
  if (!terminated) throw new Error('Packed release archive is missing its tar terminator.')
  if (pendingPath !== undefined) throw new Error('Packed release archive ends with unresolved path metadata.')
  return files.sort((a, b) => a.path.localeCompare(b.path))
}

function assertPackedArchivePath(path: string, directory: boolean): string {
  if (path.includes('\\')) throw new Error(`Packed release archive path must use forward slashes: ${path}`)
  if (!directory && path.endsWith('/')) throw new Error(`Packed release archive file path must not end with a slash: ${path}`)
  const normalized = path.replace(/\/+$/u, '')
  if (directory && normalized === 'package') return ''
  if (!normalized.startsWith('package/')) throw new Error(`Packed release archive entry must be under package/: ${path}`)
  const pkgPath = normalized.slice('package/'.length)
  assertSafePackagePath(pkgPath)
  return pkgPath
}

function assertTarHeaderChecksum(header: Uint8Array): void {
  const expected = tarHeaderNumber(header.subarray(148, 156), 'checksum')
  let actual = 0
  for (let i = 0; i < header.byteLength; i += 1) actual += i >= 148 && i < 156 ? 32 : (header[i] ?? 0)
  if (actual !== expected) throw new Error('Packed release archive contains an invalid tar header checksum.')
}

function tarHeaderNumber(field: Uint8Array, label: string): number {
  if ((field[0] ?? 0) >= 128) throw new Error(`Packed release archive uses an unsupported binary tar ${label}.`)
  const val = tarText(field).trim()
  if (!val) return 0
  if (!/^[0-7]+$/u.test(val)) throw new Error(`Packed release archive has an invalid tar ${label}.`)
  const parsed = Number.parseInt(val, 8)
  if (!Number.isSafeInteger(parsed) || parsed < 0) throw new Error(`Packed release archive tar ${label} is out of range.`)
  return parsed
}

function tarText(value: Uint8Array): string {
  const end = value.indexOf(0)
  return TAR_TEXT.decode(end === -1 ? value : value.subarray(0, end))
}

function readPaxPath(body: Uint8Array): string | undefined {
  let offset = 0, path: string | undefined
  while (offset < body.byteLength) {
    const space = body.indexOf(32, offset)
    if (space === -1) throw new Error('Packed release archive has malformed PAX metadata.')
    const lenText = TAR_TEXT.decode(body.subarray(offset, space))
    if (!/^[1-9]\d*$/u.test(lenText)) throw new Error('Packed release archive has malformed PAX record length.')
    const len = Number.parseInt(lenText, 10), end = offset + len
    if (!Number.isSafeInteger(len) || end > body.byteLength || end <= space + 1) throw new Error('Packed release archive has truncated PAX metadata.')
    const rec = TAR_TEXT.decode(body.subarray(space + 1, end))
    const sepIdx = rec.indexOf('=')
    if (!rec.endsWith('\n') || sepIdx <= 0) throw new Error('Packed release archive has malformed PAX metadata.')
    const key = rec.slice(0, sepIdx)
    if (key !== 'path') throw new Error(`Packed release archive uses unsupported PAX metadata: ${key}`)
    if (path !== undefined) throw new Error('Packed release archive contains duplicate PAX path metadata.')
    path = rec.slice(sepIdx + 1, -1)
    offset = end
  }
  return path
}

function assertSafeOutputDirectory(repositoryRoot: string, outputDirectory: string): void {
  const contains = (parent: string, cand: string) => {
    const rel = relative(parent, cand)
    return rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))
  }
  if (contains(outputDirectory, repositoryRoot)) throw new Error(`Release output directory cannot contain the repository root: ${outputDirectory}`)
  for (const dir of ['xerxes', '.git', 'node_modules']) {
    if (contains(outputDirectory, join(repositoryRoot, dir))) throw new Error(`Release output directory cannot contain source or metadata: ${outputDirectory}`)
  }
}

async function ensureEmptyDirectory(path: string): Promise<void> {
  try {
    const info = await lstat(path)
    if (info.isSymbolicLink() || !info.isDirectory()) throw new Error(`Release output path must be a real directory: ${path}`)
    if ((await readdir(path)).length > 0) throw new Error(`Release output directory must be empty: ${path}`)
  } catch (error) {
    if (!(typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT')) throw error
    await mkdir(path, { recursive: true })
  }
}

async function assertRegularFile(path: string, message: string): Promise<void> {
  try {
    const info = await lstat(path)
    if (!info.isFile() || info.isSymbolicLink()) throw new Error(message)
    await access(path)
  } catch (error) { if (error instanceof Error && error.message === message) throw error; throw new Error(message) }
}

async function assertDirectory(path: string, message: string): Promise<void> {
  try {
    const info = await lstat(path)
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error(message)
  } catch (error) { if (error instanceof Error && error.message === message) throw error; throw new Error(message) }
}

function assertSafePackagePath(path: string): void {
  if (path.length === 0 || isAbsolute(path) || path.split(/[\\/]/u).some(p => p === '..' || p.length === 0)) {
    throw new Error(`Unsafe release package path: ${path}`)
  }
}

const normalizeVersion = (v: string): string => { const n = v.startsWith('v') ? v.slice(1) : v; assertVersion(n, 'Expected release version'); return n }
const assertVersion = (v: string, label: string): void => { if (!VERSION_PATTERN.test(v)) throw new Error(`${label} must be a semantic version, received: ${v}`) }
const writeJson = (path: string, value: unknown): Promise<void> => writeFile(path, `${JSON.stringify(value, null, 2)}\n`, 'utf8')

async function readJson(path: string): Promise<unknown> {
  try { return JSON.parse(await readFile(path, 'utf8')) as unknown }
  catch (error) { throw new Error(`Cannot read JSON file ${path}: ${errorMessage(error)}`) }
}

function assertRecord(value: unknown, label: string): Readonly<Record<string, unknown>> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${label} must be an object.`)
  return value as Readonly<Record<string, unknown>>
}

function recordString(value: Readonly<Record<string, unknown>>, key: string, label: string): string {
  const f = value[key]
  if (typeof f !== 'string') throw new Error(`${label} ${key} must be a string.`)
  return f
}

function recordNumber(value: Readonly<Record<string, unknown>>, key: string, label: string): number {
  const f = value[key]
  if (typeof f !== 'number' || !Number.isSafeInteger(f) || f < 0) throw new Error(`${label} ${key} must be a non-negative integer.`)
  return f
}

if (import.meta.main) process.exitCode = await main()
