// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Locate a trustworthy installed Cargo, compile the Phonon helper and
 * validate the helper and its notices at build and packaging time.
 *
 * Normal builds must never ship the robotic fallback voice by accident: a
 * missing toolchain, failed compilation or malformed helper is an error with
 * an actionable message. `XERXES_ALLOW_FALLBACK_VOICE=1` is the only way to
 * build without Phonon, and it records why in `voice-build.json` so the app
 * can report the real engine and reason at runtime.
 */

import { cp, mkdir, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { delimiter, dirname, isAbsolute, join, resolve } from 'node:path'

import { machOExecutableProblems } from './machO.js'

export const PHONON_HELPER = 'xerxes-phonon'
export const PHONON_NOTICE = 'Phonon-LICENSE.txt'
export const VOICE_BUILD_MANIFEST = 'voice-build.json'
export const FALLBACK_VOICE_OPT_OUT = 'XERXES_ALLOW_FALLBACK_VOICE'
const MIN_HELPER_BYTES = 256 * 1024

export type Env = Readonly<Record<string, string | undefined>>
export interface CargoCandidate { readonly path: string; readonly source: string }
export interface CommandResult { readonly exitCode: number; readonly stdout: string; readonly stderr: string }
export type Runner = (argv: readonly string[], env: Record<string, string>, inherit?: boolean) => Promise<CommandResult>

export type CargoLookup =
  | { readonly ok: true; readonly cargo: string; readonly source: string; readonly version: string; readonly env: Record<string, string> }
  | { readonly ok: false; readonly searched: readonly string[]; readonly rejected: readonly string[] }

export const defaultRunner: Runner = async (argv, env, inherit = false) => {
  const child = Bun.spawn([...argv], { env, stdin: 'ignore', stdout: inherit ? 'inherit' : 'pipe', stderr: inherit ? 'inherit' : 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([
    inherit ? '' : new Response(child.stdout as ReadableStream).text(),
    inherit ? '' : new Response(child.stderr as ReadableStream).text(),
    child.exited,
  ])
  return { exitCode, stdout, stderr }
}

/** Ordered candidates: explicit CARGO, PATH, CARGO_HOME, the normal rustup
 * location in the user's home, then Homebrew. Duplicates are dropped. */
export function cargoCandidates(env: Env, home: string | undefined): CargoCandidate[] {
  const list: CargoCandidate[] = []
  const add = (path: string, source: string) => { if (isAbsolute(path) && !list.some(c => c.path === path)) list.push({ path, source }) }
  const explicit = env.CARGO?.trim()
  if (explicit) add(explicit, 'CARGO')
  for (const dir of (env.PATH ?? '').split(delimiter)) if (dir) add(join(dir, 'cargo'), 'PATH')
  const cargoHome = env.CARGO_HOME?.trim()
  if (cargoHome) add(join(cargoHome, 'bin', 'cargo'), 'CARGO_HOME')
  if (home) add(join(home, '.cargo', 'bin', 'cargo'), '~/.cargo/bin')
  add('/opt/homebrew/bin/cargo', 'Homebrew')
  add('/usr/local/bin/cargo', 'Homebrew (Intel)')
  return list
}

/** A trusted executable is a regular, executable file (after symlinks) owned
 * by this user or root, writable by nobody else, in a directory nobody else
 * can write to. Returns the reason it is refused, or undefined. */
export async function untrustedReason(path: string, uid = process.getuid?.() ?? -1): Promise<string | undefined> {
  let resolved: string
  try { resolved = await realpath(path) } catch { return 'not found' }
  const info = await stat(resolved)
  if (!info.isFile()) return 'not a regular file'
  if ((info.mode & 0o111) === 0) return 'not executable'
  for (const [label, target] of [['file', info], ['directory', await stat(dirname(resolved))]] as const) {
    if (uid >= 0 && target.uid !== uid && target.uid !== 0) return `${label} ${resolved} is owned by another user`
    if ((target.mode & 0o022) !== 0) return `${label} ${resolved} is writable by other users`
  }
  return undefined
}

/** Environment for every Cargo call: the toolchain's own directory first so a
 * rustup proxy can find rustc on a sparse PATH, and never auto-install a
 * toolchain behind the user's back. */
export function cargoEnv(env: Env, cargo: string): Record<string, string> {
  const base: Record<string, string> = {}
  for (const [k, v] of Object.entries(env)) if (v !== undefined) base[k] = v
  const path = [dirname(cargo), ...(env.PATH ?? '/usr/bin:/bin:/usr/sbin:/sbin').split(delimiter)].filter((d, i, all) => d && all.indexOf(d) === i)
  return { ...base, PATH: path.join(delimiter), RUSTUP_AUTO_INSTALL: '0' }
}

export async function findCargo(options: { env?: Env; home?: string; run?: Runner; uid?: number } = {}): Promise<CargoLookup> {
  const env = options.env ?? process.env
  const run = options.run ?? defaultRunner
  const candidates = cargoCandidates(env, options.home ?? env.HOME ?? homedir())
  const rejected: string[] = []
  for (const candidate of candidates) {
    const why = await untrustedReason(candidate.path, options.uid)
    if (why === 'not found') continue
    if (why) { rejected.push(`${candidate.path} (${candidate.source}): ${why}`); continue }
    const childEnv = cargoEnv(env, candidate.path)
    const probe = await run([candidate.path, '--version'], childEnv).catch((e: unknown) => ({ exitCode: -1, stdout: '', stderr: String(e) }))
    const version = probe.stdout.trim()
    if (probe.exitCode === 0 && /^cargo \d+\.\d+\.\d+/u.test(version)) {
      return { ok: true, cargo: candidate.path, source: candidate.source, version, env: childEnv }
    }
    const detail = (probe.stderr || probe.stdout).trim().split('\n').slice(-2).join(' ').slice(0, 300)
    rejected.push(`${candidate.path} (${candidate.source}): \`cargo --version\` failed${detail ? `: ${detail}` : ''}`)
  }
  return { ok: false, searched: candidates.map(c => `${c.path} (${c.source})`), rejected }
}

export function missingCargoMessage(lookup: Extract<CargoLookup, { ok: false }>): string {
  return [
    'The Phonon voice helper needs Rust\'s Cargo, and no usable installation was found.',
    'Without it the app would ship only the robotic fallback voice, so the build stopped.',
    'Searched:', ...lookup.searched.map(s => `  - ${s}`),
    ...(lookup.rejected.length ? ['Refused:', ...lookup.rejected.map(s => `  - ${s}`)] : []),
    'Fix one of:',
    '  - Install Rust from https://rustup.rs, then run `rustup default stable` (Cargo lands in ~/.cargo/bin, which is found even when PATH is sparse).',
    '  - If rustup reports no installed toolchain, run `rustup toolchain install stable` yourself; builds never install one automatically.',
    '  - Point CARGO at a trusted cargo binary: CARGO=/path/to/cargo.',
    `  - For a deliberate development build without Phonon, set ${FALLBACK_VOICE_OPT_OUT}=1 (the app then reports the fallback and why).`,
  ].join('\n')
}

/** Check the compiled helper: a non-trivial executable Mach-O for this CPU
 * (or a universal binary containing it). Returns problems, empty when valid. */
export async function validatePhononHelper(path: string, arch: string = process.arch, platform: string = process.platform): Promise<string[]> {
  return machOExecutableProblems(path, 'Phonon helper', { arch, platform, minBytes: MIN_HELPER_BYTES })
}

/** The notice that must travel with the helper and model downloads. */
export async function validatePhononNotice(path: string): Promise<string[]> {
  let text: string
  try { text = await readFile(path, 'utf8') } catch { return [`Phonon license notice is missing at ${path}.`] }
  const problems: string[] = []
  if (!text.includes('gradium/phonon-31m-en')) problems.push(`Phonon notice at ${path} does not name the Phonon model.`)
  if (!text.includes('Apache License')) problems.push(`Phonon notice at ${path} does not contain the Apache-2.0 license text.`)
  return problems
}

export async function validatePhononSources(packageDir: string): Promise<string[]> {
  const problems: string[] = []
  for (const file of ['native/phonon/Cargo.toml', 'native/phonon/Cargo.lock', 'native/phonon/src/main.rs']) {
    try { if (!(await stat(join(packageDir, file))).isFile()) problems.push(`${file} is not a file.`) }
    catch { problems.push(`${file} is missing; the Phonon helper cannot be built.`) }
  }
  return problems.concat(await validatePhononNotice(join(packageDir, 'assets/notices', PHONON_NOTICE)))
}

export type VoiceBuild =
  | { readonly phonon: true; readonly cargo: string; readonly source: string }
  | { readonly phonon: false; readonly reason: string }

export interface PhononBuildOptions {
  readonly packageDir: string
  readonly outputDirectory: string
  readonly targetDir: string
  readonly env?: Env
  readonly home?: string
  readonly run?: Runner
  readonly uid?: number
  readonly arch?: string
  readonly platform?: string
  readonly log?: (line: string) => void
}

const optedOut = (env: Env) => env[FALLBACK_VOICE_OPT_OUT] === '1'

/** Scrub absolute source paths that rustc can embed in panic locations. Use
 * Cargo's encoded form so paths (and existing encoded flags) retain spaces. */
export async function helperCompileEnv(env: Record<string, string>, options: PhononBuildOptions): Promise<Record<string, string>> {
  const home = options.home ?? env.HOME ?? homedir()
  const cargoHome = env.CARGO_HOME || join(env.HOME ?? home, '.cargo')
  const prefixes = new Map<string, string>()
  for (const [path, replacement] of [
    [home, '/build/home'], [options.packageDir, '/build/workspace'],
    [options.targetDir, '/build/target'], [cargoHome, '/build/cargo'],
  ] as const) {
    if (!path) continue
    const absolute = resolve(path)
    const canonical = await realpath(absolute).catch(() => absolute)
    for (const prefix of [absolute, canonical]) {
      if (prefix !== dirname(prefix)) prefixes.set(prefix, replacement)
    }
  }
  // rustc chooses the last matching prefix, so apply more specific paths
  // after their parents, and leave the caller's own remaps last of all.
  const flags = [...prefixes].sort(([a], [b]) => a.length - b.length)
    .map(([from, to]) => `--remap-path-prefix=${from}=${to}`)
  const separator = '\x1f'
  // Even an empty encoded value takes precedence; plain RUSTFLAGS are split
  // on whitespace by Cargo, not interpreted as shell-quoted arguments.
  const inherited = env.CARGO_ENCODED_RUSTFLAGS ?? (env.RUSTFLAGS ?? env.CARGO_BUILD_RUSTFLAGS ?? '')
    .split(/\p{White_Space}+/u).filter(Boolean).join(separator)
  if (inherited) flags.push(inherited)
  return { ...env, CARGO_ENCODED_RUSTFLAGS: flags.join(separator) }
}

/** Build stage: compile, validate and copy the helper plus notice, and write
 * the voice-build manifest. Throws with a precise message unless the caller
 * deliberately opted out of Phonon. */
export async function buildPhononHelper(options: PhononBuildOptions): Promise<VoiceBuild> {
  const env = options.env ?? process.env
  const run = options.run ?? defaultRunner
  const log = options.log ?? (line => console.warn(line))
  const helper = join(options.outputDirectory, PHONON_HELPER)
  const notice = join(options.outputDirectory, PHONON_NOTICE)
  await mkdir(options.outputDirectory, { recursive: true })
  await rm(helper, { force: true })
  await rm(notice, { force: true })
  const record = async (result: VoiceBuild) => {
    await writeFile(join(options.outputDirectory, VOICE_BUILD_MANIFEST), `${JSON.stringify(result, null, 2)}\n`, 'utf8')
    return result
  }
  const fail = async (message: string): Promise<VoiceBuild> => {
    if (!optedOut(env)) throw new Error(message)
    log(`${FALLBACK_VOICE_OPT_OUT}=1: building WITHOUT the Phonon voice. Live voice will use the fallback.\n${message}`)
    return record({ phonon: false, reason: message.split('\n')[0]! })
  }
  const sources = await validatePhononSources(options.packageDir)
  if (sources.length) return fail(`Phonon sources are incomplete:\n${sources.join('\n')}`)
  const lookup = await findCargo({ env, ...(options.home === undefined ? {} : { home: options.home }), run, ...(options.uid === undefined ? {} : { uid: options.uid }) })
  if (!lookup.ok) return fail(missingCargoMessage(lookup))
  log(`Phonon helper: using ${lookup.version} from ${lookup.cargo} (${lookup.source}).`)
  const manifest = join(options.packageDir, 'native/phonon/Cargo.toml')
  const compileEnv = await helperCompileEnv(lookup.env, options)
  const compiled = await run([lookup.cargo, 'build', '--locked', '--release', '--manifest-path', manifest, '--target-dir', options.targetDir], compileEnv, true)
  if (compiled.exitCode !== 0) {
    return fail(`Phonon helper compilation failed (cargo exited ${compiled.exitCode}). See the Cargo output above; a first build needs network access to fetch crates listed in Cargo.lock.`)
  }
  const built = join(options.targetDir, 'release', PHONON_HELPER)
  const problems = await validatePhononHelper(built, options.arch, options.platform)
  if (problems.length) return fail(problems.join('\n'))
  await cp(built, helper)
  await cp(join(options.packageDir, 'assets/notices', PHONON_NOTICE), notice)
  const copied = [...await validatePhononHelper(helper, options.arch, options.platform), ...await validatePhononNotice(notice)]
  if (copied.length) return fail(copied.join('\n'))
  return record({ phonon: true, cargo: lookup.version, source: lookup.source })
}

/** Packaging stage: the app directory must carry a valid helper and notice,
 * unless its build manifest records a deliberate fallback build. */
export async function validatePackagedVoice(appDirectory: string, options: { arch?: string; release?: boolean } = {}): Promise<VoiceBuild> {
  let manifest: unknown
  try { manifest = JSON.parse(await readFile(join(appDirectory, VOICE_BUILD_MANIFEST), 'utf8')) } catch { manifest = undefined }
  const deliberate = typeof manifest === 'object' && manifest !== null && (manifest as { phonon?: unknown }).phonon === false
  if (deliberate && !options.release) {
    const reason = String((manifest as { reason?: unknown }).reason ?? 'unknown')
    return { phonon: false, reason }
  }
  const problems = [
    ...await validatePhononHelper(join(appDirectory, PHONON_HELPER), options.arch),
    ...await validatePhononNotice(join(appDirectory, PHONON_NOTICE)),
  ]
  if (problems.length) {
    throw new Error([
      'The desktop build is missing a valid Phonon voice helper, so packaging stopped.',
      ...problems,
      deliberate ? `Release packaging never accepts a ${FALLBACK_VOICE_OPT_OUT}=1 build.` : 'Rebuild with `bun scripts/buildDesktop.ts` after installing Cargo (https://rustup.rs).',
    ].join('\n'))
  }
  return { phonon: true, cargo: 'validated', source: 'package' }
}
