// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Build the ffmpeg and ffprobe programs the macOS app ships, from the pinned
 * official FFmpeg source release, as an LGPL-2.1-or-later configuration.
 *
 * Prebuilt macOS downloads enable GPL encoders such as x264 and x265, so the
 * app builds FFmpeg itself. The tarball is fetched over https and must match
 * the pinned SHA-256 before it is unpacked. Autodetection is off, so nothing
 * from the build machine (Homebrew libraries, nasm, pkg-config) leaks in, and
 * the programs link only macOS system libraries. GPL, nonfree and version-3
 * options are never passed, and every build must report the LGPL before it is
 * cached or packaged.
 *
 * Run directly to build or refresh the cache: `bun scripts/ffmpegBundle.ts [--arch arm64|x64]`.
 */

import { chmod, cp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { availableParallelism } from 'node:os'
import { join } from 'node:path'

import { cachedDownload, PACKAGE_DIR, REPO_ROOT } from './buildCommon.js'
import { machOExecutableProblems } from './machO.js'

export const FFMPEG_VERSION = '9.1'
export const FFMPEG_SOURCE_URL = `https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz`
/** Same pin as Homebrew's and MacPorts' FFmpeg 9.1 packages (12,557,532 bytes). */
export const FFMPEG_SOURCE_SHA256 = '1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433'
export const FFMPEG_TOOLS = ['ffmpeg', 'ffprobe'] as const
/** Folder beside the packaged CLI (`Contents/Resources/runtime/ffmpeg`); `mediaExecutable` looks here first. */
export const FFMPEG_RUNTIME_DIR = 'ffmpeg'
export const FFMPEG_NOTICE = 'FFmpeg-LICENSE.txt'
export const FFMPEG_VERSION_FILE = 'FFmpeg-version.txt'
/** Electron's LSMinimumSystemVersion for the packaged app. */
export const FFMPEG_MIN_MACOS = '13.0'
export const FFMPEG_CACHE_DIR = join(REPO_ROOT, 'node_modules/.cache/xerxes-ffmpeg')
const MANIFEST = 'ffmpeg-build.json'
const MIN_TOOL_BYTES = 1024 * 1024
/** Bump when the build steps change in a way the configure options do not capture. */
const RECIPE = 1

export type MacArch = 'arm64' | 'x64'
export interface FfmpegBuild { readonly dir: string; readonly arch: MacArch; readonly configure: readonly string[] }
export interface FfmpegBuildOptions { readonly cacheDir?: string; readonly arch?: string; readonly log?: (line: string) => void }
interface Output { readonly exitCode: number; readonly stdout: string; readonly stderr: string }

export function macArch(arch: string): MacArch {
  if (arch !== 'arm64' && arch !== 'x64') throw new Error(`FFmpeg is bundled only for arm64 and x64 Macs, not ${arch}.`)
  return arch
}

/** LGPL configure options: no GPL, nonfree or version-3 code and no autodetected external libraries. */
export function ffmpegConfigureArgs(arch: MacArch, host: string = process.arch): string[] {
  const target = `-arch ${arch === 'arm64' ? 'arm64' : 'x86_64'} -mmacosx-version-min=${FFMPEG_MIN_MACOS}`
  return [
    // Autodetection also covers threads and zlib, which ffmpeg itself and the PNG decoder need.
    '--disable-autodetect', '--enable-pthreads', '--enable-zlib',
    '--disable-network', '--disable-ffplay', '--disable-doc', '--disable-debug',
    '--disable-shared', '--enable-static',
    '--cc=/usr/bin/clang', '--target-os=darwin', `--arch=${arch === 'arm64' ? 'aarch64' : 'x86_64'}`,
    `--extra-cflags=${target}`, `--extra-ldflags=${target}`,
    // nasm would have to come from the build machine; the C and inline-assembly paths need nothing extra.
    ...(arch === 'x64' ? ['--disable-x86asm'] : []),
    ...(arch === host ? [] : ['--enable-cross-compile']),
  ]
}

export function verifySourceDigest(bytes: Uint8Array): void {
  const digest = new Bun.CryptoHasher('sha256').update(bytes).digest('hex')
  if (digest !== FFMPEG_SOURCE_SHA256) throw new Error(`FFmpeg source SHA-256 mismatch: expected ${FFMPEG_SOURCE_SHA256}, got ${digest}.`)
}

/** Problems in `-version` and `-L` output: another release, a GPL, nonfree or version-3 configuration, or a license other than LGPL 2.1+. */
export function licenseProblems(tool: string, version: string, license: string): string[] {
  const problems: string[] = []
  if (!version.startsWith(`${tool} version ${FFMPEG_VERSION} `)) problems.push(`${tool} does not report FFmpeg ${FFMPEG_VERSION}.`)
  const configuration = version.split('\n').find(line => line.trimStart().startsWith('configuration:'))
  if (configuration === undefined) problems.push(`${tool} does not report its configuration.`)
  else for (const flag of ['--enable-gpl', '--enable-nonfree', '--enable-version3']) if (configuration.includes(flag)) problems.push(`${tool} was configured with ${flag}.`)
  const text = license.replace(/\s+/g, ' ')
  if (!text.includes('GNU Lesser General Public License') || !text.includes('version 2.1 of the License')) problems.push(`${tool} does not report the LGPL version 2.1 or later.`)
  return problems
}

/** Problems in `otool -L` output: any linked library outside macOS itself. */
export function linkageProblems(tool: string, otool: string): string[] {
  return otool.split('\n').slice(1).map(line => line.trim()).filter(line => line && !line.endsWith(':'))
    .map(line => line.split(' (')[0]!)
    .filter(lib => !lib.startsWith('/usr/lib/') && !lib.startsWith('/System/Library/'))
    .map(lib => `${tool} links ${lib}, which is not part of macOS.`)
}

export function noticeProblems(text: string): string[] {
  const required = [`FFmpeg ${FFMPEG_VERSION}`, FFMPEG_SOURCE_SHA256, 'GNU LESSER GENERAL PUBLIC LICENSE', 'Version 2.1, February 1999', 'Independent JPEG Group']
  return required.filter(part => !text.includes(part)).map(part => `FFmpeg notice is missing "${part}".`)
}

/** Child environment: system tools only, so Homebrew's pkg-config, nasm and libraries stay out of the build. */
function buildEnv(): Record<string, string> {
  const env: Record<string, string> = { PATH: '/usr/bin:/bin:/usr/sbin:/sbin', LC_ALL: 'C', MACOSX_DEPLOYMENT_TARGET: FFMPEG_MIN_MACOS }
  for (const key of ['HOME', 'TMPDIR', 'DEVELOPER_DIR']) { const value = process.env[key]; if (value) env[key] = value }
  return env
}

async function capture(argv: readonly string[], cwd?: string): Promise<Output> {
  const child = Bun.spawn([...argv], { ...(cwd === undefined ? {} : { cwd }), env: buildEnv(), stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { exitCode, stdout, stderr }
}

async function step(argv: readonly string[], cwd: string, label: string, logFile: string): Promise<void> {
  const out = await capture(argv, cwd)
  await writeFile(logFile, `$ ${argv.join(' ')}\n${out.stdout}\n${out.stderr}`)
  if (out.exitCode === 0) return
  const tail = `${out.stdout}\n${out.stderr}`.trim().split('\n').slice(-25).join('\n')
  throw new Error(`${label} failed (exit ${out.exitCode}). Last output:\n${tail}\nFull log: ${logFile}`)
}

/** Both tools in `dir` are Mach-O executables for `arch`, run, report FFmpeg under the LGPL 2.1+ and link only macOS libraries. */
export async function checkFfmpegTools(dir: string, arch: string = process.arch): Promise<string[]> {
  const problems: string[] = []
  for (const tool of FFMPEG_TOOLS) {
    const path = join(dir, tool)
    const binary = await machOExecutableProblems(path, `Bundled ${tool}`, { arch, minBytes: MIN_TOOL_BYTES })
    if (binary.length) { problems.push(...binary); continue }
    const [version, license, otool] = await Promise.all([capture([path, '-version']), capture([path, '-hide_banner', '-L']), capture(['/usr/bin/otool', '-L', path])])
    if (version.exitCode !== 0 || license.exitCode !== 0) {
      problems.push(`${tool} at ${path} does not run (exit ${version.exitCode || license.exitCode}): ${(version.stderr || license.stderr).trim().slice(0, 300)}`)
      continue
    }
    problems.push(...licenseProblems(tool, version.stdout, license.stdout))
    if (otool.exitCode !== 0) problems.push(`otool could not read ${path}: ${otool.stderr.trim().slice(0, 300)}`)
    else problems.push(...linkageProblems(tool, otool.stdout))
  }
  return problems
}

/** Each signed tool verifies strictly and carries the hardened runtime. They need no entitlements. */
export async function signatureProblems(dir: string): Promise<string[]> {
  const problems: string[] = []
  for (const tool of FFMPEG_TOOLS) {
    const path = join(dir, tool)
    const verify = await capture(['/usr/bin/codesign', '--verify', '--strict', path])
    if (verify.exitCode !== 0) problems.push(`${tool} signature does not verify: ${verify.stderr.trim().slice(0, 300)}`)
    const details = await capture(['/usr/bin/codesign', '--display', '--verbose=2', path])
    if (!/flags=0x[0-9a-f]+\([^)]*\bruntime\b/.test(details.stderr)) problems.push(`${tool} is not signed with the hardened runtime.`)
  }
  return problems
}

/** Build ffmpeg and ffprobe for one Mac CPU, or reuse a cached build after checking it again. */
export async function buildFfmpeg(options: FfmpegBuildOptions = {}): Promise<FfmpegBuild> {
  const arch = macArch(options.arch ?? process.arch), cacheDir = options.cacheDir ?? FFMPEG_CACHE_DIR
  const log = options.log ?? (line => console.log(line))
  const configure = ffmpegConfigureArgs(arch)
  const key = new Bun.CryptoHasher('sha256').update(JSON.stringify([RECIPE, FFMPEG_VERSION, FFMPEG_SOURCE_SHA256, arch, configure])).digest('hex').slice(0, 16)
  const dir = join(cacheDir, `ffmpeg-${FFMPEG_VERSION}-${arch}-${key}`)
  if (await Bun.file(join(dir, MANIFEST)).exists() && !(await checkFfmpegTools(dir, arch)).length) {
    log(`FFmpeg ${FFMPEG_VERSION} (${arch}, LGPL): using the cached build in ${dir}`)
    return { dir, arch, configure }
  }
  if (process.platform !== 'darwin') throw new Error('The bundled FFmpeg tools are built only on macOS.')

  await mkdir(cacheDir, { recursive: true })
  const tarball = join(cacheDir, `ffmpeg-${FFMPEG_VERSION}.tar.xz`)
  try { verifySourceDigest(await cachedDownload(tarball, FFMPEG_SOURCE_URL, 'FFmpeg source')) } catch (error) {
    await rm(tarball, { force: true })
    throw error
  }

  // A fresh directory per build: the verified archive is unpacked into it and nothing else.
  const work = join(cacheDir, `work-${arch}-${key}`), staging = `${dir}.partial`
  await rm(work, { recursive: true, force: true })
  await mkdir(work, { recursive: true })
  await step(['/usr/bin/tar', '-xJf', tarball, '-C', work], work, 'Unpacking the FFmpeg source', join(work, 'unpack.log'))
  const source = join(work, `ffmpeg-${FFMPEG_VERSION}`)
  if ((await readFile(join(source, 'RELEASE'), 'utf8')).trim() !== FFMPEG_VERSION) throw new Error(`The FFmpeg source is not release ${FFMPEG_VERSION}.`)
  log(`FFmpeg ${FFMPEG_VERSION} (${arch}): configuring an LGPL build`)
  await step(['/bin/sh', './configure', ...configure], source, 'FFmpeg configure', join(work, 'configure.log'))
  log(`FFmpeg ${FFMPEG_VERSION} (${arch}): compiling ffmpeg and ffprobe`)
  await step(['/usr/bin/make', `-j${availableParallelism()}`, ...FFMPEG_TOOLS], source, 'FFmpeg build', join(work, 'make.log'))

  await rm(staging, { recursive: true, force: true })
  await mkdir(staging, { recursive: true })
  for (const tool of FFMPEG_TOOLS) {
    await cp(join(source, tool), join(staging, tool))
    await chmod(join(staging, tool), 0o755)
  }
  const problems = await checkFfmpegTools(staging, arch)
  if (problems.length) throw new Error([`The FFmpeg ${FFMPEG_VERSION} build failed its checks, so nothing was cached.`, ...problems].join('\n'))
  await writeFile(join(staging, MANIFEST), `${JSON.stringify({ version: FFMPEG_VERSION, source: FFMPEG_SOURCE_URL, sha256: FFMPEG_SOURCE_SHA256, arch, configure }, null, 2)}\n`)
  await rm(dir, { recursive: true, force: true })
  await rename(staging, dir)
  await rm(work, { recursive: true, force: true })
  log(`FFmpeg ${FFMPEG_VERSION} (${arch}, LGPL): built ${dir}`)
  return { dir, arch, configure }
}

/** Release, source and configure options of the copy inside the app, so anyone can rebuild it. */
export function ffmpegVersionText(build: Pick<FfmpegBuild, 'arch' | 'configure'>): string {
  const word = (text: string) => /^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`
  // Keep `--option=` bare and quote only the value, as FFmpeg's own `configuration:` line does.
  const quote = (arg: string) => { const option = /^(--[\w-]+=)(.*)$/s.exec(arg); return option ? option[1]! + word(option[2]!) : word(arg) }
  return [
    `FFmpeg ${FFMPEG_VERSION}: the ffmpeg and ffprobe programs, licensed under the GNU LGPL version 2.1 or later (see ${FFMPEG_NOTICE}).`,
    `Source: ${FFMPEG_SOURCE_URL}`,
    `SHA-256: ${FFMPEG_SOURCE_SHA256}`,
    `Built from the unmodified source for ${build.arch === 'arm64' ? 'Apple silicon (arm64)' : 'Intel (x86_64)'}, macOS ${FFMPEG_MIN_MACOS} or later, with:`,
    `  ./configure ${build.configure.map(quote).join(' ')}`,
    `  make ${FFMPEG_TOOLS.join(' ')}`,
    '',
  ].join('\n')
}

/** Copy the tools beside the packaged CLI and the notices beside Bun's at the Resources root. */
export async function installFfmpeg(build: FfmpegBuild, runtimeDir: string, resources: string, noticeSource = join(PACKAGE_DIR, 'assets/notices', FFMPEG_NOTICE)): Promise<void> {
  const notice = await readFile(noticeSource, 'utf8')
  const problems = noticeProblems(notice)
  if (problems.length) throw new Error(problems.join('\n'))
  const target = join(runtimeDir, FFMPEG_RUNTIME_DIR)
  await rm(target, { recursive: true, force: true })
  await mkdir(target, { recursive: true })
  for (const tool of FFMPEG_TOOLS) {
    await cp(join(build.dir, tool), join(target, tool))
    await chmod(join(target, tool), 0o755)
  }
  await writeFile(join(resources, FFMPEG_NOTICE), notice)
  await writeFile(join(resources, FFMPEG_VERSION_FILE), ffmpegVersionText(build))
}

if (import.meta.main) {
  const flag = process.argv.indexOf('--arch')
  const build = await buildFfmpeg(flag < 0 ? {} : { arch: process.argv[flag + 1] ?? '' })
  console.log(build.dir)
}
