// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { chmod, mkdir, readFile, realpath, stat, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import {
  FFMPEG_NOTICE, FFMPEG_RUNTIME_DIR, FFMPEG_SOURCE_SHA256, FFMPEG_TOOLS, FFMPEG_VERSION, FFMPEG_VERSION_FILE,
  ffmpegConfigureArgs, ffmpegVersionText, installFfmpeg, licenseProblems, linkageProblems, macArch, noticeProblems, verifySourceDigest,
} from '../scripts/ffmpegBundle.js'
import { mediaExecutable } from '../src/hub/supervisor/abilities/localMedia.js'
import { withTempDir } from './support/tempWorkspace.js'

const PACKAGE_DIR = resolve(import.meta.dir, '..')
const NOTICE = join(PACKAGE_DIR, 'assets/notices', FFMPEG_NOTICE)
const APP_FFMPEG = join(PACKAGE_DIR, 'dist/Xerxes Agents.app/Contents/Resources/runtime', FFMPEG_RUNTIME_DIR)

const VERSION = `ffmpeg version ${FFMPEG_VERSION} Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with Apple clang\nconfiguration: --disable-autodetect --enable-pthreads --enable-zlib\n`
const LGPL = 'ffmpeg is free software; you can redistribute it and/or\nmodify it under the terms of the GNU Lesser General Public\nLicense as published by the Free Software Foundation; either\nversion 2.1 of the License, or (at your option) any later version.\n'
const GPL = 'ffmpeg is free software; you can redistribute it and/or modify\nit under the terms of the GNU General Public License as published by\nthe Free Software Foundation; either version 2 of the License, or\n(at your option) any later version.\n'

test('configure stays LGPL: no GPL, nonfree, version-3 or external libraries, and no autodetected build-machine libraries', () => {
  for (const arch of ['arm64', 'x64'] as const) {
    const args = ffmpegConfigureArgs(arch, 'arm64')
    expect(args).toEqual(expect.arrayContaining(['--disable-autodetect', '--enable-pthreads', '--enable-zlib', '--disable-network', '--disable-ffplay']))
    expect(args.filter(a => /^--enable-(gpl|nonfree|version3|lib)/.test(a))).toEqual([])
    expect(args.filter(a => a.includes('-mmacosx-version-min=13.0'))).toHaveLength(2)
  }
  expect(ffmpegConfigureArgs('x64', 'arm64')).toEqual(expect.arrayContaining(['--arch=x86_64', '--disable-x86asm', '--enable-cross-compile']))
  expect(ffmpegConfigureArgs('arm64', 'arm64')).not.toContain('--enable-cross-compile')
  expect(ffmpegConfigureArgs('arm64', 'arm64')).toContain('--arch=aarch64')
  expect(() => macArch('ia32')).toThrow('arm64 and x64')
})

test('a source archive that does not match the pinned SHA-256 is refused', () => {
  expect(FFMPEG_SOURCE_SHA256).toMatch(/^[0-9a-f]{64}$/)
  expect(() => verifySourceDigest(new TextEncoder().encode('not the FFmpeg release'))).toThrow('SHA-256 mismatch')
})

test('license checks accept only FFmpeg 9.1 configured and reported as LGPL 2.1 or later', () => {
  expect(licenseProblems('ffmpeg', VERSION, LGPL)).toEqual([])
  expect(licenseProblems('ffmpeg', VERSION, GPL).join('\n')).toContain('LGPL')
  expect(licenseProblems('ffmpeg', VERSION.replace('--enable-zlib', '--enable-zlib --enable-gpl --enable-libx264'), LGPL).join('\n')).toContain('--enable-gpl')
  expect(licenseProblems('ffmpeg', VERSION.replace('--enable-zlib', '--enable-nonfree'), LGPL).join('\n')).toContain('--enable-nonfree')
  expect(licenseProblems('ffmpeg', VERSION.replace(`version ${FFMPEG_VERSION} `, 'version 8.0 '), LGPL).join('\n')).toContain(`FFmpeg ${FFMPEG_VERSION}`)
  expect(licenseProblems('ffprobe', VERSION.replace('configuration:', 'config:'), LGPL).join('\n')).toContain('configuration')
})

test('the tools may link only macOS system libraries', () => {
  const system = 'ffmpeg:\n\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n\t/usr/lib/libz.1.dylib (compatibility version 1.0.0)\n\t/System/Library/Frameworks/CoreMedia.framework/Versions/A/CoreMedia (compatibility version 1.0.0)\n'
  expect(linkageProblems('ffmpeg', system)).toEqual([])
  expect(linkageProblems('ffmpeg', system + '\t/opt/homebrew/opt/x264/lib/libx264.164.dylib (compatibility version 164.0.0)\n')).toEqual([
    'ffmpeg links /opt/homebrew/opt/x264/lib/libx264.164.dylib, which is not part of macOS.',
  ])
})

test('the shipped notice names the release and source, credits the IJG and carries the LGPL 2.1 text', async () => {
  const notice = await readFile(NOTICE, 'utf8')
  expect(noticeProblems(notice)).toEqual([])
  expect(notice).toContain('https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz')
  expect(notice).toContain('Xerxes Agents does not own FFmpeg')
  expect(noticeProblems('FFmpeg').length).toBeGreaterThan(0)
})

test('installing puts both tools beside the packaged CLI as executables and the notices in Resources', () => withTempDir(async root => {
  const build = join(root, 'build'), resources = join(root, 'Resources'), runtime = join(resources, 'runtime')
  await Promise.all([mkdir(build, { recursive: true }), mkdir(runtime, { recursive: true })])
  for (const tool of FFMPEG_TOOLS) { await writeFile(join(build, tool), tool); await chmod(join(build, tool), 0o600) }
  const configure = ffmpegConfigureArgs('arm64', 'arm64')
  await installFfmpeg({ dir: build, arch: 'arm64', configure }, runtime, resources, NOTICE)
  for (const tool of FFMPEG_TOOLS) {
    const path = join(runtime, FFMPEG_RUNTIME_DIR, tool)
    expect(await readFile(path, 'utf8')).toBe(tool)
    expect((await stat(path)).mode & 0o777).toBe(0o755)
  }
  expect(await readFile(join(resources, FFMPEG_NOTICE), 'utf8')).toBe(await readFile(NOTICE, 'utf8'))
  const version = await readFile(join(resources, FFMPEG_VERSION_FILE), 'utf8')
  expect(version).toBe(ffmpegVersionText({ arch: 'arm64', configure }))
  expect(version).toContain(FFMPEG_SOURCE_SHA256)
  expect(version).toContain("--extra-cflags='-arch arm64 -mmacosx-version-min=13.0'")
  const bad = join(root, 'bad-notice.txt')
  await writeFile(bad, 'FFmpeg')
  await expect(installFfmpeg({ dir: build, arch: 'arm64', configure }, runtime, resources, bad)).rejects.toThrow('FFmpeg notice is missing')
}, 'xerxes-ffmpeg-install-'))

test('desktop packaging installs, signs and rechecks the bundled tools on every signing path', async () => {
  const packager = await readFile(join(PACKAGE_DIR, 'scripts/packageDesktopMac.ts'), 'utf8')
  expect(packager).toContain('await installFfmpeg(ffmpeg, runtimeDir, resources)')
  expect(packager).toContain("signFfmpeg(applicationBundle, local, false)")
  expect(packager).toContain("signFfmpeg(applicationBundle, '-', false)")
  expect(packager.match(/await checkSignedFfmpeg\(applicationBundle\)/g)).toHaveLength(2)
  const release = packager.slice(packager.indexOf('async function signForRelease'))
  expect(release.indexOf('await signFfmpeg(bundle, identity, true)')).toBeGreaterThan(0)
  expect(release.indexOf('await signFfmpeg(bundle, identity, true)')).toBeLessThan(release.indexOf('await sign(bundle)'))
  const signer = packager.slice(packager.indexOf('async function signFfmpeg'), packager.indexOf('async function checkSignedFfmpeg'))
  expect(signer).toContain("'--options', 'runtime'")
  expect(signer).not.toContain('--entitlements')
})

test('the bundled runtime looks for FFmpeg beside its own cli.js', () => withTempDir(async root => {
  const entry = join(root, 'entry.ts'), out = join(root, 'runtime')
  const source = join(PACKAGE_DIR, 'src/hub/supervisor/abilities/localMedia.ts')
  await writeFile(entry, `import { BUNDLED_MEDIA_DIR } from ${JSON.stringify(source)}\nconsole.log(BUNDLED_MEDIA_DIR)\n`)
  // Same target and minification as `build:runtime`.
  const built = await Bun.build({ entrypoints: [entry], target: 'bun', minify: true, outdir: out, naming: 'cli.js' })
  expect(built.success).toBe(true)
  const child = Bun.spawn([process.execPath, join(out, 'cli.js')], { cwd: root, stdout: 'pipe', stderr: 'pipe' })
  const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  expect(code, stderr).toBe(0)
  expect([join(out, FFMPEG_RUNTIME_DIR), join(await realpath(out), FFMPEG_RUNTIME_DIR)]).toContain(stdout.trim())
}, 'xerxes-ffmpeg-bundle-path-'))

const appBuilt = process.platform === 'darwin' && FFMPEG_TOOLS.every(tool => existsSync(join(APP_FFMPEG, tool)))

test.skipIf(!appBuilt)('the built app runs its own ffmpeg and ffprobe without a system install', () => withTempDir(async dir => {
  const env = { PATH: '/usr/bin:/bin', LC_ALL: 'C' }
  const run = (argv: string[]) => {
    const out = Bun.spawnSync(argv, { env, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
    return { code: out.exitCode, stdout: out.stdout.toString(), stderr: out.stderr.toString() }
  }
  for (const tool of FFMPEG_TOOLS) {
    const exe = mediaExecutable(tool, () => null, APP_FFMPEG)
    expect(exe).toBe(join(APP_FFMPEG, tool))
    const version = run([exe, '-version']), license = run([exe, '-hide_banner', '-L'])
    expect(version.code, version.stderr).toBe(0)
    expect(licenseProblems(tool, version.stdout, license.stdout)).toEqual([])
  }
  const still = join(dir, 'frame.png')
  const made = run([join(APP_FFMPEG, 'ffmpeg'), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=160x96', '-frames:v', '1', still])
  expect(made.code, made.stderr).toBe(0)
  const probe = run([join(APP_FFMPEG, 'ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,width,height', '-of', 'json', still])
  expect(probe.code, probe.stderr).toBe(0)
  expect(JSON.parse(probe.stdout)).toMatchObject({ streams: [{ codec_name: 'png', width: 160, height: 96 }] })
}, 'xerxes-ffmpeg-smoke-'))
