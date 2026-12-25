// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { chmod, cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import {
  buildPhononHelper, cargoCandidates, cargoEnv, FALLBACK_VOICE_OPT_OUT, findCargo, missingCargoMessage,
  PHONON_HELPER, PHONON_NOTICE, type Runner, untrustedReason, validatePackagedVoice, validatePhononHelper, VOICE_BUILD_MANIFEST,
} from '../scripts/phononToolchain.js'

const PACKAGE_DIR = resolve(import.meta.dir, '..')
const dirs: string[] = []
const temp = async () => { const d = await mkdtemp(join(tmpdir(), 'phonon-tc-')); dirs.push(d); return d }
afterEach(async () => { for (const d of dirs.splice(0)) await rm(d, { recursive: true, force: true }) })

/** A fake Mach-O for this CPU large enough to pass the size floor. */
function fakeHelper(arch = process.arch): Uint8Array {
  const bytes = new Uint8Array(300 * 1024)
  const view = new DataView(bytes.buffer)
  view.setUint32(0, 0xfeedfacf, true)
  view.setUint32(4, arch === 'arm64' ? 0x0100000c : 0x01000007, true)
  return bytes
}
async function executable(path: string, body: string | Uint8Array = '#!/bin/sh\n') {
  await mkdir(join(path, '..'), { recursive: true })
  await writeFile(path, body)
  await chmod(path, 0o755)
}
async function fakePackage(root: string) {
  await mkdir(join(root, 'native/phonon/src'), { recursive: true })
  for (const f of ['Cargo.toml', 'Cargo.lock', 'src/main.rs']) await writeFile(join(root, 'native/phonon', f), 'x')
  await mkdir(join(root, 'assets/notices'), { recursive: true })
  await cp(join(PACKAGE_DIR, 'assets/notices', PHONON_NOTICE), join(root, 'assets/notices', PHONON_NOTICE))
}
/** Runner that answers `--version` and simulates `cargo build` writing a helper. */
function fakeCargo(opts: { version?: string; build?: 'ok' | 'fail' | 'tiny' | 'wrong-arch' } = {}): { run: Runner; calls: string[][]; envs: Record<string, string>[] } {
  const calls: string[][] = [], envs: Record<string, string>[] = []
  const run: Runner = async (argv, env) => {
    calls.push([...argv]); envs.push(env)
    if (argv[1] === '--version') return { exitCode: opts.version === undefined ? 0 : 1, stdout: opts.version === undefined ? 'cargo 1.93.0 (abc 2026-01-01)\n' : '', stderr: opts.version ?? '' }
    const target = argv[argv.indexOf('--target-dir') + 1]!
    if (opts.build === 'fail') return { exitCode: 101, stdout: '', stderr: '' }
    const body = opts.build === 'tiny' ? new Uint8Array(10) : fakeHelper(opts.build === 'wrong-arch' ? (process.arch === 'arm64' ? 'x64' : 'arm64') : process.arch)
    await executable(join(target, 'release', PHONON_HELPER), body)
    return { exitCode: 0, stdout: '', stderr: '' }
  }
  return { run, calls, envs }
}

test('candidates include the normal rustup home location even when PATH is sparse', () => {
  const list = cargoCandidates({ PATH: '/usr/bin:/bin' }, '/Users/me')
  expect(list.map(c => c.path)).toContain('/Users/me/.cargo/bin/cargo')
  expect(list.map(c => c.path)).toContain('/opt/homebrew/bin/cargo')
  expect(list[0]!.path).toBe('/usr/bin/cargo')
  // Explicit CARGO wins, relative PATH entries are ignored.
  const explicit = cargoCandidates({ CARGO: '/x/cargo', PATH: 'rel:/usr/bin', CARGO_HOME: '/ch' }, undefined)
  expect(explicit.map(c => c.source)).toEqual(['CARGO', 'PATH', 'CARGO_HOME', 'Homebrew', 'Homebrew (Intel)'])
})

test('sparse PATH still finds ~/.cargo/bin/cargo and puts its directory on the child PATH without auto-installing', async () => {
  const home = await temp()
  await executable(join(home, '.cargo/bin/cargo'))
  const { run, envs } = fakeCargo()
  const found = await findCargo({ env: { PATH: '/usr/bin:/bin' }, home, run })
  expect(found.ok).toBe(true)
  if (!found.ok) return
  expect(found.cargo).toBe(join(home, '.cargo/bin/cargo'))
  expect(found.source).toBe('~/.cargo/bin')
  expect(found.version).toMatch(/^cargo 1\.93\.0/)
  expect(envs[0]!.PATH!.split(':')[0]).toBe(join(home, '.cargo/bin'))
  expect(envs[0]!.RUSTUP_AUTO_INSTALL).toBe('0')
})

test('missing Cargo reports every searched location and the actionable fixes', async () => {
  const home = await temp()
  const found = await findCargo({ env: { PATH: '' }, home, run: fakeCargo().run })
  expect(found.ok).toBe(false)
  if (found.ok) return
  const message = missingCargoMessage(found)
  expect(message).toContain(join(home, '.cargo/bin/cargo'))
  expect(message).toContain('https://rustup.rs')
  expect(message).toContain('CARGO=')
  expect(message).toContain(FALLBACK_VOICE_OPT_OUT)
})

test('a rustup proxy without a toolchain is refused with its error, never treated as found', async () => {
  const home = await temp()
  await executable(join(home, '.cargo/bin/cargo'))
  const found = await findCargo({ env: { PATH: '' }, home, run: fakeCargo({ version: 'error: no default toolchain configured' }).run })
  expect(found.ok).toBe(false)
  if (found.ok) return
  expect(found.rejected.join('\n')).toContain('no default toolchain configured')
})

test('world-writable or non-executable cargo candidates are refused', async () => {
  const dir = await temp()
  const cargo = join(dir, 'bin/cargo')
  await executable(cargo)
  await chmod(cargo, 0o777)
  expect(await untrustedReason(cargo)).toContain('writable by other users')
  await chmod(cargo, 0o644)
  expect(await untrustedReason(cargo)).toBe('not executable')
  await chmod(cargo, 0o755)
  await chmod(join(dir, 'bin'), 0o777)
  expect(await untrustedReason(cargo)).toContain('directory')
  await chmod(join(dir, 'bin'), 0o755)
  expect(await untrustedReason(cargo)).toBeUndefined()
  expect(await untrustedReason(join(dir, 'nope'))).toBe('not found')
})

test('cargoEnv keeps the inherited PATH after the toolchain directory without duplicates', () => {
  const env = cargoEnv({ PATH: '/a:/u/.cargo/bin:/b', HOME: '/u' }, '/u/.cargo/bin/cargo')
  expect(env.PATH).toBe('/u/.cargo/bin:/a:/b')
  expect(env.HOME).toBe('/u')
})

test('helper validation rejects missing, truncated, non-executable, wrong-CPU and non-Mach-O helpers', async () => {
  const dir = await temp()
  const path = join(dir, PHONON_HELPER)
  expect((await validatePhononHelper(path))[0]).toContain('missing')
  await executable(path, new Uint8Array(10))
  expect((await validatePhononHelper(path, process.arch, 'darwin')).join('\n')).toContain('truncated')
  await executable(path, fakeHelper())
  expect(await validatePhononHelper(path, process.arch, 'darwin')).toEqual([])
  await chmod(path, 0o644)
  expect((await validatePhononHelper(path, process.arch, 'darwin')).join('\n')).toContain('not executable')
  await executable(path, fakeHelper(process.arch === 'arm64' ? 'x64' : 'arm64'))
  expect((await validatePhononHelper(path, process.arch, 'darwin')).join('\n')).toContain('different CPU')
  await executable(path, new Uint8Array(300 * 1024).fill(0x41))
  expect((await validatePhononHelper(path, process.arch, 'darwin')).join('\n')).toContain('not a 64-bit macOS executable')
})

test('a normal build without Cargo fails loudly and writes no helper or manifest', async () => {
  const pkg = await temp(), out = await temp(), home = await temp()
  await fakePackage(pkg)
  await expect(buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), env: { PATH: '' }, home, run: fakeCargo().run }))
    .rejects.toThrow('no usable installation was found')
  expect(await Bun.file(join(out, PHONON_HELPER)).exists()).toBe(false)
  expect(await Bun.file(join(out, VOICE_BUILD_MANIFEST)).exists()).toBe(false)
})

test('the deliberate opt-out records the fallback and its reason, and packaging accepts it only outside release', async () => {
  const pkg = await temp(), out = await temp(), home = await temp()
  await fakePackage(pkg)
  const logs: string[] = []
  const result = await buildPhononHelper({
    packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), env: { PATH: '', [FALLBACK_VOICE_OPT_OUT]: '1' }, home, run: fakeCargo().run, log: l => logs.push(l),
  })
  expect(result.phonon).toBe(false)
  expect(logs.join('\n')).toContain('WITHOUT the Phonon voice')
  const manifest = JSON.parse(await readFile(join(out, VOICE_BUILD_MANIFEST), 'utf8'))
  expect(manifest).toEqual({ phonon: false, reason: expect.stringContaining('Cargo') })
  expect((await validatePackagedVoice(out)).phonon).toBe(false)
  await expect(validatePackagedVoice(out, { release: true })).rejects.toThrow('never accepts')
})

test('compilation failure, truncated output and wrong CPU stop a normal build', async () => {
  for (const [build, message] of [['fail', 'compilation failed'], ['tiny', 'truncated'], ['wrong-arch', 'different CPU']] as const) {
    const pkg = await temp(), out = await temp(), home = await temp()
    await fakePackage(pkg)
    await executable(join(home, '.cargo/bin/cargo'))
    // The fixture targets macOS even when this test runs on a Linux host.
    await expect(buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), platform: 'darwin', env: { PATH: '' }, home, run: fakeCargo({ build }).run, log: () => {} }))
      .rejects.toThrow(message)
  }
})

test('incomplete sources or a bad notice stop the build before Cargo runs', async () => {
  const pkg = await temp(), out = await temp(), home = await temp()
  await fakePackage(pkg)
  await writeFile(join(pkg, 'assets/notices', PHONON_NOTICE), 'nothing useful')
  const cargo = fakeCargo()
  await expect(buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), env: { PATH: '' }, home, run: cargo.run }))
    .rejects.toThrow('Apache-2.0 license text')
  await rm(join(pkg, 'native/phonon/Cargo.lock'))
  await expect(buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), env: { PATH: '' }, home, run: cargo.run }))
    .rejects.toThrow('Cargo.lock is missing')
  expect(cargo.calls).toEqual([])
})

test.each([
  { name: 'plain flags', flags: { RUSTFLAGS: ' -C\topt-level=2  --cfg=test_flag ' }, args: ['-C', 'opt-level=2', '--cfg=test_flag'] },
  { name: 'encoded flags', flags: { CARGO_ENCODED_RUSTFLAGS: '-C\x1flink-arg=/demo path/value\x1f--remap-path-prefix=/Users/demo=/caller', RUSTFLAGS: '--cfg=ignored' }, args: ['-C', 'link-arg=/demo path/value', '--remap-path-prefix=/Users/demo=/caller'] },
  { name: 'empty encoded flags', flags: { CARGO_ENCODED_RUSTFLAGS: '', RUSTFLAGS: '--cfg=ignored' }, args: [] },
  { name: 'build flags', flags: { CARGO_BUILD_RUSTFLAGS: '--cfg=build_flag' }, args: ['--cfg=build_flag'] },
])('compile remaps build paths and preserves $name', async ({ flags, args }) => {
  const root = await temp(), pkg = join(root, 'demo project'), out = join(root, 'out')
  const cargoPath = join(root, 'bin/cargo')
  const home = '/Users/demo', cargoHome = '/demo cargo/cache', targetDir = join(pkg, 'demo target')
  await fakePackage(pkg)
  await executable(cargoPath)
  const cargo = fakeCargo()
  await buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir, platform: 'darwin', env: { HOME: home, CARGO_HOME: cargoHome, CARGO: cargoPath, PATH: '', ...flags }, run: cargo.run, log: () => {} })
  expect(cargo.calls).toEqual([[cargoPath, '--version'], [cargoPath, 'build', '--locked', '--release', '--manifest-path', join(pkg, 'native/phonon/Cargo.toml'), '--target-dir', targetDir]])
  expect(cargo.envs[0]!.CARGO_ENCODED_RUSTFLAGS).toBe(flags.CARGO_ENCODED_RUSTFLAGS)
  const encoded = cargo.envs[1]!.CARGO_ENCODED_RUSTFLAGS!.split('\x1f')
  const remaps = encoded.slice(0, encoded.length - args.length)
  const workspace = `--remap-path-prefix=${pkg}=/build/workspace`
  const target = `--remap-path-prefix=${targetDir}=/build/target`
  expect(remaps).toContain(`--remap-path-prefix=${home}=/build/home`)
  expect(remaps).toContain(`--remap-path-prefix=${cargoHome}=/build/cargo`)
  expect(remaps).toContain(workspace)
  expect(remaps).toContain(target)
  expect(remaps.indexOf(workspace)).toBeLessThan(remaps.indexOf(target))
  expect(encoded.slice(remaps.length)).toEqual([...args])
})

test('success copies a validated helper and notice, records the engine and passes packaging validation', async () => {
  const pkg = await temp(), out = await temp(), home = await temp()
  await fakePackage(pkg)
  await executable(join(home, '.cargo/bin/cargo'))
  const cargo = fakeCargo()
  const result = await buildPhononHelper({ packageDir: pkg, outputDirectory: out, targetDir: join(out, 't'), platform: 'darwin', env: { PATH: '/usr/bin' }, home, run: cargo.run, log: () => {} })
  expect(result).toEqual({ phonon: true, cargo: 'cargo 1.93.0 (abc 2026-01-01)', source: '~/.cargo/bin' })
  const buildCall = cargo.calls.find(c => c.includes('build'))!
  expect(buildCall).toContain('--locked')
  expect(await validatePhononHelper(join(out, PHONON_HELPER))).toEqual([])
  expect((await validatePackagedVoice(out, { release: true })).phonon).toBe(true)
  // A later bad copy in the app directory is caught at packaging time.
  await writeFile(join(out, PHONON_HELPER), 'x')
  await expect(validatePackagedVoice(out)).rejects.toThrow('Phonon voice helper')
})
