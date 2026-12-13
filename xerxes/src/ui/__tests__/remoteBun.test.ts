// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterAll, describe, expect, it } from 'vitest'
import { chmod, mkdir, mkdtemp, rm, stat, symlink } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { remoteBunInstallScript } from '../lib/remoteBun.js'
import { cachedWhich } from './support/opentuiHarness.js'
import { storedZip } from './support/zipArchive.js'

const BASE_TOOLS = ['sh', 'grep', 'cut', 'sed', 'mktemp', 'rm', 'mkdir', 'mv', 'chmod', 'cat', 'cp', 'basename', 'ldd', 'sysctl'] as const
const RELEASES = 'https://github.com/oven-sh/bun/releases/latest/download'
const DEFAULT_OVERRIDES = 'xerxes_has_avx2() { return 0; }\nxerxes_is_musl() { return 1; }\nxerxes_is_rosetta() { return 1; }'
const BUN_SCRIPT = remoteBunInstallScript()

let sharedBaseBin: Promise<string> | undefined
const getBaseBin = () => (sharedBaseBin ??= (async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-remote-bun-base-'))
  await Promise.all(BASE_TOOLS.map(async name => {
    const path = cachedWhich(name)
    if (path) await symlink(path, join(dir, name))
  }))
  return dir
})())
afterAll(async () => { if (sharedBaseBin) await rm(await sharedBaseBin, { recursive: true, force: true }) })

interface BunEnv {
  readonly bin: string
  readonly home: string
  readonly fixtures: string
  readonly executable: (name: string, body: string) => Promise<void>
  readonly tools: (names: readonly string[]) => Promise<void>
  readonly downloader: (name: 'curl' | 'wget') => Promise<void>
  readonly host: (system: string, machine: string) => Promise<void>
  readonly release: (asset: string, binary?: string, sum?: string) => Promise<void>
  readonly install: (overrides?: string) => Promise<{ code: number; output: string }>
  readonly calls: () => Promise<string[]>
}

async function withBunEnv(body: (env: BunEnv) => Promise<void>): Promise<void> {
  const [root, baseBin] = await Promise.all([mkdtemp(join(tmpdir(), 'xerxes-remote-bun-')), getBaseBin()])
  const bin = join(root, 'bin'), home = join(root, 'home'), fixtures = join(root, 'fixtures')
  await Promise.all([mkdir(bin), mkdir(home), mkdir(fixtures)])
  const executable = async (name: string, script: string) => {
    const file = join(bin, name)
    await Bun.write(file, `#!/bin/sh\nset -eu\n${script}`)
    await chmod(file, 0o755)
  }
  const tools = async (names: readonly string[]) => {
    await Promise.all(names.map(async name => {
      const path = cachedWhich(name)
      if (path) await symlink(path, join(bin, name))
    }))
  }
  const downloader = (name: 'curl' | 'wget') => executable(name, `out=''; url=''
while [ $# -gt 0 ]; do case "$1" in -o|-O) out=$2; shift 2 ;; https://*) url=$1; shift ;; *) shift ;; esac; done
echo "${name} $url" >> "$FIXTURES/calls"
[ -f "$FIXTURES/$(basename "$url")" ] || exit 22
cp "$FIXTURES/$(basename "$url")" "$out"
`)
  const host = (system: string, machine: string) => executable('uname', `case "$1" in -s) echo ${system} ;; -m) echo ${machine} ;; esac\n`)
  const release = async (asset: string, binary = '#!/bin/sh\necho 1.3.99\n', sum?: string) => {
    const zip = storedZip([{ path: `${asset}/` }, { path: `${asset}/bun`, content: binary, mode: 0o755 }])
    await Bun.write(join(fixtures, `${asset}.zip`), zip)
    const digest = sum ?? createHash('sha256').update(zip).digest('hex')
    await Bun.write(join(fixtures, 'SHASUMS256.txt'), `${'0'.repeat(64)}  bun-other.zip\n${digest}  ${asset}.zip\n`)
  }
  const install = async (overrides = DEFAULT_OVERRIDES) => {
    const child = Bun.spawn([join(baseBin, 'sh'), '-c', `${BUN_SCRIPT}\n${overrides}\nxerxes_install_bun`], {
      env: { HOME: home, PATH: `${bin}:${baseBin}`, TMPDIR: root, FIXTURES: fixtures }, stdout: 'pipe', stderr: 'pipe',
    })
    const [code, output] = await Promise.all([child.exited, new Response(child.stdout).text()])
    return { code, output: output.trim() }
  }
  const calls = async () => (await Bun.file(join(fixtures, 'calls')).exists() ? (await Bun.file(join(fixtures, 'calls')).text()).trim().split('\n') : [])
  try {
    await host('Linux', 'x86_64')
    await body({ bin, home, fixtures, executable, tools, downloader, host, release, install, calls })
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

describe('remoteBunInstallScript', () => {
  it.concurrent('installs Bun on a host that has wget but no curl, verified against the published checksum', () => withBunEnv(async env => {
    await Promise.all([env.tools(['unzip', 'shasum']), env.downloader('wget'), env.release('bun-linux-x64')])
    expect(await env.install()).toEqual({ code: 0, output: '' })
    const installed = join(env.home, '.bun/bin/bun')
    expect(await Bun.file(installed).text()).toBe('#!/bin/sh\necho 1.3.99\n')
    expect((await stat(installed)).mode & 0o777).toBe(0o755)
    expect(await env.calls()).toEqual([`wget ${RELEASES}/bun-linux-x64.zip`, `wget ${RELEASES}/SHASUMS256.txt`])
    expect(await Bun.file(join(env.home, '.bun/bin/bun.partial')).exists()).toBe(false)
  }))

  it.concurrent('prefers curl when both downloaders exist and replaces an outdated Bun in place', () => withBunEnv(async env => {
    await Promise.all([
      env.tools(['unzip', 'shasum']), env.downloader('curl'), env.downloader('wget'), env.release('bun-linux-x64'),
      mkdir(join(env.home, '.bun/bin'), { recursive: true }).then(() => Bun.write(join(env.home, '.bun/bin/bun'), 'old')),
    ])
    expect((await env.install()).code).toBe(0)
    expect(await Bun.file(join(env.home, '.bun/bin/bun')).text()).toContain('1.3.99')
    expect((await env.calls()).every(line => line.startsWith('curl '))).toBe(true)
  }))

  it.concurrent('refuses a download that does not match its checksum and leaves the existing Bun alone', () => withBunEnv(async env => {
    await Promise.all([
      env.tools(['unzip', 'shasum']), env.downloader('wget'),
      env.release('bun-linux-x64', '#!/bin/sh\necho tampered\n', 'f'.repeat(64)),
      mkdir(join(env.home, '.bun/bin'), { recursive: true }).then(() => Bun.write(join(env.home, '.bun/bin/bun'), 'old')),
    ])
    expect(await env.install()).toEqual({ code: 1, output: 'The Bun download did not match its published checksum. Reconnect to try again.' })
    expect(await Bun.file(join(env.home, '.bun/bin/bun')).text()).toBe('old')
  }))

  it.concurrent('unpacks with bsdtar when unzip is missing', () => withBunEnv(async env => {
    const installBsdtar = async () => {
      if (cachedWhich('bsdtar')) return env.tools(['bsdtar'])
      const unzip = cachedWhich('unzip')
      if (!unzip) throw new Error('this test needs bsdtar or unzip on the host')
      await env.executable('bsdtar', `archive=''; dir=''\nwhile [ $# -gt 0 ]; do case "$1" in -xf) archive=$2; shift 2 ;; -C) dir=$2; shift 2 ;; *) shift ;; esac; done\nexec '${unzip}' -oq "$archive" -d "$dir"\n`)
    }
    await Promise.all([installBsdtar(), env.tools(['shasum']), env.downloader('wget'), env.release('bun-linux-x64')])
    expect((await env.install()).code).toBe(0)
    expect(await Bun.file(join(env.home, '.bun/bin/bun')).exists()).toBe(true)
  }))

  it.concurrent('names exactly the tool to install when the host has no downloader or no unpacker', () => withBunEnv(async env => {
    await env.tools(['unzip'])
    expect(await env.install()).toEqual({ code: 1, output: 'Install curl or wget on this host, then reconnect.' })
    await Promise.all([rm(join(env.bin, 'unzip')), env.downloader('wget')])
    expect(await env.install()).toEqual({ code: 1, output: 'Install unzip on this host, then reconnect.' })
    expect(await env.calls()).toEqual([])
  }))

  it.concurrent('reports an unreachable release host without installing anything', () => withBunEnv(async env => {
    await Promise.all([env.tools(['unzip', 'shasum']), env.downloader('wget')])
    expect(await env.install()).toEqual({ code: 1, output: 'Could not download Bun. Check that this host can reach github.com.' })
    expect(await Bun.file(join(env.home, '.bun/bin/bun')).exists()).toBe(false)
  }))

  it.concurrent('chooses the official build for each host', async () => {
    const cases: ReadonlyArray<readonly [string, string, string, string]> = [
      ['Linux', 'x86_64', '', 'bun-linux-x64'],
      ['Linux', 'x86_64', 'xerxes_has_avx2() { return 1; }', 'bun-linux-x64-baseline'],
      ['Linux', 'x86_64', 'xerxes_is_musl() { return 0; }', 'bun-linux-x64-musl'],
      ['Linux', 'x86_64', 'xerxes_is_musl() { return 0; }\nxerxes_has_avx2() { return 1; }', 'bun-linux-x64-musl-baseline'],
      ['Linux', 'aarch64', 'xerxes_has_avx2() { return 1; }', 'bun-linux-aarch64'],
      ['Linux', 'arm64', 'xerxes_is_musl() { return 0; }', 'bun-linux-aarch64-musl'],
      ['Darwin', 'arm64', '', 'bun-darwin-aarch64'],
      ['Darwin', 'x86_64', 'xerxes_is_rosetta() { return 0; }', 'bun-darwin-aarch64'],
      ['Darwin', 'x86_64', 'xerxes_has_avx2() { return 1; }', 'bun-darwin-x64-baseline'],
    ]
    await Promise.all([
      ...cases.map(([system, machine, quirk, asset]) => withBunEnv(async env => {
        await Promise.all([env.tools(['unzip', 'shasum']), env.downloader('wget'), env.host(system, machine), env.release(asset)])
        const result = await env.install(`${DEFAULT_OVERRIDES}\n${quirk}`)
        expect({ asset, code: result.code }).toEqual({ asset, code: 0 })
        expect((await env.calls())[0]).toBe(`wget ${RELEASES}/${asset}.zip`)
      })),
      withBunEnv(async env => {
        await Promise.all([env.tools(['unzip', 'shasum']), env.downloader('wget'), env.host('FreeBSD', 'amd64')])
        expect(await env.install()).toEqual({ code: 1, output: 'Bun has no build for this host (FreeBSD amd64).' })
      }),
    ])
  })
})
