// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { runInstallCommand } from '../src/runtime/companionInstall.js'
import { CUA_DRIVER_VERSION, ensureCuaDriver, setUpCuaDriver, type CuaDriverInstallHost } from '../src/runtime/cuaDriverInstall.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

// Offline: a fake archive and fake system tools, inside a temporary folder.
const BYTES = new TextEncoder().encode('fake driver archive')
const SHA = new Bun.CryptoHasher('sha256').update(BYTES).digest('hex')

async function makeApp(app: string, version: string): Promise<void> {
  await mkdir(join(app, 'Contents', 'MacOS'), { recursive: true })
  await writeFile(join(app, 'Contents', 'Info.plist'), version)
  await writeFile(join(app, 'Contents', 'MacOS', 'cua-driver'), version)
}

function fixture(root: string, options: { readonly shipped?: string; readonly badSignature?: string; readonly sha256?: string } = {}) {
  const calls: string[][] = [], app = join(root, 'CuaDriver.app')
  let downloads = 0
  const host: CuaDriverInstallHost = {
    platform: 'darwin', appPath: app, configFile: join(root, 'settings', 'config.json'), environment: {}, explicit: true,
    archive: { root: 'release', sha256: options.sha256 ?? SHA, url: 'https://example.invalid/driver.tar.gz' },
    fetch: async () => { downloads++; return new Response(BYTES) },
    run: async argv => {
      calls.push([...argv])
      const tool = argv[0]?.split('/').at(-1), target = argv.at(-1) ?? ''
      if (tool === 'plutil') return existsSync(target) ? { code: 0, output: `${await readFile(target, 'utf8')}\n` } : { code: 1, output: 'missing' }
      if (tool === 'codesign' && options.badSignature !== undefined && target.includes(options.badSignature)) return { code: 3, output: 'not signed by the expected team' }
      if (tool === 'tar') await makeApp(join(argv[argv.indexOf('-C') + 1] ?? '', 'release', 'CuaDriver.app'), options.shipped ?? CUA_DRIVER_VERSION)
      return { code: 0, output: '' }
    },
  }
  const version = () => readFile(join(app, 'Contents', 'Info.plist'), 'utf8')
  return { app, calls, downloads: () => downloads, host, version }
}

test('a missing driver is verified before it is placed, then usage reporting and update checks are turned off', () => withTempDir(async root => {
  const { app, calls, host, version } = fixture(root)
  await mkdir(join(root, 'settings')); await writeFile(host.configFile!, '{"telemetry_enabled": false}')
  expect(await ensureCuaDriver(host)).toEqual({ path: join(app, 'Contents', 'MacOS', 'cua-driver'), status: 'installed' })
  expect(await version()).toBe(CUA_DRIVER_VERSION)
  const signature = calls.find(c => c[0]?.endsWith('codesign'))!
  expect(signature.join(' ')).toContain('YCK386LBJ7'); expect(signature.join(' ')).toContain('com.trycua.driver')
  expect(signature.at(-1)).not.toBe(app)
  const driverCalls = calls.filter(c => c[0] === '/usr/bin/env').map(c => c.slice(4))
  expect(driverCalls).toEqual([['telemetry', 'disable']])
  expect(JSON.parse(await readFile(host.configFile!, 'utf8'))).toEqual({ telemetry_enabled: false, update_check_enabled: false })
  expect(calls.flat()).not.toContain('grant')
  expect((await readdir(root)).sort()).toEqual(['CuaDriver.app', 'settings'])
  expect(await readdir(join(root, 'settings'))).toEqual(['config.json'])
}))

test('an earlier update-check choice is kept, and unreadable settings are reported but never overwritten', () => withTempDir(async root => {
  for (const [saved, warns] of [['{"update_check_enabled": true}', false], ['not json', true]] as const) {
    const { app, host } = fixture(root)
    await mkdir(join(root, 'settings'), { recursive: true }); await writeFile(host.configFile!, saved)
    const result = await ensureCuaDriver(host)
    expect(result.status).toBe('installed'); expect(result.warning?.includes('update checks') ?? false).toBe(warns)
    expect(await readFile(host.configFile!, 'utf8')).toBe(saved)
    await rm(app, { recursive: true })
  }
}))

test('a current or newer driver is left alone without a download', () => withTempDir(async root => {
  for (const installed of [CUA_DRIVER_VERSION, '99.0.0']) {
    const { app, downloads, host, version } = fixture(root)
    await makeApp(app, installed)
    expect((await ensureCuaDriver(host)).status).toBe('present')
    expect(downloads()).toBe(0); expect(await version()).toBe(installed)
  }
}))

test('a current managed bundle must pass the publisher check before any driver command runs', () => withTempDir(async root => {
  const { app, host, calls, downloads } = fixture(root, { badSignature: 'CuaDriver.app' })
  await makeApp(app, '99.0.0')
  await expect(setUpCuaDriver(host)).rejects.toThrow(/signature|publisher/)
  expect(calls.some(args => args.includes('status'))).toBe(false)
  expect(downloads()).toBe(0)
}))

test('a failed version read cannot authorize replacing the installed driver', () => withTempDir(async root => {
  const { app, host, calls, downloads, version } = fixture(root)
  await makeApp(app, '99.0.0')
  const run = host.run!
  await expect(ensureCuaDriver({ ...host, run: (argv, timeout, signal) => argv[0]?.endsWith('plutil') && argv.at(-1)?.startsWith(app)
    ? Promise.resolve({ code: 1, output: 'plist unavailable' }) : run(argv, timeout, signal) })).rejects.toThrow(/version/)
  expect(await version()).toBe('99.0.0'); expect(downloads()).toBe(0); expect(calls.flat()).not.toContain('stop')
}))

test('a concurrent newer update wins without stopping or downgrading the driver', () => withTempDir(async root => {
  const { app, host, calls, version } = fixture(root)
  await makeApp(app, '0.28.0')
  const result = await ensureCuaDriver({ ...host, fetch: async () => {
    await makeApp(app, '99.0.0')
    return new Response(BYTES)
  } })
  expect(result.status).toBe('present'); expect(await version()).toBe('99.0.0')
  expect(calls.flat()).not.toContain('stop')
  expect(await readdir(root)).toEqual(['CuaDriver.app'])
}))

test.each(['handoff', 'lookup'])('cancellation during guide %s never opens a window', stage => withTempDir(async root => {
  const { app, host } = fixture(root), abort = new AbortController(), opened: string[] = []
  await makeApp(app, CUA_DRIVER_VERSION)
  const setup = setUpCuaDriver({ ...host, signal: abort.signal, openGuide: path => { opened.push(path) },
    askDesktop: async () => { if (stage === 'handoff') abort.abort(); return false },
    run: async (argv, timeout, signal) => {
      if (argv.includes('status')) return { code: 0, output: '{"accessibility":false,"screen_recording":true}' }
      if (argv[0]?.endsWith('pgrep')) { abort.abort(); return { code: 1, output: '' } }
      return host.run!(argv, timeout, signal)
    },
  })
  await expect(setup).rejects.toThrow(/abort/i); expect(opened).toEqual([])
}))

test('an older driver is stopped and replaced, keeping the choices its user made', () => withTempDir(async root => {
  const { app, calls, host, version } = fixture(root)
  await makeApp(app, '0.28.0')
  expect((await ensureCuaDriver(host)).status).toBe('updated')
  expect(await version()).toBe(CUA_DRIVER_VERSION)
  expect(calls).toContainEqual([join(app, 'Contents', 'MacOS', 'cua-driver'), 'stop'])
  expect(calls.flat()).not.toContain('telemetry')
  expect(await readdir(root)).toEqual(['CuaDriver.app'])
}))

test('a wrong checksum, signature or version installs nothing and leaves nothing behind', () => withTempDir(async root => {
  const cases = [
    [{ sha256: '0'.repeat(64) }, 'pinned checksum'],
    [{ badSignature: 'release' }, 'signature is not valid'],
    [{ shipped: '0.1.0' }, `Expected CuaDriver ${CUA_DRIVER_VERSION}`],
  ] as const
  for (const [options, message] of cases) {
    const { calls, host } = fixture(root, options)
    await expect(ensureCuaDriver(host)).rejects.toThrow(message)
    expect(await readdir(root)).toEqual([])
    if ('sha256' in options) expect(calls.some(c => c[0]?.endsWith('tar'))).toBe(false)
  }
}))

test('an old app from another publisher is never replaced', () => withTempDir(async root => {
  const { app, downloads, host, version } = fixture(root, { badSignature: 'CuaDriver.app' })
  await makeApp(app, '0.28.0')
  await expect(ensureCuaDriver(host)).rejects.toThrow('did not replace it')
  expect(downloads()).toBe(0); expect(await version()).toBe('0.28.0')
}))

test('the opt-out stops automatic installs, other systems are refused, and callers share one download', () => withTempDir(async root => {
  const { downloads, host } = fixture(root)
  await expect(ensureCuaDriver({ ...host, explicit: false, environment: { XERXES_AUTO_INSTALL_CUA_DRIVER: '0' } })).rejects.toThrow('xerxes install --cua-driver')
  await expect(ensureCuaDriver({ ...host, platform: 'linux' })).rejects.toThrow('macOS only')
  expect(downloads()).toBe(0)
  await Promise.all([ensureCuaDriver(host), ensureCuaDriver(host)])
  expect(downloads()).toBe(1)
}))

test('setup opens one permission guide while a switch is off, and never when setup is turned off', () => withTempDir(async root => {
  const { app, host } = fixture(root), opened: string[] = [], path = join(app, 'Contents', 'MacOS', 'cua-driver')
  let status = '', guideOpen = false
  const setup = (extra: Partial<CuaDriverInstallHost> = {}) => setUpCuaDriver({
    ...host, askDesktop: async () => false, openGuide: p => { opened.push(p) }, ...extra,
    run: async (argv, timeoutMs, signal) => argv.includes('status') ? { code: 0, output: status }
      : argv[0]?.endsWith('pgrep') ? { code: guideOpen ? 0 : 1, output: '' } : host.run!(argv, timeoutMs, signal),
  })
  const answer = (accessibility: boolean, screen: boolean) => `${JSON.stringify({ accessibility, screen_recording: screen })}\nlog line`
  status = answer(false, false)
  expect(await setup()).toMatchObject({ status: 'installed', permissions: 'guide' }); expect(opened).toEqual([path])
  status = answer(true, false)
  expect(await setup()).toMatchObject({ status: 'present', permissions: 'guide' }); expect(opened).toHaveLength(2)
  const asked: string[] = []
  expect((await setup({ askDesktop: async reason => { asked.push(reason); return true } })).permissions).toBe('desktop')
  expect(asked).toEqual(['use']); expect(opened).toHaveLength(2)
  guideOpen = true
  expect((await setup()).permissions).toBe('guide'); expect(opened).toHaveLength(2)
  guideOpen = false
  expect((await setup({ explicit: false, environment: { XERXES_AUTO_INSTALL_CUA_DRIVER: '0' } })).permissions).toBe('skipped')
  status = answer(true, true); expect((await setup()).permissions).toBe('ready')
  status = 'no answer'; expect((await setup()).permissions).toBe('unknown')
  expect(opened).toHaveLength(2)
}))

test('the CuaDriver installer reads saved configuration before planning a download', () => withTempDir(async home => {
  await mkdir(join(home, 'daemon'))
  async function plan(runtime: Record<string, unknown>, localOnly?: string) {
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ runtime }))
    const lines: string[] = []
    await withEnv({ XERXES_HOME: home, XERXES_CUA_DRIVER: undefined, XERXES_COMPUTER_USE: undefined, XERXES_LOCAL_ONLY: localOnly }, async () => {
      await runInstallCommand(['--cua-driver', '--dry-run'], { write: l => lines.push(l) })
    })
    return lines.join('\n')
  }
  const install = `Would install CuaDriver ${CUA_DRIVER_VERSION} in /Applications`
  expect(await plan({})).toBe(install)
  expect(await plan({ local_only: true })).toContain('fully local')
  expect(await plan({}, ' YES ')).toContain('fully local')
  expect(await plan({ local_only: true }, 'off')).toBe(install)
  expect(await plan({ computer_use_enabled: false })).toContain('disabled')
  expect(await plan({ computer_use_cua_driver: '/custom/driver' })).toContain('custom')
}))
