// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { loadAgentDefinitions } from '../src/agents/definitions.js'
import {
  checkAgentDefinitions, checkComputerUse, checkPlatform, checkProviderKeys, checkSubsystemStorage,
  checkWindowsTooling, checkXerxesHome, checkXerxesOnPath, formatDoctorReport, hasDoctorFailures, runAllDoctorChecks,
} from '../src/runtime/doctor.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

test('Bun doctor checks use injected host facts and do not expose credential values', () => {
  const report = runAllDoctorChecks({
    bunVersion: '1.3.12', environment: { OPENAI_API_KEY: 'secret-value' },
    fileExists: p => p === '/home/xerxes' || p.startsWith('/home/xerxes/'),
    findExecutable: () => '/bin/xerxes', home: '/home/xerxes', platform: 'linux',
  })
  expect(report.filter(i => i.severity !== 'ok')).toEqual([])
  expect(report.length).toBeGreaterThanOrEqual(6)
  expect(formatDoctorReport(report)).toContain('OPENAI_API_KEY')
  expect(formatDoctorReport(report)).not.toContain('secret-value')
  expect(hasDoctorFailures(report)).toBe(false)
})

test('computer_use doctor check reports platform fit, a missing CuaDriver, and permission guidance', () => {
  const linux = checkComputerUse({ platform: 'linux' })
  expect(linux.severity).toBe('ok')
  expect(linux.message).toContain('not applicable')
  const missing = checkComputerUse({ platform: 'darwin', environment: {}, runtime: {}, fileExists: () => false })
  expect(missing.severity).toBe('warn')
  expect(missing.message).toContain('CuaDriver is not installed')
  expect(missing.fixHint).toContain('xerxes install --cua-driver')
  const ready = checkComputerUse({ platform: 'darwin', environment: {}, runtime: {}, fileExists: () => true })
  expect(ready.severity).toBe('ok')
  for (const s of ['CuaDriver found', 'Accessibility', 'Screen Recording']) expect(ready.message).toContain(s)
})

test('computer_use doctor checks the runtime path unless the environment overrides it', () => {
  const runtime = { computer_use_cua_driver: '/configured/driver' }
  const options = { platform: 'darwin', runtime, fileExists: (path: string) => path === '/configured/driver' } as const
  const configured = checkComputerUse({ ...options, environment: {} })
  expect(configured.severity).toBe('ok')
  expect(configured.message).toContain('/configured/driver')
  const missing = checkComputerUse({ ...options, environment: { XERXES_CUA_DRIVER: '/override/driver' } })
  expect(missing.severity).toBe('warn')
  expect(missing.message).toContain('/override/driver')
  expect(missing.fixHint).toContain('XERXES_CUA_DRIVER')
  expect(missing.fixHint).not.toContain('xerxes install')
  const absent = checkComputerUse({ ...options, environment: {}, fileExists: () => false })
  expect(absent.fixHint).toContain('computer_use_cua_driver')
  expect(absent.fixHint).not.toContain('xerxes install')
})

test.skipIf(process.platform === 'win32')('computer_use doctor checks a saved path is an executable file without launching it', () => withTempDir(async home => {
  const path = join(home, 'driver')
  await mkdir(join(home, 'daemon'))
  await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ runtime: { computer_use_cua_driver: path } }))
  await writeFile(path, 'not executable', { mode: 0o600 })
  const result = checkComputerUse({ home, platform: 'darwin', environment: {} })
  expect(result.message).toContain(path)
  expect(result.severity).toBe('warn')
  expect(result.fixHint).toContain('computer_use_cua_driver')
  expect(checkComputerUse({ home, platform: 'darwin', environment: { XERXES_CUA_DRIVER: home } }).severity).toBe('warn')
}))

test('computer_use doctor skips disabled controls and warns on invalid paths without probing', () => {
  const options = { platform: 'darwin', fileExists: () => { throw new Error('unexpected probe') } } as const
  for (const disabled of [
    { environment: { XERXES_COMPUTER_USE: ' Off ' }, runtime: {} },
    { environment: {}, runtime: { computer_use_enabled: false } },
  ]) {
    const result = checkComputerUse({ ...options, ...disabled })
    expect(result.severity).toBe('ok')
    expect(result.message).toContain('disabled')
  }
  const invalid = checkComputerUse({ ...options, environment: { XERXES_CUA_DRIVER: 'relative' }, runtime: {} })
  expect(invalid.severity).toBe('warn')
  expect(invalid.fixHint).toContain('XERXES_CUA_DRIVER')
  expect(invalid.fixHint).not.toContain('xerxes install')
})

test('Bun doctor warns for absent optional setup', () => {
  expect(checkXerxesOnPath({ findExecutable: () => null }).severity).toBe('warn')
  expect(checkProviderKeys({ environment: {} }).severity).toBe('warn')
  expect(checkXerxesHome({ home: '/missing', fileExists: () => false }).severity).toBe('warn')
})

test('subsystem storage doctor check reports present and missing directories', () =>
  withTempDir(async dir => {
    for (const sub of ['scheduler', 'governed-memory', 'capabilities', 'telemetry']) await mkdir(join(dir, sub))
    const allPresent = checkSubsystemStorage({ home: dir, fileExists: () => true })
    expect(allPresent.severity).toBe('ok')
    expect(allPresent.message).toContain('scheduler')
    const missing = checkSubsystemStorage({ home: dir, fileExists: () => false })
    expect(missing.severity).toBe('warn')
    expect(missing.message).toContain('missing')
  }, 'xerxes-doctor-subsystems-'))

test('Bun doctor reports each platform as supported and names its control transport', () => {
  const win = checkPlatform({ platform: 'win32' })
  expect(win.severity).toBe('ok')
  expect(win.message).toContain('named pipe')
  const posix = checkPlatform({ platform: 'linux' })
  expect(posix.severity).toBe('ok')
  expect(posix.message).toContain('Unix socket')
})

test('Bun doctor flags missing Windows console tooling only on Windows', () => {
  const missing = checkWindowsTooling({ platform: 'win32', findExecutable: () => null })
  expect(missing.severity).toBe('warn')
  expect(missing.message).toContain('powershell.exe')
  expect(checkWindowsTooling({ platform: 'win32', findExecutable: () => 'C:\\Windows\\system32\\x.exe' }).severity).toBe('ok')
  expect(checkWindowsTooling({ platform: 'linux', findExecutable: () => null }).severity).toBe('ok')
})

test('agent-specs doctor check warns on broken specs and reports a clean catalog as ok', () =>
  withTempDir(async dir => {
    const home = join(dir, 'home')
    await mkdir(join(home, 'agents'), { recursive: true })
    try {
      await withEnv({ XERXES_HOME: home }, async () => {
        await writeFile(join(home, 'agents', 'broken.yaml'), '- this is not an agent mapping\n', 'utf8')
        loadAgentDefinitions()
        const warn = checkAgentDefinitions()
        expect(warn.name).toBe('agent-specs')
        expect(warn.severity).toBe('warn')
        expect(warn.message).toContain('broken.yaml')
        expect(warn.fixHint).toContain('broken.yaml')
        await rm(join(home, 'agents', 'broken.yaml'))
        loadAgentDefinitions()
        const ok = checkAgentDefinitions()
        expect(ok.name).toBe('agent-specs')
        expect(ok.severity).toBe('ok')
        expect(ok.fixHint).toBe('')
      })
    } finally { loadAgentDefinitions() }
  }, 'xerxes-doctor-agent-specs-'))
