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

test('computer_use doctor check reports platform fit, missing tools, and permission guidance', () => {
  const linux = checkComputerUse({ platform: 'linux' })
  expect(linux.severity).toBe('ok')
  expect(linux.message).toContain('not applicable')
  const missing = checkComputerUse({ platform: 'darwin', environment: {}, fileExists: p => !p.includes('sips') && !p.includes('CuaDriver') })
  expect(missing.severity).toBe('warn')
  expect(missing.message).toContain('sips')
  const ready = checkComputerUse({ platform: 'darwin', fileExists: () => true })
  expect(ready.severity).toBe('ok')
  for (const s of ['Accessibility', 'Xerxes Agents, VS Code, or your terminal app', 'Privacy & Security']) expect(ready.message).toContain(s)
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
