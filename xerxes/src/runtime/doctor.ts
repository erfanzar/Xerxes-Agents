// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'

import { formatAgentDefinitionLoadErrors, loadAgentDefinitions } from '../agents/definitions.js'
import { formatConfigProvenance, getConfigProvenance } from '../core/config.js'
import { errorMessage } from '../core/parse.js'
import { xerxesHome } from '../core/paths.js'
import { PROVIDERS } from '../llms/providerRegistry.js'
import { CliWriter, createCliStyle, type CliWriterOptions } from './cliStyle.js'

export type DiagnosisSeverity = 'fail' | 'ok' | 'warn'
export interface Diagnosis { readonly fixHint: string; readonly message: string; readonly name: string; readonly severity: DiagnosisSeverity }
export interface DoctorOptions {
  readonly bunVersion?: string; readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fileExists?: (path: string) => boolean; readonly findExecutable?: (name: string) => string | null
  readonly home?: string; readonly platform?: NodeJS.Platform
}
export type DoctorCheck = (options?: DoctorOptions) => Diagnosis

const WINDOWS_REQUIRED_BINARIES = ['powershell.exe', 'cmd.exe'] as const
const MACOS_COMPUTER_USE_BINARIES = ['/usr/sbin/screencapture', '/usr/bin/sips', '/usr/bin/osascript'] as const
const diagnosis = (name: string, severity: DiagnosisSeverity, message: string, fixHint = ''): Diagnosis => Object.freeze({ name, severity, message, fixHint })

export function checkBunRuntime(options: DoctorOptions = {}): Diagnosis {
  const version = options.bunVersion ?? Bun.version
  return version.trim()
    ? diagnosis('bun', 'ok', `Bun ${version}`)
    : diagnosis('bun', 'fail', 'Bun runtime version is unavailable', 'Install a supported Bun release.')
}

export function checkXerxesOnPath(options: DoctorOptions = {}): Diagnosis {
  const found = (options.findExecutable ?? Bun.which)('xerxes')
  return found
    ? diagnosis('xerxes-on-path', 'ok', `xerxes binary at ${found}`)
    : diagnosis('xerxes-on-path', 'warn', 'xerxes is not on PATH', 'Run through bun or add the Bun package bin directory to PATH.')
}

export function checkProviderKeys(options: DoctorOptions = {}): Diagnosis {
  const env = options.environment ?? process.env
  const keys = [...new Set(Object.values(PROVIDERS).flatMap(p => (p.apiKeyEnv === undefined ? [] : [p.apiKeyEnv])))]
  const present = keys.filter(k => Boolean(env[k]))
  return present.length
    ? diagnosis('provider-keys', 'ok', `providers configured via environment: ${present.join(', ')}`)
    : diagnosis('provider-keys', 'warn', 'No provider API key is set in the environment', 'Set a provider key such as OPENAI_API_KEY or ANTHROPIC_API_KEY, or configure a profile.')
}

export function checkXerxesHome(options: DoctorOptions = {}): Diagnosis {
  const home = options.home ?? xerxesHome(options.environment ?? process.env)
  return (options.fileExists ?? existsSync)(home)
    ? diagnosis('xerxes-home', 'ok', `XERXES_HOME present at ${home}`)
    : diagnosis('xerxes-home', 'warn', `XERXES_HOME has not been created at ${home}`, 'It is created on first run; this is usually safe to ignore.')
}

export function checkPlatform(options: DoctorOptions = {}): Diagnosis {
  const platform = options.platform ?? process.platform
  return diagnosis('platform', 'ok', `${platform} host; daemon control channel uses a ${platform === 'win32' ? 'named pipe' : 'Unix socket'}`)
}

export function checkWindowsTooling(options: DoctorOptions = {}): Diagnosis {
  const platform = options.platform ?? process.platform
  if (platform !== 'win32') return diagnosis('windows-tooling', 'ok', `Windows console tooling is not applicable on ${platform}`)
  const find = options.findExecutable ?? Bun.which
  const missing = WINDOWS_REQUIRED_BINARIES.filter(n => !find(n))
  return missing.length
    ? diagnosis('windows-tooling', 'warn', `Windows console tools are not on PATH: ${missing.join(', ')}`, 'Clipboard access and daemon process-identity checks need them; add %SystemRoot%\\system32 and its WindowsPowerShell\\v1.0 subdirectory to PATH.')
    : diagnosis('windows-tooling', 'ok', 'Windows console tooling available')
}

export function checkComputerUse(options: DoctorOptions = {}): Diagnosis {
  const platform = options.platform ?? process.platform
  if (platform !== 'darwin') return diagnosis('computer-use', 'ok', `computer_use macOS backend is not applicable on ${platform}`)
  const exists = options.fileExists ?? existsSync
  const driver = (options.environment ?? process.env).XERXES_CUA_DRIVER ?? '/Applications/CuaDriver.app/Contents/MacOS/cua-driver'
  if (exists(driver)) {
    return diagnosis(
      'computer-use', 'ok',
      `computer_use: CuaDriver executable detected at ${driver}; auto prefers its accessibility-tree backend. Accessibility and Screen Recording are checked lazily, not verified by doctor. The legacy macos backend instead needs grants for Xerxes Agents, VS Code, or your terminal app in Privacy & Security.`,
      'For CuaDriver Accessibility or Screen Recording errors run `cua-driver permissions grant`; Xerxes never changes its grants or configuration.',
    )
  }
  const missing = MACOS_COMPUTER_USE_BINARIES.filter(p => !exists(p))
  return missing.length
    ? diagnosis('computer-use', 'warn', `computer_use macOS backend is missing system tools: ${missing.join(', ')}`, 'screencapture, sips, and osascript ship with macOS; reinstall the OS command line tools if they are absent.')
    : diagnosis('computer-use', 'ok', 'computer_use macOS backend available by default; grant Screen Recording and Accessibility to the app that runs Xerxes (Xerxes Agents, VS Code, or your terminal app) in System Settings > Privacy & Security')
}

export function checkConfigProvenance(_options: DoctorOptions = {}): Diagnosis {
  try {
    const report = formatConfigProvenance(getConfigProvenance(), { changedOnly: true })
    return report.trim()
      ? diagnosis('config-provenance', 'ok', 'Config sources resolved', report)
      : diagnosis('config-provenance', 'ok', 'Every setting is at its built-in default')
  } catch (error) {
    return diagnosis('config-provenance', 'warn', 'Config provenance is unavailable', errorMessage(error))
  }
}

export function checkAgentDefinitions(options: DoctorOptions = {}): Diagnosis {
  if (options.home !== undefined) loadAgentDefinitions({ userDirectory: `${options.home}/agents` })
  const formatted = formatAgentDefinitionLoadErrors()
  if (formatted === undefined) return diagnosis('agent-specs', 'ok', 'Agent definitions loaded')
  const firstFile = /^- (.+?): [A-Za-z$_][\w$]*: /.exec(formatted)?.[1]
  return diagnosis('agent-specs', 'warn', formatted, firstFile ? `Fix the agent spec at ${firstFile}; affected agents are skipped until it loads cleanly.` : 'Fix the named agent spec files; affected agents are skipped until they load cleanly.')
}

export function checkSubsystemStorage(options: DoctorOptions = {}): Diagnosis {
  const home = options.home ?? xerxesHome(options.environment ?? process.env)
  const exists = options.fileExists ?? existsSync
  const subsystems = [
    ['scheduler', `${home}/scheduler`], ['memory', `${home}/governed-memory`],
    ['capabilities', `${home}/capabilities`], ['telemetry', `${home}/telemetry`],
  ] as const
  const present: string[] = [], missing: string[] = []
  for (const [name, path] of subsystems) (exists(path) ? present : missing).push(name)
  return missing.length === 0
    ? diagnosis('subsystem-storage', 'ok', `All subsystem storage directories are present: ${present.join(', ')}`)
    : diagnosis('subsystem-storage', 'warn', `Subsystem storage directories are missing: ${missing.join(', ')}`, 'Run the relevant xerxes commands (schedule, memory, capability, telemetry) to create them.')
}

export const DEFAULT_DOCTOR_CHECKS: readonly DoctorCheck[] = Object.freeze([
  checkBunRuntime, checkPlatform, checkXerxesOnPath, checkProviderKeys, checkXerxesHome,
  checkComputerUse, checkWindowsTooling, checkConfigProvenance, checkAgentDefinitions, checkSubsystemStorage,
])
export const MINIMAL_DOCTOR_CHECKS: readonly DoctorCheck[] = Object.freeze([checkBunRuntime, checkXerxesOnPath])

export const runAllDoctorChecks = (options: DoctorOptions = {}, checks: readonly DoctorCheck[] = DEFAULT_DOCTOR_CHECKS): readonly Diagnosis[] =>
  checks.map(check => check(options))
export const runMinimalDoctorChecks = (options: DoctorOptions = {}): readonly Diagnosis[] => runAllDoctorChecks(options, MINIMAL_DOCTOR_CHECKS)
export const hasDoctorFailures = (report: readonly Diagnosis[]): boolean => report.some(d => d.severity === 'fail')

const writeDiagnoses = (writer: CliWriter, report: readonly Diagnosis[]): void => {
  for (const item of report) writer.status(item.severity, item.name, item.message, item.fixHint && item.severity !== 'ok' ? item.fixHint : '')
}

export function formatDoctorReport(report: readonly Diagnosis[], writerOptions: CliWriterOptions = { style: createCliStyle('none') }): string {
  const lines: string[] = []
  writeDiagnoses(new CliWriter({ ...writerOptions, write: line => lines.push(line) }), report)
  return lines.join('\n')
}

export function printDoctorReport(report: readonly Diagnosis[], writerOptions: CliWriterOptions = {}): void {
  const writer = new CliWriter(writerOptions)
  writer.heading('Xerxes doctor')
  writer.line()
  writeDiagnoses(writer, report)
  const failures = report.filter(i => i.severity === 'fail').length
  const warnings = report.filter(i => i.severity === 'warn').length
  writer.line()
  if (failures > 0) writer.status('fail', '', `${failures} check(s) failed, ${warnings} warning(s)`)
  else if (warnings > 0) writer.status('warn', '', `${warnings} warning(s); nothing is broken`)
  else writer.status('ok', '', `all ${report.length} checks passed`)
}
