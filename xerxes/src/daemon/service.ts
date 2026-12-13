// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join, posix } from 'node:path'
import { daemonPaths } from './paths.js'

export const DAEMON_SERVICE_LABEL = 'com.xerxes.daemon'
export const LAUNCHD_PLIST_NAME = `${DAEMON_SERVICE_LABEL}.plist`
export const SYSTEMD_UNIT_NAME = 'xerxes-daemon.service'
export const SYSTEMD_SERVICE_NAME = 'xerxes-daemon'

type MaybePromise<T> = T | Promise<T>
export interface DaemonServiceFilesystemPort {
  exists(path: string): MaybePromise<boolean>; mkdir(path: string): MaybePromise<void>
  readFile(path: string): MaybePromise<string>; remove(path: string): MaybePromise<void>
  writeFile(path: string, contents: string): MaybePromise<void>
}
export interface DaemonServiceProcessResult { readonly exitCode: number; readonly stderr: string; readonly stdout: string }
export interface DaemonServiceProcessPort { isAlive(pid: number): MaybePromise<boolean>; run(argv: readonly string[]): MaybePromise<DaemonServiceProcessResult> }
export interface DaemonServicePlatformPort { current(): MaybePromise<string> }
export interface DaemonServiceHomePort { home(): MaybePromise<string>; xerxesHome(): MaybePromise<string> }
export interface DaemonServiceCwdPort { cwd(): MaybePromise<string> }
export interface DaemonServiceHost {
  readonly cwd: DaemonServiceCwdPort; readonly filesystem: DaemonServiceFilesystemPort
  readonly home: DaemonServiceHomePort; readonly platform: DaemonServicePlatformPort; readonly process: DaemonServiceProcessPort
}
export interface BunDaemonServiceCommand { readonly bunExecutable: string; readonly cliPath: string; readonly daemonArgs?: readonly string[] }
export interface DaemonServiceInstallOptions { readonly command: BunDaemonServiceCommand; readonly projectDirectory?: string; readonly logDirectory?: string }
export interface DaemonServiceStatusOptions { readonly pidPath?: string }
export interface DaemonServicePaths {
  readonly defaultLogDirectory: string; readonly defaultPidPath: string
  readonly launchdDirectory: string; readonly launchdPlistPath: string
  readonly systemdDirectory: string; readonly systemdUnitPath: string
}

export class DaemonServiceCommandError extends Error {
  readonly argv: readonly string[]; readonly exitCode: number; readonly stderr: string
  constructor(argv: readonly string[], result: DaemonServiceProcessResult) {
    const detail = result.stderr.trim()
    super(`Service command failed (${result.exitCode}): ${formatCommand(argv)}${detail ? `\n${detail}` : ''}`)
    this.name = 'DaemonServiceCommandError'; this.argv = [...argv]; this.exitCode = result.exitCode; this.stderr = result.stderr
  }
}

export function daemonServicePaths(home: string, xerxesHome: string): DaemonServicePaths {
  const h = requiredText(home, 'home'), xh = requiredText(xerxesHome, 'xerxesHome')
  const launchdDirectory = join(h, 'Library', 'LaunchAgents')
  const systemdDirectory = join(h, '.config', 'systemd', 'user')
  return Object.freeze({
    defaultLogDirectory: join(xh, 'daemon', 'logs'),
    defaultPidPath: daemonPaths('.', { XERXES_HOME: xh }).pidPath,
    launchdDirectory, launchdPlistPath: join(launchdDirectory, LAUNCHD_PLIST_NAME),
    systemdDirectory, systemdUnitPath: join(systemdDirectory, SYSTEMD_UNIT_NAME),
  })
}

export const bunDaemonServiceArgv = (command: BunDaemonServiceCommand): readonly string[] => Object.freeze([
  requiredText(command.bunExecutable, 'bunExecutable'),
  requiredText(command.cliPath, 'cliPath'),
  'daemon',
  ...(command.daemonArgs ?? []).map((arg, i) => requiredText(arg, `daemonArgs[${i}]`)),
])

export function renderLaunchdPlist(command: BunDaemonServiceCommand, projectDirectory: string, logDirectory: string): string {
  const argsXml = bunDaemonServiceArgv(command).map(a => `        <string>${xmlText(a)}</string>`).join('\n')
  const cwd = xmlText(requiredText(projectDirectory, 'projectDirectory'))
  const logs = requiredText(logDirectory, 'logDirectory')
  return `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"\n  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0">\n<dict>\n    <key>Label</key>\n    <string>${DAEMON_SERVICE_LABEL}</string>\n    <key>ProgramArguments</key>\n    <array>\n${argsXml}\n    </array>\n    <key>WorkingDirectory</key>\n    <string>${cwd}</string>\n    <key>RunAtLoad</key>\n    <true/>\n    <key>KeepAlive</key>\n    <true/>\n    <key>StandardOutPath</key>\n    <string>${xmlText(posix.join(logs, 'daemon-stdout.log'))}</string>\n    <key>StandardErrorPath</key>\n    <string>${xmlText(posix.join(logs, 'daemon-stderr.log'))}</string>\n</dict>\n</plist>\n`
}

export function renderSystemdUnit(command: BunDaemonServiceCommand, projectDirectory: string): string {
  const execStart = bunDaemonServiceArgv(command).map(systemdWord).join(' ')
  const cwd = systemdWord(requiredText(projectDirectory, 'projectDirectory'))
  return `[Unit]\nDescription=Xerxes Daemon — Background Agent\nAfter=network.target\n\n[Service]\nType=simple\nExecStart=${execStart}\nWorkingDirectory=${cwd}\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n`
}

export async function installDaemonService(host: DaemonServiceHost, options: DaemonServiceInstallOptions): Promise<string> {
  const platform = await normalizedPlatform(host)
  const paths = await hostPaths(host)
  const projectDirectory = options.projectDirectory === undefined ? requiredText(await host.cwd.cwd(), 'cwd') : requiredText(options.projectDirectory, 'projectDirectory')
  const logDirectory = options.logDirectory === undefined ? paths.defaultLogDirectory : requiredText(options.logDirectory, 'logDirectory')
  const argv = bunDaemonServiceArgv(options.command)
  if (platform === 'darwin') {
    await host.filesystem.mkdir(logDirectory)
    await host.filesystem.mkdir(paths.launchdDirectory)
    await host.filesystem.writeFile(paths.launchdPlistPath, renderLaunchdPlist(options.command, projectDirectory, logDirectory))
    await runRequired(host.process, ['launchctl', 'load', paths.launchdPlistPath])
    return `Installed: ${paths.launchdPlistPath}\nStarted via launchctl.`
  }
  if (platform === 'linux') {
    await host.filesystem.mkdir(logDirectory)
    await host.filesystem.mkdir(paths.systemdDirectory)
    await host.filesystem.writeFile(paths.systemdUnitPath, renderSystemdUnit(options.command, projectDirectory))
    for (const cmd of [['daemon-reload'], ['enable', SYSTEMD_SERVICE_NAME], ['start', SYSTEMD_SERVICE_NAME]]) {
      await runRequired(host.process, ['systemctl', '--user', ...cmd])
    }
    return `Installed: ${paths.systemdUnitPath}\nStarted via systemctl --user.`
  }
  return `Unsupported platform: ${platform}. Run manually with \`${formatCommand(argv)}\`.`
}

export async function uninstallDaemonService(host: DaemonServiceHost): Promise<string> {
  const platform = await normalizedPlatform(host)
  const paths = await hostPaths(host)
  if (platform === 'darwin') {
    if (!await host.filesystem.exists(paths.launchdPlistPath)) return 'No launchd service found.'
    await host.process.run(['launchctl', 'unload', paths.launchdPlistPath])
    await host.filesystem.remove(paths.launchdPlistPath)
    return `Removed: ${paths.launchdPlistPath}`
  }
  if (platform === 'linux') {
    if (!await host.filesystem.exists(paths.systemdUnitPath)) return 'No systemd service found.'
    await host.process.run(['systemctl', '--user', 'stop', SYSTEMD_SERVICE_NAME])
    await host.process.run(['systemctl', '--user', 'disable', SYSTEMD_SERVICE_NAME])
    await host.filesystem.remove(paths.systemdUnitPath)
    await host.process.run(['systemctl', '--user', 'daemon-reload'])
    return `Removed: ${paths.systemdUnitPath}`
  }
  return `Unsupported platform: ${platform}.`
}

export async function daemonServiceStatus(host: DaemonServiceHost, options: DaemonServiceStatusOptions = {}): Promise<string> {
  const platform = await normalizedPlatform(host)
  if (platform === 'darwin') {
    const r = await host.process.run(['launchctl', 'list', DAEMON_SERVICE_LABEL])
    return r.exitCode === 0 ? `Running (launchd)\n${r.stdout.trim()}` : 'Not running (no launchd service)'
  }
  if (platform === 'linux') {
    const state = (await host.process.run(['systemctl', '--user', 'is-active', SYSTEMD_SERVICE_NAME])).stdout.trim()
    return state === 'active' ? 'Running (systemd)' : `Not running (systemd: ${state})`
  }
  const paths = await hostPaths(host)
  const pidPath = options.pidPath === undefined ? paths.defaultPidPath : requiredText(options.pidPath, 'pidPath')
  if (!await host.filesystem.exists(pidPath)) return 'Not running'
  const text = (await host.filesystem.readFile(pidPath)).trim()
  const pid = /^[1-9]\d*$/.test(text) && Number.isSafeInteger(Number(text)) ? Number(text) : undefined
  if (pid === undefined) return 'Stale PID file (invalid PID)'
  return await host.process.isAlive(pid) ? `Running (PID: ${pid})` : `Stale PID file (PID ${pid} not running)`
}

async function hostPaths(host: DaemonServiceHost): Promise<DaemonServicePaths> {
  const [home, xh] = await Promise.all([host.home.home(), host.home.xerxesHome()])
  return daemonServicePaths(requiredText(home, 'home'), requiredText(xh, 'xerxesHome'))
}
const normalizedPlatform = async (host: DaemonServiceHost): Promise<string> => requiredText(await host.platform.current(), 'platform').toLowerCase()
async function runRequired(proc: DaemonServiceProcessPort, argv: readonly string[]): Promise<void> {
  const result = await proc.run(argv)
  if (result.exitCode !== 0) throw new DaemonServiceCommandError(argv, result)
}
function requiredText(value: string, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${field} must be a non-empty string`)
  if (/[\u0000\r\n]/.test(value)) throw new TypeError(`${field} must not contain a NUL or newline`)
  return value.trim()
}
const formatCommand = (argv: readonly string[]): string => argv.map(v => (/^[A-Za-z0-9_./:=+@%,-]+$/.test(v) ? v : `'${v.replaceAll("'", "'\\''")}'`)).join(' ')
const systemdWord = (v: string): string => `"${requiredText(v, 'systemd value').replaceAll('\\', '\\\\').replaceAll('"', '\\"')}"`
const XML_ESCAPES: Readonly<Record<string, string>> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' }
const xmlText = (v: string): string => requiredText(v, 'plist value').replace(/[&<>"']/g, ch => XML_ESCAPES[ch]!)
