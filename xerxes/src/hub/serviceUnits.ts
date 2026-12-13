// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join } from 'node:path'

import { firstLine, type CommandRunner } from './commandRunner.js'

export interface UserServiceSpec {
  readonly name: string; readonly label: string; readonly description: string
  readonly argv: readonly string[]; readonly environment: Readonly<Record<string, string>>; readonly logPath: string
}
export interface UserServiceContext {
  readonly platform: NodeJS.Platform; readonly home: string; readonly run: CommandRunner
  readonly sleep: (milliseconds: number) => Promise<void>; readonly uid?: number; readonly user?: string
}
export class UserServiceError extends Error {
  constructor(message: string) { super(message); this.name = 'UserServiceError' }
}

const plain = (value: string, what: string): void => {
  if (/[\0\r\n]/.test(value)) throw new UserServiceError(`${what} must not contain control characters`)
}

export function validateServiceSpec(spec: UserServiceSpec): void {
  if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(spec.name)) throw new UserServiceError('service name must be lowercase letters, digits and dashes')
  if (!/^[a-zA-Z0-9][a-zA-Z0-9.-]{0,127}$/.test(spec.label)) throw new UserServiceError('service label must be reverse-DNS letters, digits, dots and dashes')
  if (spec.argv.length === 0 || !isAbsolute(spec.argv[0]!)) throw new UserServiceError('the service executable must be an absolute path')
  if (!isAbsolute(spec.logPath) || /\s/.test(spec.logPath)) throw new UserServiceError('the service log path must be absolute and contain no spaces')
  plain(spec.description, 'description')
  for (const arg of spec.argv) plain(arg, 'service argument')
  for (const [k, v] of Object.entries(spec.environment)) {
    if (!/^[A-Z_][A-Z0-9_]*$/.test(k)) throw new UserServiceError(`invalid environment variable name ${JSON.stringify(k)}`)
    plain(v, `environment variable ${k}`)
  }
}

const systemdQuote = (v: string): string => `"${v.replace(/\\/g, () => '\\\\').replace(/"/g, () => '\\"').replace(/%/g, () => '%%').replace(/\$/g, () => '$$')}"`
const xml = (v: string): string => v.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&apos;')

export function renderSystemdUnit(spec: UserServiceSpec): string {
  validateServiceSpec(spec)
  const log = spec.logPath.replace(/%/g, () => '%%')
  return [
    '[Unit]', `Description=${spec.description.replace(/%/g, () => '%%')}`, 'After=network-online.target', 'Wants=network-online.target', '',
    '[Service]', 'Type=simple', `ExecStart=${spec.argv.map(systemdQuote).join(' ')}`,
    ...Object.entries(spec.environment).map(([k, v]) => `Environment=${systemdQuote(`${k}=${v}`)}`),
    'Restart=always', 'RestartSec=5', `StandardOutput=append:${log}`, `StandardError=append:${log}`, '',
    '[Install]', 'WantedBy=default.target', '',
  ].join('\n')
}

export function renderLaunchAgent(spec: UserServiceSpec): string {
  validateServiceSpec(spec)
  const env = Object.entries(spec.environment)
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">',
    '<plist version="1.0">', '<dict>', `  <key>Label</key><string>${xml(spec.label)}</string>`,
    '  <key>ProgramArguments</key>', '  <array>', ...spec.argv.map(a => `    <string>${xml(a)}</string>`), '  </array>',
    ...(env.length === 0 ? [] : ['  <key>EnvironmentVariables</key>', '  <dict>', ...env.map(([k, v]) => `    <key>${xml(k)}</key><string>${xml(v)}</string>`), '  </dict>']),
    '  <key>RunAtLoad</key><true/>', '  <key>KeepAlive</key><true/>', '  <key>ThrottleInterval</key><integer>5</integer>',
    `  <key>StandardOutPath</key><string>${xml(spec.logPath)}</string>`, `  <key>StandardErrorPath</key><string>${xml(spec.logPath)}</string>`,
    '</dict>', '</plist>', '',
  ].join('\n')
}

export function userServicePath(spec: Pick<UserServiceSpec, 'name' | 'label'>, platform: NodeJS.Platform, home: string): string | undefined {
  return platform === 'linux' ? join(home, '.config', 'systemd', 'user', `${spec.name}.service`)
    : platform === 'darwin' ? join(home, 'Library', 'LaunchAgents', `${spec.label}.plist`) : undefined
}

async function must(run: CommandRunner, argv: readonly string[], what: string): Promise<void> {
  const res = await run(argv, { timeoutMs: 30_000 })
  if (res.code !== 0 || res.timedOut) throw new UserServiceError(`${what} failed: ${firstLine(res.stderr || res.stdout)}`)
}

export async function installUserService(spec: UserServiceSpec, context: UserServiceContext): Promise<{ readonly path: string; readonly notes: readonly string[] }> {
  const path = userServicePath(spec, context.platform, context.home)
  if (path === undefined) throw new UserServiceError(`Background services are supported on Linux (systemd) and macOS (launchd), not ${context.platform}. Run the command shown with --no-service yourself.`)
  await mkdir(dirname(spec.logPath), { recursive: true, mode: 0o700 })
  await mkdir(dirname(path), { recursive: true })
  const notes: string[] = []
  if (context.platform === 'linux') {
    await writeFile(path, renderSystemdUnit(spec), { mode: 0o644 })
    await must(context.run, ['systemctl', '--user', 'daemon-reload'], 'systemctl --user daemon-reload')
    await must(context.run, ['systemctl', '--user', 'enable', `${spec.name}.service`], `enabling ${spec.name}`)
    await must(context.run, ['systemctl', '--user', 'restart', `${spec.name}.service`], `starting ${spec.name}`)
    if (context.user !== undefined) {
      const linger = await context.run(['loginctl', 'show-user', context.user, '--property=Linger'], { timeoutMs: 10_000 })
      if (!/Linger=yes/.test(linger.stdout) && (await context.run(['loginctl', 'enable-linger', context.user], { timeoutMs: 10_000 })).code !== 0) {
        notes.push(`The service stops when ${context.user} logs out. To keep it running, run once: sudo loginctl enable-linger ${context.user}`)
      }
    }
  } else {
    await writeFile(path, renderLaunchAgent(spec), { mode: 0o644 })
    const domain = `gui/${context.uid ?? process.getuid?.() ?? 0}`
    await context.run(['launchctl', 'bootout', `${domain}/${spec.label}`], { timeoutMs: 15_000 })
    let started = await context.run(['launchctl', 'bootstrap', domain, path], { timeoutMs: 15_000 })
    if (started.code !== 0) { await context.sleep(1500); started = await context.run(['launchctl', 'bootstrap', domain, path], { timeoutMs: 15_000 }) }
    if (started.code !== 0) throw new UserServiceError(`launchctl bootstrap failed: ${firstLine(started.stderr || started.stdout)}`)
  }
  return { path, notes }
}
