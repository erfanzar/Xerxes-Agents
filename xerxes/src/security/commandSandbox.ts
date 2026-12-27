// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'

export type CommandSandboxRunner = 'seatbelt' | 'bubblewrap'

export interface CommandSandboxPolicy {
  readonly writable: readonly string[]
  readonly readOnlyFolders: readonly string[]
  readonly readOnlyFiles: readonly string[]
  readonly tempFolder: string
  /** Folders a command may not read or write, whatever else it may do. */
  readonly hiddenFolders?: readonly string[]
}

export interface BoundCommandSandbox {
  readonly runner: CommandSandboxRunner
  readonly wrap: (argv: readonly string[]) => string[]
  readonly env: Readonly<Record<string, string>>
  /** It only hides private folders: the network and every other file stay open, so a result does not call it a sandbox. */
  readonly shieldOnly?: true
}

export interface CommandSandbox {
  readonly runner: CommandSandboxRunner
  bind(policy: CommandSandboxPolicy): BoundCommandSandbox
}

export interface CommandSandboxHost {
  readonly platform: NodeJS.Platform
  which(command: string): string | null
  run(argv: readonly string[]): Promise<number>
}

const SANDBOX_EXEC = '/usr/bin/sandbox-exec'
const SEATBELT_MACH_SERVICES = [
  'com.apple.system.opendirectoryd.libinfo', 'com.apple.system.notification_center',
  'com.apple.system.logger', 'com.apple.cfprefsd.daemon', 'com.apple.cfprefsd.agent',
  'com.apple.trustd.agent', 'com.apple.SecurityServer',
]

const sbplString = (text: string): string => `"${text.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
/** Last in a profile, where it wins. Apple events are refused too: another app could be told to read the folder instead. */
const hiddenRules = (folders: readonly string[]): string[] => folders.length
  ? [`(deny file-read* file-write* ${folders.map(p => `(subpath ${sbplString(p)})`).join(' ')})`, '(deny appleevent-send)'] : []
const sandboxEnv = (policy: CommandSandboxPolicy): Readonly<Record<string, string>> =>
  Object.freeze({ TMPDIR: policy.tempFolder, MPLCONFIGDIR: policy.tempFolder, XDG_CACHE_HOME: policy.tempFolder })

export function seatbeltProfile(policy: CommandSandboxPolicy): string {
  const lines = [
    '(version 1)', '(allow default)', '(deny network*)', '(deny mach-lookup)',
    `(allow mach-lookup ${SEATBELT_MACH_SERVICES.map(n => `(global-name ${sbplString(n)})`).join(' ')})`,
    '(deny file-write*)',
    `(allow file-write* ${[
      ...policy.writable.map(p => `(subpath ${sbplString(p)})`),
      '(literal "/dev/null")', '(literal "/dev/stdout")', '(literal "/dev/stderr")', '(literal "/dev/tty")', '(regex #"^/dev/fd/")',
    ].join(' ')})`,
  ]
  if (policy.readOnlyFolders.length) lines.push(`(deny file-write* ${policy.readOnlyFolders.map(p => `(subpath ${sbplString(p)})`).join(' ')})`)
  if (policy.readOnlyFiles.length) lines.push(`(deny file-write* ${policy.readOnlyFiles.map(p => `(literal ${sbplString(p)})`).join(' ')})`)
  return [...lines, ...hiddenRules(policy.hiddenFolders ?? [])].join('\n')
}

/** An empty folder, or an empty file, in place of each one that exists; bubblewrap would create the others on the real disk. */
const hiddenMounts = (paths: readonly string[]): string[] => paths.flatMap(p => {
  const found = statSync(p, { throwIfNoEntry: false })
  return found === undefined ? [] : found.isDirectory() ? ['--tmpfs', p] : ['--ro-bind', '/dev/null', p]
})

export function bubblewrapArgs(policy: CommandSandboxPolicy, argv: readonly string[]): string[] {
  return [
    '--die-with-parent', '--unshare-net', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
    ...policy.writable.flatMap(p => ['--bind', p, p]),
    ...policy.readOnlyFolders.flatMap(p => ['--ro-bind-try', p, p]),
    ...policy.readOnlyFiles.flatMap(p => ['--ro-bind', p, p]),
    ...hiddenMounts(policy.hiddenFolders ?? []), '--', ...argv,
  ]
}

export const SYSTEM_SANDBOX_HOST: CommandSandboxHost = {
  platform: process.platform,
  which: command => Bun.which(command),
  run: async argv => Bun.spawn([...argv], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' }).exited,
}

export async function findCommandSandbox(
  host: CommandSandboxHost = SYSTEM_SANDBOX_HOST,
): Promise<{ readonly sandbox: CommandSandbox } | { readonly sandbox?: undefined; readonly reason: string }> {
  if (host.platform === 'darwin') {
    const path = host.which(SANDBOX_EXEC) ?? host.which('sandbox-exec')
    if (path === null) return { reason: 'sandbox-exec is not available on this Mac' }
    const code = await host.run([path, '-p', '(version 1)(allow default)(deny network*)', '/usr/bin/true'])
    return code === 0
      ? { sandbox: { runner: 'seatbelt', bind: policy => { const p = seatbeltProfile(policy); return { runner: 'seatbelt', env: sandboxEnv(policy), wrap: argv => [SANDBOX_EXEC, '-p', p, ...argv] } } } }
      : { reason: `sandbox-exec could not start a command (exit ${code})` }
  }
  if (host.platform === 'linux') {
    const path = host.which('bwrap')
    if (path === null) return { reason: 'bubblewrap (bwrap) is not installed; install it to run commands without asking' }
    const code = await host.run([path, '--ro-bind', '/', '/', '--unshare-net', '--die-with-parent', '--', '/bin/true'])
    return code === 0
      ? { sandbox: { runner: 'bubblewrap', bind: policy => ({ runner: 'bubblewrap', env: sandboxEnv(policy), wrap: argv => [path, ...bubblewrapArgs(policy, argv)] }) } }
      : { reason: `bubblewrap could not start a command (exit ${code}); unprivileged user namespaces may be disabled` }
  }
  return { reason: `no command sandbox is supported on ${host.platform}` }
}

export type FolderShield = (folders: readonly string[]) => BoundCommandSandbox

/** Runs a command with private folders hidden and nothing else changed; undefined where this computer cannot. */
export async function findFolderShield(host: CommandSandboxHost = SYSTEM_SANDBOX_HOST): Promise<FolderShield | undefined> {
  if (host.platform === 'darwin') {
    const path = host.which(SANDBOX_EXEC)
    if (path === null || await host.run([path, '-p', ['(version 1)', '(allow default)', ...hiddenRules(['/private/var/empty'])].join('\n'), '/usr/bin/true']) !== 0) return undefined
    return folders => { const p = ['(version 1)', '(allow default)', ...hiddenRules(folders)].join('\n'); return { runner: 'seatbelt', shieldOnly: true, env: {}, wrap: argv => [path, '-p', p, ...argv] } }
  }
  if (host.platform === 'linux') {
    const path = host.which('bwrap'), open = ['--die-with-parent', '--dev-bind', '/', '/']
    if (path === null || await host.run([path, ...open, '--', '/bin/true']) !== 0) return undefined
    return folders => ({ runner: 'bubblewrap', shieldOnly: true, env: {}, wrap: argv => [path, ...open, ...hiddenMounts(folders), '--', ...argv] })
  }
  return undefined
}

let shield: Promise<FolderShield | undefined> | undefined, ready: FolderShield | undefined
/** This computer's folder shield, looked for once. */
export function folderShield(): Promise<FolderShield | undefined> {
  return shield ??= findFolderShield().catch(() => undefined).then(found => (ready = found))
}
/** Whether commands can be shielded, as far as is known yet: until `folderShield` has answered, no. */
export const folderShieldReady = (): boolean => ready !== undefined
