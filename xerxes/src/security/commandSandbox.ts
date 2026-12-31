// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, lstatSync, mkdirSync, readdirSync, readlinkSync, realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { checkFolder } from '../client/factory.js'
import { checkPlan, installerPath, type CheckMissing, type CheckPlan, type CheckToolchainHost } from './checkToolchain.js'

export type CommandSandboxRunner = 'seatbelt' | 'bubblewrap'

export interface CommandSandboxPolicy {
  readonly writable: readonly string[]
  readonly readOnlyFolders: readonly string[]
  readonly readOnlyFiles: readonly string[]
  readonly tempFolder: string
  readonly checkRoot?: string
  /** Compiler output shared by the checks of one job. Only used with `checkRoot`. */
  readonly cacheFolder?: string
  /** The owner's choice for one job: checks may use ports on this computer and compile GPU shaders. */
  readonly localAccess?: boolean
  /** Which Cargo.lock files, relative to `checkRoot`, cargo may update. Only for the builder's own runs. */
  readonly lockfile?: (path: string) => boolean
}

export interface BoundCommandSandbox {
  readonly runner: CommandSandboxRunner
  readonly wrap: (argv: readonly string[]) => string[]
  readonly env: Readonly<Record<string, string>>
  readonly isolatedCheck?: true
}

export interface CommandSandbox {
  readonly runner: CommandSandboxRunner
  bind(policy: CommandSandboxPolicy): BoundCommandSandbox
}

export interface CommandSandboxHost {
  readonly platform: NodeJS.Platform
  readonly bunExecutable?: string
  readonly toolchains?: CheckToolchainHost
  which(command: string): string | null
  run(argv: readonly string[]): Promise<number>
}

const SANDBOX_EXEC = '/usr/bin/sandbox-exec'
const SEATBELT_MACH_SERVICES = [
  'com.apple.system.opendirectoryd.libinfo', 'com.apple.system.notification_center',
  'com.apple.system.logger', 'com.apple.cfprefsd.daemon', 'com.apple.cfprefsd.agent',
  'com.apple.trustd.agent', 'com.apple.SecurityServer',
]
// A check runs code nobody has read yet. App settings and the keychain are served by
// background services, so closing the files is not enough: these must not be reachable.
const CHECK_MACH_SERVICES = SEATBELT_MACH_SERVICES.filter(name => !/cfprefsd|SecurityServer|trustd/.test(name))

const sbplString = (text: string): string => `"${text.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
const sandboxEnv = (policy: CommandSandboxPolicy): Readonly<Record<string, string>> =>
  Object.freeze({ TMPDIR: policy.tempFolder, MPLCONFIGDIR: policy.tempFolder, XDG_CACHE_HOME: policy.tempFolder })

export function seatbeltProfile(policy: CommandSandboxPolicy, services: readonly string[] = SEATBELT_MACH_SERVICES): string {
  const lines = [
    '(version 1)', '(allow default)', '(deny network*)', '(deny mach-lookup)',
    `(allow mach-lookup ${services.map(n => `(global-name ${sbplString(n)})`).join(' ')})`,
    '(deny file-write*)',
    `(allow file-write* ${[
      ...policy.writable.map(p => `(subpath ${sbplString(p)})`),
      '(literal "/dev/null")', '(literal "/dev/stdout")', '(literal "/dev/stderr")', '(literal "/dev/tty")', '(regex #"^/dev/fd/")',
    ].join(' ')})`,
  ]
  if (policy.readOnlyFolders.length) lines.push(`(deny file-write* ${policy.readOnlyFolders.map(p => `(subpath ${sbplString(p)})`).join(' ')})`)
  if (policy.readOnlyFiles.length) lines.push(`(deny file-write* ${policy.readOnlyFiles.map(p => `(literal ${sbplString(p)})`).join(' ')})`)
  return lines.join('\n')
}

export function bubblewrapArgs(policy: CommandSandboxPolicy, argv: readonly string[]): string[] {
  return [
    '--die-with-parent', '--unshare-net', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
    ...policy.writable.flatMap(p => ['--bind', p, p]),
    ...policy.readOnlyFolders.flatMap(p => ['--ro-bind-try', p, p]),
    ...policy.readOnlyFiles.flatMap(p => ['--ro-bind', p, p]),
    '--', ...argv,
  ]
}

// A check executes untrusted project code, not just a user-selected binary.
// Do not mount the owner's home, the rest of the repository, or daemon state.
const SYSTEM_READS = ['/bin', '/usr/bin', '/usr/lib', '/usr/libexec', '/usr/share']
const MAC_READS = [...SYSTEM_READS, '/System', '/Library/Developer/CommandLineTools', '/private/var/db/dyld', '/dev/fd']
const LINUX_READS = [...SYSTEM_READS, '/lib', '/lib64', '/usr/lib64', '/etc/ld.so.cache']

export const CHECK_PATH = '/usr/bin:/bin'

const DEVELOPER_TOOLS = '/Library/Developer/CommandLineTools'

export function checkExecutable(host: CommandSandboxHost, command: string): string | null {
  if (!/^[a-z][a-z0-9-]*$/.test(command)) return null
  // Desktop launches its bundled Bun by absolute path, not through the user's shell.
  return command === 'bun' && host.bunExecutable ? host.bunExecutable : host.which(command)
}

function planFor(host: CommandSandboxHost, root: string): CheckPlan {
  return checkPlan(root, {
    toolchains: host.toolchains ?? { home: homedir(), env: {} },
    which: command => command.startsWith('/') ? host.which(command) : checkExecutable(host, command),
  })
}

/** Why an approved command cannot start for this project, from files alone. */
export function checkProblem(host: CommandSandboxHost, root: string, argv: readonly string[]): CheckMissing | undefined {
  const start = planFor(host, root).start(argv)
  return 'missing' in start ? start : undefined
}

const parentsOf = (paths: readonly string[]): string[] => {
  const parents = new Set<string>()
  for (const path of paths) for (let at = dirname(path); at !== dirname(at); at = dirname(at)) parents.add(at)
  return [...parents]
}

const inside = (path: string, folders: readonly string[]): boolean => folders.some(folder => path === folder || path.startsWith(`${folder}/`))

// Vite, and so Vitest, compiles its config into node_modules/.vite-temp and has no
// setting for it. That folder holds no sources and no installed code.
export const CHECK_SCRATCH = '.vite-temp'
const scratchRule = (root: string): string[] => root.includes('"') ? []
  : [`(allow file-write* (regex #"^${root.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')}/(.+/)?node_modules/\\.vite-temp(/|$)"))`]
// An incremental tsc insists on saving its notes in the project. They are never read
// back, so a check cannot leave a false result behind for the next one.
const buildInfoRules = (root: string): string[] => {
  if (root.includes('"')) return []
  const files = `(regex #"^${root.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')}/(.+/)?[^/]+\\.tsbuildinfo$")`
  return [`(allow file-write* ${files})`, `(deny file-read-data ${files})`]
}
function scratchFolders(root: string, depth = 0): string[] {
  let entries
  try { entries = readdirSync(root, { withFileTypes: true }) } catch { return [] }
  return entries.filter(entry => entry.isDirectory()).flatMap(({ name }) => {
    const path = join(root, name)
    if (name === 'node_modules') return lstatSync(join(path, CHECK_SCRATCH), { throwIfNoEntry: false })?.isDirectory() ? [join(path, CHECK_SCRATCH)] : []
    return name.startsWith('.') || depth >= 3 ? [] : scratchFolders(path, depth + 1)
  })
}

/** The lockfile of the crate a cargo command names, and those of the workspaces around it. */
function cargoLocks(root: string, argv: readonly string[], allowed: CommandSandboxPolicy['lockfile']): string[] {
  if (!allowed || argv[0] !== 'cargo') return []
  const parts = (checkFolder(argv)?.folder ?? '').split('/').filter(Boolean)
  return Array.from({ length: parts.length + 1 }, (_, i) => [...parts.slice(0, i), 'Cargo.lock'].join('/')).filter(allowed).map(path => join(root, path))
}

function bindCheck(host: CommandSandboxHost, runner: CommandSandboxRunner, launcher: string, root: string, policy: CommandSandboxPolicy): BoundCommandSandbox {
  const { tempFolder: temp, localAccess } = policy
  if (policy.cacheFolder) mkdirSync(policy.cacheFolder, { recursive: true })
  // The sandbox compares real paths.
  const cache = policy.cacheFolder && realpathSync(policy.cacheFolder)
  const plan = planFor(host, root), mac = runner === 'seatbelt'
  const folders = { root, temp, ...(cache ? { cache } : {}) }
  const tools = plan.env(folders)
  const writable = [temp, ...(cache ? [cache] : [])]
  const env = Object.freeze({
    HOME: temp, TMPDIR: temp, TEMP: temp, TMP: temp, XDG_CACHE_HOME: temp, XDG_CONFIG_HOME: temp,
    CI: '1', NO_COLOR: '1', LANG: 'en_US.UTF-8', BUN_INSTALL_CACHE_DIR: join(temp, 'bun-cache'),
    // Apple's compiler shims otherwise look this up outside the check's folders.
    ...(mac && existsSync(DEVELOPER_TOOLS) ? { DEVELOPER_DIR: DEVELOPER_TOOLS } : {}),
    ...tools, PATH: [...plan.path, ...(tools.PATH ? [tools.PATH] : []), CHECK_PATH].join(':'),
  })
  return { runner, isolatedCheck: true, env, wrap: argv => {
    const start = argv[0] ? plan.start(argv, folders) : { missing: 'The approved check runner is not installed' }
    if ('missing' in start) throw new Error(start.missing)
    const [executable = '', ...args] = start.argv, reads = [...new Set([...plan.reads, ...start.reads])]
    const links = [...new Set([...plan.links, ...start.links ?? []])]
    const locks = cargoLocks(root, argv, policy.lockfile)
    if (runner === 'bubblewrap') {
      const mounted = [...LINUX_READS, ...reads]
      return [
        launcher, '--die-with-parent', '--unshare-net', '--unshare-pid', '--unshare-ipc', '--dev', '/dev', '--proc', '/proc',
        ...mounted.flatMap(p => ['--ro-bind-try', p, p]),
        ...links.filter(link => !inside(link, [...mounted, root])).flatMap(link => ['--symlink', readlinkSync(link), link]),
        ...(inside(executable, [...reads, root]) ? [] : ['--ro-bind', executable, executable]), '--ro-bind', root, root, '--ro-bind', '/dev/null', join(root, '.git'),
        ...(existsSync(join(root, 'package.json')) ? scratchFolders(root) : []).flatMap(p => ['--tmpfs', p]),
        ...[...writable, ...locks.filter(existsSync)].flatMap(p => ['--bind', p, p]), '--chdir', root, '--', executable, ...args,
      ]
    }
    const profile = [
      seatbeltProfile({ writable, readOnlyFolders: [], readOnlyFiles: [], tempFolder: temp }, CHECK_MACH_SERVICES), '(deny user-preference-read user-preference-write)', ...scratchRule(root),
      // The check may manage the processes it starts, and no others.
      '(deny file-read*)', '(deny process-info*)', '(allow process-info* (target same-sandbox))',
      '(deny signal)', '(allow signal (target same-sandbox))',
      ...(localAccess ? [
        // Not `network*`: with a local address that would also match an outgoing internet connection.
        '(allow network-bind network-inbound (local ip "localhost:*"))', '(allow network-outbound (remote ip "localhost:*"))',
        '(allow mach-lookup (global-name "com.apple.MTLCompilerService"))',
      ] : []),
      `(allow file-read* ${[...MAC_READS, root, ...writable, ...reads].map(p => `(subpath ${sbplString(p)})`).join(' ')})`,
      // Compilers resolve full paths. They may see that these parent folders exist, not what is in them.
      `(allow file-read-metadata ${[...parentsOf([root, ...writable, DEVELOPER_TOOLS, ...reads, ...links]), ...links, '/tmp', '/var', '/etc'].map(p => `(literal ${sbplString(p)})`).join(' ')})`,
      // dyld needs the root directory itself, not any of its descendants.
      `(allow file-read* ${['/', executable, '/dev/null', '/dev/random', '/dev/urandom', '/private/etc/localtime', '/private/etc/ssl/openssl.cnf', '/private/var/select/sh'].map(p => `(literal ${sbplString(p)})`).join(' ')})`,
      ...buildInfoRules(root),
      ...(locks.length ? [`(allow file-write* ${locks.map(p => `(literal ${sbplString(p)})`).join(' ')})`] : []),
      // A socket file in the check's own folder reaches nothing outside the check.
      `(allow network-bind network-inbound (local unix-socket (subpath ${sbplString(temp)})))`, `(allow network-outbound (remote unix-socket (subpath ${sbplString(temp)})))`,
      `(deny file-read* (subpath ${sbplString(join(root, '.git'))}))`,
      // Test runners look at every entry of the project folder and stop if one cannot be examined.
      `(allow file-read-metadata (literal ${sbplString(join(root, '.git'))}))`,
    ].join('\n')
    return [launcher, '-p', profile, executable, ...args]
  } }
}

export const SYSTEM_SANDBOX_HOST: CommandSandboxHost = {
  platform: process.platform,
  bunExecutable: process.execPath,
  toolchains: { home: homedir(), env: process.env },
  which: command => Bun.which(command) ?? Bun.which(command, { PATH: installerPath({ home: homedir(), env: process.env }) }),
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
      ? { sandbox: { runner: 'seatbelt', bind: policy => {
        if (policy.checkRoot) return bindCheck(host, 'seatbelt', SANDBOX_EXEC, policy.checkRoot, policy)
        const p = seatbeltProfile(policy)
        return { runner: 'seatbelt', env: sandboxEnv(policy), wrap: argv => [SANDBOX_EXEC, '-p', p, ...argv] }
      } } }
      : { reason: `sandbox-exec could not start a command (exit ${code})` }
  }
  if (host.platform === 'linux') {
    const path = host.which('bwrap')
    if (path === null) return { reason: 'bubblewrap (bwrap) is not installed; install it to run commands without asking' }
    const code = await host.run([path, '--ro-bind', '/', '/', '--unshare-net', '--die-with-parent', '--', '/bin/true'])
    return code === 0
      ? { sandbox: { runner: 'bubblewrap', bind: policy => policy.checkRoot
        ? bindCheck(host, 'bubblewrap', path, policy.checkRoot, policy)
        : { runner: 'bubblewrap', env: sandboxEnv(policy), wrap: argv => [path, ...bubblewrapArgs(policy, argv)] } } }
      : { reason: `bubblewrap could not start a command (exit ${code}); unprivileged user namespaces may be disabled` }
  }
  return { reason: `no command sandbox is supported on ${host.platform}` }
}
