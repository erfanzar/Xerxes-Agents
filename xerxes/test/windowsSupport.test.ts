// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { defaultAcpRegistryDirectory } from '../src/acp/registry.js'
import { controlChannelPath, defaultControlChannelPath, defaultInteractiveShell, environmentNamesMatch, fallbackExecutablePath, isNamedPipePath, isWindows, safeEnvironmentNames, shellCommandArgv } from '../src/core/hostPlatform.js'
import { processCommandProbe } from '../src/core/processLiveness.js'
import { isBatchScript, planSpawn, WindowsSpawnError } from '../src/core/windowsSpawn.js'
import { daemonPaths } from '../src/daemon/paths.js'
import { PtySessionManager } from '../src/operators/pty.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { DaemonTranscriptStore, normalizeDaemonTranscript } from '../src/session/daemonTranscript.js'
import { controlChannelPath as uiControlChannelPath } from '../src/ui/lib/hostPlatform.js'
import { withTempDir } from './support/tempWorkspace.js'

const DIGEST = 'a1b2c3d4e5f60718'

test('the control channel is a named pipe on Windows and a Unix socket elsewhere', () => {
  expect(controlChannelPath('/srv/u/.xerxes/daemon/projects', DIGEST, 'win32')).toBe(`\\\\.\\pipe\\xerxes-${DIGEST}`)
  expect(controlChannelPath('/srv/u/.xerxes/daemon/projects', DIGEST, 'linux')).toBe(`/srv/u/.xerxes/daemon/projects/${DIGEST}.sock`)
  expect(defaultControlChannelPath('/srv/u/.xerxes/daemon', 'win32')).toBe('\\\\.\\pipe\\xerxes-daemon')
  expect(defaultControlChannelPath('/srv/u/.xerxes/daemon', 'darwin')).toBe('/srv/u/.xerxes/daemon/xerxes.sock')
})
test('the runtime and TUI derive the identical control-channel address', () => {
  for (const platform of ['win32', 'linux', 'darwin'] as const) expect(uiControlChannelPath('/base/projects', DIGEST, platform)).toBe(controlChannelPath('/base/projects', DIGEST, platform))
})
test('daemonPaths keeps the pid file on disk while the channel becomes a pipe', () => {
  const windows = daemonPaths('/project', { XERXES_HOME: '/xh' }, 'win32'), posix = daemonPaths('/project', { XERXES_HOME: '/xh' }, 'linux')
  expect(isNamedPipePath(windows.socketPath)).toBe(true); expect(windows.pidPath.endsWith('.pid')).toBe(true); expect(isNamedPipePath(windows.pidPath)).toBe(false)
  expect(posix.socketPath.endsWith('.sock')).toBe(true); expect(isNamedPipePath(posix.socketPath)).toBe(false)
})
test('an explicit XERXES_DAEMON_SOCKET overrides the derived address on every platform', () => {
  expect(daemonPaths('/project', { XERXES_HOME: '/xh', XERXES_DAEMON_SOCKET: '\\\\.\\pipe\\custom-channel' }, 'win32').socketPath).toBe('\\\\.\\pipe\\custom-channel')
  expect(daemonPaths('/project', { XERXES_HOME: '/xh', XERXES_DAEMON_SOCKET: '/tmp/x.sock' }, 'linux').socketPath).toBe('/tmp/x.sock')
})
test('isNamedPipePath recognizes both pipe prefixes and rejects ordinary paths', () => {
  for (const p of ['\\\\.\\pipe\\xerxes-abc', '\\\\?\\pipe\\xerxes-abc', '\\\\.\\PIPE\\xerxes-abc']) expect(isNamedPipePath(p)).toBe(true)
  for (const p of ['/srv/u/.xerxes/daemon/projects/abc.sock', 'C:\\Users\\u\\pipe\\abc', '']) expect(isNamedPipePath(p)).toBe(false)
})
test('the default interactive shell follows the host convention', () => {
  expect(defaultInteractiveShell({ COMSPEC: 'C:\\Windows\\system32\\cmd.exe' }, 'win32')).toBe('C:\\Windows\\system32\\cmd.exe'); expect(defaultInteractiveShell({}, 'win32')).toBe('cmd.exe')
  expect(defaultInteractiveShell({ SHELL: '/bin/zsh' }, 'linux')).toBe('/bin/zsh'); expect(defaultInteractiveShell({}, 'linux')).toBe('/bin/sh')
})
test('shellCommandArgv uses cmd.exe and PowerShell argument forms on Windows', () => {
  expect(shellCommandArgv('C:\\Windows\\system32\\cmd.exe', 'git status', true, 'win32')).toEqual(['C:\\Windows\\system32\\cmd.exe', '/d', '/s', '/c', 'git status'])
  expect(shellCommandArgv('powershell.exe', 'git status', true, 'win32')).toEqual(['powershell.exe', '-NoLogo', '-NoProfile', '-Command', 'git status'])
  expect(shellCommandArgv('pwsh.exe', '', true, 'win32')).toEqual(['pwsh.exe', '-NoLogo', '-NoProfile']); expect(shellCommandArgv('cmd.exe', 'dir', true, 'win32')).not.toContain('-l')
})
test('shellCommandArgv preserves the existing POSIX login behaviour', () => {
  expect(shellCommandArgv('/bin/bash', 'ls', true, 'linux')).toEqual(['/bin/bash', '-l', '-c', 'ls']); expect(shellCommandArgv('/bin/bash', 'ls', false, 'linux')).toEqual(['/bin/bash', '-c', 'ls'])
  expect(shellCommandArgv('/bin/sh', 'ls', true, 'linux')).toEqual(['/bin/sh', '-c', 'ls']); expect(shellCommandArgv('/bin/zsh', '', true, 'linux')).toEqual(['/bin/zsh', '-l'])
})
test('the sandbox environment allow-list covers what Windows children actually need', () => {
  const windows = safeEnvironmentNames('win32'); for (const required of ['PATH', 'PATHEXT', 'COMSPEC', 'SystemRoot', 'TEMP']) expect(windows).toContain(required)
  expect(safeEnvironmentNames('linux')).toEqual(['PATH', 'HOME', 'LANG', 'LC_ALL', 'TERM'])
})
test('the sandbox PATH fallback resolves real directories on Windows', () => {
  const path = fallbackExecutablePath({ SystemRoot: 'C:\\Windows' }, 'win32'); expect(path).toContain('C:\\Windows\\system32'); expect(path.length).toBeGreaterThan(0)
  expect(fallbackExecutablePath({}, 'win32')).toContain('C:\\Windows\\system32'); expect(fallbackExecutablePath({}, 'linux')).toBe('/usr/bin:/bin')
})
test('environment names compare case-insensitively only on Windows', () => {
  expect(environmentNamesMatch('node_options', 'NODE_OPTIONS', 'win32')).toBe(true); expect(environmentNamesMatch('node_options', 'NODE_OPTIONS', 'linux')).toBe(false); expect(environmentNamesMatch('PATH', 'PATH', 'linux')).toBe(true)
})
test('process identity is read with ps on POSIX and a CIM query on Windows', () => {
  const [posixCommand, posixArgs] = processCommandProbe(4321, 'linux'), [windowsCommand, windowsArgs] = processCommandProbe(4321, 'win32')
  expect(posixCommand).toBe('ps'); expect(posixArgs).toEqual(['-p', '4321', '-o', 'command='])
  expect(windowsCommand).toBe('powershell.exe'); expect(windowsArgs.join(' ')).toContain('ProcessId=4321'); expect(windowsArgs).toContain('-NoProfile')
})
test('a non-finite pid cannot reach the Windows identity query as syntax', () => {
  const [, args] = processCommandProbe(Number.NaN, 'win32')
  expect(args.join(' ')).toContain('ProcessId=-1'); expect(args.join(' ')).not.toContain('NaN'); expect(processCommandProbe(12.9, 'win32')[1].join(' ')).toContain('ProcessId=12')
})
test('planSpawn leaves POSIX argv untouched', () => { expect(planSpawn('git', ['status'], { platform: 'linux' })).toEqual({ argv: ['git', 'status'] }) })
test('planSpawn resolves through PATHEXT and runs a plain executable directly', () => {
  const plan = planSpawn('git', ['status'], { platform: 'win32', which: () => 'C:\\Program Files\\Git\\cmd\\git.exe' })
  expect(plan.argv).toEqual(['C:\\Program Files\\Git\\cmd\\git.exe', 'status']); expect(plan.windowsVerbatimArguments).toBeUndefined()
})
test('planSpawn wraps a .cmd shim in cmd.exe, which is the only way to run one', () => {
  const plan = planSpawn('npx', ['-y', 'some-mcp-server'], { platform: 'win32', env: { COMSPEC: 'C:\\Windows\\system32\\cmd.exe' }, which: () => 'C:\\Users\\u\\AppData\\Roaming\\npm\\npx.cmd' })
  expect(plan.windowsVerbatimArguments).toBe(true); expect(plan.argv.slice(0, 4)).toEqual(['C:\\Windows\\system32\\cmd.exe', '/d', '/s', '/c']); expect(plan.argv[4]).toBe('""C:\\Users\\u\\AppData\\Roaming\\npm\\npx.cmd" "-y" "some-mcp-server""')
})
test('planSpawn keeps an argument containing spaces as a single token', () => {
  expect(planSpawn('npx', ['--goal', 'audit the auth layer'], { platform: 'win32', env: { COMSPEC: 'cmd.exe' }, which: () => 'C:\\npm\\npx.cmd' }).argv[4]).toContain('"audit the auth layer"')
})
test('planSpawn refuses batch arguments that cmd.exe quoting cannot neutralize', () => {
  const attempt = (arg: string) => planSpawn('npx', [arg], { platform: 'win32', which: () => 'C:\\npm\\npx.cmd' })
  for (const bad of ['%PATH%', 'a\nb', 'a\rb']) expect(() => attempt(bad)).toThrow(WindowsSpawnError)
  expect(() => planSpawn('git', ['%PATH%'], { platform: 'win32', which: () => 'C:\\Git\\git.exe' })).not.toThrow()
})
test('planSpawn passes an unresolvable name through so the runtime reports it', () => { expect(planSpawn('nope', ['x'], { platform: 'win32', which: () => null }).argv).toEqual(['nope', 'x']) })
test('isBatchScript matches the extensions CreateProcess cannot execute', () => {
  for (const p of ['C:\\npm\\npx.cmd', 'C:\\npm\\NPX.CMD', 'C:\\tools\\run.bat']) expect(isBatchScript(p)).toBe(true)
  for (const p of ['C:\\Git\\git.exe', '/usr/bin/git']) expect(isBatchScript(p)).toBe(false)
})
test('the ACP registry root follows %APPDATA% on Windows and XDG elsewhere', () => {
  expect(defaultAcpRegistryDirectory({ APPDATA: 'C:\\Users\\u\\AppData\\Roaming' }, 'C:\\Users\\u', 'win32')).toBe('C:\\Users\\u\\AppData\\Roaming\\agent-registry')
  expect(defaultAcpRegistryDirectory({}, 'C:\\Users\\u', 'win32')).toBe('C:\\Users\\u\\AppData\\Roaming\\agent-registry')
  expect(defaultAcpRegistryDirectory({ XDG_CONFIG_HOME: '/xdg' }, '/srv/u', 'linux')).toBe('/xdg/agent-registry'); expect(defaultAcpRegistryDirectory({}, '/srv/u', 'linux')).toBe('/srv/u/.config/agent-registry')
})
test('isWindows only reports win32', () => { expect(isWindows('win32')).toBe(true); expect(isWindows('linux')).toBe(false); expect(isWindows('darwin')).toBe(false) })
test.skipIf(process.platform !== 'win32')('a Windows PTY runs when supported or reports the runtime limitation without a live orphan', async () => {
  const terminals = new TerminalRegistry(), manager = new PtySessionManager({ terminals })
  try {
    let result
    try { result = await manager.createSession('echo pty-windows-alive', { yieldTimeMs: 2_000, ownerSessionId: 'windows-test' }) }
    catch (error) { expect(error instanceof Error ? error.message : '').toContain('Interactive PTY sessions are unavailable in this Bun runtime'); expect(terminals.list('windows-test').every(r => !r.running)).toBe(true); return }
    expect(result.stdout).toContain('pty-windows-alive'); expect(terminals.inspect('windows-test', result.sessionId)?.output).toContain('pty-windows-alive')
  } finally { await manager.closeAll() }
})
test.skipIf(process.platform !== 'win32')('saving a transcript on Windows does not fsync a directory handle (EPERM)', () => withTempDir(async directory => {
  const store = new DaemonTranscriptStore({ directory, currentProjectDirectory: directory })
  const transcript = normalizeDaemonTranscript({ session_id: 'feed1234', turn_count: 1, messages: [{ role: 'user', content: 'persist me' }] }, { requestedSessionKey: 'feed1234', currentProjectDirectory: directory })
  if (!transcript) throw new Error('expected transcript to normalize')
  await store.save(transcript); expect((await store.load('feed1234'))?.messages).toHaveLength(1)
}, 'xerxes-windows-transcript-'))
