// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFile, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { daemonProjects, runHubCli } from '../src/hub/cli.js'
import type { CommandResult, CommandRunner } from '../src/hub/commandRunner.js'
import { HubLinkError, linkFailureMessage, linkRetryDelayMs, parseSshConfigDump, pinHostKeys, runHubLink, runLinkTunnel, validateSshTarget } from '../src/hub/hubLink.js'
import { HubSetupError, parseTailscaleStatus, runHubSetup } from '../src/hub/hubSetup.js'
import { hubPaths } from '../src/hub/paths.js'
import { installUserService, renderLaunchAgent, renderSystemdUnit, UserServiceError } from '../src/hub/serviceUnits.js'
import { HubSettingsError, hubSettingsPath, loadHubSettings, saveHubSettings, settingsEnvironment } from '../src/hub/settings.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)

function fakeRunner(handler: (argv: readonly string[]) => Partial<CommandResult> | undefined) {
  const calls: string[][] = []
  const run: CommandRunner = async argv => (calls.push([...argv]), { code: 0, stdout: '', stderr: '', timedOut: false, ...(handler(argv) ?? {}) })
  return { run, calls }
}
const noSleep = async (): Promise<void> => {}, noop = () => {}

describe('hub settings', () => {
  test('round-trips with 0600, environment variables win, and a broken file is refused untouched', async () => {
    const paths = { stateDir: await tempDir('xh-settings-') }
    expect(await loadHubSettings(paths)).toEqual({})
    await saveHubSettings(paths, { publicOrigin: 'https://hub.tail1.ts.net', port: 8787 })
    expect(await loadHubSettings(paths)).toEqual({ publicOrigin: 'https://hub.tail1.ts.net', port: 8787 })
    expect((await stat(hubSettingsPath(paths))).mode & 0o777).toBe(0o600)
    expect(settingsEnvironment({ XERXES_HUB_PORT: '9000' }, await loadHubSettings(paths))).toMatchObject({ XERXES_HUB_PORT: '9000', XERXES_HUB_PUBLIC_ORIGINS: 'https://hub.tail1.ts.net' })
    await writeFile(hubSettingsPath(paths), '{nope'); await expect(loadHubSettings(paths)).rejects.toThrow(HubSettingsError)
    expect(await readFile(hubSettingsPath(paths), 'utf8')).toBe('{nope')
    for (const [json, err] of [[{ version: 1, public_origin: 'http://x/path' }, 'exact origin'], [{ version: 1, secret: 'x' }, 'unknown setting']] as const) {
      await writeFile(hubSettingsPath(paths), JSON.stringify(json)); await expect(loadHubSettings(paths)).rejects.toThrow(err)
    }
  })
})

describe('user service units', () => {
  const spec = { name: 'svc', label: 'dev.x.svc', description: 'Test 100%', argv: ['/opt/bun', '/a/$HOME/%h', 'run'], environment: { PATH: '/usr/bin' }, logPath: '/tmp/x.log' }
  test('systemd units quote words and never expand % or $', () => {
    const unit = renderSystemdUnit(spec)
    expect(unit).toContain('Description=Test 100%%'); expect(unit).toContain('ExecStart="/opt/bun" "/a/$$HOME/%%h" "run"')
    expect(unit).toContain('Environment="PATH=/usr/bin"'); expect(unit).toContain('Restart=always')
  })
  test('launchd agents escape XML and keep the job alive', () => {
    const plist = renderLaunchAgent({ ...spec, argv: ['/opt/bun', '<&>'] })
    expect(plist).toContain('<string>&lt;&amp;&gt;</string>'); expect(plist).toContain('<key>KeepAlive</key><true/>'); expect(plist).toContain('<key>Label</key><string>dev.x.svc</string>')
  })
  test('refuses relative executables, control characters, bad names and unsupported platforms', async () => {
    for (const patch of [{ argv: ['bun'] }, { argv: ['/opt/bun', 'a\nb'] }, { name: 'Bad Name' }, { environment: { 'bad-name': 'x' } }]) expect(() => renderSystemdUnit({ ...spec, ...patch })).toThrow(UserServiceError)
    await expect(installUserService(spec, { platform: 'win32', home: await tempDir('xh-unit-'), run: fakeRunner(() => undefined).run, sleep: noSleep })).rejects.toThrow(/Linux .*macOS/)
  })
  test('a failed systemctl step is reported, not ignored', async () => {
    const home = await tempDir('xh-unit-'), fake = fakeRunner(argv => (argv[2] === 'restart' ? { code: 1, stderr: 'Failed to connect to bus' } : undefined))
    await expect(installUserService({ ...spec, logPath: join(home, 'x.log') }, { platform: 'linux', home, run: fake.run, sleep: noSleep })).rejects.toThrow('Failed to connect to bus')
  })
})

describe('hub setup', () => {
  test('reads the tailnet name, waits for Serve approval, saves settings, creates the owner, installs the service and prints a pairing link; rerunning keeps the owner', async () => {
    const home = await tempDir('xh-setup-'), paths = hubPaths({ XERXES_HOME: join(home, '.xerxes') }), lines: string[] = []
    let serveCalls = 0
    const fake = fakeRunner(argv => argv[0] !== 'tailscale' ? undefined : argv[1] === 'status' ? { stdout: JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'hub.tail1.ts.net.' } }) } : argv[1] === 'serve' ? (++serveCalls === 1 ? { code: 1, stderr: 'Serve is not enabled on your tailnet.\nTo enable, visit:\n\n  https://login.tailscale.com/f/serve?node=abc\n' } : {}) : undefined)
    const deps = { platform: 'linux' as const, home, run: fake.run, sleep: noSleep, tailscale: 'tailscale', fetchHealth: async () => true, out: (l: string) => lines.push(l), err: (l: string) => lines.push(l) }
    const options = { paths, environment: { USER: 'alice', PATH: '/usr/bin' }, executable: '/opt/bun', scriptPath: '/opt/xerxes/cli.js', port: 8787 }
    const result = await runHubSetup(options, deps), text = lines.join('\n')
    expect(result.origin).toBe('https://hub.tail1.ts.net'); expect(serveCalls).toBe(2)
    expect(fake.calls).toContainEqual(['tailscale', 'serve', '--bg', '--https=443', 'http://127.0.0.1:8787'])
    expect(text).toContain('https://login.tailscale.com/f/serve?node=abc'); expect(text).toContain('Created the owner "alice"')
    expect(text).toContain('https://hub.tail1.ts.net/pair#'); expect(text).toContain(`xerxes hub pair confirm ${result.pairingId}`)
    expect(await loadHubSettings(paths)).toEqual({ publicOrigin: 'https://hub.tail1.ts.net', host: '127.0.0.1', port: 8787 })
    expect(await readFile(join(home, '.config', 'systemd', 'user', 'xerxes-hub.service'), 'utf8')).toContain('ExecStart="/opt/bun" "/opt/xerxes/cli.js" "hub" "run"')
    expect(fake.calls).toContainEqual(['systemctl', '--user', 'restart', 'xerxes-hub.service'])
    lines.length = 0; const again = await runHubSetup({ ...options, pair: false }, deps)
    expect(again.ownerId).toBe(result.ownerId); expect(again.pairingId).toBeUndefined(); expect(lines.join('\n')).toContain('The owner already exists')
  })
  test('stops with the next step when Tailscale is missing, signed out or has no name', async () => {
    const home = await tempDir('xh-setup-'), paths = hubPaths({ XERXES_HOME: home })
    const run = (handler: (argv: readonly string[]) => Partial<CommandResult> | undefined) => runHubSetup({ paths, environment: {}, executable: '/opt/bun', scriptPath: '/opt/cli.js' }, { platform: 'linux', home, run: fakeRunner(handler).run, sleep: noSleep, tailscale: 'tailscale', fetchHealth: async () => true, out: noop, err: noop })
    await expect(run(argv => (argv[1] === 'version' ? { code: 127 } : undefined))).rejects.toThrow(/not installed/)
    await expect(run(argv => (argv[1] === 'status' ? { stdout: JSON.stringify({ BackendState: 'NeedsLogin' }) } : undefined))).rejects.toThrow(HubSetupError)
    await expect(run(argv => (argv[1] === 'status' ? { stdout: JSON.stringify({ BackendState: 'Running', Self: {} }) } : undefined))).rejects.toThrow(/MagicDNS/)
    expect(await loadHubSettings(paths)).toEqual({})
  })
  test('parses tailscale status', () => {
    expect(parseTailscaleStatus(JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'a.b.ts.net.' } }))).toEqual({ backendState: 'Running', dnsName: 'a.b.ts.net' })
    expect(() => parseTailscaleStatus('nope')).toThrow(HubSetupError)
  })
})

describe('hub link', () => {
  const linkOptions = (home: string) => ({ target: 'xerxes@hub', localSocket: '/opt/me/.xerxes/daemon/global-1.sock', executable: '/opt/bun', scriptPath: '/opt/cli.js', environment: { PATH: '/usr/bin' }, logPath: join(home, 'link.log'), machine: 'Mac', remoteXerxes: '~/.bun/bin/bun ~/x/cli.js' })
  const PEM = '-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAabc\n-----END PUBLIC KEY-----\n'
  const sshDump = 'host 203.0.113.10\nhostname 203.0.113.10\nport 22\nuserknownhostsfile /u/.ssh/known_hosts /u/.ssh/known_hosts2\n'
  const hubKey = '203.0.113.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHubKeyForTestsOnly'
  const hubHandler = (argv: readonly string[]): Partial<CommandResult> | undefined => {
    const cmd = argv.at(-1) ?? ''
    if (cmd.startsWith('mkdir -p')) return { stdout: '/srv/xerxes\n' }
    if (cmd.includes("'machines' 'add-local'")) return { stdout: JSON.stringify({ machine_id: 'machine-1', created: true, removed_workspace_ids: ['old-1', 'old-2'] }) + '\n' }
    if (cmd.includes("'info' '--json'")) return { stdout: JSON.stringify({ hub_id: 'hub-abc', fingerprint: 'f', public_key_pem: PEM, public_origin: null, version: '1' }) + '\n' }
    return undefined
  }
  const linkDeps = (home: string, run: CommandRunner, overrides: Record<string, unknown> = {}) => ({ platform: 'linux' as const, home, run, sleep: noSleep, ssh: '/usr/bin/ssh', hostname: 'mac.local', socketExists: () => true, out: noop, enrollLocal: async () => {}, ...overrides })

  test('prepares the Hub host, installs the tunnel service, registers ONE machine, replaces old entries and enrolls the Hub key locally (idempotent)', async () => {
    const home = await tempDir('xh-link-'), fake = fakeRunner(hubHandler), lines: string[] = [], enrolled: unknown[] = []
    const deps = linkDeps(home, fake.run, { out: (l: string) => { lines.push(l) }, enrollLocal: async (i: unknown) => { enrolled.push(i) } })
    const result = await runHubLink(linkOptions(home), deps)
    expect(result).toMatchObject({ machineId: 'machine-1', remoteSocket: '/srv/xerxes/.xerxes/tunnels/mac-daemon.sock', enrolled: true })
    expect(fake.calls.map(c => c.at(-1)!).filter(c => c.includes('add-local'))).toEqual(["~/.bun/bin/bun ~/x/cli.js 'hub' 'machines' 'add-local' 'Mac' '--socket' '/srv/xerxes/.xerxes/tunnels/mac-daemon.sock' '--json'"])
    expect(lines.join('\n')).toContain('replaced 2 older per-project entries')
    expect(enrolled).toEqual([{ socketPath: '/opt/me/.xerxes/daemon/global-1.sock', hubId: 'hub-abc', publicKeyPem: PEM }])
    expect(fake.calls.some(call => call.at(-1) === "test -S '/srv/xerxes/.xerxes/tunnels/mac-daemon.sock'")).toBe(true)
    for (const call of fake.calls.filter(row => row[0] === '/usr/bin/ssh')) {
      expect(call).toContain('BatchMode=yes'); expect(call).toContain('ControlMaster=no'); expect(call).toContain('ControlPath=none'); expect(call[call.indexOf('--') + 1]).toBe('xerxes@hub')
    }
    await runHubLink(linkOptions(home), deps); expect(enrolled).toHaveLength(2)
    expect(await readFile(join(home, '.config', 'systemd', 'user', 'xerxes-hub-link-xerxes-hub.service'), 'utf8')).toContain('"link-tunnel" "xerxes@hub" "--remote-socket" "/srv/xerxes/.xerxes/tunnels/mac-daemon.sock" "--local-socket" "/opt/me/.xerxes/daemon/global-1.sock"')
  })
  test('re-linking under another machine name keeps the existing tunnel socket, so the Hub entry is not stranded', async () => {
    const home = await tempDir('xh-relink-'), fake = fakeRunner(hubHandler), deps = linkDeps(home, fake.run, { hostname: 'Workstation-Pro.local' })
    expect((await runHubLink(linkOptions(home), deps)).remoteSocket).toBe('/srv/xerxes/.xerxes/tunnels/mac-daemon.sock')
    const { machine: _machine, ...withoutMachine } = linkOptions(home)
    expect((await runHubLink(withoutMachine, deps)).remoteSocket).toBe('/srv/xerxes/.xerxes/tunnels/mac-daemon.sock')
    expect(fake.calls.map(c => c.at(-1)!).filter(c => c.includes('add-local')).at(-1)).toContain("'--socket' '/srv/xerxes/.xerxes/tunnels/mac-daemon.sock'")
    expect((await runHubLink(withoutMachine, { ...deps, home: await tempDir('xh-fresh-') })).remoteSocket).toBe('/srv/xerxes/.xerxes/tunnels/workstation-pro-daemon.sock')
  })
  test('fails with the next step: no local daemon, bad target, no Xerxes on the Hub host, tunnel never appears', async () => {
    const home = await tempDir('xh-link-'), prepared = (argv: readonly string[]) => ((argv.at(-1) ?? '').startsWith('mkdir -p') ? { stdout: '/srv/xerxes\n' } : undefined)
    const deps = (handler: (argv: readonly string[]) => Partial<CommandResult> | undefined, socketExists = true) => linkDeps(home, fakeRunner(handler).run, { hostname: 'mac', socketExists: () => socketExists })
    await expect(runHubLink(linkOptions(home), deps(prepared, false))).rejects.toThrow(/No Xerxes daemon/)
    await expect(runHubLink({ ...linkOptions(home), target: '-oProxyCommand=x' }, deps(prepared))).rejects.toThrow(HubLinkError)
    await expect(runHubLink(linkOptions(home), deps(argv => prepared(argv) ?? ((argv.at(-1) ?? '').includes('add-local') ? { code: 127 } : undefined)))).rejects.toThrow(/not installed/)
    await expect(runHubLink({ ...linkOptions(home), socketWaitMs: 0 }, deps(argv => prepared(argv) ?? ((argv.at(-1) ?? '').startsWith('test -S') ? { code: 1 } : undefined)))).rejects.toThrow(/never appeared/)
    expect(() => validateSshTarget('user@host name')).toThrow(HubLinkError); expect(validateSshTarget('xerxes@203.0.113.10')).toBe('xerxes@203.0.113.10')
  })
  test('the tunnel runner clears a stale forwarded socket, then forwards this daemon', async () => {
    const fake = fakeRunner(() => undefined); let attached: readonly string[] = []
    expect(await runLinkTunnel({ ssh: '/usr/bin/ssh', target: 'xerxes@hub', remoteSocket: '/srv/x/.xerxes/tunnels/m.sock', localSocket: '/opt/me/d.sock' }, { run: fake.run, runAttached: async argv => ((attached = argv), 255) })).toBe(255)
    expect(fake.calls[0]!.at(-1)).toBe("rm -f '/srv/x/.xerxes/tunnels/m.sock'")
    expect(attached).toContain('ExitOnForwardFailure=yes'); expect(attached).toContain('ControlMaster=no'); expect(attached).toContain('ControlPath=none'); expect(attached[attached.indexOf('-R') + 1]).toBe('/srv/x/.xerxes/tunnels/m.sock:/opt/me/d.sock')
  })
  test('ssh -G output resolves the host-key name (port and HostKeyAlias aware) and the user known_hosts files', () => {
    expect(parseSshConfigDump(sshDump)).toEqual({ name: '203.0.113.10', files: ['/u/.ssh/known_hosts', '/u/.ssh/known_hosts2'] })
    expect(parseSshConfigDump('hostname h.example\nport 2222\nuserknownhostsfile ~/.ssh/known_hosts /abs/kh\n')).toEqual({ name: '[h.example]:2222', files: ['/abs/kh'] })
    expect(parseSshConfigDump('hostname h\nport 22\nhostkeyalias hub\nuserknownhostsfile /k\n')?.name).toBe('hub'); expect(parseSshConfigDump('port 22\n')).toBeUndefined()
  })
  test('the link pins host keys the user already trusts and keeps them after ~/.ssh/known_hosts is cleaned up', async () => {
    const pinned = join(await tempDir('xh-pin-'), 'hub', 'known_hosts'); let userTrusts = true
    const fake = fakeRunner(argv => argv[1] === '-G' ? { stdout: sshDump } : argv[1] === '-F' ? (userTrusts && argv[4] === '/u/.ssh/known_hosts' ? { stdout: `# Host 203.0.113.10 found: line 3\n${hubKey}\n` } : { code: 1 }) : undefined)
    const input = { ssh: '/usr/bin/ssh', sshKeygen: '/usr/bin/ssh-keygen', target: 'xerxes@203.0.113.10', knownHostsPath: pinned }
    expect(await pinHostKeys(input, fake.run)).toEqual({ name: '203.0.113.10', files: ['/u/.ssh/known_hosts', '/u/.ssh/known_hosts2'] })
    expect(await readFile(pinned, 'utf8')).toBe(`${hubKey}\n`); expect((await stat(pinned)).mode & 0o777).toBe(0o600)
    await pinHostKeys(input, fake.run); expect(await readFile(pinned, 'utf8')).toBe(`${hubKey}\n`)
    userTrusts = false; await pinHostKeys(input, fake.run); expect(await readFile(pinned, 'utf8')).toBe(`${hubKey}\n`)
    await expect(pinHostKeys({ ...input, knownHostsPath: 'relative/kh' }, fake.run)).rejects.toThrow(HubLinkError)
  })
  test('a refused tunnel logs why, backs off, records its state, and the next good attempt checks the pinned keys first', async () => {
    const dir = await tempDir('xh-tunnel-'), pinned = join(dir, 'known_hosts'), statePath = join(dir, 'link-hub.json'), sleeps: number[] = [], logs: string[] = []
    let reachable = false, attached: readonly string[] = []
    const fake = fakeRunner(argv => argv[1] === '-G' ? { stdout: sshDump } : argv[1] === '-F' ? { code: 1 } : (argv.at(-1) ?? '').startsWith('rm -f') ? (reachable ? undefined : { code: 255, stderr: 'Host key verification failed.\r\n' }) : undefined)
    const deps = { run: fake.run, runAttached: async (argv: readonly string[]) => ((attached = argv), 0), sleep: async (ms: number) => { sleeps.push(ms) }, log: (l: string) => { logs.push(l) }, now: () => new Date('2026-11-23T00:00:00Z') }
    const input = { ssh: '/usr/bin/ssh', sshKeygen: '/usr/bin/ssh-keygen', target: 'xerxes@203.0.113.10', remoteSocket: '/srv/x/.xerxes/tunnels/m.sock', localSocket: '/opt/me/d.sock', knownHostsPath: pinned, statePath }
    expect(await runLinkTunnel(input, deps)).toBe(255); expect(await runLinkTunnel(input, deps)).toBe(255)
    expect(attached).toEqual([]); expect(sleeps).toEqual([5_000, 10_000]); expect(logs).toHaveLength(2); expect(logs[1]).toContain('has no trusted SSH host key'); expect(logs[1]).toContain('failure 2')
    expect(JSON.parse(await readFile(statePath, 'utf8'))).toMatchObject({ failures: 2, last_error: expect.stringContaining('no trusted SSH host key') })
    reachable = true; expect(await runLinkTunnel(input, deps)).toBe(0)
    expect(JSON.parse(await readFile(statePath, 'utf8'))).toMatchObject({ failures: 0, connected_at: '2026-11-23T00:00:00.000Z' })
    expect(attached).toContain(`UserKnownHostsFile=${pinned} /u/.ssh/known_hosts /u/.ssh/known_hosts2`); expect(attached).toContain('ExitOnForwardFailure=yes')
  })
  test('failure messages name the action and the backoff is capped', () => {
    expect(linkFailureMessage('@@@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @@@', 'x@h')).toContain('CHANGED')
    expect(linkFailureMessage('x@h: Permission denied (publickey).', 'x@h')).toContain('refused this machine')
    expect(linkFailureMessage('ssh: connect to host h port 22: Network is unreachable', 'x@h')).toContain('Network is unreachable')
    expect([1, 2, 3, 7, 50].map(linkRetryDelayMs)).toEqual([5_000, 10_000, 20_000, 300_000, 300_000])
  })
})

describe('hub CLI helpers', () => {
  test('add-local updates the entry for the same project and socket instead of duplicating it', async () => {
    const paths = hubPaths({ XERXES_HOME: await tempDir('xh-cli-') }), quiet = { paths, stdout: noop, stderr: noop }
    expect(await runHubCli(['workspaces', 'add-local', '/srv/a', '--socket', '/tmp/t.sock'], quiet)).toBe(0)
    expect(await runHubCli(['workspaces', 'add-local', '/srv/a', '--socket', '/tmp/t.sock', '--label', 'Renamed'], quiet)).toBe(0)
    expect(await runHubCli(['workspaces', 'add-local', '/srv/a'], quiet)).toBe(0)
    const rows = (await new WorkspaceRegistry(paths.workspacesPath).load()).workspaces
    expect(rows).toHaveLength(2); expect(rows[0]).toMatchObject({ label: 'Renamed', endpoint: { kind: 'local', socketPath: '/tmp/t.sock' }, connection: { autoConnect: true } })
    expect(rows[1]?.endpoint).not.toHaveProperty('socketPath')
  })
  test('daemonProjects lists the absolute project directories of open chats with one summary call', async () => {
    const dir = await tempDir('xh-dp-'), socketPath = join(dir, 'd.sock'), seen: unknown[] = []
    const server = Bun.listen<undefined>({ unix: socketPath, socket: { data(s, b) { const f = JSON.parse(b.toString().trim()) as { id: number }; seen.push(f); s.write(JSON.stringify({ jsonrpc: '2.0', id: f.id, result: { ok: true, sessions: [{ cwd: '/b' }, { cwd: '/a' }, { cwd: '/b' }, { cwd: 'rel' }, {}] } }) + '\n') } } })
    registerCleanup(() => { server.stop(true) })
    expect(await daemonProjects(socketPath)).toEqual(['/a', '/b']); expect(seen).toMatchObject([{ method: 'session.active_list', params: { history_limit: 0 } }])
    await expect(daemonProjects(join(dir, 'missing.sock'), 500)).rejects.toBeDefined()
  })
})
