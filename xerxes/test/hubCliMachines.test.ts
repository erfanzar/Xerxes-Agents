// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { runHubCli } from '../src/hub/cli.js'
import type { CommandResult, CommandRunner } from '../src/hub/commandRunner.js'
import { ensureLauncher, launcherScript } from '../src/hub/hubSetup.js'
import { remoteXerxesCommand, runHubRemote } from '../src/hub/hubLink.js'
import { hubPaths } from '../src/hub/paths.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { disposeAll, tempDir } from './hubHarness.js'

afterEach(disposeAll)

async function cli(args: string[], home: string, environment: Record<string, string | undefined> = {}) {
  const paths = hubPaths({ XERXES_HOME: home }), out: string[] = [], err: string[] = []
  const code = await runHubCli(args, { paths, lifecycle: { paths, environment: { XERXES_HOME: home, ...environment } }, stdout: l => out.push(l), stderr: l => err.push(l) })
  return { code, out, err, paths }
}
const oneObject = (out: string[]): Record<string, unknown> => {
  expect(out).toHaveLength(1); const v: unknown = JSON.parse(out[0]!)
  expect(v !== null && typeof v === 'object' && !Array.isArray(v)).toBe(true); return v as Record<string, unknown>
}
const json = async (args: string[], home: string, env?: Record<string, string | undefined>) => oneObject((await cli(args, home, env)).out)

describe('hub CLI --json', () => {
  test('info prints exactly one object with the Hub key and origin', async () => {
    const home = await tempDir('xh-cli-'), first = await cli(['info', '--json'], home, { XERXES_HUB_PUBLIC_ORIGINS: 'https://hub.tail1.ts.net' }), info = oneObject(first.out)
    expect(first.code).toBe(0); expect(Object.keys(info).sort()).toEqual(['fingerprint', 'hub_id', 'public_key_pem', 'public_origin', 'version']); expect(info.public_origin).toBe('https://hub.tail1.ts.net')
    expect(String(info.public_key_pem)).toContain('BEGIN PUBLIC KEY'); expect(String(info.hub_id)).toBe(`hub-${String(info.fingerprint).slice(0, 16)}`)
    const second = await json(['info', '--json'], home); expect(second.public_origin).toBeNull(); expect(second.hub_id).toBe(info.hub_id); expect(JSON.stringify(info)).not.toContain('PRIVATE')
  })
  test('machines add-local is idempotent by socket, replaces per-project entries and lists machines', async () => {
    const home = await tempDir('xh-cli-'), registry = new WorkspaceRegistry(hubPaths({ XERXES_HOME: home }).workspacesPath), base = { connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }
    let rev = (await registry.load()).revision
    for (const [label, dir, sock] of [['/srv/a', '/srv/a', '/tmp/tunnel.sock'], ['/srv/b', '/srv/b', '/tmp/tunnel.sock'], ['other', '/srv/c', '/tmp/other.sock']] as const)
      rev = (await registry.add({ label, projectDir: dir, endpoint: { kind: 'local', socketPath: sock }, ...base }, rev)).revision
    const added = await json(['machines', 'add-local', 'Mac', '--socket', '/tmp/tunnel.sock', '--json'], home)
    expect(added).toMatchObject({ created: true }); expect(added.removed_workspace_ids as string[]).toHaveLength(2)
    expect(await json(['machines', 'add-local', 'Mac renamed', '--socket', '/tmp/tunnel.sock', '--json'], home)).toMatchObject({ created: false, machine_id: added.machine_id, removed_workspace_ids: [] })
    const rows = (await registry.load()).workspaces
    expect(rows).toHaveLength(2); expect(rows.find(r => r.id === added.machine_id)!).toMatchObject({ label: 'Mac renamed', projectDir: '/', connection: { autoConnect: true, discover: true } })
    const machines = (await json(['machines', 'list', '--json'], home)).machines as Array<Record<string, unknown>>
    expect(machines).toHaveLength(2); expect(machines.find(r => r.id === added.machine_id)).toMatchObject({ label: 'Mac renamed', endpoint_kind: 'local', discover: true, projects: [] })
    expect((machines.find(r => r.discover === false)!.projects as Array<Record<string, unknown>>)[0]).toMatchObject({ project_dir: '/srv/c', health: 'offline' })
    expect(await json(['machines', 'remove', String(added.machine_id), '--json'], home)).toEqual({ removed: added.machine_id })
    expect((await registry.load()).workspaces.map(r => r.id)).not.toContain(added.machine_id); expect((await cli(['machines', 'add-local', 'NoSocket', '--json'], home)).code).toBe(1)
  })
  test('machines add-route / remove-route keep fallback routes on one machine, idempotently, one JSON object each', async () => {
    const home = await tempDir('xh-cli-'), id = String((await json(['machines', 'add-local', 'TPU', '--socket', '/tmp/tpu-tunnel.sock', '--json'], home)).machine_id)
    const hub = ['--alias', 'tpu', '--remote-socket', '/srv/alice/.xerxes/daemon/global.sock']
    expect(await json(['machines', 'add-route', id, ...hub, '--json'], home)).toMatchObject({ machine_id: id, added: true, routes: [{ via: 'hub', endpoint: { kind: 'ssh', sshAlias: 'tpu', remoteSocketPath: '/srv/alice/.xerxes/daemon/global.sock' } }] })
    expect(await json(['machines', 'add-route', id, ...hub, '--json'], home)).toMatchObject({ added: false })
    expect(((await json(['machines', 'add-route', id, '--via', 'mac', '--socket', '/tmp/mac-relay.sock', '--json'], home)).routes as Array<{ via: string }>).map(r => r.via)).toEqual(['hub', 'mac'])
    for (const bad of [['machines', 'add-route', id, '--alias', '-oProxyCommand=x', '--remote-socket', '/r.sock', '--json'], ['machines', 'add-route', 'nope', ...hub, '--json'], ['machines', 'add-route', id, '--alias', 'tpu', '--json']]) expect((await cli(bad, home)).code).toBe(1)
    expect(((await json(['machines', 'remove-route', id, ...hub, '--json'], home)).routes as Array<{ via: string }>).map(r => r.via)).toEqual(['mac'])
  })
  test('trust needs a target and a socket that a daemon listens on', async () => {
    const home = await tempDir('xh-cli-'); expect((await cli(['trust', 'xerxes@hub'], home)).code).toBe(1)
    const missing = await cli(['trust', 'xerxes@hub', '--socket', join(home, 'none.sock'), '--json'], home)
    expect(missing.code).toBe(1); expect(missing.out).toEqual([]); expect(missing.err.join('\n')).toContain('No Xerxes daemon is listening')
  })
  test('pair --json carries the pairing, comparison code and QR; owner-less Hubs say so on stderr', async () => {
    const home = await tempDir('xh-cli-'), env = { XERXES_HUB_PUBLIC_ORIGINS: 'https://hub.test' }, none = await cli(['pair', '--json'], home, env)
    expect(none.code).toBe(1); expect(none.out).toEqual([]); expect((await cli(['owner', 'init', '--name', 'Alice'], home, env)).code).toBe(0)
    const paired = await cli(['pair', '--label', 'Desktop', '--no-confirm', '--json'], home, env), body = oneObject(paired.out)
    expect(paired.code).toBe(0); expect(Object.keys(body).sort()).toEqual(['comparison_code', 'confirm_required', 'expires_at', 'pairing_id', 'qr_svg', 'url'])
    expect(body.confirm_required).toBe(false); expect(String(body.url)).toContain('https://hub.test/pair#'); expect(String(body.comparison_code)).toMatch(/^\d{6}$/)
    expect(String(body.qr_svg)).toContain('<svg'); expect(Number.isFinite(Date.parse(String(body.expires_at)))).toBe(true); expect((await json(['pair', '--json'], home, env)).confirm_required).toBe(true)
  })
})

describe('hub remote and the launcher', () => {
  const fake = (handler: (argv: readonly string[]) => Partial<CommandResult>) => { const calls: string[][] = []; const run: CommandRunner = async argv => (calls.push([...argv]), { code: 0, stdout: '', stderr: '', timedOut: false, ...handler(argv) }); return { calls, run } }
  test('runs "xerxes hub <args>" over a non-interactive, never multiplexed ssh with every argument quoted', async () => {
    const runner = fake(() => ({ stdout: '{"ok":true}\n', stderr: 'note', code: 3 }))
    expect(await runHubRemote({ ssh: '/usr/bin/ssh', target: 'xerxes@hub', args: ['info', '--json', "it's"] }, runner.run)).toMatchObject({ code: 3, stdout: '{"ok":true}\n', stderr: 'note' })
    const argv = runner.calls[0]!, cmd = argv.at(-1)!
    for (const option of ['BatchMode=yes', 'ControlMaster=no', 'ControlPath=none']) expect(argv).toContain(option)
    expect(argv[argv.indexOf('--') + 1]).toBe('xerxes@hub'); expect(cmd).toContain('"$HOME/.xerxes/bin/xerxes" \'hub\' \'info\' \'--json\' \'it\'\\\'\'s\''); expect(cmd).toContain('exec xerxes ')
    await expect(runHubRemote({ ssh: '/usr/bin/ssh', target: '-oProxyCommand=x', args: ['info'] }, runner.run)).rejects.toThrow('Invalid SSH target')
    await expect(runHubRemote({ ssh: '/usr/bin/ssh', target: 'xerxes@hub', args: [] }, runner.run)).rejects.toThrow('usage')
    expect(remoteXerxesCommand(['hub', 'info'], '~/.bun/bin/bun ~/x/cli.js')).toBe("~/.bun/bin/bun ~/x/cli.js 'hub' 'info'")
  })
  test('the hub remote command relays stdout, stderr and the exit code of the remote command', async () => {
    const home = await tempDir('xh-cli-'); expect((await cli(['remote'], home)).code).toBe(1); expect((await cli(['remote', '-oProxyCommand=x', 'info'], home)).code).toBe(1)
  })
  test('hub setup writes the launcher 0755 with the absolute bun and cli, and rewrites it only when it differs', async () => {
    const home = await tempDir('xh-launch-'), path = await ensureLauncher(home, '/opt/bun', '/opt/x y/cli.js'), text = await readFile(path, 'utf8')
    expect(path).toBe(join(home, '.xerxes', 'bin', 'xerxes')); expect(text).toBe(launcherScript('/opt/bun', '/opt/x y/cli.js'))
    expect(text.startsWith('#!/bin/sh\n')).toBe(true); expect(text).toContain("exec '/opt/bun' '/opt/x y/cli.js' \"$@\""); expect((await stat(path)).mode & 0o777).toBe(0o755)
    const before = (await stat(path)).mtimeMs; await ensureLauncher(home, '/opt/bun', '/opt/x y/cli.js'); expect((await stat(path)).mtimeMs).toBe(before)
    await ensureLauncher(home, '/opt/bun2', '/opt/cli.js'); expect(await readFile(path, 'utf8')).toContain("exec '/opt/bun2' '/opt/cli.js'"); expect((await stat(path)).mode & 0o777).toBe(0o755)
  })
})
