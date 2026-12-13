// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { runHubCli } from '../src/hub/cli.js'
import { hubPaths } from '../src/hub/paths.js'
import { toPoolWorkspace } from '../src/hub/service.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { withTempDir } from './support/tempWorkspace.js'

const inHome = (run: (paths: ReturnType<typeof hubPaths>) => Promise<void>) => withTempDir(dir => run(hubPaths({ XERXES_HOME: dir })), 'xh-ssh-endpoint-')
const ssh = (remoteSocketPath?: string) => ({
  label: 'box', projectDir: '/srv/project',
  endpoint: { kind: 'ssh', sshAlias: 'box', remoteProjectDir: '/srv/project', ...(remoteSocketPath === undefined ? {} : { remoteSocketPath }) },
  connection: { autoConnect: false }, consent: { bootstrap: false, update: false },
})

test('an SSH workspace keeps its remote socket path through the registry and into the pool', () => inHome(async paths => {
  const registry = new WorkspaceRegistry(paths.workspacesPath), sock = '/srv/xerxes/.xerxes/daemon/global-abc.sock'
  const saved = await registry.add(ssh(sock), 0)
  const entry = (await new WorkspaceRegistry(paths.workspacesPath).load()).workspaces.find(r => r.id === saved.workspaces.at(-1)!.id)!
  expect(entry.endpoint).toMatchObject({ kind: 'ssh', remoteSocketPath: sock })
  expect(toPoolWorkspace(entry).endpoint).toEqual({ kind: 'ssh', sshAlias: 'box', remoteSocketPath: sock })
}))

test('relative or colon-bearing remote socket paths are refused', () => inHome(async paths => {
  const registry = new WorkspaceRegistry(paths.workspacesPath)
  await expect(registry.add(ssh('relative.sock'), 0)).rejects.toMatchObject({ code: 'invalid_input' })
  await expect(registry.add(ssh('/tmp/a:b.sock'), 0)).rejects.toMatchObject({ code: 'invalid_input' })
}))

test('add-ssh --socket stores the path; without it the CLI warns that the workspace cannot connect', () => inHome(async paths => {
  const errors: string[] = [], quiet = { paths, stdout: () => {}, stderr: (l: string) => errors.push(l) }
  expect(await runHubCli(['workspaces', 'add-ssh', 'box', '/srv/a', '--socket', '/run/x/d.sock', '--label', 'A'], quiet)).toBe(0)
  expect(errors).toEqual([])
  expect(await runHubCli(['workspaces', 'add-ssh', 'box', '/srv/b'], quiet)).toBe(0)
  expect(errors).toEqual([expect.stringContaining('--socket')])
  const rows = (await new WorkspaceRegistry(paths.workspacesPath).load()).workspaces
  expect(rows.find(r => r.projectDir === '/srv/a')).toMatchObject({ label: 'A', endpoint: { remoteSocketPath: '/run/x/d.sock' } })
  expect(rows.find(r => r.projectDir === '/srv/b')?.endpoint).not.toHaveProperty('remoteSocketPath')
}))
