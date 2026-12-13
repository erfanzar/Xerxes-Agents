// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { runHubCli } from '../src/hub/cli.js'
import { hubPaths } from '../src/hub/paths.js'
import { loadOrCreateHubSigner } from '../src/hub/signer.js'
import { WorkspaceRegistry } from '../src/hub/workspaceRegistry.js'
import { withTempDir } from './support/tempWorkspace.js'

test('workspaces enroll pins the Hub key on a local daemon through its local hub.enroll RPC', () => withTempDir(async dir => {
  const socketPath = join(dir, 'd.sock'), enrollmentPath = join(dir, 'hub-enrollments.json')
  const server = new DaemonServer({ socketPath, projectDirectory: dir, hubEnrollmentPath: enrollmentPath, runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') }) })
  await server.start()
  try {
    const paths = hubPaths({ XERXES_HOME: join(dir, 'home') }), registry = new WorkspaceRegistry(paths.workspacesPath)
    const saved = await registry.add({ label: 'local', projectDir: dir, endpoint: { kind: 'local', socketPath }, connection: { autoConnect: false }, consent: { bootstrap: false, update: false } }, (await registry.load()).revision)
    const id = saved.workspaces.at(-1)!.id, lines: string[] = [], errors: string[] = []
    const code = await runHubCli(['workspaces', 'enroll', id], { paths, stdout: l => lines.push(l), stderr: l => errors.push(l) })
    expect(errors).toEqual([]); expect(code).toBe(0)
    const signer = await loadOrCreateHubSigner({ paths })
    expect(lines.join('\n')).toContain(signer.fingerprint)
    const pinned = JSON.parse(await readFile(enrollmentPath, 'utf8')) as { hubs: { hub_id: string; fingerprint: string }[] }
    expect(pinned.hubs).toEqual([expect.objectContaining({ hub_id: signer.hubId, fingerprint: signer.fingerprint })])
    expect(await runHubCli(['workspaces', 'enroll', 'missing'], { paths, stdout: () => {}, stderr: () => {} })).toBe(1)
  } finally { await server.stop() }
}, 'xh-enroll-'))
