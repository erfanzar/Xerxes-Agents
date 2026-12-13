// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { SandboxExecutionRequest } from '../src/security/sandbox.js'
import {
  DaytonaSandboxAdapter,
  DockerSandboxAdapter,
  ModalSandboxAdapter,
  SandboxBackendAdapterConfigurationError,
  SandboxBackendNotRegisteredError,
  SandboxBackendRegistry,
  SandboxBackendUnavailableError,
  SingularitySandboxAdapter,
  SshSandboxAdapter,
  SubprocessSandboxAdapter,
  type DockerSandboxHostRequest,
  type SandboxCommandResult,
  type SshSandboxHostRequest,
  type SubprocessSandboxHostRequest,
} from '../src/security/sandboxBackends/index.js'

const req = (args: SandboxExecutionRequest['arguments']): SandboxExecutionRequest => ({ arguments: args, context: { metadata: {} }, toolName: 'exec_command' })
const okRes = (ov: Partial<SandboxCommandResult> = {}): SandboxCommandResult => ({ exitCode: 0, stderr: '', stdout: 'ok', timedOut: false, truncated: false, ...ov })

test('Docker adapter validates a direct argv request and delegates only to an injected host', async () => {
  const calls: DockerSandboxHostRequest[] = []
  const adapter = new DockerSandboxAdapter({
    config: { environment: { XERXES_VISIBLE: 'configured' }, image: 'registry.example/xerxes:bun', maxOutputChars: 321, maxTimeoutMs: 1_000, memoryLimitMb: 768, mountPaths: { '/host/workspace': '/workspace' }, networkAccess: false, timeoutMs: 500, workingDirectory: '/workspace' },
    host: { async runContainer(r) { calls.push(r); return okRes({ resourceId: 'container-7' }) } },
  })
  const output = JSON.parse(await adapter.execute(req({ cmd: 'bun', args: ['test'] })))
  expect(calls).toEqual([{
    command: { argv: ['bun', 'test'], cwd: '/workspace', environment: { XERXES_VISIBLE: 'configured' }, maxOutputChars: 321, timeoutMs: 500 },
    image: 'registry.example/xerxes:bun', memoryLimitMb: 768, mounts: [{ hostPath: '/host/workspace', containerPath: '/workspace', readOnly: true }], networkAccess: false, toolName: 'exec_command',
  }])
  expect(output).toEqual({ backend: 'docker', command: ['bun', 'test'], cwd: '/workspace', exitCode: 0, resourceId: 'container-7', stderr: '', stdout: 'ok', timedOut: false, truncated: false })
  expect(adapter.getCapabilities()).toMatchObject({ commandTransport: 'direct_argv_host_port', hostConfigured: true, networkIsolation: 'host_defined' })
})

test('missing adapter hosts fail closed rather than discovering a Docker SDK or shell', async () => {
  const adapter = new DockerSandboxAdapter()
  expect(await adapter.isAvailable()).toBeFalse()
  await expect(adapter.execute(req({ cmd: 'bun' }))).rejects.toBeInstanceOf(SandboxBackendAdapterConfigurationError)
})

test('Daytona and Modal adapters preserve remote resource lifecycle and cleanup failures', async () => {
  const dEvents: string[] = []
  const daytona = new DaytonaSandboxAdapter({
    config: { region: 'eu-west-1', workspaceImage: 'daytona/bun:1' },
    host: {
      async createWorkspace(r) {
        dEvents.push(`create:${r.image}:${r.region}`)
        return { id: 'workspace-9', async execute(c) { dEvents.push(`execute:${c.command.argv.join(' ')}`); return okRes() }, async delete() { dEvents.push('delete') } }
      },
    },
  })
  expect(JSON.parse(await daytona.execute(req({ cmd: 'bun', args: ['--version'] }))).resourceId).toBe('workspace-9')
  expect(dEvents).toEqual(['create:daytona/bun:1:eu-west-1', 'execute:bun --version', 'delete'])

  const mEvents: string[] = []
  const modal = new ModalSandboxAdapter({
    config: { cpu: 2, image: 'modal/bun:1', memoryLimitMb: 2_048 },
    host: {
      async createSandbox(r) {
        mEvents.push(`create:${r.image}:${r.cpu}:${r.memoryLimitMb}`)
        return { id: 'modal-6', async wait() { mEvents.push('wait'); return okRes() }, async close() { mEvents.push('close') } }
      },
    },
  })
  expect(JSON.parse(await modal.execute(req({ cmd: 'bun', args: ['run', 'check'] }))).resourceId).toBe('modal-6')
  expect(mEvents).toEqual(['create:modal/bun:1:2:2048', 'wait', 'close'])

  const cleanupFailure = new Error('remote close denied')
  const broken = new ModalSandboxAdapter({ host: { async createSandbox() { return { id: 'modal-broken', async wait() { return okRes() }, async close() { throw cleanupFailure } } } } })
  await expect(broken.execute(req({ cmd: 'bun' }))).rejects.toBe(cleanupFailure)
})

test('Singularity requires a host-reported runtime and SSH requires an explicit endpoint', async () => {
  const missing = new SingularitySandboxAdapter({ host: { async resolveRuntime() { return undefined }, async executeContainer() { throw new Error('must not execute when no runtime is available') } } })
  await expect(missing.execute(req({ cmd: 'bun' }))).rejects.toBeInstanceOf(SandboxBackendUnavailableError)

  const sshCalls: SshSandboxHostRequest[] = []
  const ssh = new SshSandboxAdapter({
    config: { host: 'build.example.test', identityFile: 'credential-ref:ssh-build', port: 2222, user: 'runner' },
    host: { async executeRemote(r) { sshCalls.push(r); return okRes() } },
  })
  await ssh.execute(req({ cmd: 'bun', args: ['run', 'test'], workdir: 'project' }))
  expect(sshCalls).toEqual([{
    command: { argv: ['bun', 'run', 'test'], cwd: 'project', environment: {}, maxOutputChars: 20_000, timeoutMs: 60_000 },
    connection: { host: 'build.example.test', identityFile: 'credential-ref:ssh-build', port: 2222, user: 'runner' }, toolName: 'exec_command',
  }])
  expect(JSON.stringify(await ssh.execute(req({ cmd: 'bun' })))).not.toContain('credential-ref:ssh-build')
})

test('subprocess adapter has an allow-list and never substitutes the existing Bun subprocess implementation', async () => {
  const calls: SubprocessSandboxHostRequest[] = []
  const adapter = new SubprocessSandboxAdapter({
    config: { allowedCommands: ['bun'], memoryLimitMb: 256, networkAccessRequested: false },
    host: { async executeSubprocess(r) { calls.push(r); return okRes({ stdout: 'host confirmed' }) } },
  })
  expect(JSON.parse(await adapter.execute(req({ cmd: 'bun', args: ['--version'] }))).stdout).toBe('host confirmed')
  expect(calls).toEqual([{ command: { argv: ['bun', '--version'], environment: {}, maxOutputChars: 20_000, timeoutMs: 60_000 }, memoryLimitMb: 256, networkAccessRequested: false, toolName: 'exec_command' }])
  await expect(adapter.execute(req({ cmd: 'sh' }))).rejects.toThrow('not in the subprocess allow-list')
})

test('the caller-owned registry exposes only registered adapters and keeps names stable', () => {
  const docker = new DockerSandboxAdapter(); const reg = new SandboxBackendRegistry([docker])
  expect(reg.list()).toEqual(['docker']); expect(reg.get('docker')).toBe(docker)
  expect(() => reg.get('modal')).toThrow(SandboxBackendNotRegisteredError)
})
