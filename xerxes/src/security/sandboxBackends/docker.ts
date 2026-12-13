// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, normalizeSandboxCommandPolicy, positiveSafeInteger, prepareSandboxCommand, requiredHostMethod, requiredText, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommand, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostProbe } from './contracts.js'

export interface DockerSandboxMount { readonly containerPath: string; readonly hostPath: string; readonly readOnly: boolean }
export interface DockerSandboxConfig extends SandboxCommandPolicyOptions {
  readonly image?: string; readonly memoryLimitMb?: number; readonly mountPaths?: Readonly<Record<string, string>>; readonly mountReadonly?: boolean; readonly networkAccess?: boolean
}
export interface DockerSandboxHostRequest {
  readonly command: SandboxCommand; readonly image: string; readonly memoryLimitMb: number; readonly mounts: readonly DockerSandboxMount[]
  readonly networkAccess: boolean; readonly signal?: AbortSignal; readonly toolName: string
}
export interface DockerSandboxHost extends SandboxHostProbe { runContainer(request: DockerSandboxHostRequest): Promise<SandboxCommandResult> }
export interface DockerSandboxAdapterOptions { readonly config?: DockerSandboxConfig; readonly host?: DockerSandboxHost }
interface ResolvedDockerSandboxConfig { readonly commandPolicy: SandboxCommandPolicy; readonly image: string; readonly memoryLimitMb: number; readonly mounts: readonly DockerSandboxMount[]; readonly networkAccess: boolean }

export class DockerSandboxAdapter extends HostSandboxAdapter<'docker', DockerSandboxHost, ResolvedDockerSandboxConfig> {
  constructor(options: DockerSandboxAdapterOptions = {}) {
    const s = options.config ?? {}, readOnly = s.mountReadonly ?? true
    if (typeof readOnly !== 'boolean') throw new TypeError('docker mountReadonly must be a boolean')
    const mounts = Object.freeze(Object.entries(s.mountPaths ?? {}).sort(([a], [b]) => a.localeCompare(b)).map(([hostPath, containerPath]) =>
      Object.freeze({ hostPath: requiredText('docker', hostPath, 'mountPaths host path'), containerPath: requiredText('docker', containerPath, 'mountPaths container path'), readOnly }),
    ))
    super('docker', Object.freeze({
      commandPolicy: normalizeSandboxCommandPolicy('docker', s), image: requiredText('docker', s.image ?? 'oven/bun:1.3', 'image'),
      memoryLimitMb: positiveSafeInteger('docker', s.memoryLimitMb ?? 512, 'memoryLimitMb'), mounts, networkAccess: s.networkAccess ?? false,
    }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'executing a Docker sandbox command', 'runContainer')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy)
    const result = await host.runContainer({ command: prepared.command, image: this.config.image, memoryLimitMb: this.config.memoryLimitMb, mounts: this.config.mounts, networkAccess: this.config.networkAccess, toolName: prepared.toolName, ...(prepared.signal === undefined ? {} : { signal: prepared.signal }) })
    return serializeSandboxCommandResult(this.name, prepared.command, result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ image: this.config.image, memoryLimitMb: this.config.memoryLimitMb, networkAccess: this.config.networkAccess, mountCount: this.config.mounts.length })
  }
}
