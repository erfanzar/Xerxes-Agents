// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, SandboxBackendAdapterConfigurationError, SandboxBackendAdapterRequestError, UNSAFE_EXECUTABLE, normalizeSandboxCommandPolicy, positiveSafeInteger, prepareSandboxCommand, requiredHostMethod, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommand, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostProbe } from './contracts.js'

export interface SubprocessSandboxHostRequest { readonly command: SandboxCommand; readonly memoryLimitMb: number; readonly networkAccessRequested: boolean; readonly signal?: AbortSignal; readonly toolName: string }
export interface SubprocessSandboxHost extends SandboxHostProbe { executeSubprocess(request: SubprocessSandboxHostRequest): Promise<SandboxCommandResult> }
export interface SubprocessSandboxConfig extends SandboxCommandPolicyOptions { readonly allowedCommands: Iterable<string>; readonly memoryLimitMb?: number; readonly networkAccessRequested?: boolean }
export interface SubprocessSandboxAdapterOptions { readonly config: SubprocessSandboxConfig; readonly host?: SubprocessSandboxHost }
interface ResolvedSubprocessSandboxConfig { readonly allowedCommands: ReadonlySet<string>; readonly commandPolicy: SandboxCommandPolicy; readonly memoryLimitMb: number; readonly networkAccessRequested: boolean }

export class SubprocessSandboxAdapter extends HostSandboxAdapter<'subprocess', SubprocessSandboxHost, ResolvedSubprocessSandboxConfig> {
  constructor(options: SubprocessSandboxAdapterOptions) {
    const cfg = options.config
    if (cfg === null || typeof cfg !== 'object') throw new SandboxBackendAdapterConfigurationError('subprocess', 'config with allowedCommands is required')
    const allowedCommands = new Set<string>()
    for (const v of cfg.allowedCommands) {
      if (typeof v !== 'string' || !v || v.trim() !== v || UNSAFE_EXECUTABLE.test(v)) throw new SandboxBackendAdapterConfigurationError('subprocess', 'allowedCommands must contain direct executable names or paths without shell syntax')
      allowedCommands.add(v)
    }
    if (!allowedCommands.size) throw new SandboxBackendAdapterConfigurationError('subprocess', 'allowedCommands must not be empty')
    super('subprocess', Object.freeze({ allowedCommands, commandPolicy: normalizeSandboxCommandPolicy('subprocess', cfg), memoryLimitMb: positiveSafeInteger('subprocess', cfg.memoryLimitMb ?? 512, 'memoryLimitMb'), networkAccessRequested: cfg.networkAccessRequested ?? false }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'executing a subprocess sandbox command', 'executeSubprocess')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy), executable = prepared.command.argv[0]
    if (executable === undefined || !this.config.allowedCommands.has(executable)) throw new SandboxBackendAdapterRequestError(this.name, prepared.toolName, `command ${JSON.stringify(executable)} is not in the subprocess allow-list`, executable)
    const result = await host.executeSubprocess({ command: prepared.command, memoryLimitMb: this.config.memoryLimitMb, networkAccessRequested: this.config.networkAccessRequested, toolName: prepared.toolName, ...(prepared.signal === undefined ? {} : { signal: prepared.signal }) })
    return serializeSandboxCommandResult(this.name, prepared.command, result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ allowedCommands: [...this.config.allowedCommands].sort(), memoryLimitMb: this.config.memoryLimitMb, networkAccessRequested: this.config.networkAccessRequested, isolationLevel: 'host_defined' })
  }
}
