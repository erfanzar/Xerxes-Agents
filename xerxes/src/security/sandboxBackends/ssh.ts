// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, SandboxBackendAdapterConfigurationError, normalizeSandboxCommandPolicy, positiveSafeInteger, prepareSandboxCommand, requiredHostMethod, requiredText, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommand, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostProbe } from './contracts.js'

export interface SshConnectionConfig { readonly host: string; readonly identityFile?: string; readonly port?: number; readonly user?: string }
export interface SshSandboxHostRequest { readonly command: SandboxCommand; readonly connection: SshConnectionConfig; readonly signal?: AbortSignal; readonly toolName: string }
export interface SshSandboxHost extends SandboxHostProbe { executeRemote(request: SshSandboxHostRequest): Promise<SandboxCommandResult> }
export interface SshSandboxConfig extends SandboxCommandPolicyOptions, SshConnectionConfig {}
export interface SshSandboxAdapterOptions { readonly config: SshSandboxConfig; readonly host?: SshSandboxHost }
interface ResolvedSshSandboxConfig { readonly commandPolicy: SandboxCommandPolicy; readonly connection: SshConnectionConfig }

export class SshSandboxAdapter extends HostSandboxAdapter<'ssh', SshSandboxHost, ResolvedSshSandboxConfig> {
  constructor(options: SshSandboxAdapterOptions) {
    const cfg = options.config
    if (cfg === null || typeof cfg !== 'object') throw new SandboxBackendAdapterConfigurationError('ssh', 'config with an explicit host is required')
    const port = cfg.port === undefined ? undefined : positiveSafeInteger('ssh', cfg.port, 'port')
    if (port !== undefined && port > 65_535) throw new SandboxBackendAdapterConfigurationError('ssh', 'port must not exceed 65535', { port })
    const user = cfg.user === undefined ? undefined : requiredText('ssh', cfg.user, 'user')
    const identityFile = cfg.identityFile === undefined ? undefined : requiredText('ssh', cfg.identityFile, 'identityFile')
    super('ssh', Object.freeze({
      commandPolicy: normalizeSandboxCommandPolicy('ssh', cfg),
      connection: Object.freeze({ host: requiredText('ssh', cfg.host, 'host'), ...(user === undefined ? {} : { user }), ...(port === undefined ? {} : { port }), ...(identityFile === undefined ? {} : { identityFile }) }),
    }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'executing an SSH sandbox command', 'executeRemote')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy)
    const result = await host.executeRemote({ command: prepared.command, connection: this.config.connection, toolName: prepared.toolName, ...(prepared.signal === undefined ? {} : { signal: prepared.signal }) })
    return serializeSandboxCommandResult(this.name, prepared.command, result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ endpointConfigured: true, port: this.config.connection.port, userConfigured: this.config.connection.user !== undefined, identityConfigured: this.config.connection.identityFile !== undefined }, 'remote_host_defined')
  }
}
