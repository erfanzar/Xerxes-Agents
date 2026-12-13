// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, SandboxBackendUnavailableError, normalizeSandboxCommandPolicy, prepareSandboxCommand, requiredHostMethod, requiredText, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommand, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostProbe } from './contracts.js'

export type SingularityRuntime = 'apptainer' | 'singularity'
export interface SingularitySandboxHostRequest { readonly command: SandboxCommand; readonly image: string; readonly runtime: SingularityRuntime; readonly signal?: AbortSignal; readonly toolName: string }
export interface SingularitySandboxHost extends SandboxHostProbe { executeContainer(request: SingularitySandboxHostRequest): Promise<SandboxCommandResult>; resolveRuntime(): Promise<SingularityRuntime | undefined> }
export interface SingularitySandboxConfig extends SandboxCommandPolicyOptions { readonly image?: string }
export interface SingularitySandboxAdapterOptions { readonly config?: SingularitySandboxConfig; readonly host?: SingularitySandboxHost }
interface ResolvedSingularitySandboxConfig { readonly commandPolicy: SandboxCommandPolicy; readonly image: string }

export class SingularitySandboxAdapter extends HostSandboxAdapter<'singularity', SingularitySandboxHost, ResolvedSingularitySandboxConfig> {
  constructor(options: SingularitySandboxAdapterOptions = {}) {
    const s = options.config ?? {}
    super('singularity', Object.freeze({ commandPolicy: normalizeSandboxCommandPolicy('singularity', s), image: requiredText('singularity', s.image ?? 'docker://oven/bun:1.3', 'image') }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'resolving an HPC container runtime', 'resolveRuntime')
    requiredHostMethod(this.name, host, 'executing an HPC container command', 'executeContainer')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy)
    const runtime = await host.resolveRuntime()
    if (runtime === undefined) throw new SandboxBackendUnavailableError(this.name, 'neither singularity nor apptainer is available from the host')
    const result = await host.executeContainer({ command: prepared.command, image: this.config.image, runtime, toolName: prepared.toolName, ...(prepared.signal === undefined ? {} : { signal: prepared.signal }) })
    return serializeSandboxCommandResult(this.name, prepared.command, result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ image: this.config.image, supportedRuntimes: ['singularity', 'apptainer'] })
  }
}
