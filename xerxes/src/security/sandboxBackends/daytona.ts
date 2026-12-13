// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, SandboxBackendProtocolError, normalizeSandboxCommandPolicy, prepareSandboxCommand, requiredHostMethod, requiredText, runWithCleanup, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostExecutionRequest, SandboxHostProbe } from './contracts.js'

export interface DaytonaWorkspaceCreateRequest { readonly image: string; readonly region: string }
export interface DaytonaWorkspace { readonly id: string; delete(): Promise<void>; execute(request: SandboxHostExecutionRequest): Promise<SandboxCommandResult> }
export interface DaytonaSandboxHost extends SandboxHostProbe { createWorkspace(request: DaytonaWorkspaceCreateRequest): Promise<DaytonaWorkspace> }
export interface DaytonaSandboxConfig extends SandboxCommandPolicyOptions { readonly region?: string; readonly workspaceImage?: string }
export interface DaytonaSandboxAdapterOptions { readonly config?: DaytonaSandboxConfig; readonly host?: DaytonaSandboxHost }
interface ResolvedDaytonaSandboxConfig { readonly commandPolicy: SandboxCommandPolicy; readonly region: string; readonly workspaceImage: string }

export class DaytonaSandboxAdapter extends HostSandboxAdapter<'daytona', DaytonaSandboxHost, ResolvedDaytonaSandboxConfig> {
  constructor(options: DaytonaSandboxAdapterOptions = {}) {
    const s = options.config ?? {}
    super('daytona', Object.freeze({ commandPolicy: normalizeSandboxCommandPolicy('daytona', s), region: requiredText('daytona', s.region ?? 'us-east-1', 'region'), workspaceImage: requiredText('daytona', s.workspaceImage ?? 'oven/bun:1.3', 'workspaceImage') }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'creating a Daytona workspace', 'createWorkspace')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy)
    const ws = await host.createWorkspace({ image: this.config.workspaceImage, region: this.config.region })
    if (!ws || typeof ws !== 'object' || typeof ws.id !== 'string' || !ws.id.trim() || typeof ws.execute !== 'function' || typeof ws.delete !== 'function') {
      throw new SandboxBackendProtocolError('daytona', 'host must return a workspace with id, execute(), and delete()')
    }
    const result = await runWithCleanup(this.name, () => ws.execute(prepared), () => ws.delete(), 'Daytona sandbox execution and workspace cleanup both failed', 'workspace execution completed without a result')
    return serializeSandboxCommandResult(this.name, prepared.command, result.resourceId === undefined ? { ...result, resourceId: ws.id } : result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ workspaceImage: this.config.workspaceImage, region: this.config.region, lifecycle: 'create_execute_delete' })
  }
}
