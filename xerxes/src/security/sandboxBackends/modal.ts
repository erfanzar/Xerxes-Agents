// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HostSandboxAdapter, SandboxBackendProtocolError, normalizeSandboxCommandPolicy, positiveSafeInteger, prepareSandboxCommand, requiredHostMethod, requiredText, runWithCleanup, serializeSandboxCommandResult } from './contracts.js'
import type { SandboxBackendAdapter, SandboxCommand, SandboxCommandPolicy, SandboxCommandPolicyOptions, SandboxCommandResult, SandboxHostProbe } from './contracts.js'

export interface ModalSandboxCreateRequest { readonly command: SandboxCommand; readonly cpu: number; readonly image: string; readonly memoryLimitMb: number; readonly signal?: AbortSignal; readonly toolName: string }
export interface ModalSandbox { readonly id: string; close(): Promise<void>; wait(signal?: AbortSignal): Promise<SandboxCommandResult> }
export interface ModalSandboxHost extends SandboxHostProbe { createSandbox(request: ModalSandboxCreateRequest): Promise<ModalSandbox> }
export interface ModalSandboxConfig extends SandboxCommandPolicyOptions { readonly cpu?: number; readonly image?: string; readonly memoryLimitMb?: number }
export interface ModalSandboxAdapterOptions { readonly config?: ModalSandboxConfig; readonly host?: ModalSandboxHost }
interface ResolvedModalSandboxConfig { readonly commandPolicy: SandboxCommandPolicy; readonly cpu: number; readonly image: string; readonly memoryLimitMb: number }

export class ModalSandboxAdapter extends HostSandboxAdapter<'modal', ModalSandboxHost, ResolvedModalSandboxConfig> {
  constructor(options: ModalSandboxAdapterOptions = {}) {
    const s = options.config ?? {}, cpu = s.cpu ?? 1
    if (typeof cpu !== 'number' || !Number.isFinite(cpu) || cpu <= 0) throw new TypeError('modal cpu must be a positive finite number')
    super('modal', Object.freeze({ commandPolicy: normalizeSandboxCommandPolicy('modal', s), cpu, image: requiredText('modal', s.image ?? 'oven/bun:1.3', 'image'), memoryLimitMb: positiveSafeInteger('modal', s.memoryLimitMb ?? 1_024, 'memoryLimitMb') }), options.host)
  }

  async execute(request: Parameters<SandboxBackendAdapter['execute']>[0]): Promise<string> {
    const host = requiredHostMethod(this.name, this.host, 'creating a Modal sandbox', 'createSandbox')
    const prepared = prepareSandboxCommand(this.name, request, this.config.commandPolicy)
    const sandbox = await host.createSandbox({ command: prepared.command, cpu: this.config.cpu, image: this.config.image, memoryLimitMb: this.config.memoryLimitMb, toolName: prepared.toolName, ...(prepared.signal === undefined ? {} : { signal: prepared.signal }) })
    if (!sandbox || typeof sandbox !== 'object' || typeof sandbox.id !== 'string' || !sandbox.id.trim() || typeof sandbox.wait !== 'function' || typeof sandbox.close !== 'function') {
      throw new SandboxBackendProtocolError('modal', 'host must return a sandbox with id, wait(), and close()')
    }
    const result = await runWithCleanup(this.name, () => sandbox.wait(prepared.signal), () => sandbox.close(), 'Modal sandbox execution and cleanup both failed', 'sandbox wait completed without a result')
    return serializeSandboxCommandResult(this.name, prepared.command, result.resourceId === undefined ? { ...result, resourceId: sandbox.id } : result)
  }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return this.baseCapabilities({ image: this.config.image, cpu: this.config.cpu, memoryLimitMb: this.config.memoryLimitMb, lifecycle: 'create_wait_close' })
  }
}
