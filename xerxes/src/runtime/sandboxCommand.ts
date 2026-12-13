// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { defaultLocalSandboxHost } from '../security/defaultLocalSandboxHost.js'
import { LocalSandboxBackend, type LocalSandboxPolicy } from '../security/localSandbox.js'
import { formatKvLines, okResult, type CommandResult } from './commandOptions.js'

export type SandboxCommandAction = 'status'
export interface SandboxCommandOptions { readonly action: SandboxCommandAction }
export type SandboxCommandResult = CommandResult

export async function runSandboxCommand(options: SandboxCommandOptions): Promise<SandboxCommandResult> {
  switch (options.action) {
    case 'status': {
      const policy: LocalSandboxPolicy = { environment: {}, memoryLimitMb: 128, mountPaths: {}, mountReadonly: true, networkAccess: false, timeoutMs: 5_000 }
      const caps = new LocalSandboxBackend(defaultLocalSandboxHost, policy).getCapabilities()
      return okResult(formatKvLines([
        ['platform', caps.platform], ['available', caps.available], ['runner', caps.runner ?? 'none'],
        ['enforcement', caps.enforcement], ['filesystemIsolation', caps.filesystemIsolation],
        ['networkIsolation', caps.networkIsolation], ['processIsolation', caps.processIsolation],
        ['failClosed', caps.failClosed], ['limitations', (caps.limitations as readonly string[]).join(', ') || 'none'],
      ]))
    }
  }
}
