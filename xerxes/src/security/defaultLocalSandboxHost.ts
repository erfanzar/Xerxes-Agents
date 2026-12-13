// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LocalSandboxHost, LocalSandboxProbeResult, LocalSandboxRunner } from './localSandbox.js'
import type { SandboxExecutionRequest } from './sandbox.js'

const fullProbe = (found: boolean, missing: string): LocalSandboxProbeResult => ({
  available: found, enforcement: found ? 'full' : 'none', filesystemIsolation: found,
  networkIsolation: found, processIsolation: found, limitations: found ? [] : [missing],
})

export const defaultLocalSandboxHost: LocalSandboxHost = {
  platform: process.platform,

  async probe(runner: LocalSandboxRunner): Promise<LocalSandboxProbeResult> {
    if (runner === 'bubblewrap') return fullProbe(Bun.which('bwrap') !== null, 'bubblewrap (bwrap) is not installed')
    if (runner === 'seatbelt') return fullProbe(Bun.which('sandbox-exec') !== null, 'sandbox-exec is not available on this macOS host')
    if (runner === 'landlock') return fullProbe(false, 'Landlock probing requires a compiled helper or kernel feature test')
    const found = process.platform === 'win32' && Bun.which('powershell.exe') !== null
    return {
      available: found, enforcement: found ? 'partial' : 'none', filesystemIsolation: found,
      networkIsolation: false, processIsolation: found,
      limitations: [found ? 'network isolation requires Windows Firewall or AppContainer rules' : 'windows-acl requires Windows PowerShell'],
    }
  },

  async execute(runner: LocalSandboxRunner, _request: SandboxExecutionRequest, _policy: unknown): Promise<string> {
    throw new Error(`Default host does not execute commands; use an injected host for ${runner}`)
  },
}
