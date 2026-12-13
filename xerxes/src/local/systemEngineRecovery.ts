// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseLocalConfig } from './catalog.js'
import { engineRecoveryFor, type RecoverableEngine, type RecoverEngine } from './engineRecovery.js'
import { createLmStudioEngine, systemLmStudioPorts } from './lmstudio.js'
import { createLocalServer, systemServerPorts } from './server.js'

export function systemEngineRecoveryFor(
  runtime: Record<string, unknown>,
  env: Readonly<Record<string, string | undefined>>,
): (route: { readonly baseUrl: string | undefined; readonly model: string }) => RecoverEngine | undefined {
  const cfg = () => parseLocalConfig(runtime, env)
  const engines: readonly RecoverableEngine[] = [
    { recover: t => { const { lmsPath } = cfg(); return createLmStudioEngine(systemLmStudioPorts(), lmsPath === undefined ? {} : { lmsPath }).recover(t) } },
    { recover: t => { const { llamaServerPath } = cfg(); return createLocalServer(systemServerPorts(), llamaServerPath === undefined ? {} : { binaryPath: llamaServerPath }).recover(t) } },
    { recover: t => { const { mlxServerPath } = cfg(); return createLocalServer(systemServerPorts(), { engine: 'mlx', ...(mlxServerPath === undefined ? {} : { binaryPath: mlxServerPath }) }).recover(t) } },
  ]
  return route => engineRecoveryFor(engines, route)
}
