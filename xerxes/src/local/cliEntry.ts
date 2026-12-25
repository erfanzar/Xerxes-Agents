// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ProfileStore } from '../bridge/profiles.js'
import { loadSystemDaemonConfig } from '../daemon/config.js'
import { parseLocalConfig } from './catalog.js'
import { installLlamaCpp, canInstallLlamaCpp } from './engineInstall.js'
import { runLocalCommand, type LocalCommandPorts, type SaveLocalProfileInput } from './command.js'
import { freeDiskBytes, unpackTarGz } from './disk.js'
import { ggufAttention, readGgufMetadata } from './ggufMetadata.js'
import { probeHardware, systemHardwarePorts } from './hardware.js'
import { createLmStudioEngine, systemLmStudioPorts } from './lmstudio.js'
import { probeLoadedWindows, systemWindowFetch } from './loadedWindow.js'
import { freeMemoryBytes, runningModelServers } from './memoryFit.js'
import { readMlxAttention } from './mlxConfig.js'
import { createLocalServer, systemServerPorts } from './server.js'

export interface LocalCommandIo { stdout(text: string): void; stderr(text: string): void; readonly signal?: AbortSignal }

export function systemLocalCommandPorts(io: LocalCommandIo): LocalCommandPorts {
  const runtime = loadSystemDaemonConfig().runtime, local = parseLocalConfig(runtime, process.env)
  return {
    hardware: () => probeHardware(systemHardwarePorts()),
    fetch: (url, init) => fetch(url, init),
    server: createLocalServer(systemServerPorts(), local.llamaServerPath === undefined ? {} : { binaryPath: local.llamaServerPath }),
    mlx: createLocalServer(systemServerPorts(), { engine: 'mlx', ...(local.mlxServerPath === undefined ? {} : { binaryPath: local.mlxServerPath }) }),
    lmstudio: createLmStudioEngine(systemLmStudioPorts(), local.lmsPath === undefined ? {} : { lmsPath: local.lmsPath }),
    loadedWindow: baseUrl => probeLoadedWindows({ baseUrl }, systemWindowFetch),
    memoryFit: {
      freeBytes: hw => freeMemoryBytes(hw, systemHardwarePorts().run),
      attention: async path => ggufAttention(path, await readGgufMetadata(path)),
      weightsBytes: path => Bun.file(path).size,
      mlxAttention: readMlxAttention,
      runningServers: () => runningModelServers(systemHardwarePorts().run),
    },
    engineInstaller: {
      available: canInstallLlamaCpp,
      install: (machine, onProgress, signal) => installLlamaCpp({
        machine, onProgress, fetch: (url, init) => fetch(url, init), unpack: unpackTarGz, ...(signal === undefined ? {} : { signal }),
      }),
    },
    diskFreeBytes: freeDiskBytes,
    saveProfile: async input => saveLocalProfile(new ProfileStore(), input),
    stdout: io.stdout, stderr: io.stderr, config: runtime, env: process.env,
    ...(io.signal === undefined ? {} : { signal: io.signal }),
  }
}

export async function runLocalCli(argv: readonly string[]): Promise<number> {
  const controller = new AbortController(), onSignal = () => controller.abort()
  process.once('SIGINT', onSignal)
  try {
    return await runLocalCommand([...argv], systemLocalCommandPorts({
      stdout: t => { process.stdout.write(t) }, stderr: t => { process.stderr.write(t) }, signal: controller.signal,
    }))
  } finally { process.off('SIGINT', onSignal) }
}

export function saveLocalProfile(store: ProfileStore, input: SaveLocalProfileInput): void {
  store.save({ name: input.name, apiKey: '', baseUrl: input.baseUrl, model: input.model, provider: input.provider, dataTrust: input.dataTrust, promptProfile: input.promptProfile, setActive: false })
  store.replaceModelCapabilities(input.name, { [input.model]: { context_limit: input.contextLimit } })
}
