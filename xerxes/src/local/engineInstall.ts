// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The llama.cpp build Xerxes installs for itself, so a Mac without one needs no
 * terminal. It is one of llama.cpp's own release archives, pinned by build and
 * SHA-256, kept in Xerxes's folder and never put on PATH. A `llama-server` the
 * user configured or installed, when new enough, is used instead.
 */

import { existsSync } from 'node:fs'
import { chmod, mkdir, readdir, rename, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { randomBytes } from 'node:crypto'

import { xerxesHome } from '../daemon/paths.js'
import { DownloadError, ensureModelFile, type DownloadProgress, type FetchPort } from './download.js'
import { whichEngine } from './enginePath.js'
import type { HardwareProfile } from './hardware.js'

interface EngineArchive { readonly sha256: string; readonly bytes: number }

export const MANAGED_LLAMA_CPP: { readonly build: number; readonly version: string; readonly archives: Readonly<Record<string, EngineArchive>> } = {
  build: 12_359,
  version: '1.0.0',
  archives: {
    'macos-arm64': { sha256: '82b00abc740160e1b9980e6cc79c117345fa34af058c80e6c0a69aa8ddccde75', bytes: 16_907_811 },
    'macos-x64': { sha256: '25320d529077ef5a3d16e7b5da26438f221d88c8c0930a32b0c79457f5eede56', bytes: 12_661_621 },
  },
}

type Machine = Pick<HardwareProfile, 'platform' | 'arch'>
const targetOf = (machine: Machine): string | undefined => {
  const name = `${machine.platform === 'darwin' ? 'macos' : machine.platform}-${machine.arch}`
  return Object.hasOwn(MANAGED_LLAMA_CPP.archives, name) ? name : undefined
}

export const canInstallLlamaCpp = (machine: Machine): boolean => targetOf(machine) !== undefined
export const engineDirectory = (home: string = xerxesHome()): string => join(home, 'local', 'engines', `llama.cpp-b${MANAGED_LLAMA_CPP.build}`)

/** The engine Xerxes installed, when it has. */
export function managedLlamaServer(home: string = xerxesHome()): string | undefined {
  const path = join(engineDirectory(home), 'llama-server')
  return existsSync(path) ? path : undefined
}

/** Xerxes's own copy first: it is only installed when the machine had none, or one too old for the model. */
export const findLlamaServer = (): string | undefined => managedLlamaServer() ?? whichEngine('llama-server')

export interface InstallEngineOptions {
  readonly machine: Machine; readonly fetch: FetchPort; readonly home?: string
  /** Unpacks a .tar.gz into a folder that exists. */
  readonly unpack: (archive: string, directory: string) => Promise<void>
  readonly onProgress?: (progress: DownloadProgress) => void; readonly signal?: AbortSignal
  readonly archive?: EngineArchive
}

async function folderWith(name: string, directory: string, depth = 2): Promise<string | undefined> {
  const entries = await readdir(directory, { withFileTypes: true })
  if (entries.some(entry => entry.name === name && !entry.isDirectory())) return directory
  if (depth === 0) return undefined
  for (const entry of entries) {
    if (!entry.isDirectory()) continue
    const found = await folderWith(name, join(directory, entry.name), depth - 1)
    if (found) return found
  }
  return undefined
}

export async function installLlamaCpp(options: InstallEngineOptions): Promise<string> {
  const target = targetOf(options.machine)
  if (target === undefined) throw new DownloadError('BAD_SOURCE', 'Xerxes has no ready-made local engine for this computer.')
  const home = options.home ?? xerxesHome(), installed = managedLlamaServer(home)
  if (installed) return installed
  const { build, archives } = MANAGED_LLAMA_CPP, archive = options.archive ?? archives[target]!
  const destination = engineDirectory(home), parent = join(destination, '..'), fileName = `llama-b${build}-bin-${target}.tar.gz`
  const file = await ensureModelFile({
    destDir: parent, fileName, fetch: options.fetch,
    source: { url: `https://github.com/ggml-org/llama.cpp/releases/download/b${build}/${fileName}`, ...archive },
    ...(options.onProgress ? { onProgress: options.onProgress } : {}), ...(options.signal ? { signal: options.signal } : {}),
  })
  const staging = join(parent, `.unpack-${process.pid}-${randomBytes(4).toString('hex')}`)
  try {
    await mkdir(staging, { recursive: true, mode: 0o700 })
    await options.unpack(file.path, staging)
    const found = await folderWith('llama-server', staging)
    if (!found) throw new DownloadError('FILE_NOT_FOUND', 'The local engine archive did not contain llama-server.')
    await chmod(join(found, 'llama-server'), 0o755)
    // Renamed into place whole, so a half-unpacked engine is never found.
    await rm(destination, { recursive: true, force: true })
    await rename(found, destination)
  } finally {
    await rm(staging, { recursive: true, force: true })
    await rm(file.path, { force: true }); await rm(`${file.path}.verified`, { force: true })
  }
  return join(destination, 'llama-server')
}
