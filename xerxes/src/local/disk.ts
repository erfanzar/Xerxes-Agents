// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { statfs } from 'node:fs/promises'
import { dirname } from 'node:path'

import { spawnCaptured } from './shared.js'

/** Free bytes for this user on the volume that holds a folder, which need not exist yet. */
export async function freeDiskBytes(directory: string): Promise<number | undefined> {
  let at = directory
  while (!existsSync(at)) { const up = dirname(at); if (up === at) return undefined; at = up }
  try { const info = await statfs(at); return info.bavail * info.bsize } catch { return undefined }
}

export async function unpackTarGz(archive: string, directory: string): Promise<void> {
  const { exitCode, stderr, timedOut } = await spawnCaptured(['/usr/bin/tar', '-xzf', archive, '-C', directory], 120_000, true)
  if (exitCode !== 0) throw new Error(timedOut ? 'Unpacking the local engine took too long.' : `Could not unpack the local engine: ${stderr.trim() || `tar exited with ${exitCode}`}`)
}
