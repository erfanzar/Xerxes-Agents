// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { computeDaemonBuildId } from './fingerprint.js'

const SOURCE_EXTENSIONS = ['.md', '.ts', '.tsx', '.yaml', '.yml'] as const

export async function sourceDaemonBuildId(sourceRoot: string): Promise<string | undefined> {
  if (!(await Bun.file(join(sourceRoot, 'daemon', 'server.ts')).exists())) return undefined
  const files = await sourceFiles(sourceRoot)
  if (!files.length) return undefined
  return computeDaemonBuildId({
    files, sourceRoot,
    sourceReader: {
      async readFile(root, rel) { const f = Bun.file(join(root, rel)); return (await f.exists()) ? new Uint8Array(await f.arrayBuffer()) : undefined },
    },
  })
}

export async function daemonBuildIdForEntry(sourceRoot: string, entryPath: string): Promise<string | undefined> {
  const sourceBuild = await sourceDaemonBuildId(sourceRoot)
  if (sourceBuild) return sourceBuild
  const stamped = Bun.file(join(dirname(entryPath), 'build-id'))
  if (await stamped.exists()) { const v = (await stamped.text()).trim(); if (v) return v }
  const entry = Bun.file(entryPath)
  if (!(await entry.exists())) return undefined
  const digest = new Bun.CryptoHasher('sha256')
  digest.update(new TextEncoder().encode('xerxes-bun-entry\0'))
  digest.update(new Uint8Array(await entry.arrayBuffer()))
  return digest.digest('hex').slice(0, 16)
}

async function sourceFiles(sourceRoot: string, relDir = ''): Promise<string[]> {
  const entries = (await readdir(join(sourceRoot, relDir), { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))
  const files: string[] = []
  for (const e of entries) {
    const rel = relDir ? `${relDir}/${e.name}` : e.name
    if (e.isDirectory()) files.push(...(await sourceFiles(sourceRoot, rel)))
    else if (e.isFile() && SOURCE_EXTENSIONS.some(ext => e.name.endsWith(ext))) files.push(rel)
  }
  return files
}
