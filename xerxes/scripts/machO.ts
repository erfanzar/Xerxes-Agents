// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared check for the native executables the macOS app ships (Phonon, FFmpeg). */

import { lstat, open } from 'node:fs/promises'

const MACHO_CPU: Readonly<Record<string, number>> = { arm64: 0x0100000c, x64: 0x01000007 }

export interface MachOCheck {
  readonly arch: string
  readonly platform?: string
  readonly minBytes: number
}

/** A non-trivial, executable, regular-file Mach-O for `arch` (or a universal
 * binary). Returns problems, empty when valid. Off macOS only the file checks run. */
export async function machOExecutableProblems(path: string, label: string, check: MachOCheck): Promise<string[]> {
  let info
  try { info = await lstat(path) } catch { return [`${label} is missing at ${path}.`] }
  if (!info.isFile()) return [`${label} at ${path} is not a regular file.`]
  const problems: string[] = []
  if ((info.mode & 0o111) === 0) problems.push(`${label} at ${path} is not executable.`)
  if (info.size < check.minBytes) problems.push(`${label} at ${path} is only ${info.size} bytes; the build output looks truncated.`)
  if ((check.platform ?? process.platform) !== 'darwin') return problems
  const handle = await open(path, 'r')
  const header = Buffer.alloc(8)
  try { await handle.read(header, 0, 8, 0) } finally { await handle.close() }
  const magic = header.readUInt32LE(0), want = MACHO_CPU[check.arch]
  if (magic === 0xfeedfacf) {
    if (want !== undefined && header.readUInt32LE(4) !== want) problems.push(`${label} at ${path} was built for a different CPU than ${check.arch}.`)
  } else if (header.readUInt32BE(0) !== 0xcafebabe) problems.push(`${label} at ${path} is not a 64-bit macOS executable.`)
  return problems
}
