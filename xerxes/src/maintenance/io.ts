// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, stat, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'

import { atomicWriteText } from '../core/atomicFs.js'
import { errorMessage } from '../core/parse.js'

export { errorMessage }
export interface WriteOptions { atomic?: boolean; dryRun?: boolean }
export interface ParsedFileArguments { atomic: boolean; dryRun: boolean; paths: string[] }

const UTF8_DECODER = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })

export const resolvePaths = (paths: readonly string[]): string[] => paths.map(p => resolve(p))
export const readUtf8Text = async (path: string): Promise<string> => UTF8_DECODER.decode(await readFile(path))

export async function writeTextFile(path: string, content: string, options: WriteOptions = {}): Promise<void> {
  if (options.dryRun === true) return
  if (options.atomic === false) { await writeFile(path, content, 'utf8'); return }
  const mode = (await stat(path)).mode & 0o777
  await atomicWriteText(path, content, { mode })
}

export function parseFileArguments(args: readonly string[], usage: string): ParsedFileArguments | undefined {
  let atomic = true, dryRun = false, positional = false
  const paths: string[] = []
  for (const arg of args) {
    if (!positional && arg === '--') { positional = true; continue }
    if (!positional && (arg === '--help' || arg === '-h')) { console.log(usage); return undefined }
    if (!positional && arg === '--dry-run') { dryRun = true; continue }
    if (!positional && arg === '--no-atomic') { atomic = false; continue }
    if (!positional && arg.startsWith('-')) throw new Error(`Unknown option: ${arg}`)
    paths.push(arg)
  }
  return { atomic, dryRun, paths: resolvePaths(paths) }
}
