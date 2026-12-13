// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { isRecord } from '../core/parse.js'
import { scanContextContent } from '../security/promptScanner.js'
import { INSTRUCTION_FILE_CANDIDATES, MAX_BOOTSTRAP_INSTRUCTION_FILE_BYTES } from './bootstrap.js'

const DIGESTS_KEY = 'instruction_file_digests'
const MAX_UPDATE_CONTENT_BYTES = MAX_BOOTSTRAP_INSTRUCTION_FILE_BYTES
const MAX_UPDATE_LAYER_BYTES = 32 * 1024
const WALK_UP_DEPTH = 10

export interface InstructionFileSnapshot { readonly digest: string; readonly name: string; readonly path: string }
interface DiscoveredFile extends InstructionFileSnapshot { readonly text: string }

const sha256 = (text: string): string => new Bun.CryptoHasher('sha256').update(text).digest('hex')

export function readInstructionDigests(metadata: Readonly<Record<string, unknown>>): Record<string, string> {
  const raw = metadata[DIGESTS_KEY]
  if (!isRecord(raw)) return {}
  const out: Record<string, string> = {}
  for (const [path, digest] of Object.entries(raw)) if (typeof digest === 'string' && digest) out[path] = digest
  return out
}

async function discoverWithContent(cwd: string): Promise<DiscoveredFile[]> {
  const found = await Promise.all(INSTRUCTION_FILE_CANDIDATES.map(async name => {
    for (let current = cwd, depth = 0; depth < WALK_UP_DEPTH; depth += 1) {
      const candidate = join(current, name)
      const text = await readFile(candidate, 'utf8').catch(() => undefined)
      if (text !== undefined && text.trim()) return { digest: sha256(text), name, path: candidate, text }
      const parent = dirname(current)
      if (parent === current) break
      current = parent
    }
    return undefined
  }))
  return found.filter((f): f is NonNullable<typeof f> => f !== undefined)
}

export async function discoverInstructionFiles(cwd: string): Promise<InstructionFileSnapshot[]> {
  return (await discoverWithContent(cwd)).map(({ digest, name, path }) => ({ digest, name, path }))
}

export async function instructionFileUpdateLayer(cwd: string, metadata: Record<string, unknown>): Promise<string> {
  const current = await discoverWithContent(cwd)
  const baselineExists = isRecord(metadata[DIGESTS_KEY])
  const prior = readInstructionDigests(metadata)
  const next: Record<string, string> = {}
  for (const f of current) next[f.path] = f.digest
  metadata[DIGESTS_KEY] = next

  const added: DiscoveredFile[] = [], changed: DiscoveredFile[] = []
  for (const f of current) {
    const old = prior[f.path]
    if (old === undefined) added.push(f)
    else if (old !== f.digest) changed.push(f)
  }
  const removed = Object.keys(prior).filter(p => next[p] === undefined)
  if (!baselineExists || (!added.length && !changed.length && !removed.length)) return ''

  const sections: string[] = [
    '# Updated project instructions',
    'Instruction files changed on disk since this session loaded them. The stable project-context section above predates this change; the content below is current and takes precedence.',
  ]
  let budget = MAX_UPDATE_LAYER_BYTES
  const appendFile = (f: DiscoveredFile, verb: 'Added' | 'Updated') => {
    if (budget <= 0) return
    const scanned = scanContextContent(f.text.slice(0, MAX_UPDATE_CONTENT_BYTES), f.path)
    const entry = `\n## ${verb}: ${f.path}\n${scanned.slice(0, budget)}`
    sections.push(entry)
    budget -= Buffer.byteLength(entry, 'utf8')
  }
  for (const f of changed) appendFile(f, 'Updated')
  for (const f of added) appendFile(f, 'Added')
  for (const p of removed) sections.push(`\n## Removed: ${p}\nThe instructions from this file no longer apply.`)
  return sections.join('\n')
}
