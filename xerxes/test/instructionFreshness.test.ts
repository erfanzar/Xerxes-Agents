// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { describe, expect, test } from 'bun:test'

import { discoverInstructionFiles, instructionFileUpdateLayer, readInstructionDigests } from '../src/runtime/instructionFreshness.js'
import { withTempDir } from './support/tempWorkspace.js'

describe('discoverInstructionFiles', () => {
  test('finds nearest file per name walking up, including .local.md overlays', () =>
    withTempDir(async root => {
      const sub = join(root, 'pkg', 'deep')
      mkdirSync(sub, { recursive: true })
      writeFileSync(join(root, 'AGENTS.md'), 'root agents')
      writeFileSync(join(root, 'pkg', 'AGENTS.md'), 'pkg agents')
      writeFileSync(join(root, 'AGENTS.local.md'), 'personal overlay')
      const byName = new Map((await discoverInstructionFiles(sub)).map(f => [f.name, f]))
      expect(byName.get('AGENTS.md')?.path).toBe(join(root, 'pkg', 'AGENTS.md'))
      expect(byName.get('AGENTS.local.md')?.path).toBe(join(root, 'AGENTS.local.md'))
    }, 'xerxes-freshness-'))
})

describe('instructionFileUpdateLayer', () => {
  test('first contact records the baseline silently', () =>
    withTempDir(async root => {
      writeFileSync(join(root, 'AGENTS.md'), 'v1')
      const metadata: Record<string, unknown> = {}
      expect(await instructionFileUpdateLayer(root, metadata)).toBe('')
      expect(Object.keys(readInstructionDigests(metadata))).toEqual([join(root, 'AGENTS.md')])
    }, 'xerxes-freshness-'))

  test('an edited file announces itself with fresh scanned content', () =>
    withTempDir(async root => {
      const path = join(root, 'AGENTS.md'), metadata: Record<string, unknown> = {}
      writeFileSync(path, 'v1 instructions')
      await instructionFileUpdateLayer(root, metadata)
      writeFileSync(path, 'v2 instructions: always run bun run verify')
      const layer = await instructionFileUpdateLayer(root, metadata)
      expect(layer).toContain('Updated project instructions')
      expect(layer).toContain(`Updated: ${path}`)
      expect(layer).toContain('v2 instructions: always run bun run verify')
      expect(layer).not.toContain('v1 instructions')
      expect(await instructionFileUpdateLayer(root, metadata)).toBe('')
    }, 'xerxes-freshness-'))

  test('a deleted file announces removal; a new file announces addition', () =>
    withTempDir(async root => {
      const path = join(root, 'AGENTS.md'), metadata: Record<string, unknown> = {}
      writeFileSync(path, 'v1')
      await instructionFileUpdateLayer(root, metadata)
      rmSync(path)
      const removed = await instructionFileUpdateLayer(root, metadata)
      expect(removed).toContain(`Removed: ${path}`)
      expect(removed).toContain('no longer apply')
      writeFileSync(join(root, 'CLAUDE.md'), 'claude rules')
      const added = await instructionFileUpdateLayer(root, metadata)
      expect(added).toContain(`Added: ${join(root, 'CLAUDE.md')}`)
      expect(added).toContain('claude rules')
    }, 'xerxes-freshness-'))

  test('malformed stored digests read as an empty baseline', () =>
    withTempDir(async root => {
      writeFileSync(join(root, 'AGENTS.md'), 'v1')
      const metadata: Record<string, unknown> = { instruction_file_digests: 'garbage' }
      expect(await instructionFileUpdateLayer(root, metadata)).toBe('')
      expect(Object.keys(readInstructionDigests(metadata))).toHaveLength(1)
    }, 'xerxes-freshness-'))
})
