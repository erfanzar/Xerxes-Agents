// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { REPO_ROOT } from '../scripts/buildCommon.js'
import { buildVoiceAssets, VOICE_WORKERS } from '../scripts/buildVoice.js'

test('browser voice workers do not embed absolute build paths', async () => {
  const output = await mkdtemp(join(tmpdir(), 'xerxes-voice-build-'))
  try {
    await buildVoiceAssets(output)
    const root = JSON.stringify(await realpath(REPO_ROOT)).slice(1, -1)
    for (const [, name] of VOICE_WORKERS) {
      const text = await Bun.file(join(output, name)).text()
      expect(text.length, name).toBeGreaterThan(0)
      expect(text.includes(root), name).toBe(false)
      // Also catch Bun's directory injection when dependencies resolve outside the checkout.
      expect(/\b__dirname\s*=\s*["'](?:\/|[a-z]:[\\/]|\\\\)/iu.test(text), name).toBe(false)
    }
  } finally {
    await rm(output, { recursive: true, force: true })
  }
}, 30_000)
