// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { AGY_OUTER_HOST_ENV_KEYS, hasOuterAgyHostEnv } from '../../auth/agyRuntimeEnv.js'

/** Drop stale TMPDIR/TEMP/TMP variables inherited from ephemeral launcher shells. */
export function sanitizeTmpdirEnv(env: NodeJS.ProcessEnv = process.env): void {
  for (const key of ['TMPDIR', 'TEMP', 'TMP'] as const) if (env[key] && !existsSync(env[key]!)) delete env[key]
}

/** Strip outer Antigravity sandbox env vars so child `agy acp` stays isolated. */
export function sanitizeDesktopInheritedEnv(env: NodeJS.ProcessEnv = process.env): void {
  const outer = hasOuterAgyHostEnv(env)
  for (const key of AGY_OUTER_HOST_ENV_KEYS) delete env[key]
  if (outer) delete env.GEMINI_HOME
}

/** Create a temp dir resilient to a deleted TMPDIR (falls back to `/tmp` on POSIX). */
export async function mkdtempSafe(prefix: string): Promise<string> {
  const primary = process.env.TMPDIR?.trim() || tmpdir()
  try { return await mkdtemp(join(primary, prefix)) }
  catch (error) {
    if ((error as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT' || process.platform === 'win32' || primary === '/tmp') throw error
    sanitizeTmpdirEnv()
    return await mkdtemp(join('/tmp', prefix))
  }
}
