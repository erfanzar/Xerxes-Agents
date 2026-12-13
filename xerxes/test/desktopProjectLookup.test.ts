// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, realpath } from 'node:fs/promises'
import { join } from 'node:path'
import { withTempDir } from './support/tempWorkspace.js'

const GIT_LOOKUP_TIMEOUT_MS = 1_000

test.skipIf(process.platform === 'win32')('a hung Git lookup is killed and falls back to the selected directory', () => withTempDir(async raw => {
  const directory = await realpath(raw), git = join(directory, 'git'), mod = join(import.meta.dir, '../src/desktop/main/spawn.ts')
  await Bun.write(git, "#!/bin/sh\ntrap '' TERM\nwhile :; do :; done\n")
  await chmod(git, 0o700)
  const probe = `import {canonicalProjectDir} from ${JSON.stringify(mod)};const s=performance.now();const dir=canonicalProjectDir(${JSON.stringify(directory)});console.log(JSON.stringify({dir,ms:performance.now()-s}))`
  const runner = Bun.spawn([process.execPath, '-e', probe], { env: { ...process.env, PATH: directory }, stdout: 'pipe', stderr: 'pipe' })
  const guard = setTimeout(() => runner.kill(), 15_000)
  try {
    expect(await runner.exited).toBe(0)
    const { dir, ms } = JSON.parse((await new Response(runner.stdout).text()).trim()) as { dir: string; ms: number }
    expect(dir).toBe(directory)
    expect(ms).toBeGreaterThanOrEqual(GIT_LOOKUP_TIMEOUT_MS * 0.95)
    expect(Bun.spawnSync(['pgrep', '-f', git]).stdout.toString().trim()).toBe('')
  } finally {
    clearTimeout(guard)
    if (runner.exitCode === null) runner.kill()
    await runner.exited
    Bun.spawnSync(['pkill', '-9', '-f', git])
  }
}, 'xerxes-git-lookup-'), 30_000)
