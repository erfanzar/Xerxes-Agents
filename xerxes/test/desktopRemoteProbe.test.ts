// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import { remoteProbeCommand } from '../src/desktop/main/remote.js'
import { withTempDir } from './support/tempWorkspace.js'

const runProbe = async (home: string, program: string) => {
  const child = Bun.spawn(['/bin/sh', '-c', remoteProbeCommand(program)], { env: { HOME: home, PATH: '/usr/bin:/bin' }, stdout: 'pipe', stderr: 'pipe' })
  const [stdout, code] = await Promise.all([new Response(child.stdout).text(), child.exited])
  return { code, stdout }
}

test('a host without Bun answers XERXES_REMOTE_MISSING instead of failing with 127', () => withTempDir(async home => {
  const res = await runProbe(home, "console.log('XERXES_REMOTE_ALIVE')")
  expect(res.code).toBe(0); expect(res.stdout.trim().split('\n')).toEqual(['XERXES_REMOTE_MISSING'])
}, 'remote-probe-nobun-'))

test('a host with Bun in ~/.bun/bin runs the probe program, including quotes in it', () => withTempDir(async home => {
  await mkdir(join(home, '.bun', 'bin'), { recursive: true })
  await symlink(process.execPath, join(home, '.bun', 'bin', 'bun'))
  const res = await runProbe(home, "console.log('XERXES_REMOTE_ALIVE', \"it's\")")
  expect(res.code).toBe(0); expect(res.stdout.trim()).toBe("XERXES_REMOTE_ALIVE it's")
}, 'remote-probe-bun-'))
