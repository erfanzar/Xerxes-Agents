// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { delimiter, join } from 'node:path'

import { expect, test } from 'bun:test'

import { provideSkillCommand, skillCommandScript } from '../src/skills/skillCommand.js'
import { withTempDir } from './support/tempWorkspace.js'

const posix = process.platform === 'win32' ? test.skip : test

posix('the app gives skills a working xerxes command that runs skill commands only', () => withTempDir(async dir => {
  const entry = join(dir, "it's here", 'entry.ts'), env: Record<string, string | undefined> = { PATH: '/usr/bin:/bin' }
  await Bun.write(entry, 'console.log(JSON.stringify(process.argv.slice(2)))')
  const file = await provideSkillCommand({ home: join(dir, 'home'), env, platform: process.platform, bun: process.execPath, entry, which: () => null })
  expect(file).toBe(join(dir, 'home', 'bin', 'xerxes')); expect(env.PATH).toBe(['/usr/bin', '/bin', join(dir, 'home', 'bin')].join(delimiter))
  const run = (...args: string[]) => Bun.spawnSync(['/bin/sh', '-c', 'xerxes "$@"', 'sh', ...args], { env: env as Record<string, string> })
  expect(JSON.parse(run('skill', 'arxiv', 'two words').stdout.toString())).toEqual(['skill', 'arxiv', 'two words'])
  const other = run('daemon', 'stop')
  expect(other.exitCode).toBe(2); expect(other.stderr.toString()).toContain('Only "xerxes skill"')
  // A second start changes nothing, and does not add the folder twice.
  await provideSkillCommand({ home: join(dir, 'home'), env, platform: process.platform, bun: process.execPath, entry, which: () => null })
  expect(env.PATH!.split(delimiter)).toHaveLength(3)
}))

test('a wrong path is reported, not written down', () => withTempDir(async dir => {
  const env: Record<string, string | undefined> = { PATH: '/usr/bin' }
  await expect(provideSkillCommand({ home: dir, env, platform: 'darwin', bun: 'bun', entry: join(dir, 'gone.ts'), which: () => null })).rejects.toThrow('there is no Xerxes at')
  expect(env.PATH).toBe('/usr/bin'); expect(await Bun.file(join(dir, 'bin', 'xerxes')).exists()).toBe(false)
}))

test('an installed xerxes command is left in charge', () => withTempDir(async dir => {
  const env: Record<string, string | undefined> = { PATH: '/usr/bin' }
  expect(await provideSkillCommand({ home: dir, env, platform: 'darwin', bun: 'bun', entry: 'e.ts', which: () => '/opt/homebrew/bin/xerxes' })).toBeUndefined()
  expect(env.PATH).toBe('/usr/bin'); expect(await Bun.file(join(dir, 'bin', 'xerxes')).exists()).toBe(false)
}))

test('Windows gets a batch file', () => {
  const script = skillCommandScript('C:\\bun.exe', 'C:\\x\\cli.js', 'win32')
  expect(script).toStartWith('@echo off\r\n'); expect(script).toContain('"C:\\bun.exe" "C:\\x\\cli.js" %*')
})
