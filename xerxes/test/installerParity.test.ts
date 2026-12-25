// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, readFile, realpath, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

const PROJECT_ROOT = resolve(import.meta.dir, '../..')
const INSTALLER = join(PROJECT_ROOT, 'scripts', 'install.sh')

async function runCmd(cmd: readonly string[], opts: { cwd?: string; env?: Readonly<Record<string, string>> } = {}) {
  const child = Bun.spawn([...cmd], { cwd: opts.cwd ?? PROJECT_ROOT, env: opts.env ? { ...process.env, ...opts.env } : process.env, stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { exitCode, stderr, stdout }
}
const execute = (cmd: readonly string[], env: Readonly<Record<string, string>> = {}) => runCmd(cmd, { env })
const sourceInstaller = (script: string, env: Readonly<Record<string, string>> = {}) =>
  execute(['sh', '-c', `. "$INSTALLER_PATH"; ${script}`], { INSTALLER_PATH: INSTALLER, XERXES_INSTALLER_SOURCE_ONLY: '1', ...env })
const markerCount = (content: string) => content.split('# >>> xerxes PATH >>>').length - 1
const gitOut = async (args: readonly string[], cwd: string) => {
  const res = await runCmd(['git', ...args], { cwd })
  expect(res.exitCode, res.stderr).toBe(0)
  return res.stdout.trim()
}

test('native installer validates as shell and identifies a local Bun checkout', async () => {
  const syntax = await execute(['sh', '-n', 'scripts/install.sh'])
  expect(syntax.exitCode).toBe(0)
  expect(syntax.stderr).toBe('')
  const srcOnly = await sourceInstaller('local_checkout_root ./scripts/install.sh')
  expect(srcOnly.exitCode).toBe(0)
  expect(srcOnly.stdout.trim()).toBe(PROJECT_ROOT)
  expect(srcOnly.stderr).toBe('')
  const source = await Bun.file(INSTALLER).text()
  expect(source).not.toContain('python')
  expect(source).not.toContain('uv ')
  expect(source).toContain('bun install --frozen-lockfile')
  expect(source).toContain('bun run build')
  expect(source).toContain('xerxes/dist/cli.js')
})

test('native installer writes Bun and ACP launchers against an explicit local source', () => withTempDir(async root => {
  const binDir = join(root, 'bin')
  const installed = await execute(['sh', 'scripts/install.sh'], { HOME: root, SHELL: '/bin/sh', XERXES_BIN_DIRECTORY: binDir, XERXES_SOURCE_DIRECTORY: '.' })
  expect(installed.exitCode, installed.stderr).toBe(0)
  expect(installed.stdout).toContain('Xerxes is ready.')
  expect(installed.stdout).toContain('[1/6] checking prerequisites')
  expect(installed.stdout).toContain('[6/6] verifying the installation')
  expect(installed.stdout).not.toContain('\x1b[')

  const canonicalBin = await realpath(binDir)
  const discovered = await execute(['sh', '-c', '. "$HOME/.profile"; command -v xerxes'], { HOME: root, PATH: process.env.PATH ?? '/usr/bin:/bin', SHELL: '/bin/sh' })
  expect(discovered.exitCode, discovered.stderr).toBe(0)
  expect(discovered.stdout.trim()).toBe(join(canonicalBin, 'xerxes'))

  const launcher = await execute([join(binDir, 'xerxes'), '--version'])
  expect(launcher.exitCode, launcher.stderr).toBe(0)
  expect(launcher.stdout.trim()).toBe('0.10.8')

  expect(await Bun.file(join(binDir, 'xerxes-acp')).text()).toContain("/xerxes/dist/cli.js' acp \"$@\"")
  expect(await Bun.file(join(binDir, 'xerxes-acp')).exists()).toBeTrue()

  const regDir = join(root, 'registry')
  const registry = await execute([join(binDir, 'xerxes-acp'), '--write-registry'], { XDG_CONFIG_HOME: regDir })
  expect(registry.exitCode, registry.stderr).toBe(0)
  expect(registry.stdout).toContain('Wrote ACP registry manifest:')
  const manifest = JSON.parse(await Bun.file(join(regDir, 'agent-registry', 'xerxes', 'agent.json')).text()) as Record<string, unknown>
  expect(manifest.distribution).toEqual({ type: 'command', command: 'xerxes-acp', args: [] })
}), 30_000)

test('native installer persists an idempotent PATH entry for common user shells', () => withTempDir(async root => {
  const cfgPath = (env: Record<string, string>) => sourceInstaller('prepare_bin_directory; persist_bin_path', env)
  const zshHome = join(root, 'zsh-home')
  const zDot = join(zshHome, 'z-dot')
  const firstBin = join(zshHome, 'first bin')
  await mkdir(zshHome, { recursive: true })
  const firstZsh = await cfgPath({ HOME: zshHome, SHELL: '/bin/zsh', XERXES_BIN_DIRECTORY: firstBin, ZDOTDIR: zDot })
  expect(firstZsh.exitCode, firstZsh.stderr).toBe(0)
  const zshrc = join(zDot, '.zshrc')
  const firstText = await readFile(zshrc, 'utf8')
  expect(markerCount(firstText)).toBe(1)
  const canonFirst = await realpath(firstBin)
  const prio = await execute(['sh', '-c', '. "$ZSHRC"; printf "%s" "$PATH"'], { PATH: `/tmp/older-xerxes:${canonFirst}:/usr/bin:/bin`, ZSHRC: zshrc })
  expect(prio.exitCode, prio.stderr).toBe(0)
  expect(prio.stdout.startsWith(`${canonFirst}:`)).toBeTrue()

  const repeated = await cfgPath({ HOME: zshHome, SHELL: '/bin/zsh', XERXES_BIN_DIRECTORY: firstBin, ZDOTDIR: zDot })
  expect(repeated.exitCode, repeated.stderr).toBe(0)
  expect(await readFile(zshrc, 'utf8')).toBe(firstText)

  const secondBin = join(zshHome, 'replacement bin')
  const changed = await cfgPath({ HOME: zshHome, SHELL: '/bin/zsh', XERXES_BIN_DIRECTORY: secondBin, ZDOTDIR: zDot })
  expect(changed.exitCode, changed.stderr).toBe(0)
  const changedText = await readFile(zshrc, 'utf8')
  expect(markerCount(changedText)).toBe(1)
  expect(changedText).not.toContain(await realpath(firstBin))
  expect(changedText).toContain(await realpath(secondBin))

  const bashHome = join(root, 'bash-home')
  const bashProfile = join(bashHome, '.bash_profile')
  await mkdir(bashHome, { recursive: true })
  await writeFile(bashProfile, 'export KEEP_BASH_SETTING=1\n', 'utf8')
  const bash = await cfgPath({ HOME: bashHome, SHELL: '/bin/bash', XERXES_BIN_DIRECTORY: join(bashHome, 'bin') })
  expect(bash.exitCode, bash.stderr).toBe(0)
  expect(markerCount(await readFile(join(bashHome, '.bashrc'), 'utf8'))).toBe(1)
  const bashText = await readFile(bashProfile, 'utf8')
  expect(bashText).toContain('export KEEP_BASH_SETTING=1')
  expect(markerCount(bashText)).toBe(1)

  const fishHome = join(root, 'fish-home')
  const fishCfg = join(fishHome, 'config')
  await mkdir(fishHome, { recursive: true })
  const fish = await cfgPath({ HOME: fishHome, SHELL: '/usr/bin/fish', XDG_CONFIG_HOME: fishCfg, XERXES_BIN_DIRECTORY: join(fishHome, "bin ' slash\\") })
  expect(fish.exitCode, fish.stderr).toBe(0)
  const fishText = await readFile(join(fishCfg, 'fish', 'conf.d', 'xerxes.fish'), 'utf8')
  expect(markerCount(fishText)).toBe(1)
  expect(fishText).toContain('set -gx PATH')
  expect(fishText).not.toContain('export PATH')
  expect(fishText).toContain("\\'")
  expect(fishText).toContain('\\\\')
}))

test('native installer shell-quotes custom launcher and PATH directories', () => withTempDir(async home => {
  const binDir = join(home, "bin ' quote $(touch SHOULD_NOT_EXIST)")
  const fakeSrc = join(home, "source ' quote $(touch SHOULD_NOT_EXIST)")
  const configured = await sourceInstaller('prepare_bin_directory; write_launcher "$XERXES_SOURCE_DIRECTORY" xerxes; persist_bin_path', { HOME: home, SHELL: '/bin/sh', XERXES_BIN_DIRECTORY: binDir, XERXES_SOURCE_DIRECTORY: fakeSrc })
  expect(configured.exitCode, configured.stderr).toBe(0)
  const launcher = join(await realpath(binDir), 'xerxes')
  const syntax = await execute(['sh', '-n', launcher])
  expect(syntax.exitCode, syntax.stderr).toBe(0)
  await chmod(launcher, 0o755)
  expect((await execute(['sh', '-c', 'cd "$HOME"; "$LAUNCHER" --version'], { HOME: home, LAUNCHER: launcher, PATH: process.env.PATH ?? '/usr/bin:/bin' })).exitCode).not.toBe(0)
  const discovered = await execute(['sh', '-c', 'cd "$HOME"; . "$HOME/.profile"; command -v xerxes'], { HOME: home, PATH: '/usr/bin:/bin', SHELL: '/bin/sh' })
  expect(discovered.exitCode, discovered.stderr).toBe(0)
  expect(discovered.stdout.trim()).toBe(launcher)
  expect(await Bun.file(join(home, 'SHOULD_NOT_EXIST')).exists()).toBeFalse()
}))

test('native installer rejects launcher directories unsafe for PATH', () => withTempDir(async home => {
  for (const binDir of ['relative/bin', `${home}/colon:bin`, `${home}/line\nbreak`, `${home}/carriage\rreturn`]) {
    const res = await sourceInstaller('prepare_bin_directory', { HOME: home, SHELL: '/bin/sh', XERXES_BIN_DIRECTORY: binDir })
    expect(res.exitCode).not.toBe(0)
    expect(res.stderr).toContain('XERXES_BIN_DIRECTORY')
  }
}))

test('remote installer clones and safely fast-forwards its managed checkout', () => withTempDir(async root => {
  const seed = join(root, 'seed')
  const origin = join(root, 'origin.git')
  const other = join(root, 'other.git')
  const installDir = join(root, 'managed')
  await mkdir(join(seed, 'xerxes'), { recursive: true })
  await writeFile(join(seed, 'package.json'), '{}\n', 'utf8')
  await writeFile(join(seed, 'bun.lock'), 'fixture lock\n', 'utf8')
  await writeFile(join(seed, 'xerxes', 'revision.txt'), 'first\n', 'utf8')
  for (const args of [['init', '-b', 'main'], ['config', 'user.email', 'installer-test@xerxes.invalid'], ['config', 'user.name', 'Xerxes Installer Test'], ['add', '.'], ['commit', '-m', 'initial fixture']]) await gitOut(args, seed)
  await gitOut(['clone', '--bare', seed, origin], root)
  await gitOut(['clone', '--bare', seed, other], root)
  await gitOut(['remote', 'add', 'origin', `file://${origin}`], seed)

  const additions = { XERXES_INSTALL_DIRECTORY: installDir, XERXES_REPOSITORY_URL: `file://${origin}` }
  const cloned = await sourceInstaller('resolve_source', additions)
  const canonDir = await realpath(installDir)
  expect(cloned.exitCode, cloned.stderr).toBe(0)
  expect(cloned.stdout).toBe(`${canonDir}\n`)
  expect(cloned.stderr).toContain('cloning native Bun source')
  expect(await readFile(join(installDir, 'xerxes', 'revision.txt'), 'utf8')).toBe('first\n')

  await gitOut(['remote', 'add', 'other', `file://${other}`], installDir)
  await gitOut(['fetch', 'other'], installDir)
  await gitOut(['branch', '--set-upstream-to', 'other/main', 'main'], installDir)

  await writeFile(join(seed, 'xerxes', 'revision.txt'), 'second\n', 'utf8')
  await gitOut(['add', '.'], seed)
  await gitOut(['commit', '-m', 'advance fixture'], seed)
  await gitOut(['push', 'origin', 'main'], seed)

  const updated = await sourceInstaller('resolve_source', additions)
  expect(updated.exitCode, updated.stderr).toBe(0)
  expect(updated.stdout).toBe(`${canonDir}\n`)
  expect(updated.stderr).toContain('updating native Bun source')
  expect(await gitOut(['rev-parse', 'HEAD'], installDir)).toBe(await gitOut(['rev-parse', 'refs/remotes/origin/main'], installDir))
  expect(await gitOut(['rev-parse', 'HEAD'], installDir)).not.toBe(await gitOut(['rev-parse', 'refs/remotes/other/main'], installDir))
  expect(await readFile(join(installDir, 'xerxes', 'revision.txt'), 'utf8')).toBe('second\n')

  await writeFile(join(installDir, 'xerxes', 'revision.txt'), 'local edit\n', 'utf8')
  const dirty = await sourceInstaller('resolve_source', additions)
  expect(dirty.exitCode).not.toBe(0)
  expect(dirty.stdout).toBe('')
  expect(dirty.stderr).toContain('has local changes; refusing to update')
}), 30_000)

test('remote installer refuses an unrelated existing directory', () => withTempDir(async root => {
  const installDir = join(root, 'managed')
  await mkdir(installDir)
  const res = await sourceInstaller('resolve_source', { XERXES_INSTALL_DIRECTORY: installDir })
  expect(res.exitCode).not.toBe(0)
  expect(res.stdout).toBe('')
  expect(res.stderr).toContain('is not a managed Git checkout')
}))

test('native installer removes the retired Xerxes alias without changing other shell settings', () => withTempDir(async home => {
  const zshrc = join(home, '.zshrc')
  await writeFile(zshrc, `export KEEP_BEFORE=1\n# >>> xerxes installer >>>\nalias xerxes="${home}/.xerxes-venv/bin/xerxes"\n# <<< xerxes installer <<<\nexport KEEP_AFTER=1\n`, 'utf8')
  const migrated = await sourceInstaller('remove_legacy_xerxes_aliases', { HOME: home })
  expect(migrated.exitCode, migrated.stderr).toBe(0)
  expect(migrated.stdout).toContain('removed retired Xerxes alias')
  expect(await readFile(zshrc, 'utf8')).toBe('export KEEP_BEFORE=1\nexport KEEP_AFTER=1\n')
}))

test('native installer warns when an earlier build is still running', async () => {
  const cli = join(PROJECT_ROOT, 'xerxes', 'dist', 'cli.js')
  const ui = join(PROJECT_ROOT, 'xerxes', 'dist', 'ui', 'entry.js')
  const running = await sourceInstaller('warn_running_xerxes_processes "$SOURCE_ROOT"', {
    SOURCE_ROOT: PROJECT_ROOT,
    XERXES_INSTALLER_PROCESS_LIST: `101 bun ${cli} daemon --project-dir /tmp/project\n102 bun ${ui}\n103 bun /tmp/unrelated.js`,
  })
  expect(running.exitCode, running.stderr).toBe(0)
  expect(running.stdout).toBe('')
  expect(running.stderr).toContain('2 running Xerxes process(es) still have the previous build loaded')
  expect(running.stderr).toContain('leaves active sessions running')
  const idle = await sourceInstaller('warn_running_xerxes_processes "$SOURCE_ROOT"', { SOURCE_ROOT: PROJECT_ROOT, XERXES_INSTALLER_PROCESS_LIST: '103 bun /tmp/unrelated.js' })
  expect(idle.exitCode, idle.stderr).toBe(0)
  expect(idle.stderr).toBe('')
})

test('native installer keeps Antigravity CLI (agy) strictly opt-in with Terms link', () => withTempDir(async root => {
  const fakeBin = join(root, 'fake-bin')
  const marker = join(root, 'curl-was-called')
  await mkdir(fakeBin, { recursive: true })
  const fakeCurl = join(fakeBin, 'curl')
  await writeFile(fakeCurl, '#!/bin/sh\necho "called:$*" >> "$TEST_CURL_MARKER"\nout=""\nwhile [ "$#" -gt 0 ]; do\n  if [ "$1" = "-o" ]; then out="$2"; shift 2; continue; fi\n  shift\ndone\nif [ -n "$out" ]; then printf "#!/bin/sh\\nexit 0\\n" > "$out"; fi\nexit 0\n', 'utf8')
  await chmod(fakeCurl, 0o755)
  const env = { HOME: root, PATH: `${fakeBin}:/usr/bin:/bin`, TEST_CURL_MARKER: marker, XERXES_BIN_DIRECTORY: join(root, 'bin') }

  const def = await sourceInstaller('ensure_agy', env)
  expect(def.exitCode, def.stderr).toBe(0)
  expect(await Bun.file(marker).exists()).toBeFalse()
  expect(def.stdout).toContain('xerxes install --agy')
  expect(def.stdout).toContain('https://antigravity.google/terms/')

  const optIn = await sourceInstaller('parse_installer_args --with-agy; ensure_agy', env)
  expect(optIn.exitCode, optIn.stderr).toBe(0)
  expect(await Bun.file(marker).exists()).toBeTrue()
  expect(optIn.stdout).toContain('https://antigravity.google/terms/')
  expect(optIn.stdout).toContain('installed Antigravity CLI (agy)')
}))
