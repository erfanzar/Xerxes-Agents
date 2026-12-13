// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { mkdtemp, mkdir, chmod, rm, stat, utimes } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createHash } from 'node:crypto'
import { remoteBootstrapScript } from '../lib/remoteBootstrap.js'
import { remoteBunInstallScript } from '../lib/remoteBun.js'
import { storedZip } from './support/zipArchive.js'

const writeExec = async (dir: string, name: string, content: string) => {
  const file = join(dir, name)
  await Bun.write(file, `#!/bin/sh\nset -eu\n${content}`)
  await chmod(file, 0o755)
}

async function waitForFile(path: string, timeoutMs = 5_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!await Bun.file(path).exists()) {
    if (Date.now() >= deadline) throw new Error(`Fixture did not create ${path}`)
    await Bun.sleep(10)
  }
}

async function setupFixture() {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-setup-lock-'))
  const bin = join(root, 'bin'), home = join(root, 'home'), project = join(root, 'workspace')
  const runtime = join(home, '.xerxes/remote-runtime'), revision = 'c'.repeat(40)
  await Promise.all([mkdir(bin), mkdir(runtime, { recursive: true }), mkdir(project)])
  await Promise.all([
    writeExec(bin, 'git', `if [ "$1" = ls-remote ]; then printf '${revision}\\trefs/heads/main\\n'; fi\n`),
    writeExec(bin, 'bun', `
if [ "$1" = -e ]; then case "$2" in
  *renameSync*) exec "$REAL_BUN" "$@" ;;
  *XERXES_REMOTE_READY*)
    echo prepare >> "$HOME/prepare-calls"
    touch "$HOME/preparing"
    if [ "\${HOLD_PREPARE:-0}" = 1 ]; then while [ ! -f "$HOME/prepared" ]; do sleep 0.02; done; fi
    if [ "\${SPAWN_DAEMON:-0}" = 1 ]; then (sleep 1 </dev/null >/dev/null 2>&1 &); fi
    echo 'XERXES_REMOTE_READY {}' ;;
esac; exit 0; fi
if [ "$1" = install ]; then
  echo install >> "$HOME/calls"
  touch "$HOME/entered"
  if [ "\${HOLD:-0}" = 1 ]; then while [ ! -f "$HOME/release" ]; do sleep 0.02; done; fi
fi
if [ "$1" = run ]; then
  mkdir -p xerxes/dist/ui; touch xerxes/dist/cli.js xerxes/dist/ui/entry.js
  if [ "\${LEGACY_PUBLISH:-0}" = 1 ]; then
    mkdir -p "$HOME/.xerxes/remote-runtime/${revision}"
    touch "$HOME/.xerxes/remote-runtime/${revision}/.ready" "$HOME/.xerxes/remote-runtime/${revision}/legacy-winner"
  fi
fi
`),
  ])
  const children: ReturnType<typeof Bun.spawn>[] = []
  const start = (extra: Record<string, string> = {}, shortWait = false, mode: 'tui' | 'daemon' = 'tui') => {
    const script = remoteBootstrapScript(project, mode)
    const child = Bun.spawn(['sh', '-c', shortWait ? script.replaceAll(' 240 ', ' 1 ') : script], {
      env: { ...process.env, HOME: home, PATH: bin + ':/usr/bin:/bin', REAL_BUN: process.execPath, ...extra },
      stdout: 'pipe', stderr: 'pipe', detached: true,
    })
    children.push(child)
    const result = Promise.all([child.exited, new Response(child.stdout).text(), new Response(child.stderr).text()])
      .then(([code, output, error]) => ({ code, output, error }))
    return { child, result, stop: (signal: NodeJS.Signals = 'SIGTERM') => process.kill(-child.pid, signal) }
  }
  const entered = () => waitForFile(join(home, 'entered'))
  const finish = () => Bun.write(join(home, 'release'), '')
  const cleanup = async () => {
    for (const child of children) if (child.exitCode === null) {
      try { process.kill(-child.pid, 'SIGKILL') } catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ESRCH') throw error }
    }
    await Promise.all(children.map(child => child.exited))
    await rm(root, { recursive: true, force: true })
  }
  return { home, runtime, revision, start, entered, finish, cleanup }
}

describe('remoteBootstrapScript', () => {
  it.concurrent('installs missing remote Xerxes, skips unchanged builds, updates and preserves previous releases', async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-bootstrap-'))
    const bin = join(root, 'bin'), home = join(root, 'home'), project = join(root, "project's $(touch nope)")
    await Promise.all([mkdir(bin), mkdir(home), mkdir(project)])
    const revision = join(root, 'revision'), calls = join(root, 'calls')
    const first = 'a'.repeat(40), second = 'b'.repeat(40)
    await Promise.all([
      Bun.write(revision, first),
      writeExec(bin, 'git', 'if [ "$1" = ls-remote ]; then printf "%s\\trefs/heads/main\\n" "$(cat "$REVISION")"; fi\n'),
      writeExec(bin, 'bun', `echo "$*" >> "$CALLS"
if [ "$1" = -e ]; then case "$2" in *renameSync*) exec "$REAL_BUN" "$@" ;; esac; fi
if [ "$1" = install ]; then if [ "\${FAIL_BUILD:-0}" = 1 ]; then printf 'private-sentinel-credential' >&2; exit 1; fi; exit; fi
if [ "$1" = run ]; then mkdir -p xerxes/dist/ui; touch xerxes/dist/cli.js xerxes/dist/ui/entry.js; fi
if [ "$1" != install ] && [ "$1" != run ] && [ "\${2:-}" != --help ]; then printf '%s' "$PWD" > "$HOME/opened"; fi
`),
    ])
    const run = async (extra: Record<string, string> = {}) => {
      const child = Bun.spawn(['sh', '-c', remoteBootstrapScript(project)], {
        env: { ...process.env, HOME: home, PATH: bin + ':/usr/bin:/bin', REVISION: revision, CALLS: calls, REAL_BUN: process.execPath, ...extra },
        stdout: 'pipe', stderr: 'pipe',
      })
      const [code, output, error] = await Promise.all([child.exited, new Response(child.stdout).text(), new Response(child.stderr).text()])
      return { code, output, error }
    }
    try {
      expect((await run()).code).toBe(0)
      expect(await Bun.file(join(home, 'opened')).text()).toBe(project)
      expect(await Bun.file(join(home, '.xerxes/remote-runtime', first, '.ready')).exists()).toBe(true)
      expect((await run()).output).not.toContain('installing/updating')
      expect((await Bun.file(calls).text()).match(/install --frozen/g)).toHaveLength(1)
      await Bun.write(revision, second)
      const failed = await run({ FAIL_BUILD: '1' })
      expect(failed.code).not.toBe(0)
      expect(failed.error).toContain('Dependency installation or build failed')
      expect(failed.error + failed.output).not.toContain('private-sentinel-credential')
      const log = join(home, '.xerxes/remote-runtime/setup.log')
      expect(await Bun.file(log).text()).toBe('Dependency installation or build failed.\n')
      expect((await stat(log)).mode & 0o777).toBe(0o600)
      expect(await Bun.file(join(home, '.xerxes/remote-runtime', second, '.ready')).exists()).toBe(false)
      expect((await run()).code).toBe(0)
      expect(await Bun.file(join(home, '.xerxes/remote-runtime', first, '.ready')).exists()).toBe(true)
      expect(await Bun.file(join(home, '.xerxes/remote-runtime', second, '.ready')).exists()).toBe(true)

      const asset = Bun.spawnSync(['sh', '-c', remoteBunInstallScript() + '\nxerxes_bun_asset'], { env: { ...process.env, PATH: bin + ':/usr/bin:/bin' } }).stdout.toString()
      const releases = join(root, 'releases')
      await mkdir(releases, { recursive: true })
      const stub = await Bun.file(join(bin, 'bun')).text()
      await rm(join(bin, 'bun'))
      const zip = storedZip([{ path: asset + '/' }, { path: asset + '/bun', content: stub, mode: 0o755 }])
      await Bun.write(join(releases, asset + '.zip'), zip)
      const digest = createHash('sha256').update(zip).digest('hex')
      await Promise.all([
        Bun.write(join(releases, 'SHASUMS256.txt'), `${digest}  ${asset}.zip\n`),
        writeExec(bin, 'curl', 'while [ "$1" != -o ]; do url=$1; shift; done; cp "$RELEASES/$(basename "$url")" "$2"\n'),
      ])
      const installed = await run({ RELEASES: releases })
      expect(installed.code).toBe(0)
      expect(installed.output).toContain('installing/updating Bun')
      expect(await Bun.file(join(home, '.bun/bin/bun')).exists()).toBe(true)
    } finally { await rm(root, { recursive: true, force: true }) }
  })

  it.concurrent('prunes releases nothing uses, keeping the current, the previous and any a running process started from', async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-prune-'))
    const bin = join(root, 'bin'), home = join(root, 'home'), project = join(root, 'project')
    await Promise.all([mkdir(bin), mkdir(home), mkdir(project)])
    const revisionFile = join(root, 'revision')
    const runtime = join(home, '.xerxes/remote-runtime')
    await Promise.all([
      writeExec(bin, 'git', 'if [ "$1" = ls-remote ]; then printf "%s\\trefs/heads/main\\n" "$(cat "$REVISION")"; fi\n'),
      writeExec(bin, 'bun', `if [ "$1" = -e ]; then case "$2" in *renameSync*) exec "$REAL_BUN" "$@" ;; esac; fi\nif [ "$1" = run ]; then mkdir -p xerxes/dist/ui; touch xerxes/dist/cli.js xerxes/dist/ui/entry.js; fi\n`),
    ])
    const revisions = ['1', '2', '3', '4', '5'].map(digit => digit.repeat(40))
    const exists = (revision: string) => Bun.file(join(runtime, revision, '.ready')).exists()
    let holder: ReturnType<typeof Bun.spawn> | undefined
    const publish = async (index: number) => {
      await Bun.write(revisionFile, revisions[index]!)
      const child = Bun.spawn(['sh', '-c', remoteBootstrapScript(project)], {
        env: { ...process.env, HOME: home, PATH: bin + ':/usr/bin:/bin', REVISION: revisionFile, REAL_BUN: process.execPath },
        stdout: 'pipe', stderr: 'pipe',
      })
      expect(await child.exited, await new Response(child.stderr).text()).toBe(0)
      const at = new Date(Date.UTC(2026, 0, 1, 0, index))
      await utimes(join(runtime, revisions[index]!, '.ready'), at, at)
    }
    try {
      for (const index of [0, 1, 2]) await publish(index)
      expect(await exists(revisions[0]!)).toBe(false)
      expect(await exists(revisions[1]!)).toBe(true)
      expect(await exists(revisions[2]!)).toBe(true)
      holder = Bun.spawn([process.execPath, '-e', 'setInterval(() => {}, 1000)', join(runtime, revisions[2]!, 'xerxes/dist/cli.js'), 'daemon'], { stdout: 'ignore', stderr: 'ignore' })
      for (const index of [3, 4]) await publish(index)
      expect(await exists(revisions[1]!)).toBe(false)
      expect(await exists(revisions[2]!)).toBe(true)
      expect(await exists(revisions[3]!)).toBe(true)
      expect(await exists(revisions[4]!)).toBe(true)
    } finally {
      holder?.kill('SIGKILL')
      await holder?.exited
      await rm(root, { recursive: true, force: true })
    }
  })

  it.concurrent('passes a confirmed restart-now to the remote runtime preparation', () => {
    expect(remoteBootstrapScript('/work', 'daemon', { force: true })).toContain('{ force: true }')
    expect(remoteBootstrapScript('/work', 'daemon')).toContain('{ force: false }')
    expect(remoteBootstrapScript('/work', 'daemon', { version: '0.8.11' })).toContain('{ force: false, version: "0.8.11" }')
    const hostile = remoteBootstrapScript('/work', 'daemon', { version: "1.0.0'; touch /tmp/pwned" })
    expect(hostile).not.toContain('pwned')
    expect(hostile).toContain('{ force: false }')
  })

  it.concurrent("installs the client's own release tag, and main only when that tag does not exist", async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-pinned-'))
    const bin = join(root, 'bin'), home = join(root, 'home'), project = join(root, 'project')
    await Promise.all([mkdir(bin), mkdir(home), mkdir(project)])
    const tagged = 'd'.repeat(40), peeled = 'e'.repeat(40), main = 'f'.repeat(40)
    await Promise.all([
      writeExec(bin, 'git', `if [ "$1" = ls-remote ]; then\n  case "$3" in\n    refs/tags/v0.8.11) printf '${tagged}\\trefs/tags/v0.8.11\\n${peeled}\\trefs/tags/v0.8.11^{}\\n' ;;\n    refs/tags/*) ;;\n    refs/heads/main) printf '${main}\\trefs/heads/main\\n' ;;\n  esac\nfi\n`),
      writeExec(bin, 'bun', `if [ "$1" = -e ]; then case "$2" in *renameSync*) exec "$REAL_BUN" "$@" ;; esac; fi\nif [ "$1" = run ]; then mkdir -p xerxes/dist/ui; touch xerxes/dist/cli.js xerxes/dist/ui/entry.js; fi\n`),
    ])
    const run = async (version?: string) => {
      const child = Bun.spawn(['sh', '-c', remoteBootstrapScript(project, 'tui', version === undefined ? {} : { version })], {
        env: { ...process.env, HOME: home, PATH: bin + ':/usr/bin:/bin', REAL_BUN: process.execPath }, stdout: 'pipe', stderr: 'pipe',
      })
      expect(await child.exited, await new Response(child.stderr).text()).toBe(0)
    }
    const runtime = join(home, '.xerxes/remote-runtime')
    try {
      await run('0.8.11')
      expect(await Bun.file(join(runtime, peeled, '.ready')).exists()).toBe(true)
      expect(await Bun.file(join(runtime, main, '.ready')).exists()).toBe(false)
      await run('0.0.1')
      expect(await Bun.file(join(runtime, main, '.ready')).exists()).toBe(true)
    } finally { await rm(root, { recursive: true, force: true }) }
  })

  it.concurrent('automatically bypasses a stale legacy lock without deleting another client’s marker', async () => {
    const f = await setupFixture()
    try {
      await mkdir(join(f.runtime, 'setup.lock'))
      await Bun.write(join(f.runtime, 'setup.lock', 'untouched'), 'legacy owner data')
      expect((await f.start().result).code).toBe(0)
      expect(await Bun.file(join(f.runtime, f.revision, '.ready')).exists()).toBe(true)
      expect(await Bun.file(join(f.runtime, 'setup.lock', 'untouched')).text()).toBe('legacy owner data')
      expect((await stat(join(f.runtime, 'setup.guard'))).mode & 0o777).toBe(0o600)
    } finally { await f.cleanup() }
  })

  it.concurrent('waits for a concurrent setup and reuses its build instead of building twice', async () => {
    const f = await setupFixture()
    try {
      const first = f.start({ HOLD: '1' })
      await f.entered()
      const second = f.start()
      await Bun.sleep(60)
      expect(second.child.exitCode).toBeNull()
      expect(await Bun.file(join(f.home, 'calls')).text()).toBe('install\n')
      await f.finish()
      expect((await first.result).code).toBe(0)
      expect((await second.result).code).toBe(0)
      expect(await Bun.file(join(f.home, 'calls')).text()).toBe('install\n')
    } finally { await f.cleanup() }
  })

  it.concurrent('recovers automatically after abrupt setup termination with the guard file still present', async () => {
    const f = await setupFixture()
    try {
      const first = f.start({ HOLD: '1' })
      await f.entered()
      first.stop('SIGKILL')
      expect((await first.result).code).not.toBe(0)
      expect(await Bun.file(join(f.runtime, 'setup.guard')).exists()).toBe(true)
      expect((await f.start().result).code).toBe(0)
      expect(await Bun.file(join(f.runtime, f.revision, '.ready')).exists()).toBe(true)
    } finally { await f.cleanup() }
  })

  it.concurrent('cancelling a waiting connection leaves the active installer intact and reconnect succeeds', async () => {
    const f = await setupFixture()
    try {
      const first = f.start({ HOLD: '1' })
      await f.entered()
      const waiting = f.start()
      await Bun.sleep(60)
      waiting.stop()
      expect((await waiting.result).code).not.toBe(0)
      expect(first.child.exitCode).toBeNull()
      await f.finish()
      expect((await first.result).code).toBe(0)
      expect((await f.start().result).code).toBe(0)
      expect(await Bun.file(join(f.home, 'calls')).text()).toBe('install\n')
    } finally { await f.cleanup() }
  })

  it.concurrent('keeps a complete release published concurrently by a legacy client', async () => {
    const f = await setupFixture()
    try {
      const result = await f.start({ LEGACY_PUBLISH: '1' }).result
      expect(result.code, result.error).toBe(0)
      expect(await Bun.file(join(f.runtime, f.revision, 'legacy-winner')).exists()).toBe(true)
    } finally { await f.cleanup() }
  })

  it.concurrent('bounds a lock wait and offers reconnect without stealing the active setup', async () => {
    const f = await setupFixture()
    try {
      const first = f.start({ HOLD: '1' })
      await f.entered()
      const timedOut = await f.start({}, true).result
      expect(timedOut.code).not.toBe(0)
      expect(timedOut.error).toContain('Another setup is still working. Reconnect to wait for it')
      expect(first.child.exitCode).toBeNull()
      await f.finish()
      expect((await first.result).code).toBe(0)
      expect((await f.start().result).code).toBe(0)
    } finally { await f.cleanup() }
  })

  it.concurrent('prepares one connection at a time so a second one never meets the runtime mid-restart', async () => {
    const f = await setupFixture()
    try {
      expect((await f.start().result).code).toBe(0)
      const first = f.start({ HOLD_PREPARE: '1' }, false, 'daemon')
      await waitForFile(join(f.home, 'preparing'))
      const second = f.start({}, false, 'daemon')
      await Bun.sleep(60)
      expect(second.child.exitCode).toBeNull()
      expect(await Bun.file(join(f.home, 'prepare-calls')).text()).toBe('prepare\n')
      await Bun.write(join(f.home, 'prepared'), '')
      for (const result of await Promise.all([first.result, second.result])) {
        expect(result.code, result.error).toBe(0)
        expect(result.output).toContain('XERXES_REMOTE_READY')
      }
      expect(await Bun.file(join(f.home, 'prepare-calls')).text()).toBe('prepare\nprepare\n')
      expect((await f.start({ SPAWN_DAEMON: '1' }, false, 'daemon').result).code).toBe(0)
      const next = await f.start({}, true, 'daemon').result
      expect(next.code, next.error).toBe(0)
    } finally { await f.cleanup() }
  })

  it.concurrent('leaves a conflicting incomplete release intact and reports an actionable failure', async () => {
    const f = await setupFixture()
    try {
      await mkdir(join(f.runtime, f.revision))
      await Bun.write(join(f.runtime, f.revision, 'retained'), 'incomplete build')
      const result = await f.start().result
      expect(result.code).not.toBe(0)
      expect(result.error).toContain('Check for an incomplete release')
      expect(await Bun.file(join(f.runtime, f.revision, 'retained')).text()).toBe('incomplete build')
      expect(await Bun.file(join(f.runtime, f.revision, '.ready')).exists()).toBe(false)
    } finally { await f.cleanup() }
  })
})
