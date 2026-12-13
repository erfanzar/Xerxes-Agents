// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Test the exact macOS bundle before installing it. A successful build or
 * --version invocation never reaches the daemon's runtime factory. */
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { DAEMON_PROTOCOL_VERSION } from '../src/daemon/fingerprint.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'

export async function smokeDesktopDaemon(bundle: string): Promise<void> {
  const resources = resolve(bundle, 'Contents', 'Resources')
  const cli = join(resources, 'runtime', 'cli.js')
  const build = (await readFile(join(resources, 'runtime', 'build-id'), 'utf8')).trim()
  if (!/^[0-9a-f]{16}$/.test(build)) throw new Error('Missing desktop runtime fingerprint')

  // Keep the socket short on macOS and never attach to an existing daemon.
  const root = await mkdtemp('/tmp/xerxes-desktop-check-')
  const projectDir = join(root, 'project')
  const socketPath = join(root, 'test.sock')
  try {
    await mkdir(projectDir)
    const rpc = new DaemonRpc({ projectDir, socketPath, deadlineMs: 15_000 })
    const child = Bun.spawn([
      join(resources, 'bun'), cli, 'daemon', '--project-dir', projectDir,
      '--socket', socketPath, '--pid-file', join(root, 'test.pid'),
    ], {
      cwd: projectDir,
      env: {
        HOME: root, XERXES_HOME: join(root, '.xerxes'), TMPDIR: root, PATH: '/usr/bin:/bin:/usr/sbin:/sbin',
        XERXES_AUTO_INSTALL_COMPANIONS: '0', XERXES_CLAUDE_CODE_AUTOUPDATE: '0', XERXES_MODELS_DEV: '0',
      },
      stdin: 'ignore', stdout: 'ignore', stderr: 'pipe',
    })
    const diagnostics = new Response(child.stderr).text()
    try {
      const deadline = Date.now() + 15_000
      while (!existsSync(socketPath)) {
        if (child.exitCode !== null || child.signalCode !== null) {
          throw new Error('Packaged daemon exited before listening.\n' + (await diagnostics).slice(-1200))
        }
        if (Date.now() > deadline) throw new Error('Packaged daemon did not start within 15 seconds')
        await Bun.sleep(25)
      }
      const status = await rpc.call('runtime.status')
      if (status.ok !== true || status.pid !== child.pid || status.daemon_build_id !== build ||
          status.daemon_protocol !== DAEMON_PROTOCOL_VERSION) throw new Error('Unexpected packaged daemon identity')
      const init = await rpc.call('initialize', { session_key: 'desktop-smoke', history_limit: 0 })
      if (init.ok !== true || !init.session || init.daemon_build_id !== build) {
        throw new Error('Packaged daemon could not initialize an empty workspace')
      }
      console.log('Verified runtime.status and initialize for ' + build)
    } finally {
      rpc.dispose()
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM')
      const timer = setTimeout(() => child.kill('SIGKILL'), 3000)
      try { await child.exited } finally { clearTimeout(timer) }
    }
  } finally {
    await rm(root, { force: true, recursive: true })
  }
}

if (import.meta.main) {
  const bundle = process.argv[2]
  if (!bundle) throw new Error('Pass the path to Xerxes Agents.app')
  await smokeDesktopDaemon(bundle)
}
