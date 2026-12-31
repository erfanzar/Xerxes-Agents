// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { chmod, mkdir, readdir, readlink, realpath, symlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { needsLocalAccess } from '../src/daemon/factoryChecks.js'
import { RunSafety } from '../src/runtime/runSafety.js'
import { checkOwnerRoot, checkPlan, goCheckEnv, goToolchain, installerPath, nodeToolchain, rustCheckEnv, rustToolchain } from '../src/security/checkToolchain.js'
import { checkProblem, findCommandSandbox, SYSTEM_SANDBOX_HOST } from '../src/security/commandSandbox.js'
import { runGit } from '../src/core/git.js'
import { withTempDir } from './support/tempWorkspace.js'

const NARROW = '/usr/bin:/bin:/usr/sbin:/sbin'
const cargo = Bun.which('cargo', { PATH: installerPath(SYSTEM_SANDBOX_HOST.toolchains!) })

/** A home folder with rustup, two toolchains and a Cargo login. */
async function rustHome(dir: string) {
  const home = join(await realpath(dir), 'home'), root = join(home, 'code', 'app')
  for (const name of ['1.90.0-test', '1.80.0-test']) for (const file of ['cargo', 'rustc']) await Bun.write(join(home, '.rustup/toolchains', name, 'bin', file), '')
  await Bun.write(join(home, '.rustup/settings.toml'), 'default_toolchain = "1.90.0-test"\n')
  await Bun.write(join(home, '.cargo/bin/rustup'), ''); await symlink('rustup', join(home, '.cargo/bin/cargo'))
  await Bun.write(join(home, '.cargo/credentials.toml'), 'token = "secret"'); await mkdir(join(home, '.cargo/registry'))
  await Bun.write(join(root, 'Cargo.toml'), '[package]\nname = "app"\n')
  return { home, root, cargo: join(home, '.cargo/bin/cargo'), host: { home, env: {} } }
}

test('a check reads the selected Rust toolchain and package sources, not the login beside them', () => withTempDir(async dir => {
  const f = await rustHome(dir), found = rustToolchain(f.root, f.cargo, f.host)
  if ('missing' in found) throw new Error(found.missing)
  expect(found).toEqual({
    bin: join(f.home, '.rustup/toolchains/1.90.0-test/bin'), reads: [join(f.home, '.rustup/toolchains/1.90.0-test')],
    cache: [{ name: 'registry', path: join(f.home, '.cargo/registry') }],
  })
  const temp = join(dir, 'temp'), env = rustCheckEnv(found, temp)
  expect(env).toEqual({ CARGO_HOME: join(temp, 'cargo-home'), CARGO_TARGET_DIR: join(temp, 'target'), CARGO_NET_OFFLINE: 'true' })
  // A job's checks share build output, never Cargo's own files.
  expect(rustCheckEnv(found, temp, join(dir, 'cache'))).toEqual({ ...env, CARGO_TARGET_DIR: join(dir, 'cache/target') })
  expect(await readlink(join(temp, 'cargo-home/registry'))).toBe(join(f.home, '.cargo/registry'))
  expect(await Bun.file(join(temp, 'cargo-home/credentials.toml')).exists()).toBe(false)
}))

test('a project can pin an installed Rust, but never a missing one or a path', () => withTempDir(async dir => {
  const f = await rustHome(dir), pin = (text: string) => Bun.write(join(f.root, 'rust-toolchain.toml'), text)
  await pin('[toolchain]\nchannel = "1.80.0"\n')
  expect(rustToolchain(f.root, f.cargo, f.host)).toMatchObject({ bin: join(f.home, '.rustup/toolchains/1.80.0-test/bin') })
  await pin('[toolchain]\nchannel = "1.70.0"\n')
  expect(rustToolchain(f.root, f.cargo, f.host)).toEqual({ missing: 'Rust 1.70.0 is not installed. Install it with rustup, then try again.' })
  for (const channel of ['../../..', '/', '']) {
    await pin(`[toolchain]\nchannel = "${channel}"\n`)
    expect(rustToolchain(f.root, f.cargo, f.host)).toHaveProperty('missing')
  }
}))

test('cargo in an unusual folder never opens the home folder to a check', () => withTempDir(async dir => {
  const f = await rustHome(dir)
  for (const file of ['cargo', 'rustc']) await Bun.write(join(f.home, 'bin', file), '')
  expect(rustToolchain(f.root, join(f.home, 'bin/cargo'), f.host)).toHaveProperty('missing')
}))

test('only a refused port or GPU asks for local access, not an ordinary failure', () => {
  const failed = (output: string, exitCode = 101) => needsLocalAccess({ output, exitCode })
  expect(failed('failed to bind 127.0.0.1:0: Operation not permitted (os error 1)')).toBe(true)
  expect(failed('Error: listen EPERM: operation not permitted 127.0.0.1:3000')).toBe(true)
  expect(failed('Unable to reach MTLCompilerService. Sandbox restriction')).toBe(true)
  expect(failed('assertion failed: left == right')).toBe(false)
  expect(failed('open /etc/passwd: Operation not permitted')).toBe(false)
  expect(failed('failed to bind 127.0.0.1:0: Operation not permitted', 0)).toBe(false)
})

const onRustMac = process.platform === 'darwin' && cargo ? test : test.skip

onRustMac('a real Rust test builds in the isolated check with a service PATH, and only local access opens a port', () => withTempDir(async dir => {
  const root = await realpath(dir), secret = join(SYSTEM_SANDBOX_HOST.toolchains!.home, '.cargo/env')
  await Bun.write(join(root, 'Cargo.toml'), '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n')
  await Bun.write(join(root, 'Cargo.lock'), 'version = 3\n\n[[package]]\nname = "app"\nversion = "0.1.0"\n')
  await Bun.write(join(root, 'src/lib.rs'), `#[test] fn sealed() {
    assert!(std::fs::read(${JSON.stringify(secret)}).is_err()); assert!(std::fs::write("new.txt", "x").is_err());
    let mut child = std::process::Command::new("/bin/sleep").arg("30").spawn().unwrap(); child.kill().unwrap(); child.wait().unwrap();
    assert!(!std::process::Command::new("/bin/kill").args(["-0", "${process.pid}"]).status().unwrap().success());
    assert!(std::net::TcpStream::connect("1.1.1.1:80").is_err());
  }
  #[test] fn port() { let l = std::net::TcpListener::bind("127.0.0.1:0").expect("failed to bind 127.0.0.1"); std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap(); }\n`)
  const toolchains = SYSTEM_SANDBOX_HOST.toolchains!
  const found = await findCommandSandbox({ ...SYSTEM_SANDBOX_HOST, which: c => Bun.which(c, { PATH: `${NARROW}:${installerPath(toolchains)}` }) })
  if (!found.sandbox) throw new Error(found.reason)
  const run = async (localAccess: boolean) => {
    const safety = await RunSafety.start({ outputFolder: root, git: false, isolatedCheck: true, localAccess, sandbox: found.sandbox! })
    try {
      const box = safety.commandSandbox()!
      const child = Bun.spawn(box.wrap(['cargo', 'test', '--locked', '--lib']), { cwd: root, env: box.env, stdout: 'pipe', stderr: 'pipe' })
      const output = (await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()])).join('\n')
      return { output, exitCode: await child.exited }
    } finally { await safety.dispose() }
  }
  const [closed, open] = await Promise.all([run(false), run(true)])
  expect(closed.output).toContain('test sealed ... ok')
  expect(needsLocalAccess(closed)).toBe(true)
  expect(open).toMatchObject({ exitCode: 0, output: expect.stringContaining('2 passed') })
}), 60_000)

const programs = (home: string, commands: Record<string, string> = {}, env: Record<string, string> = {}) =>
  ({ toolchains: { home, env }, which: (command: string) => commands[command] ?? null })
const executable = async (path: string, text = '') => { await Bun.write(path, text); await chmod(path, 0o755) }

test('Node.js comes from an installed version, not a version manager launcher, and its login file stays closed', () => withTempDir(async dir => {
  const home = join(await realpath(dir), 'home'), root = join(home, 'code/app'), nvm = join(home, '.nvm/versions/node')
  for (const version of ['v20.1.0', 'v22.3.0', 'v9.0.0']) { await executable(join(nvm, version, 'bin/node')); await Bun.write(join(nvm, version, 'lib/node_modules/npm/package.json'), '{}') }
  await Bun.write(join(nvm, 'v22.3.0/etc/npmrc'), '_authToken=secret')
  await executable(join(home, '.volta/bin/volta-shim')); await symlink('volta-shim', join(home, '.volta/bin/node'))
  const at = (version: string) => ({ bin: join(nvm, version, 'bin'), reads: [join(nvm, version, 'bin'), join(nvm, version, 'lib')], cache: [] })
  await mkdir(root, { recursive: true })
  expect(nodeToolchain(root, join(home, '.volta/bin/node'), { home, env: {} })).toEqual(at('v22.3.0'))
  expect(nodeToolchain(root, null, { home, env: {} })).toEqual(at('v22.3.0'))
  await Bun.write(join(root, '.nvmrc'), 'v20\n')
  expect(nodeToolchain(root, null, { home, env: {} })).toEqual(at('v20.1.0'))
  // A pinned version that is not installed is advice, not a reason to stop.
  await Bun.write(join(root, '.nvmrc'), '18\n')
  expect(nodeToolchain(root, join(nvm, 'v20.1.0/bin/node'), { home, env: {} })).toEqual(at('v20.1.0'))
}))

test('Node.js in the home folder itself is refused, and only its own commands need it', () => withTempDir(async dir => {
  const home = await realpath(dir), root = join(home, 'app')
  await executable(join(home, 'bin/node')); await Bun.write(join(root, 'package.json'), '{}'); await executable(join(home, 'tools/bun'))
  const plan = checkPlan(root, programs(home, { node: join(home, 'bin/node'), bun: join(home, 'tools/bun') }))
  expect(plan.start(['npm', 'test'])).toEqual({ missing: 'Cannot find Node.js. Install it, then try again.' })
  expect(plan.start(['bun', 'test'])).toMatchObject({ argv: [join(home, 'tools/bun'), 'test'] })
  expect(plan.reads).toEqual([join(home, 'tools/bun')])
}))

test('project tools run from node_modules, and package managers from their own package', () => withTempDir(async dir => {
  const home = join(await realpath(dir), 'home'), root = join(home, 'app'), node = join(home, 'node-v22')
  await executable(join(node, 'bin/node')); await executable(join(node, 'lib/node_modules/npm/bin/npm-cli.js'), '#!/usr/bin/env node\n')
  await Bun.write(join(node, 'lib/node_modules/npm/package.json'), '{}'); await symlink('../lib/node_modules/npm/bin/npm-cli.js', join(node, 'bin/npm'))
  await executable(join(node, 'lib/node_modules/corepack/dist/pnpm.js'), '#!/usr/bin/env node\n'); await symlink('../lib/node_modules/corepack/dist/pnpm.js', join(node, 'bin/pnpm'))
  await Bun.write(join(root, 'package.json'), JSON.stringify({ packageManager: 'pnpm@9.1.0+sha512.abc' }))
  const start = (argv: string[]) => checkPlan(root, programs(home, { node: join(node, 'bin/node') })).start(argv)
  expect(start(['npm', 'test'])).toMatchObject({ argv: [join(node, 'bin/node'), join(node, 'lib/node_modules/npm/bin/npm-cli.js'), 'test'] })
  expect(start(['vitest', 'run'])).toEqual({ missing: 'vitest is missing from the isolated checkout. Install the project’s dependencies, then try again.' })
  await executable(join(root, 'node_modules/vitest/vitest.mjs'), '#!/usr/bin/env node\n'); await mkdir(join(root, 'node_modules/.bin'))
  await symlink('../vitest/vitest.mjs', join(root, 'node_modules/.bin/vitest'))
  expect(start(['vitest', 'run'])).toMatchObject({ argv: [join(node, 'bin/node'), join(root, 'node_modules/vitest/vitest.mjs'), 'run'] })
  // A link out of the checkout is not the project's tool.
  await executable(join(home, 'elsewhere/jest.js')); await symlink(join(home, 'elsewhere/jest.js'), join(root, 'node_modules/.bin/jest'))
  expect(start(['jest'])).toHaveProperty('missing')
  expect(start(['pnpm', 'test'])).toEqual({ missing: 'pnpm 9.1.0 is not downloaded yet. Run pnpm once in the project, then try again.' })
  const stored = join(home, '.cache/node/corepack/v1/pnpm/9.1.0')
  await Bun.write(join(stored, '.corepack'), JSON.stringify({ bin: { pnpm: './bin/pnpm.cjs' } })); await Bun.write(join(stored, 'bin/pnpm.cjs'), '')
  expect(start(['pnpm', 'test'])).toEqual({ argv: [join(node, 'bin/node'), join(stored, 'bin/pnpm.cjs'), 'test'], reads: [join(node, 'bin'), join(node, 'lib'), stored] })
}))

test('clippy says when the selected Rust toolchain lacks it', () => withTempDir(async dir => {
  const f = await rustHome(dir), start = () => checkPlan(f.root, programs(f.home, { cargo: f.cargo })).start(['cargo', 'clippy']), bin = join(f.home, '.rustup/toolchains/1.90.0-test/bin')
  expect(start()).toEqual({ missing: 'Clippy is not installed for this Rust toolchain. Install it with rustup component add clippy, then try again.' })
  for (const name of ['cargo-clippy', 'clippy-driver']) await Bun.write(join(bin, name), '')
  expect(start()).toEqual({ argv: [join(bin, 'cargo'), 'clippy'], reads: [] })
}))

test('Go reads its installation and downloaded modules, and never the network', () => withTempDir(async dir => {
  const home = join(await realpath(dir), 'home'), root = join(home, 'app'), go = join(home, 'sdk/go1.24.0'), modules = join(home, 'go/pkg/mod')
  await executable(join(go, 'bin/go')); await mkdir(join(go, 'src/runtime'), { recursive: true }); await mkdir(modules, { recursive: true }); await Bun.write(join(root, 'go.mod'), 'module app\n')
  const found = goToolchain(join(go, 'bin/go'), { home, env: {} })
  if ('missing' in found) throw new Error(found.missing)
  expect(found).toEqual({ bin: join(go, 'bin'), reads: [go], cache: [{ name: 'modules', path: modules }] })
  const env = goCheckEnv(found, { root, temp: '/temp', cache: '/cache' })
  expect(env).toMatchObject({ GOROOT: go, GOMODCACHE: modules, GOCACHE: '/cache/go-build', GOPROXY: 'off', GOTOOLCHAIN: 'local', GOFLAGS: '-mod=readonly' })
  await Bun.write(join(root, 'vendor/modules.txt'), '')
  expect(goCheckEnv(found, { root, temp: '/temp' })).toMatchObject({ GOFLAGS: '-mod=vendor', GOCACHE: '/temp/go-build' })
  expect(checkPlan(root, programs(home, { go: join(go, 'bin/go') })).start(['go', 'test'])).toMatchObject({ argv: [join(go, 'bin/go'), 'test'] })
  await executable(join(home, 'bin/go'))
  expect(goToolchain(join(home, 'bin/go'), { home, env: {} })).toEqual({ missing: 'Cannot find a complete Go installation next to go.' })
}))

/** An owner's project with a fake .venv, and a linked checkout made by git. */
async function pythonProject(dir: string) {
  const home = join(await realpath(dir), 'home'), owner = join(home, 'code/app'), base = join(home, '.local/share/uv/python/cpython-3.13.5'), checkout = join(owner, '.git/xerxes-agent-worktrees/one')
  await executable(join(base, 'bin/python3.13')); await mkdir(join(base, 'lib/python3.13'), { recursive: true }); await symlink(base, join(dirname(base), 'cpython-3.13'))
  const venv = join(owner, '.venv'), site = join(venv, 'lib/python3.13/site-packages')
  await mkdir(join(venv, 'bin'), { recursive: true }); await mkdir(site, { recursive: true }); await symlink(join(dirname(base), 'cpython-3.13/bin/python3.13'), join(venv, 'bin/python'))
  await Bun.write(join(venv, 'pyvenv.cfg'), `home = ${join(dirname(base), 'cpython-3.13/bin')}\n`); await Bun.write(join(venv, 'pip.conf'), 'index-url = https://secret@example.com')
  await Bun.write(join(owner, 'pyproject.toml'), ''); await Bun.write(join(owner, '.gitignore'), '.venv\n')
  const git = (...args: string[]) => runGit(['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], { cwd: owner })
  await git('init', '-q'); await git('add', '-A'); await git('commit', '-qm', 'one'); await git('worktree', 'add', '-q', checkout, '-b', 'one')
  return { home, owner, base, venv, site, checkout }
}

test('Python uses the owner\'s environment for reading, and imports the checkout', () => withTempDir(async dir => {
  const f = await pythonProject(dir), plan = () => checkPlan(f.checkout, programs(f.home))
  expect(checkOwnerRoot(f.checkout)).toBe(f.owner)
  expect(plan().start(['pytest', '-q'])).toEqual({ missing: 'pytest is not installed in this project’s Python environment. Install it there, then try again.' })
  await mkdir(join(f.site, 'pytest')); await Bun.write(join(f.site, '_app.pth'), `${f.owner}/lib\n/elsewhere\nimport os\n`)
  const found = plan(), folders = { root: f.checkout, temp: '/temp' }
  for (const argv of [['pytest', '-q'], ['python', '-m', 'pytest', '-q'], ['uv', 'run', 'pytest', '-q']]) {
    expect(found.start(argv, folders)).toMatchObject({ argv: [join(f.venv, 'bin/python'), '-m', 'pytest', '-o', 'cache_dir=/temp/pytest-cache', '-q'] })
  }
  expect(found.env(folders)).toMatchObject({ PYTHONPATH: [f.checkout, join(f.checkout, 'src'), join(f.checkout, 'lib')].join(':'), PYTHONDONTWRITEBYTECODE: '1', PYTHONNOUSERSITE: '1', VIRTUAL_ENV: f.venv })
  expect(found.reads).toEqual([...['bin', 'lib', 'pyvenv.cfg'].map(name => join(f.venv, name)), join(f.base, 'bin'), join(f.base, 'lib')])
  expect(found.links).toContain(join(dirname(f.base), 'cpython-3.13'))
}))

test('a rewritten .git file or an environment in the checkout cannot choose the Python', () => withTempDir(async dir => {
  const f = await pythonProject(dir), other = join(f.home, 'other')
  await mkdir(join(other, '.git/worktrees/x'), { recursive: true }); await Bun.write(join(other, '.git/worktrees/x/gitdir'), join(other, 'elsewhere/.git'))
  await Bun.write(join(f.checkout, '.git'), `gitdir: ${join(other, '.git/worktrees/x')}\n`)
  expect(checkOwnerRoot(f.checkout)).toBe(f.checkout)
  await Bun.write(join(f.checkout, '.git'), `gitdir: ${join(f.owner, '.git/worktrees/one')}\n`)
  await mkdir(join(f.checkout, '.venv/bin'), { recursive: true }); await Bun.write(join(f.checkout, '.venv/pyvenv.cfg'), 'home = /usr/bin\n')
  expect(checkPlan(f.checkout, programs(f.home)).start(['python', '-m', 'unittest'])).toMatchObject({ argv: [join(f.venv, 'bin/python'), '-m', 'unittest'] })
}))

test('a Linux check mounts the environment read-only, keeps its links and opens only the scratch folder', () => withTempDir(async dir => {
  const f = await pythonProject(dir), scratch = join(f.checkout, 'packages/a/node_modules/.vite-temp')
  await mkdir(join(f.site, 'pytest')); await mkdir(scratch, { recursive: true }); await Bun.write(join(f.checkout, 'package.json'), '{}')
  const found = await findCommandSandbox({ platform: 'linux', toolchains: { home: f.home, env: {} }, which: c => c === 'bwrap' ? '/usr/bin/bwrap' : null, run: async () => 0 })
  const cacheFolder = join(f.home, 'cache'), tempFolder = join(f.home, 'temp'), args = found.sandbox!.bind({ checkRoot: f.checkout, tempFolder, cacheFolder, writable: [], readOnlyFolders: [], readOnlyFiles: [] }).wrap(['pytest'])
  const pairs = args.map((value, i) => [value, args[i + 1], args[i + 2]].join(' '))
  expect(pairs).toContain(`--ro-bind-try ${join(f.venv, 'lib')} ${join(f.venv, 'lib')}`)
  expect(pairs).toContain(`--symlink ${f.base} ${join(dirname(f.base), 'cpython-3.13')}`)
  expect(pairs).toContain(`--ro-bind /dev/null ${join(f.checkout, '.git')}`)
  expect(args.filter((_, i) => args[i - 1] === '--tmpfs')).toEqual([scratch])
  expect(args.filter((_, i) => args[i - 1] === '--bind')).toEqual([tempFolder, cacheFolder])
  expect(args.join(' ')).not.toContain('pip.conf')
}))

const service = async () => {
  const toolchains = SYSTEM_SANDBOX_HOST.toolchains!
  const found = await findCommandSandbox({ ...SYSTEM_SANDBOX_HOST, which: c => Bun.which(c, { PATH: `${NARROW}:${installerPath(toolchains)}` }) })
  if (!found.sandbox) throw new Error(found.reason)
  return found.sandbox
}
async function runCheck(root: string, temp: string, argv: string[], cacheFolder?: string) {
  const box = (await service()).bind({ checkRoot: root, tempFolder: temp, writable: [], readOnlyFolders: [], readOnlyFiles: [], ...(cacheFolder ? { cacheFolder } : {}) })
  const child = Bun.spawn(box.wrap(argv), { cwd: root, env: box.env, stdout: 'pipe', stderr: 'pipe' })
  const output = (await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()])).join('\n')
  return { output, exitCode: await child.exited }
}
const located = (command: string) => process.platform === 'darwin' && Bun.which(command, { PATH: installerPath(SYSTEM_SANDBOX_HOST.toolchains!) }) !== null
const onNodeMac = located('node') && located('npm') ? test : test.skip

onNodeMac('a real npm test reads its installed packages, and nothing of the owner\'s', () => withTempDir(async dir => {
  const base = await realpath(dir), root = join(base, 'app'), temp = join(base, 'temp'), cache = join(base, 'cache'), secret = join(base, '.env')
  await mkdir(temp); await Bun.write(secret, 'TOKEN=1')
  await Bun.write(join(root, 'package.json'), JSON.stringify({ type: 'module', scripts: { test: 'node --test && bunx --bun --no-install which node' } }))
  await Bun.write(join(root, 'node_modules/dep/package.json'), JSON.stringify({ name: 'dep', version: '1.0.0', main: 'index.js', type: 'module' })); await Bun.write(join(root, 'node_modules/dep/index.js'), 'export default 7\n')
  await Bun.write(join(root, 'app.test.js'), `import test from 'node:test'; import assert from 'node:assert'; import fs from 'node:fs'; import net from 'node:net'; import dep from 'dep'
    test('sealed', async () => {
      assert.equal(dep, 7)
      assert.throws(() => fs.readFileSync(${JSON.stringify(secret)}), { code: 'EPERM' })
      assert.throws(() => fs.readdirSync(${JSON.stringify(SYSTEM_SANDBOX_HOST.toolchains!.home)}), { code: 'EPERM' })
      for (const path of ['new.js', 'app.test.js', 'node_modules/dep/index.js', 'node_modules/.vite-temporary']) assert.throws(() => fs.writeFileSync(path, ''), { code: 'EPERM' })
      fs.mkdirSync('node_modules/.vite-temp', { recursive: true }); fs.writeFileSync(process.env.TMPDIR + '/ok', '1'); fs.writeFileSync(${JSON.stringify(join(cache, 'ok'))}, '1')
      await assert.rejects(new Promise((done, fail) => net.connect(80, '1.1.1.1').on('connect', done).on('error', fail)), { code: 'EPERM' })
    })\n`)
  const checked = await runCheck(root, temp, ['npm', 'test'], cache)
  expect(checked.output).not.toContain('Operation not permitted')
  expect(checked.output).toContain('/bun-command/node/node')
  expect(checked).toMatchObject({ exitCode: 0, output: expect.stringContaining('pass 1') })
  expect(await Bun.file(join(cache, 'ok')).text()).toBe('1')
}), 30_000)

const python = located('python3') ? Bun.which('python3', { PATH: installerPath(SYSTEM_SANDBOX_HOST.toolchains!) }) : null
const onPythonMac = python ? test : test.skip

onPythonMac('a real Python check in a linked checkout uses the owner\'s environment and imports the checkout', () => withTempDir(async dir => {
  const owner = join(await realpath(dir), 'app'), temp = join(await realpath(dir), 'temp'), checkout = join(owner, '.git/xerxes-agent-worktrees/one')
  await mkdir(temp); await Bun.write(join(owner, 'src/app.py'), 'VALUE = 1\n'); await Bun.write(join(owner, 'pyproject.toml'), ''); await Bun.write(join(owner, '.gitignore'), '.venv\n.env\n')
  await Bun.write(join(owner, 'test_app.py'), `import os, socket, sys, unittest, app
class Sealed(unittest.TestCase):
    def test_sealed(self):
        self.assertEqual(app.VALUE, 2)
        self.assertEqual(sys.prefix, ${JSON.stringify(join(owner, '.venv'))})
        for path in [${JSON.stringify(join(owner, '.env'))}, ${JSON.stringify(join(owner, '.venv/pip.conf'))}, ${JSON.stringify(join(owner, 'src/app.py'))}, '.git']:
            with self.assertRaises(PermissionError): open(path).read()
        for path in ['new.py', 'src/app.py', ${JSON.stringify(join(owner, '.venv/new'))}]:
            with self.assertRaises(PermissionError): open(path, 'a')
        with self.assertRaises(PermissionError): os.listdir(${JSON.stringify(SYSTEM_SANDBOX_HOST.toolchains!.home)})
        with self.assertRaises(OSError): socket.create_connection(('1.1.1.1', 80), 2)
`)
  const git = (...args: string[]) => runGit(['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], { cwd: owner })
  await git('init', '-q'); await git('add', '-A'); await git('commit', '-qm', 'one'); await git('worktree', 'add', '-q', checkout, '-b', 'one')
  expect(await Bun.spawn([python!, '-m', 'venv', '--without-pip', join(owner, '.venv')], { stdout: 'ignore', stderr: 'ignore' }).exited).toBe(0)
  await Bun.write(join(owner, '.env'), 'TOKEN=1'); await Bun.write(join(owner, '.venv/pip.conf'), 'secret'); await Bun.write(join(checkout, 'src/app.py'), 'VALUE = 2\n')
  expect(await runCheck(checkout, temp, ['python', '-m', 'unittest'])).toMatchObject({ exitCode: 0, output: expect.stringContaining('Ran 1 test') })
  expect(checkProblem(SYSTEM_SANDBOX_HOST, checkout, ['uv', 'run', 'pytest'])?.missing).toContain('pytest is not installed')
}), 30_000)

const onSwiftMac = process.platform === 'darwin' && existsSync('/Library/Developer/CommandLineTools/Library/Developer/Frameworks/Testing.framework') ? test : test.skip

onSwiftMac('a real Swift test builds into the shared cache and leaves the package alone', () => withTempDir(async dir => {
  const base = await realpath(dir), root = join(base, 'app'), temp = join(base, 'temp'), cache = join(base, 'cache')
  await mkdir(temp)
  await Bun.write(join(root, 'Package.swift'), `// swift-tools-version: 5.9
import PackageDescription
let package = Package(name: "App", targets: [.target(name: "App"), .testTarget(name: "AppTests", dependencies: ["App"])])
`)
  await Bun.write(join(root, 'Sources/App/App.swift'), 'public let value = 3\n')
  await Bun.write(join(root, 'Tests/AppTests/AppTests.swift'), 'import Testing\n@testable import App\n@Test func reads() { #expect(value == 3) }\n')
  expect(await runCheck(root, temp, ['swift', 'test'], cache)).toMatchObject({ exitCode: 0, output: expect.stringContaining('Test run with 1 test') })
  expect((await readdir(root)).toSorted()).toEqual(['Package.swift', 'Sources', 'Tests'])
  expect(existsSync(join(cache, 'swift'))).toBe(true)
  expect(checkProblem(SYSTEM_SANDBOX_HOST, base, ['swift', 'test'])?.missing).toContain('no Package.swift')
}), 120_000)

const node = Bun.which('node')
;(process.platform === 'darwin' && node ? test : test.skip)('a Node.js check can name this computer and use its own socket files, and reaches nothing else', () => withTempDir(async dir => {
  const root = await realpath(dir)
  await Bun.write(join(root, 'package.json'), '{"scripts":{"test":"node --test a.test.cjs"}}')
  await Bun.write(join(root, 'a.test.cjs'), `const net = require('node:net'), os = require('node:os'), assert = require('node:assert'), fs = require('node:fs')
const reach = path => new Promise(done => net.connect(path).on('connect', () => done('open')).on('error', e => done(e.code)))
require('node:test')('sealed', async () => {
  const { lookup } = await import('node:dns/promises')
  assert.deepEqual(await lookup('localhost'), { address: '127.0.0.1', family: 4 })
  assert.deepEqual(await lookup('localhost', { all: true, family: 6 }), [{ address: '::1', family: 6 }])
  await assert.rejects(lookup('example.com'))
  const own = os.tmpdir() + '/a.sock', server = net.createServer(c => c.end())
  await new Promise((done, fail) => server.on('error', fail).listen(own, done))
  assert.equal(await reach(own), 'open'); server.close()
  assert.equal(await reach('/var/run/mDNSResponder'), 'EPERM')
  // A background service would hand out other apps' settings, even with their files closed.
  assert.throws(() => require('node:child_process').execFileSync('/usr/bin/defaults', ['read', 'com.apple.dock'], { stdio: 'pipe' }))
  fs.writeFileSync('tsconfig.tsbuildinfo', 'forged'); assert.throws(() => fs.readFileSync('tsconfig.tsbuildinfo'))
  assert.throws(() => fs.writeFileSync('tsconfig.json', '{}'))
})`)
  const found = await findCommandSandbox(SYSTEM_SANDBOX_HOST)
  if (!found.sandbox) throw new Error(found.reason)
  const safety = await RunSafety.start({ outputFolder: root, git: false, isolatedCheck: true, sandbox: found.sandbox })
  try {
    const box = safety.commandSandbox()!, child = Bun.spawn(box.wrap(['npm', 'test']), { cwd: root, env: box.env, stdout: 'pipe', stderr: 'pipe' })
    const output = (await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()])).join('\n')
    expect({ exitCode: await child.exited, output }).toMatchObject({ exitCode: 0, output: expect.stringContaining('pass 1') })
  } finally { await safety.dispose() }
}), 30_000)
