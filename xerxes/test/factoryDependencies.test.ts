// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { lstat, mkdir, readlink, realpath, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import { factoryArgv } from '../src/client/factory.js'
import { runGit } from '../src/core/git.js'
import { freezeFactoryChecks, unavailableFactoryCheck } from '../src/daemon/factoryChecks.js'
import { removeIgnoredFiles } from '../src/daemon/factoryCarry.js'
import { copyFactoryDependencies, removeFactoryDependencies } from '../src/daemon/factoryDependencies.js'
import { withTempDir } from './support/tempWorkspace.js'

/** A workspace project with installed packages and a linked checkout. */
async function project(dir: string, ignore = 'node_modules\n') {
  const source = join(await realpath(dir), 'app'), checkout = join(source, '.git/xerxes-agent-worktrees/one')
  const write = (path: string, text: string) => Bun.write(join(source, path), text)
  await write('.gitignore', ignore); await write('package.json', JSON.stringify({ workspaces: ['packages/*'], scripts: { test: 'vitest run' } }))
  await write('packages/a/index.ts', 'export const n = 1\n'); await write('packages/b/index.ts', '')
  const git = (...args: string[]) => runGit(['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], { cwd: source })
  await git('init', '-q'); await git('add', '-A'); await git('commit', '-qm', 'one'); await git('worktree', 'add', '-q', checkout, '-b', 'one')
  await write('node_modules/dep/index.js', 'original'); await write('packages/b/node_modules/local/index.js', '')
  await mkdir(join(source, 'node_modules/@app')); await symlink('../../packages/a', join(source, 'node_modules/@app/a')); await symlink('../../outside', join(source, 'node_modules/outside'))
  return { source, checkout, write }
}
const exists = (path: string) => lstat(path).then(() => true, () => false)

test('installed packages are copied, and links between workspace packages reach the checkout', () => withTempDir(async dir => {
  const { source, checkout } = await project(dir)
  await Bun.write(join(checkout, 'packages/a/index.ts'), 'export const n = 2\n')
  const copied = await copyFactoryDependencies({ source, checkout })
  expect(copied).toEqual(['node_modules', 'packages/b/node_modules'])
  expect((await lstat(join(checkout, 'node_modules'))).isSymbolicLink()).toBe(false)
  expect(await Bun.file(join(checkout, 'node_modules/@app/a/index.ts')).text()).toContain('n = 2')
  expect(await readlink(join(checkout, 'node_modules/outside'))).toBe('../../outside')
  await Bun.write(join(checkout, 'node_modules/dep/index.js'), 'changed')
  expect(await Bun.file(join(source, 'node_modules/dep/index.js')).text()).toBe('original')
  // A copy that was cut off is made again, and still counted for cleaning up.
  expect(await copyFactoryDependencies({ source, checkout })).toEqual(copied)
  expect(await Bun.file(join(checkout, 'node_modules/dep/index.js')).text()).toBe('original')
  await removeFactoryDependencies(checkout, copied)
  expect(await exists(join(checkout, 'node_modules'))).toBe(false)
  expect(await exists(join(source, 'node_modules/dep/index.js'))).toBe(true)
  expect((await runGit(['status', '--short'], { cwd: checkout })).stdout.trim()).toBe('M packages/a/index.ts')
}))

test('only ignored, real folders with a place in the checkout are copied', () => withTempDir(async dir => {
  const { source, checkout, write } = await project(dir, '/node_modules\n/packages/*/node_modules\n!/packages/b/node_modules\n')
  await write('packages/new/node_modules/x/index.js', ''); await write('dist/node_modules/x/index.js', '')
  await symlink('../../node_modules', join(source, 'packages/a/node_modules'))
  await write('nested/.git/HEAD', ''); await write('nested/node_modules/x/index.js', '')
  expect(await copyFactoryDependencies({ source, checkout })).toEqual(['node_modules'])
}))

test('a checkout folder replaced by a link is never written or removed through', () => withTempDir(async dir => {
  const { source, checkout } = await project(dir), outside = join(await realpath(dir), 'outside')
  await Bun.write(join(outside, 'node_modules/keep.js'), ''); await Bun.$`rm -r ${join(checkout, 'packages/b')}`.quiet(); await symlink(outside, join(checkout, 'packages/b'))
  expect(await copyFactoryDependencies({ source, checkout })).toEqual(['node_modules'])
  await removeFactoryDependencies(checkout, ['packages/b/node_modules', '../../../node_modules', join(source, 'node_modules'), 'packages/a', 'node_modules/dep'])
  expect(await exists(join(outside, 'node_modules/keep.js'))).toBe(true)
  expect(await exists(join(source, 'node_modules/dep'))).toBe(true)
  expect(await exists(join(checkout, 'packages/a/index.ts'))).toBe(true)
  await expect(copyFactoryDependencies({ source, checkout, signal: AbortSignal.abort(new Error('stopped')) })).rejects.toThrow('stopped')
}))

test('before approval installed packages count, and in the checkout only copied ones do', () => withTempDir(async dir => {
  const { source, checkout, write } = await project(dir)
  const brief = { outcome: 'o', scope: 's', constraints: '', checks: [{ description: 'd', command: 'bun run test' }] }
  expect(await unavailableFactoryCheck(source, brief, 'workspace')).toContain('vitest is missing')
  await write('node_modules/.bin/vitest', '')
  expect(await unavailableFactoryCheck(source, brief, 'workspace')).toBeUndefined()
  expect(await unavailableFactoryCheck(checkout, brief)).toContain('vitest is missing from the isolated checkout')
  await copyFactoryDependencies({ source, checkout })
  expect(await unavailableFactoryCheck(checkout, brief)).toBeUndefined()
}))

test('Cargo checks can name one crate and run clippy', () => {
  for (const command of ['cargo test -p my-crate', 'cargo check --offline --package core', 'cargo test -p core --test control', 'cargo test --package core --lib focus::moves',
    'cargo clippy', 'cargo clippy --workspace --locked', 'cargo clippy -p core -- -D warnings']) expect(factoryArgv(command)).toEqual(command.split(' '))
  const invalid = ['cargo test -p', 'cargo test -p ../core', 'cargo test -p --lib', 'cargo test -p a -p b', 'cargo check -p core extra', 'cargo clippy --fix', 'cargo clippy -- -A warnings', 'cargo clippy -- -D warnings -D dead_code',
    'cargo test -- -D warnings', 'cargo check -- -D warnings', 'cargo clippy --', 'cargo build', 'cargo run -p core']
  expect(invalid.filter(command => factoryArgv(command))).toEqual([])
})

test('Python and Swift checks accept literal targets only', () => {
  for (const command of ['pytest', 'pytest -x -q tests/test_a.py', 'pytest tests/test_a.py::TestA::test_b', "pytest -k 'moves focus' -m 'not slow'", 'pytest --maxfail=1 --tb=short .',
    'python -m pytest tests', 'python3 -m unittest', 'python -m unittest -v tests.test_a', 'python -m unittest discover -s tests', 'uv run pytest -q', 'uv run python -m pytest',
    'ruff check', 'ruff check src tests', 'uv run ruff check .', 'mypy src', 'uv run mypy src', 'swift build', 'swift test', 'swift test --filter AppTests.adds']) {
    expect(factoryArgv(command)).toBeDefined()
  }
  const invalid = ['pytest -p plugin', 'pytest -c other.ini', 'pytest --rootdir=..', 'pytest --co', 'pytest -o a=b', 'pytest ../tests', 'pytest /tmp', 'pytest --pdb', 'pytest -k', "pytest -k '-x'", 'pytest -k a -k b',
    'pytest tests::..', 'python -c pass', 'python setup.py', 'python tests/run.py', 'python -m pip install x', 'python -m http.server', 'python -m unittest discover -p x', 'python -m unittest discover -s ..',
    'unittest', 'uv run python run.py', 'uv sync', 'uv run --with x pytest', 'uv pip install x', 'uv run make', 'ruff', 'ruff format', 'ruff check --fix', 'ruff check --config=x', 'mypy --config-file=x', 'mypy -c pass', 'mypy -m app',
    'swift run', 'swift test --filter', 'swift test --package-path ../other', 'swift test --package-path .build', 'swift build -c release', 'swift package update']
  expect(invalid.filter(command => factoryArgv(command))).toEqual([])
})

test('Python runner settings and existing tests are protected', () => withTempDir(async dir => {
  const root = await realpath(dir)
  for (const path of ['pyproject.toml', 'pkg/conftest.py', 'tests/test_a.py', 'tests/helpers.py', 'src/app/thing_test.py', 'src/app/core.py']) await Bun.write(join(root, path), '')
  const { protectedPaths } = await freezeFactoryChecks(root, { outcome: 'o', scope: 's', constraints: '', checks: [
    { description: 'a', command: 'pytest src/app/core.py::x' }, { description: 'b', command: 'uv run pytest -k tests' }, { description: 'c', command: 'python -m unittest tests.test_a' }] })
  expect(protectedPaths).toEqual(['pkg/conftest.py', 'pyproject.toml', 'src/app/core.py', 'src/app/thing_test.py', 'tests/helpers.py', 'tests/test_a.py'])
}))

test('a lockfile the project keeps out of Git reaches the checkout, or no cargo check could start', () => withTempDir(async dir => {
  const { source, checkout, write } = await project(dir, 'node_modules\nCargo.lock\n')
  await write('Cargo.toml', '[package]\nname = "a"\n'); await write('Cargo.lock', 'version = 4\n')
  const copied = await copyFactoryDependencies({ source, checkout })
  expect(copied).toContain('Cargo.lock')
  expect(await Bun.file(join(checkout, 'Cargo.lock')).text()).toBe('version = 4\n')
  // A second copy keeps what the build's own cargo runs wrote there.
  await Bun.write(join(checkout, 'Cargo.lock'), 'version = 4\n# new crate\n')
  expect(await copyFactoryDependencies({ source, checkout })).toEqual(copied)
  expect(await Bun.file(join(checkout, 'Cargo.lock')).text()).toContain('new crate')
  expect(await removeIgnoredFiles(checkout, 'HEAD', copied)).toEqual([])
  await removeFactoryDependencies(checkout, copied)
  expect(await exists(join(checkout, 'Cargo.lock'))).toBe(false)
}))
