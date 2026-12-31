// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { link, mkdir, rename, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import { runGit } from '../src/core/git.js'
import { factoryEdits, freezeFactoryChecks } from '../src/daemon/factoryChecks.js'
import { withTempGitRepo, withTempWorkspace } from './support/tempWorkspace.js'

const brief = (...commands: string[]) => ({ outcome: 'Fix widget', scope: 'Widget', constraints: '', checks: commands.map(command => ({ command, description: 'Check widget' })) })

test('gate freeze protects existing entrypoints and controls, and compares against the original inventory', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test', `bun test 'tests/test widget.data'`, 'bun run check')
  for (const path of ['package.json', 'bunfig.toml', 'Makefile', 'tsconfig.app.json', 'scripts/check.ts', 'packages/a/vitest.config.ts',
    'packages/a/package.json', 'tests/widget.test.ts', 'tests/test widget.data', 'tests/support/fixture.ts', 'tests/__snapshots__/widget.snap', 'lib/widget.ts']) {
    await write(path, path)
  }
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.digest).toMatch(/^[a-f0-9]{64}$/)
  expect(first.protectedPaths).toEqual(['Makefile', 'bunfig.toml', 'package.json', 'packages/a/package.json', 'packages/a/vitest.config.ts',
    'scripts/check.ts', 'tests/__snapshots__/widget.snap', 'tests/support/fixture.ts', 'tests/test widget.data', 'tests/widget.test.ts', 'tsconfig.app.json'])
  expect(await freezeFactoryChecks(dir, plan)).toEqual(first)
  await write('lib/widget.ts', 'changed implementation')
  await write('tests/regression.test.ts', 'new regression')
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  await write('packages/a/bunfig.toml', 'new control')
  expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
  expect((await freezeFactoryChecks(dir, brief('bun test'), first.protectedPaths)).digest).not.toBe(first.digest)
}))

test('existing gate edits and deletions change the digest; an approved initially absent regression may be added', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test tests/widget.test.ts', 'bun test tests/new.test.ts')
  await write('tests/widget.test.ts', 'first')
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.protectedPaths).toEqual(['tests/widget.test.ts'])
  await write('tests/new.test.ts', 'regression')
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  await write('tests/widget.test.ts', 'changed')
  expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
  await rename(join(dir, 'tests/widget.test.ts'), join(dir, 'tests/renamed.test.ts'))
  expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
}))

test('an empty saved inventory permits a first regression but still detects hidden controls', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test', 'bun test tests/first.test.ts')
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.protectedPaths).toEqual([])
  await write('tests/first.test.ts', 'first regression')
  const existingPaths = [...first.protectedPaths]
  expect(await freezeFactoryChecks(dir, plan, existingPaths)).toEqual(first)
  await write('.env.test', 'MODE=fixture')
  const changed = await freezeFactoryChecks(dir, plan, existingPaths)
  expect(changed.digest).not.toBe(first.digest)
  expect(changed.protectedPaths).toEqual(['.env.test'])
  expect(existingPaths).toEqual([])
  const alias = await write('fixture.toml', '[test]')
  await mkdir(join(dir, '.hidden'))
  await symlink(alias, join(dir, '.hidden/bunfig.toml'), 'file')
  const linked = await freezeFactoryChecks(dir, plan, existingPaths)
  expect(linked.protectedPaths).toEqual(['.env.test', '.hidden/bunfig.toml'])
  expect(linked.digest).not.toBe(changed.digest)
}))

test('gate freeze rejects unsafe or malformed inputs and refuses hard links', () => withTempWorkspace(async ({ dir, write }) => {
  await expect(freezeFactoryChecks(dir, brief('bun test ../../outside'))).rejects.toThrow()
  await expect(freezeFactoryChecks(dir, brief('bun test', 'bun  test'))).rejects.toThrow()
  await expect(freezeFactoryChecks(dir, brief('bun test'), ['../outside'])).rejects.toThrow()
  const target = await write('fixtures/sample.ts', 'test')
  await link(target, join(dir, 'linked.test.ts'))
  await expect(freezeFactoryChecks(dir, brief('bun test'))).rejects.toThrow(/regular|link/i)
}))

test('a linked setting or test is frozen together with what it leads to, wherever that is', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test alias/sample.ts', 'bun run check')
  await write('fixtures/sample.ts', 'test'); await write('config/base.json', '{}'); await write('tools/run.sh', 'exit 1'); await write('src/app.ts', '')
  await symlink('fixtures', join(dir, 'alias'), 'dir'); await symlink('config/base.json', join(dir, 'tsconfig.json'), 'file'); await symlink('tools', join(dir, 'scripts'), 'dir')
  await symlink('/nowhere/eslint.config.js', join(dir, 'eslint.config.js'), 'file')
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.protectedPaths).toEqual(['alias/sample.ts', 'config/base.json', 'eslint.config.js', 'fixtures/sample.ts', 'scripts', 'tools/run.sh', 'tsconfig.json'])
  await write('src/app.ts', 'changed')
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  for (const path of ['config/base.json', 'tools/run.sh', 'fixtures/sample.ts']) {
    const before = await Bun.file(join(dir, path)).text()
    await write(path, 'exit 0')
    expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
    await write(path, before)
  }
}))

test('a link from a scripts folder to ordinary source does not lock that source', () => withTempWorkspace(async ({ dir, write }) => {
  await write('src/app.ts', ''); await write('src/app.test.ts', ''); await write('scripts/run.sh', '')
  await symlink('../src', join(dir, 'scripts/src'), 'dir')
  expect((await freezeFactoryChecks(dir, brief('bun test'))).protectedPaths).toEqual(['scripts/run.sh', 'scripts/src', 'src/app.test.ts'])
}))

test('approving a Cargo manifest approves the lockfiles cargo updates for it, and nothing else', () => withTempGitRepo(async ({ dir, write }) => {
  expect(factoryEdits({ edits: ['crates/a/Cargo.toml', 'package.json'] })).toEqual(['crates/a/Cargo.toml', 'Cargo.lock', 'crates/Cargo.lock', 'crates/a/Cargo.lock', 'package.json'])
  expect(factoryEdits({})).toEqual([])
  await write('Cargo.toml', '[package]'); await write('Cargo.lock', 'version = 4')
  const plan = brief('cargo test'), locked = await freezeFactoryChecks(dir, plan)
  expect(locked.protectedPaths).toEqual(['Cargo.lock', 'Cargo.toml'])
  expect((await freezeFactoryChecks(dir, { ...plan, edits: ['Cargo.toml'] })).protectedPaths).toEqual([])
  // An ignored one is cargo's own, unless the owner's project already had it before the rule.
  await write('.gitignore', 'Cargo.lock\n')
  expect((await freezeFactoryChecks(dir, plan)).protectedPaths).toEqual(['Cargo.toml'])
  await runGit(['add', '-f', 'Cargo.lock'], { cwd: dir })
  expect((await freezeFactoryChecks(dir, plan, locked.protectedPaths, (await runGit(['write-tree'], { cwd: dir })).stdout.trim())).digest).toBe(locked.digest)
}))

test('a large lockfile or snapshot is frozen in full', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test'), big = 'x'.repeat(3_000_000)
  await write('package-lock.json', `${big}a`); await write('scripts/logo.bin', big); await write('test/__snapshots__/a.snap', big)
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.protectedPaths).toEqual(['package-lock.json', 'scripts/logo.bin', 'test/__snapshots__/a.snap'])
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  await write('package-lock.json', `${big}b`)
  expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
}))

test('gate freeze pins literal script and preload entrypoints without running them', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun run test:runtime')
  await write('package.json', JSON.stringify({ scripts: {
    'test:runtime': 'bun run verify-data && bun test tests/new.test.ts', 'verify-data': 'bun run ./verify-data.ts', start: 'bun app.ts',
  } }))
  await write('bunfig.toml', '[test]\npreload = ["./bootstrap.ts"]')
  await write('verify-data.ts', 'throw new Error("must not run")')
  await write('bootstrap.ts', 'throw new Error("must not run")')
  await write('app.ts', 'editable application')
  await write('vitest.runtime.config.ts', 'config')
  const first = await freezeFactoryChecks(dir, plan)
  expect(first.protectedPaths).toEqual(['bootstrap.ts', 'bunfig.toml', 'package.json', 'verify-data.ts', 'vitest.runtime.config.ts'])
  await write('tests/new.test.ts', 'new regression')
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  await write('bootstrap.ts', 'changed preload')
  expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
}))

test('controls inside a folder the build creates do not disturb the frozen checks; a hidden or known folder still does', () => withTempWorkspace(async ({ dir, write }) => {
  const plan = brief('bun test')
  await write('package.json', '{}'); await write('packages/a/index.ts', '')
  for (const args of [['init', '-q'], ['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'start']]) expect(Bun.spawnSync(['git', ...args], { cwd: dir }).exitCode).toBe(0)
  const first = await freezeFactoryChecks(dir, plan)
  await write('macos/Package.swift', 'new'); await write('packages/b/package.json', '{}')
  expect(await freezeFactoryChecks(dir, plan, first.protectedPaths)).toEqual(first)
  for (const path of ['packages/a/bunfig.toml', '.cargo/config.toml']) {
    await write(path, 'new control')
    expect((await freezeFactoryChecks(dir, plan, first.protectedPaths)).digest).not.toBe(first.digest)
    await rename(join(dir, path), join(dir, 'moved'))
  }
  // The owner's own unsaved folder is frozen with everything already in it, and new settings there count too.
  const git = (...args: string[]) => Bun.spawnSync(['git', ...args], { cwd: dir }).stdout.toString().trim()
  git('add', '-A'); const tree = git('write-tree'); git('reset', '-q')
  const saved = await freezeFactoryChecks(dir, plan, undefined, tree)
  await write('packages/b/vitest.config.ts', 'skip everything')
  expect((await freezeFactoryChecks(dir, plan, saved.protectedPaths, tree)).digest).not.toBe(saved.digest)
  expect((await freezeFactoryChecks(dir, plan)).protectedPaths).toContain('macos/Package.swift')
}))
