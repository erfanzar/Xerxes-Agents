// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterAll, afterEach, expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { appendFile, cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { GitScm, assertScmPath, cleanCommitMessage, commitMessagePrompt, parseNumstat, parseScmStatus } from '../src/workspace/gitScm.js'
import { makeTempDir, runTestGit } from './support/tempWorkspace.js'

const dirs: string[] = []
let unbornTemplate: string | undefined
afterEach(async () => { await Promise.all(dirs.splice(0).map(d => rm(d, { recursive: true, force: true }))) })
afterAll(async () => { if (unbornTemplate) await rm(unbornTemplate, { recursive: true, force: true }) })

const git = (cwd: string, ...args: string[]) => runTestGit(cwd, args)

async function repo(): Promise<string> {
  if (!unbornTemplate) {
    unbornTemplate = await makeTempDir('xr-scm-tpl-')
    await git(unbornTemplate, 'init', '-q', '-b', 'main')
    await appendFile(join(unbornTemplate, '.git', 'config'), '\n[user]\n\tname = Test\n\temail = test@example.com\n[commit]\n\tgpgsign = false\n')
  }
  const dir = await makeTempDir('xr-scm-')
  dirs.push(dir)
  await cp(unbornTemplate, dir, { recursive: true })
  return dir
}

test('porcelain v2 parsing splits index from worktree and keeps paths with spaces intact', () => {
  const out = [
    '# branch.oid 1234567890abcdef', '# branch.head feature/login', '# branch.upstream origin/feature/login', '# branch.ab +2 -1',
    '1 M. N... 100644 100644 100644 aaa bbb src/staged only.ts', '1 .M N... 100644 100644 100644 aaa aaa src/unstaged.ts',
    '1 MM N... 100644 100644 100644 aaa bbb both.ts', '2 R. N... 100644 100644 100644 aaa aaa R100 new name.ts', 'old name.ts',
    'u UU N... 100644 100644 100644 100644 a b c conflict.ts', '? fresh file.md', '! ignored.log', '',
  ].join('\0')
  const s = parseScmStatus(out, '/repo')
  expect(s).toMatchObject({ branch: 'feature/login', detached: false, hasHead: true, upstream: 'origin/feature/login', ahead: 2, behind: 1, truncated: false })
  expect(s.staged).toEqual([{ path: 'src/staged only.ts', status: 'M' }, { path: 'both.ts', status: 'M' }, { path: 'new name.ts', status: 'R', origPath: 'old name.ts' }])
  expect(s.unstaged).toEqual([{ path: 'src/unstaged.ts', status: 'M' }, { path: 'both.ts', status: 'M' }])
  expect(s.conflicts).toEqual([{ path: 'conflict.ts', status: 'U' }])
  expect(s.untracked).toEqual([{ path: 'fresh file.md', status: '?' }])
})

test('an unborn branch and a detached head are reported as such', () => {
  expect(parseScmStatus('# branch.oid (initial)\0# branch.head main\0', '/r')).toMatchObject({ hasHead: false, branch: 'main', detached: false })
  expect(parseScmStatus('# branch.oid abc\0# branch.head (detached)\0', '/r')).toMatchObject({ branch: null, detached: true })
})

test('groups beyond the render budget keep exact counts', () => {
  const s = parseScmStatus(Array.from({ length: 5 }, (_, i) => `? f${i}.txt`).join('\0'), '/r', 2)
  expect(s.untracked).toHaveLength(2)
  expect(s.counts.untracked).toBe(5)
  expect(s.truncated).toBe(true)
})

test('paths must stay inside the repository', () => {
  for (const bad of ['', '/etc/passwd', '../x', 'a/../../x', 'C:\\x', 'a\nb', 'a\0b']) expect(() => assertScmPath(bad)).toThrow()
  expect(assertScmPath('src/a b.ts')).toBe('src/a b.ts')
})

test('a directory outside any repository opens as null', async () => {
  const dir = await makeTempDir('xr-scm-none-')
  dirs.push(dir)
  expect(await GitScm.open(dir)).toBeNull()
})

test('stage, unstage, discard and commit round-trip against a real repository', async () => {
  const dir = await repo()
  await Promise.all([writeFile(join(dir, 'a.ts'), 'one\n'), writeFile(join(dir, '*.ts'), 'literal star\n'), mkdir(join(dir, 'sub'))])
  const scm = (await GitScm.open(join(dir, 'sub')))!
  expect(scm.root.endsWith(dir.split('/').pop()!)).toBe(true)

  let s = await scm.status()
  expect(s.hasHead).toBe(false)
  expect(s.untracked.map(f => f.path).sort()).toEqual(['*.ts', 'a.ts'])

  await scm.stage(['*.ts'])
  expect((await scm.status()).staged.map(f => f.path)).toEqual(['*.ts'])
  await scm.unstage(['*.ts'])
  expect((await scm.status()).staged).toEqual([])

  await scm.stageAll()
  expect((await scm.commit('Add files')).subject).toBe('Add files')
  s = await scm.status()
  expect(s.hasHead).toBe(true)
  expect(s.counts).toEqual({ staged: 0, unstaged: 0, untracked: 0, conflicts: 0 })

  await writeFile(join(dir, 'a.ts'), 'one\ntwo\n')
  await scm.stage(['a.ts'])
  await writeFile(join(dir, 'a.ts'), 'one\ntwo\nthree\n')
  s = await scm.status()
  expect(s.staged).toEqual([{ path: 'a.ts', status: 'M' }])
  expect(s.unstaged).toEqual([{ path: 'a.ts', status: 'M' }])
  expect((await scm.diff('a.ts', { staged: true })).lines.filter(l => l.kind === 'add').map(l => l.text)).toEqual(['+two'])
  expect((await scm.diff('a.ts')).lines.filter(l => l.kind === 'add').map(l => l.text)).toEqual(['+three'])

  await writeFile(join(dir, 'scratch.txt'), 'temp\n')
  await scm.discard(['a.ts', 'scratch.txt'])
  expect(await readFile(join(dir, 'a.ts'), 'utf8')).toBe('one\ntwo\n')
  expect(existsSync(join(dir, 'scratch.txt'))).toBe(false)
  s = await scm.status()
  expect(s.staged).toEqual([{ path: 'a.ts', status: 'M' }])
  expect(s.unstaged).toEqual([])

  const ctx = await scm.commitContext()
  expect(ctx.diff).toContain('+two')
  expect(ctx.files).toBe('M\ta.ts')
  expect(ctx.recentSubjects).toEqual(['Add files'])

  await expect(scm.commit('   ')).rejects.toThrow('commit message')
  const second = await scm.commit('Extend a')
  expect((await scm.log()).map(c => c.subject)).toEqual(['Extend a', 'Add files'])
  expect(second.short.length).toBeGreaterThan(3)
})

test('untracked files diff against nothing, and concurrent mutations do not collide on the index lock', async () => {
  const dir = await repo()
  await writeFile(join(dir, 'base.txt'), 'x\n')
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'base')
  const scm = (await GitScm.open(dir))!
  const names = Array.from({ length: 12 }, (_, i) => `f${i}.txt`)
  await Promise.all(names.map(n => writeFile(join(dir, n), `${n}\n`)))
  expect((await scm.diff('f0.txt', { untracked: true })).lines.some(l => l.kind === 'add' && l.text === '+f0.txt')).toBe(true)
  await Promise.all(names.map(n => scm.stage([n])))
  expect((await scm.status()).counts.staged).toBe(12)
})

test('branches: create, list, switch; push sets an upstream on first push; pull fast-forwards', async () => {
  const dir = await repo(), remote = await makeTempDir('xr-scm-remote-'), other = await makeTempDir('xr-scm-other-')
  dirs.push(remote, other)
  await git(remote, 'init', '-q', '--bare', '-b', 'main')
  await writeFile(join(dir, 'r.txt'), 'r\n')
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'root')
  const scm = (await GitScm.open(dir))!

  await expect(scm.push()).rejects.toThrow('no remote')
  await git(dir, 'remote', 'add', 'origin', remote)
  await expect(scm.switchBranch('bad..name', { create: true })).rejects.toThrow('not a valid branch name')
  await scm.switchBranch('feature', { create: true })
  const branches = await scm.branches()
  expect(branches.find(b => b.current)?.name).toBe('feature')
  expect(branches.map(b => b.name).sort()).toEqual(['feature', 'main'])

  await scm.push()
  expect(await scm.status()).toMatchObject({ upstream: 'origin/feature', ahead: 0 })

  await git(other, 'clone', '-q', '-b', 'feature', remote, '.')
  await writeFile(join(other, 'o.txt'), 'o\n')
  await git(other, 'add', '.')
  await git(other, 'commit', '-q', '-m', 'from elsewhere')
  await git(other, 'push', '-q')
  await scm.fetch()
  expect((await scm.status()).behind).toBe(1)
  await scm.pull()
  expect((await scm.status()).behind).toBe(0)
  expect((await scm.log(1))[0]?.subject).toBe('from elsewhere')

  await scm.switchBranch('main')
  expect((await scm.branches()).find(b => b.current)?.name).toBe('main')
})

test('the commit-message prompt carries the house style, and replies are unwrapped', () => {
  const prompt = commitMessagePrompt({ stat: ' a.ts | 2 +-', files: 'M\ta.ts\nD\told.ts', diff: '+x', truncated: true, recentSubjects: ['fix(ui): align rows', 'feat(daemon): add git'] })
  for (const s of ['- fix(ui): align rows', 'Diff (truncated', 'Changed files (name-status; everything this commit will include):\nM\ta.ts\nD\told.ts', 'bulleted list', 'Only a truly trivial one-line change may omit the body']) expect(prompt).toContain(s)
  expect(cleanCommitMessage('```\nfix(ui): tidy\n\nBody.\n```')).toBe('fix(ui): tidy\n\nBody.')
  expect(cleanCommitMessage('Commit message: "Add git panel"')).toBe('Add git panel')
  expect(cleanCommitMessage('Fix "quoted" thing')).toBe('Fix "quoted" thing')
})

test("a commit opens to its message and changed files, and each file shows that commit's diff", async () => {
  const dir = await repo()
  await Promise.all([writeFile(join(dir, 'keep.ts'), 'one\n'), writeFile(join(dir, 'old name.ts'), 'a\nb\nc\nd\ne\nf\n')])
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'root')
  await Promise.all([writeFile(join(dir, 'keep.ts'), 'one\ntwo\n'), writeFile(join(dir, 'fresh.md'), 'hi\n')])
  await git(dir, 'mv', 'old name.ts', 'new name.ts')
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'Rework files', '-m', 'Why: tidy the layout.')
  const scm = (await GitScm.open(dir))!
  const [head, root] = await scm.log(2)
  const shown = await scm.showCommit(head!.short)
  expect(shown.commit).toMatchObject({ subject: 'Rework files', body: 'Why: tidy the layout.', parents: 1 })
  expect(shown.files).toEqual(expect.arrayContaining([{ path: 'keep.ts', status: 'M' }, { path: 'fresh.md', status: 'A' }, { path: 'new name.ts', origPath: 'old name.ts', status: 'R' }]))
  expect((await scm.commitDiff(head!.hash, 'keep.ts')).lines.filter(l => l.kind === 'add').map(l => l.text)).toEqual(['+two'])
  expect((await scm.showCommit(root!.hash)).files.map(f => f.path).sort()).toEqual(['keep.ts', 'old name.ts'])
  await expect(scm.showCommit('HEAD~1')).rejects.toThrow('hash')
  await expect(scm.showCommit('--output=/tmp/x')).rejects.toThrow('hash')
})

test('generate and commit cover every change — unstaged and new files too — but never ignored ones', async () => {
  const dir = await repo()
  await Promise.all([writeFile(join(dir, '.gitignore'), '*.log\n'), writeFile(join(dir, 'tracked.ts'), 'one\n'), writeFile(join(dir, 'gone.ts'), 'bye\n')])
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'base')
  await Promise.all([writeFile(join(dir, 'tracked.ts'), 'one\ntwo\n'), rm(join(dir, 'gone.ts')), writeFile(join(dir, 'new.md'), '# fresh\n'), writeFile(join(dir, 'debug.log'), 'noise\n')])
  const scm = (await GitScm.open(dir))!

  const ctx = await scm.commitContext()
  expect(ctx.files.split('\n').sort()).toEqual(['A\tnew.md', 'D\tgone.ts', 'M\ttracked.ts'])
  expect(ctx.diff).toContain('+two')
  expect(ctx.diff).toContain('+# fresh')
  expect(ctx.diff).not.toContain('noise')
  expect((await scm.status()).counts.staged).toBe(0)

  expect((await scm.commit('Everything at once', { all: true })).subject).toBe('Everything at once')
  expect((await scm.status()).counts).toEqual({ staged: 0, unstaged: 0, untracked: 0, conflicts: 0 })
  expect((await git(dir, 'ls-files')).split('\n').filter(Boolean).sort()).toEqual(['.gitignore', 'new.md', 'tracked.ts'])
})

test('the base comparison counts branch commits and uncommitted edits, not later work on the remote default branch', async () => {
  const dir = await repo(), remote = await makeTempDir('xr-scm-base-')
  dirs.push(remote)
  const scm = (await GitScm.open(dir))!
  expect(await scm.baseDiff()).toBeNull()
  await git(remote, 'init', '-q', '--bare', '-b', 'main')
  await writeFile(join(dir, 'a.ts'), 'one\ntwo\n')
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'root')
  expect(await scm.baseDiff()).toBeNull()
  await git(dir, 'remote', 'add', 'origin', remote)
  await git(dir, 'push', '-q', '-u', 'origin', 'main')
  await scm.switchBranch('feature', { create: true })
  expect(await scm.baseDiff()).toEqual({ base: 'origin/main', added: 0, removed: 0 })
  await writeFile(join(dir, 'a.ts'), 'one\n2\nthree\n')
  await git(dir, 'commit', '-qam', 'edit')
  await writeFile(join(dir, 'a.ts'), 'one\n2\nthree\nfour\n')
  expect(await scm.baseDiff()).toEqual({ base: 'origin/main', added: 3, removed: 1 })

  await git(dir, 'stash', '-q')
  await scm.switchBranch('main')
  await writeFile(join(dir, 'later.ts'), 'x\ny\n')
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'later')
  await git(dir, 'push', '-q')
  await scm.switchBranch('feature')
  expect(await scm.baseDiff()).toEqual({ base: 'origin/main', added: 2, removed: 1 })
})

test('status totals the lines changed against HEAD, staged and unstaged, and none before a first commit', async () => {
  const dir = await repo()
  await writeFile(join(dir, 'a.ts'), 'one\ntwo\nthree\n')
  const scm = (await GitScm.open(dir))!
  expect((await scm.status()).lines).toBeUndefined()
  await git(dir, 'add', '.')
  await git(dir, 'commit', '-q', '-m', 'init')
  expect((await scm.status()).lines).toEqual({ added: 0, removed: 0 })
  await writeFile(join(dir, 'a.ts'), 'one\n2\nthree\nfour\n')
  await git(dir, 'add', 'a.ts')
  await writeFile(join(dir, 'a.ts'), 'one\n2\nthree\nfour\nfive\n')
  expect((await scm.status()).lines).toEqual({ added: 3, removed: 1 })
  expect(parseNumstat('4\t1\ta.ts\0-\t-\timg.png\0')).toEqual({ added: 4, removed: 1 })
})

test('switching local branches keeps conflicting edits and leaves the original branch selected', async () => {
  const dir = await repo(), file = join(dir, 'work.txt')
  await writeFile(file, 'original\n')
  await git(dir, 'add', 'work.txt')
  await git(dir, 'commit', '-qm', 'initial')
  const scm = (await GitScm.open(dir))!
  await scm.switchBranch('topic/branch', { create: true })
  await writeFile(file, 'topic\n')
  await git(dir, 'commit', '-qam', 'topic')
  await scm.switchBranch('main')
  expect((await scm.status()).branch).toBe('main')
  await writeFile(file, 'unsaved changes\n')
  await expect(scm.switchBranch('topic/branch')).rejects.toThrow()
  expect((await scm.branches()).find(b => b.current)?.name).toBe('main')
  expect(await readFile(file, 'utf8')).toBe('unsaved changes\n')
})
