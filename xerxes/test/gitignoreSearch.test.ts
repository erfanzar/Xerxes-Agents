// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { GLOB_TOOL_DEFINITION, GREP_TOOL_DEFINITION, globFiles, grepFiles } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { withTempDir, withTempWorkspace } from './support/tempWorkspace.js'

const inWs = (run: (ws: string, paths: WorkspacePathResolver) => Promise<void>, repo = true) =>
  withTempWorkspace(async ({ dir, paths }) => { if (repo) await mkdir(join(dir, '.git')); await run(dir, paths) }, 'xerxes-ignore-search-')

const files = async (ws: string, names: readonly string[]) => { for (const n of names) await Bun.write(join(ws, n), 'search-needle\n') }

async function vis(paths: WorkspacePathResolver, visible: readonly string[], ignored: readonly string[], opts: { path?: string; include_ignored?: boolean } = {}): Promise<void> {
  const globbed = await globFiles({ pattern: '**/*', include_hidden: true, ...opts }, paths)
  const grepped = (await grepFiles({ pattern: 'search-needle', ...opts }, paths)).split('\n')
  for (const n of visible) { expect(globbed).toContain(n); expect(grepped).toContain(n) }
  for (const n of ignored) { expect(globbed).not.toContain(n); expect(grepped).not.toContain(n) }
}

test('both search schemas expose include_ignored with a false default', () => {
  for (const def of [GLOB_TOOL_DEFINITION, GREP_TOOL_DEFINITION]) {
    expect(def.function.parameters).toMatchObject({ properties: { include_ignored: { type: 'boolean', default: false } } })
    expect(def.function.description).not.toContain('.gitignore is not honored')
  }
})

test('ignored dependency/build directories are pruned by default and restored by include_ignored', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'node_modules/\nbuild/\n')
  await files(ws, ['src/main.txt', 'node_modules/dependency.txt', 'build/output.txt', '.git/internal.txt'])
  await vis(paths, ['src/main.txt'], ['node_modules/dependency.txt', 'build/output.txt', '.git/internal.txt'])
  expect(await globFiles({ pattern: '**/*' }, paths)).not.toContain('node_modules')
  await vis(paths, ['src/main.txt', 'node_modules/dependency.txt', 'build/output.txt'], ['.git/internal.txt'], { include_ignored: true })
}))

test('nested .gitignore files are relative to their own directory and override parent patterns', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), '*.txt\n')
  await Bun.write(join(ws, 'src/.gitignore'), '!keep.txt\n/only-here.txt\n')
  await files(ws, ['root.txt', 'src/keep.txt', 'src/only-here.txt', 'src/deep/keep.txt', 'other/keep.txt'])
  await vis(paths, ['src/keep.txt', 'src/deep/keep.txt'], ['root.txt', 'src/only-here.txt', 'other/keep.txt'])
  await vis(paths, ['src/keep.txt', 'src/deep/keep.txt'], ['src/only-here.txt'], { path: 'src' })
}))

test('negation uses the last matching rule but cannot re-include a child of an excluded directory', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'cache/*\n!cache/keep.txt\nblocked/\n!blocked/keep.txt\n*.log.txt\n!keep.log.txt\nagain.log.txt\n')
  await Bun.write(join(ws, 'blocked/.gitignore'), '!keep.txt\n')
  await files(ws, ['cache/keep.txt', 'cache/drop.txt', 'blocked/keep.txt', 'keep.log.txt', 'again.log.txt'])
  await vis(paths, ['cache/keep.txt', 'keep.log.txt'], ['cache/drop.txt', 'blocked/keep.txt', 'again.log.txt'])
  await vis(paths, [], ['blocked/keep.txt'], { path: 'blocked' })
  expect(await grepFiles({ pattern: 'search-needle', path: 'blocked/keep.txt' }, paths)).toBe('No matches found.')
  expect(await grepFiles({ pattern: 'search-needle', path: 'blocked/keep.txt', include_ignored: true }, paths)).toBe('blocked/keep.txt')
}))

test('re-including a parent directory makes subsequent child negations effective', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'blocked/\n!blocked/\nblocked/*\n!blocked/keep.txt\n')
  await files(ws, ['blocked/keep.txt', 'blocked/drop.txt'])
  await vis(paths, ['blocked/keep.txt'], ['blocked/drop.txt'])
}))

test('leading or middle slashes anchor rules while basename rules apply at any depth', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), '/root.txt\nloose.txt\nassets/fixed.txt\n')
  await files(ws, ['root.txt', 'deep/root.txt', 'loose.txt', 'deep/loose.txt', 'assets/fixed.txt', 'deep/assets/fixed.txt'])
  await vis(paths, ['deep/root.txt', 'deep/assets/fixed.txt'], ['root.txt', 'loose.txt', 'deep/loose.txt', 'assets/fixed.txt'])
}))

test('directory-only rules do not exclude a regular file with the same basename', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'artifact/\n')
  await files(ws, ['artifact', 'other/artifact/output.txt', 'other/visible.txt'])
  await vis(paths, ['artifact', 'other/visible.txt'], ['other/artifact/output.txt'])
}))

test('.git/info/exclude applies below .gitignore in precedence', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.git/info/exclude'), '*.txt\n')
  await Bun.write(join(ws, '.gitignore'), '!keep.txt\n')
  await files(ws, ['drop.txt', 'deep/drop.txt', 'keep.txt'])
  await vis(paths, ['keep.txt'], ['drop.txt', 'deep/drop.txt'])
}))

test('a .git file identifies a work tree and reads an in-workspace gitdir exclude file', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'tree/.git'), 'gitdir: ../metadata\n')
  await Bun.write(join(ws, 'metadata/info/exclude'), 'excluded.txt\n')
  await Bun.write(join(ws, 'tree/.gitignore'), 'ignored.txt\n')
  await files(ws, ['tree/visible.txt', 'tree/ignored.txt', 'tree/excluded.txt'])
  await vis(paths, ['tree/visible.txt'], ['tree/ignored.txt', 'tree/excluded.txt'], { path: 'tree' })
}, false))

test('without a repository .gitignore files do not change either search', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'build/\n*.txt\n')
  await files(ws, ['build/output.txt', 'visible.txt'])
  await vis(paths, ['build/output.txt', 'visible.txt'], [])
}, false))

test('wildcards cover *, ?, ranges, negated classes, and globstars at all three positions', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'star*.txt\nsingle?.txt\nrange[0-2].txt\nnegated[!a].txt\n**/leaf.txt\ntree/**\na/**/z.txt')
  const ignored = ['star.txt', 'star-more.txt', 'single1.txt', 'range2.txt', 'negatedb.txt', 'leaf.txt', 'deep/leaf.txt', 'tree/a.txt', 'tree/deep/b.txt', 'a/z.txt', 'a/b/c/z.txt']
  const visible = ['single12.txt', 'range3.txt', 'negateda.txt', 'deep/visible.txt', 'other/a/z.txt']
  await files(ws, [...ignored, ...visible])
  await vis(paths, visible, ignored)
  expect(await globFiles({ pattern: 'tree', include_hidden: true }, paths)).toEqual(['tree'])
}))

test('comments, CRLF, escaped leading symbols, escaped wildcards, and trailing spaces follow gitignore syntax', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), '\r\n# comment\r\nignored.txt   \r\n\\#literal.txt\r\n\\!literal.txt\r\nliteral\\*.txt\r\ntrailing.txt\\ \r\n')
  const ignored = ['ignored.txt', '#literal.txt', '!literal.txt', 'literal*.txt', 'trailing.txt ']
  const visible = ['comment', 'literal-other.txt', 'trailing.txt', 'ignored.txt ']
  await files(ws, [...ignored, ...visible])
  await vis(paths, visible, ignored)
}))

test('ignore-file and gitdir symlinks cannot cause reads outside the workspace', () => inWs(async (ws, paths) => withTempDir(async outside => {
  await Bun.write(join(outside, 'rules'), '*\n')
  await symlink(join(outside, 'rules'), join(ws, '.gitignore'))
  await symlink(outside, join(ws, '.git/info'))
  await files(ws, ['visible.txt'])
  await vis(paths, ['visible.txt'], [])
  await expect(globFiles({ pattern: '**/*', path: '../' }, paths)).rejects.toThrow('escapes workspace')
  await expect(grepFiles({ pattern: 'x', path: outside }, paths)).rejects.toThrow('escapes workspace')
}, 'xerxes-ignore-outside-')))

test('ignore caches last for only one search, so changed rules affect the next walk', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'target.txt\n')
  await files(ws, ['target.txt']); await vis(paths, [], ['target.txt'])
  await Bun.write(join(ws, '.gitignore'), ''); await vis(paths, ['target.txt'], [])
}))

test('Bun glob syntax, directory matches, hidden filtering, symlinks, and result limits are preserved', () => inWs(async (ws, paths) => {
  await files(ws, ['src/a.txt', 'src/b.md', '.hidden.txt', '.hidden/deep.txt'])
  await symlink(join(ws, 'src'), join(ws, 'linked'))
  expect(await globFiles({ pattern: 'src/*.{txt,md}' }, paths)).toEqual(['src/a.txt', 'src/b.md'])
  expect(await globFiles({ pattern: 'src/' }, paths)).toEqual(['src'])
  expect(await globFiles({ pattern: '.hidden.txt' }, paths)).toEqual(['.hidden.txt'])
  expect(await globFiles({ pattern: '**/*.txt' }, paths)).toEqual(['src/a.txt'])
  expect(await globFiles({ pattern: '**/*.txt', include_hidden: true }, paths)).toEqual(['.hidden.txt', '.hidden/deep.txt', 'src/a.txt'])
  expect(await grepFiles({ pattern: 'search-needle' }, paths)).toBe('src/a.txt\nsrc/b.md')
  expect(await globFiles({ pattern: '**/*', max_results: 1 }, paths)).toHaveLength(2)
  expect(await grepFiles({ pattern: 'search-needle', max_results: 1 }, paths)).toContain('result limit reached')
}))

test('literal hidden prefixes do not opt wildcards into hidden descendants or bypass exclusions', () => inWs(async (ws, paths) => withTempDir(async outside => {
  await Bun.write(join(ws, '.gitignore'), '.ignored/\n.hidden/drop.txt\n')
  await files(ws, ['.hidden/keep.txt', '.hidden/drop.txt', '.hidden/.private.txt', '.hidden/.nested/file.txt', '.hidden/.git/config', '.ignored/file.txt'])
  await symlink(outside, join(ws, '.hidden/link'))
  await symlink(join(ws, '.hidden/.private.txt'), join(ws, '.hidden/alias'))
  await symlink(join(ws, '.hidden/drop.txt'), join(ws, '.hidden/ignored-alias'))
  const native = (pattern: string) => [...new Bun.Glob(pattern).scanSync({ cwd: ws, dot: false })]
  expect(await globFiles({ pattern: '.hidden/**' }, paths)).toEqual(native('.hidden/**').filter(name => name === '.hidden/keep.txt'))
  expect(await globFiles({ pattern: '.hidden/.nested/*' }, paths)).toEqual(native('.hidden/.nested/*'))
  expect(await globFiles({ pattern: '.hidden/.git/*', include_hidden: true }, paths)).toEqual([])
  expect(await globFiles({ pattern: '.ignored/*' }, paths)).toEqual([])
  expect(await globFiles({ pattern: '*/keep.txt' }, paths)).toEqual([])
})))

test('the ignore-aware walk retains Bun glob matching when there are no ignore rules', () => inWs(async (ws, paths) => {
  await files(ws, ['src/a.txt', 'src/b.md', 'src/deep/c.txt', 'src/.hidden.txt', 'other/b.txt', '.hidden.txt', '.hidden/deep.txt'])
  await files(ws, ['.hidden/.private.txt', 'src/.hidden/also.txt', '.hidden/.hidden.txt'])
  const patterns = [
    '**/*', '**/*.txt', '**/{a,b}.txt', '{src,other}/**/*.txt', '**/', '*', 'src/', 'src', 'src/*', 'src/**', 'src/**/', './src/*.txt',
    '.hidden.txt', '.hidden/*', '.hidden/deep.txt', './.hidden/**/*.txt', 'src/.hidden/*', '**/.hidden/*', '**/.hidden.txt', 'src/.*',
    '*/.hidden.txt', 'src/.hidden.txt', '**/{a,.hidden}.txt',
    'src/{a,b}.*', '!src', 'src/[ab].txt',
  ]
  for (const include_hidden of [false, true]) {
    for (const pattern of patterns) {
      expect({ pattern, include_hidden, matches: await globFiles({ pattern, include_hidden }, paths) })
        .toEqual({ pattern, include_hidden, matches: await globFiles({ pattern, include_hidden, include_ignored: true }, paths) })
    }
  }
}))

test('repository discovery and ignore-file reads stop at the workspace boundary', () => inWs(async ws => {
  await Bun.write(join(ws, '.gitignore'), '*.txt\n')
  await Bun.write(join(ws, 'inner/.gitignore'), '*.txt\n')
  await files(ws, ['inner/visible.txt'])
  await vis(new WorkspacePathResolver(join(ws, 'inner')), ['visible.txt'], [])
}))

test('a nested worktree marker takes precedence over the enclosing repository', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), '*.txt\n')
  await mkdir(join(ws, 'nested/.git'), { recursive: true })
  await Bun.write(join(ws, 'nested/.gitignore'), 'drop.txt\n')
  await files(ws, ['nested/keep.txt', 'nested/drop.txt'])
  await vis(paths, ['nested/keep.txt'], ['nested/drop.txt'], { path: 'nested' })
}))

test('linked worktrees use a workspace-contained common directory for info/exclude', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'tree/.git'), 'gitdir: ../metadata/worktrees/tree\n')
  await Bun.write(join(ws, 'metadata/worktrees/tree/commondir'), '../..\n')
  await Bun.write(join(ws, 'metadata/info/exclude'), 'drop.txt\n')
  await files(ws, ['tree/keep.txt', 'tree/drop.txt'])
  await vis(paths, ['tree/keep.txt'], ['tree/drop.txt'], { path: 'tree' })
}, false))

test('bracket classes include literal closing brackets, ranges, and POSIX ASCII classes', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'class[[:digit:]].txt\nclosing[]a].txt\nrange[a-c].txt\ndescending[z-a].txt\n')
  await files(ws, ['class1.txt', 'classa.txt', 'closing].txt', 'closinga.txt', 'closingb.txt', 'rangeb.txt', 'rangez.txt', 'descendingz.txt', 'descendinga.txt'])
  await vis(paths, ['classa.txt', 'closingb.txt', 'rangez.txt', 'descendinga.txt'], ['class1.txt', 'closing].txt', 'closinga.txt', 'rangeb.txt', 'descendingz.txt'])
}))

test('git wildcards count UTF-8 bytes while non-ASCII literal patterns still match', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, '.gitignore'), 'single?.txt\ntwo??.txt\nliteralé.txt\nclass[é].txt\n')
  await files(ws, ['singleé.txt', 'singlea.txt', 'twoé.txt', 'literalé.txt', 'classé.txt'])
  await vis(paths, ['singleé.txt', 'classé.txt'], ['singlea.txt', 'twoé.txt', 'literalé.txt'])
}))

test('GrepTool searches files larger than the former 1 MB ceiling and still skips binary files', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'large.txt'), 'x'.repeat(2_000_000) + '\nsearch-needle\n')
  await Bun.write(join(ws, 'binary.txt'), 'search-needle\0\n')
  expect(await grepFiles({ pattern: 'search-needle', output_mode: 'content' }, paths)).toBe('large.txt:2:search-needle')
}))

test('GrepTool reports the count and byte limit for oversized skips even when no files match', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'huge.txt'), 'x'.repeat(8_388_609))
  await Bun.write(join(ws, 'huge2.txt'), 'x'.repeat(8_388_609))
  const noMatches = await grepFiles({ pattern: 'absent' }, paths)
  expect(noMatches).toContain('No matches found.'); expect(noMatches).toContain('Skipped 2 files'); expect(noMatches).toContain('8388608-byte')
  await files(ws, ['visible.txt'])
  const matches = await grepFiles({ pattern: 'search-needle' }, paths)
  expect(matches).toContain('visible.txt'); expect(matches).toContain('Skipped 2 files')
  expect(await grepFiles({ pattern: 'absent', path: 'huge.txt' }, paths)).toContain('Skipped 1 file')
}))
