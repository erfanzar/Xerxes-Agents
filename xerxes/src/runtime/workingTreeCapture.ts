// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { realpath, unlink } from 'node:fs/promises'
import { join } from 'node:path'

export type CaptureGit = (args: readonly string[], directory: string, environment?: Record<string, string>, raw?: boolean) => Promise<string>

/** Snapshot nested repositories as ordinary files, never share their Git directories. */
export async function captureWorkingTree(options: {
  git: CaptureGit; directory: string; indexDirectory: string; base: string
  importObjects: (directory: string, tree: string, destination: string) => Promise<void>; depth?: number
}): Promise<{ tree: string; flattened: boolean }> {
  const { git, directory, indexDirectory, base, importObjects, depth = 0 } = options
  if (depth > 16) throw new Error('Nested repository capture exceeds 16 levels')
  const index = join(indexDirectory, `${crypto.randomUUID()}.capture-index`), env = { GIT_INDEX_FILE: index }
  const run = (args: readonly string[]) => git(args, directory, env)
  try {
    await run(['read-tree', base]); await run(['add', '-A', '--', '.'])
    const snapshot = await run(['write-tree'])
    const links = (await git(['ls-tree', '-r', '-z', snapshot], directory, {}, true))
      .split('\0').filter(e => e.startsWith('160000 ')).map(e => e.slice(e.indexOf('\t') + 1))
    await run(['diff', '--quiet', '--ignore-submodules=dirty', '--'])
    if (await run(['ls-files', '--others', '--exclude-standard'])) throw new Error('Working tree changed during capture; retry when edits settle')
    for (const path of links) {
      const nested = join(directory, path)
      if (await realpath(nested) !== nested || await git(['rev-parse', '--show-toplevel'], nested) !== nested) {
        throw new Error(`Initialize the nested repository at ${path} before capturing this workspace`)
      }
      const child = await captureWorkingTree({ ...options, directory: nested, base: await git(['rev-parse', 'HEAD'], nested), depth: depth + 1 })
      await importObjects(nested, child.tree, directory)
      await run(['update-index', '--force-remove', '--', path]); await run(['read-tree', `--prefix=${path}/`, child.tree])
    }
    if (await git(['rev-parse', 'HEAD'], directory) !== base) throw new Error('HEAD changed during working-tree capture; retry when edits settle')
    const tree = await run(['write-tree'])
    await run(['read-tree', snapshot]); await run(['add', '-A', '--', '.'])
    if (await run(['write-tree']) !== snapshot) throw new Error('Working tree changed during capture; retry when edits settle')
    return { tree, flattened: links.length > 0 }
  } finally {
    await unlink(index).catch(e => { if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e })
  }
}
