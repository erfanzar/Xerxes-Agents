// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { access, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  API_DOCS_MANIFEST_FILE, ApiDocsGenerationError, discoverTypeScriptModules,
  extractTypeScriptExports, formatTypeScriptSources, generateTypeScriptApiDocs,
} from '../src/maintenance/apiDocsGenerator.js'
import { withTempDir } from './support/tempWorkspace.js'

async function writeSource(root: string, rel: string, content: string): Promise<void> {
  const p = join(root, rel)
  await mkdir(join(p, '..'), { recursive: true })
  await writeFile(p, content, 'utf8')
}

test('TypeScript API docs discover modules, extract exports, and write deterministic nested indexes', () => withTempDir(async root => {
  const src = join(root, 'source'), out = join(root, 'generated-docs')
  await Promise.all([
    writeSource(src, 'index.ts', "/** Runtime entrypoint. */\nexport { child } from './feature/child.js'\nexport type { Child } from './feature/child.js'\n"),
    writeSource(src, 'feature/child.ts', "/** Contract exposed by the feature module. */\nexport interface Child {\n  readonly name: string\n}\n\n/** Construct the default child. */\nexport const child: Child = { name: 'xerxes' }\n\nconst privateValue = 1\n"),
    writeSource(src, 'feature/nested/view.tsx', '/** Render a feature view. */\nexport function View(): string { return "view" }\n'),
    writeSource(src, 'feature/ignored.d.ts', 'export interface Ignored { readonly value: string }\n'),
    writeSource(src, 'node_modules/foreign.ts', 'export const foreign = true\n'),
  ])

  const discovered = await discoverTypeScriptModules(src, '@test/runtime')
  expect(discovered.map(m => m.sourceRelativePath)).toEqual(['feature/child.ts', 'feature/nested/view.tsx', 'index.ts'])
  expect(discovered.map(m => m.documentationPath)).toEqual(['feature/child.md', 'feature/nested/view.md', 'index.api.md'])
  expect(discovered.at(-1)).toMatchObject({ moduleName: '@test/runtime' })

  const res = await generateTypeScriptApiDocs({ outputDirectory: out, packageName: '@test/runtime', sourceDirectory: src })
  expect(res.changed).toBeTrue()
  expect(res.modules).toHaveLength(3)
  expect(res.changes.filter(c => c.action === 'created')).toHaveLength(7)

  const rootIndex = await readFile(join(out, 'index.md'), 'utf8')
  for (const s of ['# @test/runtime API Reference', '[`feature`](feature/index.md)', '[`@test/runtime`](index.api.md)']) expect(rootIndex).toContain(s)

  const featIndex = await readFile(join(out, 'feature', 'index.md'), 'utf8')
  expect(featIndex.indexOf('## Packages')).toBeLessThan(featIndex.indexOf('## Modules'))
  expect(featIndex).toContain('[`nested`](nested/index.md)')
  expect(featIndex).toContain('[`@test/runtime/feature/child`](child.md)')

  const childPage = await readFile(join(out, 'feature', 'child.md'), 'utf8')
  for (const s of ['Contract exposed by the feature module.', '### `Child` (interface)', '### `child` (const)']) expect(childPage).toContain(s)
  expect(childPage).not.toContain('privateValue')

  const manifest = JSON.parse(await readFile(join(out, API_DOCS_MANIFEST_FILE), 'utf8')) as { files: string[] }
  expect(manifest.files).toEqual(['feature/child.md', 'feature/index.md', 'feature/nested/index.md', 'feature/nested/view.md', 'index.api.md', 'index.md'])
}, 'xerxes-typescript-api-docs-'))

test('dry runs identify only manifest-owned stale pages and leave handwritten output untouched', () => withTempDir(async root => {
  const src = join(root, 'source'), out = join(root, 'generated-docs')
  await Promise.all([writeSource(src, 'index.ts', 'export const root = true\n'), writeSource(src, 'nested/removed.ts', 'export const removed = true\n')])
  await generateTypeScriptApiDocs({ outputDirectory: out, sourceDirectory: src })

  const stale = join(out, 'nested', 'removed.md'), handwritten = join(out, 'handwritten.md')
  await writeFile(handwritten, '# Keep me\n', 'utf8')
  await rm(join(src, 'nested', 'removed.ts'))

  const preview = await generateTypeScriptApiDocs({ dryRun: true, outputDirectory: out, sourceDirectory: src })
  expect(preview.changed).toBeTrue()
  expect(preview.changes).toContainEqual({ action: 'deleted', path: stale })
  expect(await readFile(stale, 'utf8')).toContain('removed')
  expect(await readFile(handwritten, 'utf8')).toBe('# Keep me\n')

  const written = await generateTypeScriptApiDocs({ outputDirectory: out, sourceDirectory: src })
  expect(written.changes).toContainEqual({ action: 'deleted', path: stale })
  await expect(access(stale)).rejects.toThrow()
  expect(await readFile(handwritten, 'utf8')).toBe('# Keep me\n')
}, 'xerxes-typescript-api-docs-clean-'))

test('the generator refuses an unowned destination and keeps formatting behind an injected port', () => withTempDir(async root => {
  const src = join(root, 'source'), unsafe = join(root, 'unowned-docs')
  await writeSource(src, 'alpha.ts', 'export const alpha = true\n')
  await mkdir(unsafe, { recursive: true })
  await writeFile(join(unsafe, 'notes.md'), '# Handwritten docs\n', 'utf8')
  await expect(generateTypeScriptApiDocs({ outputDirectory: unsafe, sourceDirectory: src })).rejects.toBeInstanceOf(ApiDocsGenerationError)

  const calls: Array<{ fix: boolean; paths: readonly string[] }> = []
  const formatted = await formatTypeScriptSources(src, { format: async (paths, opts) => void calls.push({ fix: opts.fix, paths }) }, false)
  expect(formatted.paths).toEqual([join(src, 'alpha.ts')])
  expect(calls).toEqual([{ fix: false, paths: [join(src, 'alpha.ts')] }])
}, 'xerxes-typescript-api-docs-boundary-'))

test('TypeScript export extraction covers declarations, re-exports, defaults, and malformed source errors', () => {
  const exports = extractTypeScriptExports('/** A constant. */\nexport const value = 1\nexport type Alias = string\nexport { value as renamed }\nexport * from "./other.js"\nexport default class DefaultExport {}\n', 'sample.ts')
  expect(exports.map(s => [s.name, s.kind])).toEqual([['*', 're-export'], ['Alias', 'type'], ['default', 'class'], ['renamed', 're-export'], ['value', 'const']])
  expect(exports.find(s => s.name === 'value')).toMatchObject({ documentation: 'A constant.' })
  expect(() => extractTypeScriptExports('export const =', 'broken.ts')).toThrow(ApiDocsGenerationError)
})
