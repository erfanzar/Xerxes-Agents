// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { access, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { BUN_DOCS_BUILD_REPORT_FILENAME, BUN_DOCS_MANIFEST_FILENAME, BunDocsBuildError, buildBunDocsSite } from '../src/docs/siteBuilder.js'
import { withTempDir } from './support/tempWorkspace.js'

const writeFiles = async (root: string, files: Record<string, string>) => {
  for (const [rel, content] of Object.entries(files)) {
    const p = join(root, rel)
    await mkdir(join(p, '..'), { recursive: true })
    await writeFile(p, content, 'utf8')
  }
}
const baseConfig = (extra: Record<string, unknown> = {}) => JSON.stringify({
  outputDirectory: 'output', sourceDirectory: '.', title: 'Fixture',
  typescriptApi: { outputDirectory: 'typescript-api', packageName: '@fixture/runtime', sourceDirectory: '../runtime' },
  version: 1, ...extra,
}, null, 2)

test('native Bun docs builder renders Markdown and generated TypeScript API pages deterministically', () => withTempDir(async root => {
  const docsDir = join(root, 'docs')
  const outDir = join(docsDir, 'output')
  const configPath = join(docsDir, 'bun-docs.json')
  await writeFiles(root, {
    'docs/bun-docs.json': baseConfig({ staticDirectory: '_static', title: 'Fixture Xerxes' }),
    'docs/index.md': '# Fixture documentation\n\n[Guide](guide.md) · [Nested docs](nested/index.md)\n',
    'docs/guide.md': '# Guide\n\nRead the [home](index.md) and keep **deterministic** output.\n\n- one\n- two\n',
    'docs/nested/index.md': '# Nested docs\n\n[Snippet](snippet.md)\n',
    'docs/nested/snippet.md': '# Snippet\n\n```ts\nexport const value = 1\n```\n',
    'docs/obsolete.rst': '.. automodule:: obsolete.python.module\n',
    'docs/example.ipynb': '{}\n',
    'docs/_static/custom.css': '.native { color: green; }\n',
    'runtime/index.ts': '/** Root runtime contract. */\nexport interface Runtime { readonly name: string }\nexport const runtime: Runtime = { name: "fixture" }\n',
    'runtime/feature.ts': '/** A feature exported by the fixture runtime. */\nexport function feature(): string { return "ready" }\n',
  })
  const first = await buildBunDocsSite({ configPath })
  expect(first.changed).toBeTrue()
  expect(first.typeScriptApiModules).toBe(2)
  expect(first.diagnostics).toEqual([{
    code: 'unsupported-jupyter-notebook', level: 'warning',
    message: 'Jupyter notebooks are preserved as source but are not executed or rendered by the native Bun builder.',
    source: 'example.ipynb',
  }])
  expect(first.documents.some(d => d.sourcePath === 'obsolete.rst')).toBeFalse()

  const readOut = (rel: string) => readFile(join(outDir, rel), 'utf8')
  const index = await readOut('index.html')
  expect(index).toContain('href="guide.html"')
  expect(index).toContain('href="nested/index.html"')
  const guide = await readOut('guide.html')
  expect(guide).toContain('href="index.html"')
  expect(guide).toContain('<strong>deterministic</strong>')
  expect(guide).toContain('<li>one</li>')
  expect(await readOut('nested/index.html')).toContain('href="snippet.html"')
  expect(await readOut('nested/snippet.html')).toContain('<code class="language-ts">export const value = 1</code>')
  await expect(access(join(outDir, 'obsolete.html'))).rejects.toThrow()
  expect(await readOut('typescript-api/index.html')).toContain('@fixture/runtime API Reference')
  const apiMod = await readOut('typescript-api/index.api.html')
  expect(apiMod).toContain('Root runtime contract.')
  expect(apiMod).toContain('<h3><code>runtime</code> (const)</h3>')
  expect(await readOut('assets/custom.css')).toBe('.native { color: green; }\n')
  const docReport = await readOut('documentation-report.html')
  expect(docReport).toContain('Native Bun documentation report')
  expect(docReport).toContain('example.ipynb')

  const report = JSON.parse(await readOut(BUN_DOCS_BUILD_REPORT_FILENAME)) as { legacy?: unknown; notices: typeof first.diagnostics; typescriptApi: { modules: number } }
  expect(report.legacy).toBeUndefined()
  expect(report.notices).toEqual(first.diagnostics)
  expect(report.typescriptApi.modules).toBe(2)
  await expect(access(join(outDir, BUN_DOCS_MANIFEST_FILENAME))).resolves.toBeNull()

  const second = await buildBunDocsSite({ configPath })
  expect(second.changed).toBeFalse()
  expect(second.changes.every(c => c.action === 'unchanged')).toBeTrue()

  await rm(join(docsDir, 'nested/snippet.md'))
  const cleaned = await buildBunDocsSite({ configPath })
  expect(cleaned.changes).toContainEqual({ action: 'deleted', path: join(outDir, 'nested/snippet.html') })
  await expect(access(join(outDir, 'nested/snippet.html'))).rejects.toThrow()
}))

test('native builder refuses unowned output and does not process retired RST sources', () => withTempDir(async root => {
  await writeFiles(root, {
    'docs/bun-docs.json': baseConfig(), 'docs/index.md': '# Fixture\n', 'docs/retired.rst': 'Retired\n=======\n',
    'runtime/index.ts': 'export const value = true\n', 'docs/output/manual.html': '<p>keep</p>\n',
  })
  await expect(buildBunDocsSite({ configPath: join(root, 'docs/bun-docs.json') })).rejects.toBeInstanceOf(BunDocsBuildError)
  expect(await readFile(join(root, 'docs/output/manual.html'), 'utf8')).toBe('<p>keep</p>\n')
}))

test('native builder preserves wrapped list items and surrounding paragraph boundaries', () => withTempDir(async root => {
  await writeFiles(root, {
    'docs/bun-docs.json': baseConfig(),
    'docs/index.md': '# Wrapped lists\n\nIntroduction.\n\n- first item starts here\n  and continues on the next source line\n- second item\n\nBetween the lists.\n\n1. ordered item starts here\n   and continues with deeper indentation\n2. final ordered item\n\nAfter the lists.\n',
    'runtime/index.ts': 'export const value = true\n',
  })
  await buildBunDocsSite({ configPath: join(root, 'docs/bun-docs.json') })
  const html = await readFile(join(root, 'docs/output/index.html'), 'utf8')
  const parts = [
    '<p>Introduction.</p>',
    '<ul><li>first item starts here and continues on the next source line</li><li>second item</li></ul>',
    '<p>Between the lists.</p>',
    '<ol><li>ordered item starts here and continues with deeper indentation</li><li>final ordered item</li></ol>',
    '<p>After the lists.</p>',
  ]
  expect(html).toContain(parts[1]!)
  expect(html).toContain(parts[3]!)
  for (let i = 0; i < parts.length - 1; i += 1) expect(html.indexOf(parts[i]!)).toBeLessThan(html.indexOf(parts[i + 1]!))
}))

test('native configuration rejects the retired documentation compatibility field', () => withTempDir(async root => {
  await writeFiles(root, { 'docs/bun-docs.json': baseConfig({ legacy: {} }), 'docs/index.md': '# Fixture\n', 'runtime/index.ts': 'export const value = true\n' })
  await expect(buildBunDocsSite({ configPath: join(root, 'docs/bun-docs.json') })).rejects.toThrow('Unsupported Bun docs configuration key "legacy"')
}))
