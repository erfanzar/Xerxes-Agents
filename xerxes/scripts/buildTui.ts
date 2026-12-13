// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Build the sole OpenTUI entry point into the canonical TUI artifact.

import { mkdir } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { PACKAGE_DIR, resolveTuiOutput, runBunBuild } from './buildCommon.js'

const out = resolveTuiOutput(PACKAGE_DIR)

const stubDevtools: Bun.BunPlugin = {
  name: 'stub-react-devtools-core',
  setup(build) {
    build.onResolve({ filter: /^react-devtools-core$/ }, () => ({ path: 'react-devtools-core', namespace: 'stub-devtools' }))
    build.onLoad({ filter: /.*/, namespace: 'stub-devtools' }, () => ({ contents: 'export default { initialize() {}, connectToDevTools() {} }', loader: 'js' }))
  },
}

// React + @opentui/* stay external so reconciler and app share one React instance and platform optionalDeps resolve.
const OPENTUI_EXTERNAL = [
  'react', 'react/jsx-runtime', 'react/jsx-dev-runtime', 'react-reconciler',
  '@opentui/core', '@opentui/react',
  '@opentui/core-darwin-x64', '@opentui/core-darwin-arm64',
  '@opentui/core-linux-x64', '@opentui/core-linux-x64-musl',
  '@opentui/core-linux-arm64', '@opentui/core-linux-arm64-musl',
  '@opentui/core-win32-x64', '@opentui/core-win32-arm64',
]

await mkdir(dirname(out), { recursive: true })
const result = await runBunBuild({
  entrypoints: [resolve(PACKAGE_DIR, 'src/ui/opentui/entry.tsx')],
  target: 'node', format: 'esm', outfile: out,
  jsx: { runtime: 'automatic', importSource: 'react' },
  define: { 'process.env.NODE_ENV': '"production"', 'process.env.DEV': '"false"' },
  legalComments: 'none', minify: true, plugins: [stubDevtools], external: OPENTUI_EXTERNAL,
  banner: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);",
}, 'Xerxes OpenTUI bundle build', { logMessageOnly: true })

const entryArtifact = result.outputs.find(a => a.kind === 'entry-point')
if (!entryArtifact) throw new Error('the Xerxes OpenTUI build did not produce an entry-point artifact')

// Keep the generated module shebang-free so release launchers always invoke Bun explicitly.
const body = await entryArtifact.text()
await Bun.write(out, body.startsWith('#!') ? body.slice(body.indexOf('\n') + 1) : body)
console.log(`built ${out}`)
