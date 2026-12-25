// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, readFileSync, realpathSync } from 'node:fs'
import { cp, mkdir, readFile, readdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { PACKAGE_DIR, runBunBuild } from './buildCommon.js'

const TRANSFORMERS_STUB_PLUGIN: Bun.BunPlugin = {
  name: 'browser-transformers-stub-metadata',
  setup(build) {
    build.onLoad({ filter: /transformers\.web\.js$/u }, async ({ path }) => ({
      loader: 'js',
      contents: (await readFile(path, 'utf8')).replace(/\/\*![\s\S]*?\*\//gu, c =>
        /(?:onnxruntime-node|sharp) \(ignored\)|^\/\*!\s*(?:onnxruntime-node|sharp)\s*\*\/$/u.test(c) ? '' : c),
    }))
  },
}

function packageRoot(file: string, name: string): string {
  for (let dir = dirname(realpathSync(file)); ;) {
    const manifest = join(dir, 'package.json')
    if (existsSync(manifest) && (JSON.parse(readFileSync(manifest, 'utf8')) as { name?: unknown }).name === name) {
      return process.platform === 'win32' ? dir.toLowerCase() : dir
    }
    const parent = dirname(dir)
    if (parent === dir) throw new Error(`No ${name} package.json above ${file}`)
    dir = parent
  }
}

async function copyOnnxAssets(outputDirectory: string): Promise<string[]> {
  const transformerRoot = packageRoot(Bun.resolveSync('@huggingface/transformers', import.meta.dir), '@huggingface/transformers')
  const kokoroRoot = packageRoot(
    Bun.resolveSync('@huggingface/transformers', dirname(realpathSync(Bun.resolveSync('kokoro-js', import.meta.dir)))),
    '@huggingface/transformers',
  )
  if (kokoroRoot !== transformerRoot) {
    throw new Error(`Kokoro and call models must resolve one shared transformers.js runtime (app: ${transformerRoot}; kokoro-js: ${kokoroRoot})`)
  }
  const ortDir = dirname(realpathSync(Bun.resolveSync('onnxruntime-web', transformerRoot)))
  const ortOut = join(outputDirectory, 'voice-ort')
  await mkdir(ortOut, { recursive: true })
  const matches = (await readdir(ortDir)).filter(n => /^ort-wasm-simd-threaded(?:\.jsep)?\.(?:wasm|mjs)$/u.test(n))
  await Promise.all(matches.map(n => cp(join(ortDir, n), join(ortOut, n))))
  const ortFiles = await readdir(ortOut)
  if (ortFiles.length !== 4 || ortFiles.filter(n => n.endsWith('.wasm')).length !== 2) {
    throw new Error('Call build did not copy both WASM / WebGPU ONNX backends')
  }
  return ortFiles
}

export const VOICE_WORKERS: ReadonlyArray<readonly [string, string]> = [
  ['voice/worklet/pcmCapture.worklet.ts', 'voice-worklet.js'],
  ['voice/call/worker.ts', 'voice-call-worker.js'],
  ['voice/call/vadWorker.ts', 'voice-vad-worker.js'],
]

export async function buildVoiceAssets(outputDirectory: string): Promise<string[]> {
  const sourceDirectory = join(PACKAGE_DIR, 'src', 'mobile')
  const [ortFiles] = await Promise.all([
    copyOnnxAssets(outputDirectory),
    ...VOICE_WORKERS.map(([entry, name]) => runBunBuild({
      entrypoints: [join(sourceDirectory, entry)], outdir: outputDirectory, target: 'browser', format: 'esm', minify: true,
      naming: { entry: name },
      // Browser workers use URLs for assets, not the build machine's module directories.
      define: { 'process.env.NODE_ENV': JSON.stringify('production'), __dirname: JSON.stringify('.') },
      plugins: [TRANSFORMERS_STUB_PLUGIN],
    }, `${name} build`)),
  ])
  return ortFiles
}
