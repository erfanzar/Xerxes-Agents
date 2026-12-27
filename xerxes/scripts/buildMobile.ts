// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Build the phone PWA into `dist/mobile` (hashed assets, parallel voice workers, icons, sw.js). */

import { createHash } from 'node:crypto'
import { cp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'

import { decode, encode } from 'fast-png'

import { DIST_DIR, PACKAGE_DIR, REPO_ROOT, runBunBuild } from './buildCommon.js'
import { buildVoiceAssets, VOICE_WORKERS } from './buildVoice.js'

const sourceDirectory = join(PACKAGE_DIR, 'src', 'mobile')
const outputDirectory = join(DIST_DIR, 'mobile')

interface Raster { readonly width: number; readonly height: number; readonly channels: number; readonly data: Uint8Array }

/** Area-average downscale: good enough for app icons and needs no native dependency. */
export function downscale(source: Raster, size: number): Raster {
  const { width, height, channels, data } = source
  const out = new Uint8Array(size * size * channels)
  for (let y = 0; y < size; y += 1) {
    const y0 = Math.floor((y * height) / size), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / size))
    for (let x = 0; x < size; x += 1) {
      const x0 = Math.floor((x * width) / size), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / size))
      for (let c = 0; c < channels; c += 1) {
        let sum = 0, count = 0
        for (let yy = y0; yy < y1; yy += 1) {
          for (let xx = x0; xx < x1; xx += 1) { sum += data[(yy * width + xx) * channels + c] ?? 0; count += 1 }
        }
        out[(y * size + x) * channels + c] = Math.round(sum / count)
      }
    }
  }
  return { width: size, height: size, channels, data: out }
}

async function writeIcons(): Promise<void> {
  const iconDir = join(outputDirectory, 'icons')
  await mkdir(iconDir, { recursive: true })
  const logo = decode(new Uint8Array(await readFile(join(REPO_ROOT, 'assets', 'logo-512.png'))))
  if (logo.depth !== 8 || (logo.channels !== 3 && logo.channels !== 4)) {
    throw new Error(`assets/logo-512.png must be 8-bit RGB or RGBA, got depth ${logo.depth} with ${logo.channels} channels`)
  }
  const raster: Raster = { width: logo.width, height: logo.height, channels: logo.channels, data: logo.data as Uint8Array }
  // The bird alone, for inside the app; the phone's own icons are full squares it can cut to shape.
  await cp(join(REPO_ROOT, 'assets', 'logo-128.png'), join(iconDir, 'mark.png'))
  await Promise.all(([['icon-192.png', 192], ['icon-512.png', 512], ['apple-touch-icon.png', 180]] as const).map(([name, size]) => {
    const scaled = size === raster.width ? raster : downscale(raster, size)
    return writeFile(join(iconDir, name), encode({ width: scaled.width, height: scaled.height, channels: scaled.channels, depth: 8, data: scaled.data }))
  }))
}

async function buildMobile(): Promise<void> {
  await rm(outputDirectory, { recursive: true, force: true })
  await mkdir(join(outputDirectory, 'assets'), { recursive: true })

  // Parallelize main app bundle, the 3 independent voice workers, icon downscaling, ONNX assets, and manifest copy.
  const [app, ortFiles] = await Promise.all([
    runBunBuild({
      entrypoints: [join(sourceDirectory, 'main.tsx'), join(sourceDirectory, 'mobile.css')],
      outdir: join(outputDirectory, 'assets'), target: 'browser', format: 'esm', minify: true, external: ['/icons/*'],
      naming: { entry: '[name]-[hash].[ext]', chunk: '[name]-[hash].[ext]', asset: '[name]-[hash].[ext]' },
      define: { 'process.env.NODE_ENV': JSON.stringify('production') },
    }, 'mobile bundle build', { prodReactLabel: 'Mobile bundle' }),
    buildVoiceAssets(outputDirectory),
    writeIcons(),
    cp(join(sourceDirectory, 'pwa', 'manifest.webmanifest'), join(outputDirectory, 'manifest.webmanifest')),
  ])

  const script = app.outputs.find(o => o.kind === 'entry-point' && o.path.endsWith('.js'))
  const style = app.outputs.find(o => o.path.endsWith('.css'))
  if (script === undefined) throw new Error('mobile build produced no JavaScript entry point')
  if (style === undefined) throw new Error('mobile build produced no stylesheet')
  const scriptName = `/assets/${basename(script.path)}`, styleName = `/assets/${basename(style.path)}`

  const html = (await readFile(join(sourceDirectory, 'index.html'), 'utf8')).replace('{{SCRIPT}}', scriptName).replace('{{STYLE}}', styleName)
  if (html.includes('{{')) throw new Error('index.html still has an unreplaced placeholder')
  await writeFile(join(outputDirectory, 'index.html'), html, 'utf8')

  const workerNames = VOICE_WORKERS.map(([, n]) => n)
  for (const name of [...workerNames, ...ortFiles.map(n => `voice-ort/${n}`)]) {
    const file = Bun.file(join(outputDirectory, name))
    if (!(await file.exists()) || file.size === 0) throw new Error(`Missing call asset: ${name}`)
    console.log(`call asset ${name}: ${file.size} bytes`)
  }
  const jsChecks = [
    ...workerNames,
    ...ortFiles.filter(n => n.endsWith('.mjs')).map(n => `voice-ort/${n}`),
    ...app.outputs.filter(o => o.path.endsWith('.js')).map(o => `assets/${basename(o.path)}`),
  ]
  await Promise.all(jsChecks.map(async name => {
    const text = await readFile(join(outputDirectory, name), 'utf8')
    const native = /onnxruntime-node|sharp/u.exec(text)
    if (native) throw new Error(`Native inference dependency leaked into ${name}: ${text.slice(Math.max(0, native.index - 100), native.index + 140)}`)
  }))

  const shell = ['/index.html', scriptName, styleName]
  const version = createHash('sha256').update(shell.join('\n')).digest('hex').slice(0, 12)
  await runBunBuild({
    entrypoints: [join(sourceDirectory, 'pwa', 'sw.ts')], outdir: outputDirectory, target: 'browser', format: 'esm', minify: true,
    naming: { entry: 'sw.js' }, define: { __XERXES_SHELL__: JSON.stringify(shell), __XERXES_SHELL_VERSION__: JSON.stringify(version) },
  }, 'service worker build')

  console.log(`built ${outputDirectory} (shell ${version})`)
}

if (import.meta.main) await buildMobile()
