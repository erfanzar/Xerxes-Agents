// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Build the desktop app into `dist/desktop` with generated theme.css from ui/theme.ts. */

import { cp, mkdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { DAEMON_PROTOCOL_VERSION } from '../src/daemon/fingerprint.js'
import { themeStylesheet } from '../src/desktop/tokens.js'
import { DIST_DIR, PACKAGE_DIR, REPO_ROOT, readPackageVersion, requireDaemonBuildId, runBunBuild } from './buildCommon.js'

const outputDirectory = join(DIST_DIR, 'desktop')
const rendererOutput = join(outputDirectory, 'renderer')

async function buildDesktop(): Promise<void> {
  await rm(rendererOutput, { recursive: true, force: true })
  await mkdir(rendererOutput, { recursive: true })
  await rm(join(outputDirectory, 'machineHelper.js'), { force: true })

  const desktopVersion = await readPackageVersion(PACKAGE_DIR, 'desktop build')
  const expectedDaemonBuildId = await requireDaemonBuildId(PACKAGE_DIR, { checkDistStamp: true, label: 'desktop build' })

  // Package an on-device speech helper on supported macOS SDKs; clean stale binaries across builds.
  const speech = join(outputDirectory, 'xerxes-speech')
  await rm(speech, { force: true })
  if (process.platform === 'darwin') {
    const sdk = Bun.spawnSync(['xcrun', '--sdk', 'macosx', '--show-sdk-version'])
    if (Number.parseInt(sdk.stdout.toString(), 10) >= 26) {
      const arch = process.arch === 'arm64' ? 'arm64' : 'x86_64'
      const compile = Bun.spawn([
        'xcrun', 'swiftc', '-parse-as-library', '-O', '-target', `${arch}-apple-macosx26.0`,
        join(PACKAGE_DIR, 'src/desktop/main/AppleSpeech.swift'), '-o', speech,
      ], { stdout: 'inherit', stderr: 'inherit' })
      if (await compile.exited !== 0) throw new Error('Apple Speech helper compilation failed')
    } else console.warn('Apple Speech requires the macOS 26 SDK. Building with provider dictation only.')
  }

  await Promise.all([
    runBunBuild({
      entrypoints: [join(PACKAGE_DIR, 'src/desktop/renderer/main.tsx')],
      outdir: rendererOutput, target: 'browser', format: 'esm', splitting: true, minify: true,
      define: {
        'process.env.NODE_ENV': JSON.stringify('production'),
        __XERXES_SLACK_BROKER_ORIGIN__: JSON.stringify(process.env.XERXES_DESKTOP_SLACK_BROKER_ORIGIN ?? ''),
        __XERXES_DESKTOP_VERSION__: JSON.stringify(desktopVersion),
        __XERXES_DESKTOP_PROTOCOL__: String(DAEMON_PROTOCOL_VERSION),
        __XERXES_EXPECTED_DAEMON_BUILD_ID__: JSON.stringify(expectedDaemonBuildId),
      },
    }, 'desktop renderer build', { prodReactLabel: 'Desktop renderer' }),
    runBunBuild({
      entrypoints: [join(PACKAGE_DIR, 'src/mobile/voice/worklet/pcmCapture.worklet.ts')],
      outdir: rendererOutput, target: 'browser', format: 'esm', naming: 'voice-worklet.js', minify: true,
    }, 'Desktop voice worklet build'),
    runBunBuild({
      entrypoints: [join(PACKAGE_DIR, 'src/desktop/main.ts')],
      outdir: outputDirectory, target: 'node', format: 'esm', minify: true, external: ['electron'],
    }, 'desktop main-process build'),
    // Sandboxed preload must be CJS: package.json sets "type": "module".
    runBunBuild({
      entrypoints: [join(PACKAGE_DIR, 'src/desktop/preload.ts')],
      outdir: outputDirectory, target: 'node', format: 'cjs', minify: true, external: ['electron'],
    }, 'desktop preload build'),
  ])

  const rendererSrc = join(PACKAGE_DIR, 'src/desktop/renderer')
  await Promise.all([
    writeFile(join(outputDirectory, 'package.json'), `${JSON.stringify({
      name: 'xerxes-agents-desktop', productName: 'Xerxes Agents', version: desktopVersion, private: true, type: 'module', main: 'main.js',
    }, null, 2)}\n`, 'utf8'),
    writeFile(join(rendererOutput, 'theme.css'), themeStylesheet(), 'utf8'),
    ...['index.html', 'app.css', 'atelier.css', 'layout.css', 'vibes.css', 'neo.css'].map(a => cp(join(rendererSrc, a), join(rendererOutput, a))),
    cp(join(rendererSrc, 'backgrounds'), join(rendererOutput, 'backgrounds'), { recursive: true }),
    cp(join(PACKAGE_DIR, 'node_modules/@xterm/xterm/css/xterm.css'), join(rendererOutput, 'xterm.css')),
    cp(join(REPO_ROOT, 'assets/logo-128.png'), join(rendererOutput, 'logo-128.png')),
  ])

  console.log(`built ${outputDirectory}`)
}

if (import.meta.main) await buildDesktop()
