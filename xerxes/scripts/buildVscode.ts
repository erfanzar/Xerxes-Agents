// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Builds the VS Code extension (.vsix per platform) with the Bun runtime bundled inside. */

import { createHash } from 'node:crypto'
import { chmod, cp, mkdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { DAEMON_PROTOCOL_VERSION } from '../src/daemon/fingerprint.js'
import { cachedDownload, DIST_DIR, PACKAGE_DIR, readPackageVersion, REPO_ROOT, requireDaemonBuildId, runBunBuild } from './buildCommon.js'
import { copyDesktopRuntimeAssets } from './packageDesktopMac.js'

const TARGETS: Readonly<Record<string, string>> = {
  'darwin-arm64': 'bun-darwin-aarch64', 'darwin-x64': 'bun-darwin-x64',
  'linux-x64': 'bun-linux-x64', 'linux-arm64': 'bun-linux-aarch64', 'win32-x64': 'bun-windows-x64',
}

const nativeTarget = (): string => `${process.platform === 'win32' ? 'win32' : process.platform}-${process.arch === 'arm64' ? 'arm64' : 'x64'}`

const SHEET_ICONS: Partial<Record<string, string>> = {
  artifacts: '$(layers)', activity: '$(pulse)', usage: '$(graph)',
}
const SHEETS: ReadonlyArray<readonly [string, string]> = [
  ['artifacts', 'Artifacts'], ['activity', 'Activity'], ['usage', 'Usage'],
  ['subagents', 'Subagents'], ['swarm', 'Immortals Board'], ['extensions', 'Skills & Tools'], ['agents', 'Agents'],
  ['schedules', 'Scheduled Jobs'], ['outputs', 'Outputs'], ['snapshots', 'Snapshots'], ['background', 'Background'],
]
const COLOR_THEMES = [
  'xerxes', 'obsidian', 'bottle', 'paseo', 'zinc', 'rose', 'grove', 'ocean', 'copper', 'iris', 'claude', 'nous', 'github',
  'catppuccin', 'everforest', 'solarized', 'nous-alt', 'midnight', 'ember', 'mono', 'slate', 'cyberpunk',
  'toxic-forest', 'electric-night', 'afterglow', 'mahogany',
]

function manifest(version: string): Record<string, unknown> {
  return {
    name: 'xerxes-agents', displayName: 'Xerxes Agents', version, publisher: 'erfanzar', license: 'Apache-2.0',
    description: 'Multi-agent coding with Xerxes: tasks, agents, goals, approvals and providers in VS Code, with the runtime built in.',
    icon: 'media/icon.png', main: './extension.js', extensionKind: ['workspace'], activationEvents: ['onStartupFinished'],
    repository: { type: 'git', url: 'https://github.com/erfanzar/Xerxes-Agents' },
    homepage: 'https://github.com/erfanzar/Xerxes-Agents',
    bugs: { url: 'https://github.com/erfanzar/Xerxes-Agents/issues' },
    engines: { vscode: '^1.95.0' },
    categories: ['AI', 'Chat', 'Programming Languages'],
    keywords: ['agents', 'ai', 'coding agent', 'multi-agent', 'xerxes'],
    contributes: {
      viewsContainers: { activitybar: [{ id: 'xerxes', title: 'Xerxes', icon: 'media/xerxes.svg' }] },
      views: { xerxes: [{ type: 'webview', id: 'xerxes.chat', name: 'Xerxes' }] },
      commands: [
        { command: 'xerxes.newTask', title: 'New Task', category: 'Xerxes', icon: '$(add)' },
        { command: 'xerxes.history', title: 'Task History', category: 'Xerxes', icon: '$(history)' },
        { command: 'xerxes.settings', title: 'Settings', category: 'Xerxes', icon: '$(settings-gear)' },
        { command: 'xerxes.sendSelection', title: 'Send Selection to Xerxes', category: 'Xerxes' },
        { command: 'xerxes.search', title: 'Search Message History', category: 'Xerxes', icon: '$(search)' },
        { command: 'xerxes.palette', title: 'Command Palette', category: 'Xerxes' },
        { command: 'xerxes.exportTranscript', title: 'Export Transcript', category: 'Xerxes', icon: '$(export)' },
        { command: 'xerxes.toggleStyle', title: 'Switch Style (Vibes / Neo)', category: 'Xerxes', icon: '$(color-mode)' },
        ...SHEETS.map(([name, title]) => ({ command: `xerxes.panel.${name}`, title, category: 'Xerxes', ...(SHEET_ICONS[name] ? { icon: SHEET_ICONS[name] } : {}) })),
      ],
      configuration: {
        title: 'Xerxes',
        properties: {
          'xerxes.style': {
            type: 'string', enum: ['vibes', 'neo', 'classic', 'shading'], default: 'vibes',
            enumDescriptions: [
              'Quiet tonal charcoal and paper surfaces, borderless Inbox sidebar, concentric composer, and crisp status dots.',
              'Terminal-console layout with monospace typography, crisp square corners, and cobalt accents.',
              'Retired. Opens as Vibes.', 'Retired. Opens as Vibes.',
            ],
            description: "How the Xerxes view looks. High-contrast themes always keep VS Code's colours.",
          },
          'xerxes.theme': {
            type: 'string', enum: ['system', 'dark', 'light'], default: 'system',
            enumDescriptions: ["Follow VS Code's active light or dark theme.", "Always use dark mode (or a colour theme's dark variant).", "Always use light mode (or a colour theme's light variant)."],
            description: "Follow VS Code's appearance or lock light or dark mode.",
          },
          'xerxes.fontSize': {
            type: 'string', enum: ['11', '12', '13', '15', '17'], enumDescriptions: ['XS (11px)', 'S (12px)', 'M (13px)', 'L (15px)', 'XL (17px)'], default: '12',
            description: 'Interface text size for chrome, messages, and code readability across Xerxes.',
          },
          'xerxes.sidebarLayout': {
            type: 'string', enum: ['folders', 'inbox'], default: 'inbox',
            enumDescriptions: ['Projects — groups tasks by project folder.', 'Inbox — flat chronological feed with Active and Settled shelves.'],
            description: 'How tasks are organized in the Xerxes task switcher.',
          },
          'xerxes.uiScale': { type: 'number', enum: [90, 100, 110, 125, 150, 175], default: 100, description: 'UI zoom scale (%) for the Xerxes panel.' },
          'xerxes.sessionDensity': { type: 'string', enum: ['compact', 'comfortable', 'detailed'], default: 'comfortable', description: 'How much detail each task row shows in the Xerxes task list.' },
          'xerxes.terminalFont': { type: 'string', default: '', description: "An installed font (e.g. MesloLGS NF) for command output and code blocks in Xerxes. Leave blank to inherit VS Code's editor font." },
          'xerxes.colorTheme': {
            type: 'string', enum: COLOR_THEMES, default: 'xerxes',
            description: "Colour theme for Xerxes surfaces. Xerxes (pure black) is the default; Obsidian follows VS Code's own colours; high-contrast themes always keep VS Code's colours.",
          },
        },
      },
      menus: {
        'editor/context': [{ command: 'xerxes.sendSelection', when: 'editorHasSelection', group: 'xerxes@1' }],
        'view/title': [
          { command: 'xerxes.newTask', when: 'view == xerxes.chat', group: 'navigation@1' },
          { command: 'xerxes.settings', when: 'view == xerxes.chat', group: 'navigation@2' },
          { command: 'xerxes.search', when: 'view == xerxes.chat', group: '1_actions@1' },
          { command: 'xerxes.exportTranscript', when: 'view == xerxes.chat', group: '1_actions@2' },
          { command: 'xerxes.palette', when: 'view == xerxes.chat', group: '1_actions@3' },
        ],
      },
      keybindings: [{ command: 'xerxes.sendSelection', key: 'ctrl+alt+x', mac: 'cmd+alt+x', when: 'editorTextFocus' }],
    },
  }
}

function activityIcon(): string {
  const dots = Array.from({ length: 16 }, (_, i) => {
    const a = (i / 16) * Math.PI * 2
    return `<circle cx="${(12 + Math.cos(a) * 8).toFixed(2)}" cy="${(12 + Math.sin(a) * 8).toFixed(2)}" r="${i % 2 ? 1 : 1.4}"/>`
  }).join('')
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor">${dots}</svg>\n`
}

async function bunBinary(target: string, destination: string): Promise<void> {
  if (target === nativeTarget()) { await cp(process.execPath, destination); return }
  const asset = TARGETS[target]!
  const base = `https://github.com/oven-sh/bun/releases/download/bun-v${Bun.version}`
  const cache = join(DIST_DIR, 'bun-cache', `bun-v${Bun.version}`)
  await mkdir(cache, { recursive: true })
  const sums = new TextDecoder().decode(await cachedDownload(join(cache, 'SHASUMS256.txt'), `${base}/SHASUMS256.txt`, 'Bun checksums'))
  const expected = sums.split('\n').find(l => l.endsWith(` ${asset}.zip`))?.split(' ')[0]
  if (!expected) throw new Error(`Bun's published checksums do not list ${asset}`)
  const verified = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex') === expected
  const cached = join(cache, `${asset}.zip`)
  let archive = await cachedDownload(cached, `${base}/${asset}.zip`, `Bun ${asset}`)
  if (!verified(archive)) {
    await rm(cached, { force: true })
    archive = await cachedDownload(cached, `${base}/${asset}.zip`, `Bun ${asset}`)
    if (!verified(archive)) { await rm(cached, { force: true }); throw new Error(`Bun ${asset} did not match its published checksum`) }
  }
  const work = join(DIST_DIR, `vscode-bun-${asset}`)
  await rm(work, { recursive: true, force: true })
  await mkdir(work, { recursive: true })
  await writeFile(join(work, `${asset}.zip`), new Uint8Array(archive))
  const unzip = Bun.spawnSync(['unzip', '-oq', join(work, `${asset}.zip`), '-d', work])
  if (unzip.exitCode !== 0) throw new Error(`Could not unpack ${asset}: ${unzip.stderr.toString()}`)
  await cp(join(work, asset, target.startsWith('win32') ? 'bun.exe' : 'bun'), destination)
  await rm(work, { recursive: true, force: true })
}

export async function buildExtensionHost(): Promise<Bun.BuildArtifact> {
  // Bun resolves import.meta.url to a source URL when bundling for Node/CommonJS.
  // Resolve it from the installed extension.js instead, only in the extension host.
  const result = await runBunBuild({
    entrypoints: [join(PACKAGE_DIR, 'src/vscode/extension.ts')], target: 'node', format: 'cjs', minify: true, external: ['vscode'],
    define: { 'import.meta.url': '__xerxesExtensionModuleUrl' },
    banner: 'const __xerxesExtensionModuleUrl = require("node:url").pathToFileURL(__filename).href;',
  }, 'extension host build')
  const [artifact] = result.outputs
  if (!artifact || result.outputs.length !== 1) throw new Error('Expected exactly one VS Code extension host bundle')
  if ((await artifact.text()).includes('file:///')) throw new Error('VS Code extension host contains an absolute file URL')
  return artifact
}

async function build(target: string): Promise<string> {
  if (!TARGETS[target]) throw new Error(`Unsupported target ${target}. Choose one of: ${Object.keys(TARGETS).join(', ')}`)
  const extensionVersion = await readPackageVersion(PACKAGE_DIR, 'vscode build')
  const buildId = await requireDaemonBuildId(PACKAGE_DIR, { label: 'vscode build' })
  const out = join(DIST_DIR, 'vscode', target)
  const runtime = join(out, 'runtime')
  await rm(out, { recursive: true, force: true })
  await Promise.all([mkdir(join(out, 'media'), { recursive: true }), mkdir(runtime, { recursive: true })])

  await Promise.all([
    buildExtensionHost().then(artifact => Bun.write(join(out, 'extension.js'), artifact)),
    runBunBuild({ entrypoints: [join(PACKAGE_DIR, 'src/vscode/webview.ts')], outdir: join(out, 'media'), target: 'browser', format: 'iife', minify: true }, 'webview bridge build'),
    runBunBuild({
      entrypoints: [join(PACKAGE_DIR, 'src/vscode/ui/main.tsx')], outdir: join(out, 'media'), naming: 'chat.[ext]', target: 'browser', format: 'iife', minify: true,
      define: {
        'process.env.NODE_ENV': JSON.stringify('production'),
        __XERXES_DESKTOP_VERSION__: JSON.stringify(extensionVersion),
        __XERXES_DESKTOP_PROTOCOL__: String(DAEMON_PROTOCOL_VERSION),
        __XERXES_EXPECTED_DAEMON_BUILD_ID__: JSON.stringify(buildId),
      },
    }, 'chat view build'),
    cp(join(PACKAGE_DIR, 'src/vscode/ui/vscode.css'), join(out, 'media/vscode.css')),
    cp(join(DIST_DIR, 'desktop/renderer'), join(out, 'media/renderer'), { recursive: true }),
    cp(join(REPO_ROOT, 'assets/logo-128.png'), join(out, 'media/icon.png')),
    writeFile(join(out, 'media/xerxes.svg'), activityIcon(), 'utf8'),
    cp(join(DIST_DIR, 'cli.js'), join(runtime, 'cli.js')),
    cp(join(DIST_DIR, 'build-id'), join(runtime, 'build-id')),
    copyDesktopRuntimeAssets(DIST_DIR, runtime),
    cp(join(PACKAGE_DIR, 'assets/notices/Bun-LICENSE.md'), join(runtime, 'Bun-LICENSE.md')),
    writeFile(join(out, 'package.json'), `${JSON.stringify(manifest(extensionVersion), null, 2)}\n`, 'utf8'),
    cp(join(REPO_ROOT, 'LICENSE'), join(out, 'LICENSE')),
    cp(join(PACKAGE_DIR, 'src/vscode/README.md'), join(out, 'README.md')),
  ])

  const bun = join(runtime, target.startsWith('win32') ? 'bun.exe' : 'bun')
  await bunBinary(target, bun)
  await chmod(bun, 0o755)

  const vsix = join(DIST_DIR, `xerxes-agents-${extensionVersion}-${target}.vsix`)
  const vsce = Bun.spawnSync([process.execPath, join(PACKAGE_DIR, 'node_modules/@vscode/vsce/vsce'), 'package', '--target', target, '--no-dependencies', '--out', vsix], { cwd: out, stdout: 'inherit', stderr: 'inherit' })
  if (vsce.exitCode !== 0) throw new Error(`vsce package failed for ${target}`)
  return vsix
}

if (import.meta.main) {
  const args = process.argv.slice(2)
  const named = args.indexOf('--target')
  const targets = args.includes('--all') ? Object.keys(TARGETS) : [named >= 0 && args[named + 1] ? args[named + 1]! : nativeTarget()]
  for (const target of targets) console.log(`VS Code extension ready: ${await build(target)}`)
}
