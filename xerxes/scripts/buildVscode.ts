// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Builds the VS Code extension: one .vsix per platform, with the Bun runtime
 * inside so nothing else needs installing.
 *
 *   bun run build:vscode                      # this machine's platform
 *   bun run build:vscode -- --target linux-x64
 *   bun run build:vscode -- --all             # every supported platform
 *
 * Needs `bun run build:runtime` and `bun scripts/buildDesktop.ts` first (the
 * package script runs both): the extension ships the desktop renderer and the
 * runtime CLI unchanged. A non-native target downloads the matching official
 * Bun build and checks it against Bun's published SHA-256 sums.
 */

import { createHash } from 'node:crypto'
import { chmod, cp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { DAEMON_PROTOCOL_VERSION } from '../src/daemon/fingerprint.js'
import { sourceDaemonBuildId } from '../src/daemon/sourceBuild.js'
import { copyDesktopRuntimeAssets } from './packageDesktopMac.js'

const packageDirectory = join(import.meta.dir, '..')
const distDirectory = join(packageDirectory, 'dist')
const repoRoot = join(packageDirectory, '..')
/** Tries per download before a build gives up on a flaky connection. */
const DOWNLOAD_ATTEMPTS = 4

/** VS Code platform target → the official Bun build for it. */
const TARGETS: Readonly<Record<string, string>> = {
  'darwin-arm64': 'bun-darwin-aarch64',
  'darwin-x64': 'bun-darwin-x64',
  'linux-x64': 'bun-linux-x64',
  'linux-arm64': 'bun-linux-aarch64',
  'win32-x64': 'bun-windows-x64',
}

function nativeTarget(): string {
  const os = process.platform === 'win32' ? 'win32' : process.platform
  const arch = process.arch === 'arm64' ? 'arm64' : 'x64'
  return `${os}-${arch}`
}

async function version(): Promise<string> {
  const manifest = JSON.parse(await readFile(join(packageDirectory, 'package.json'), 'utf8')) as { version: string }
  return manifest.version
}

/** Primary workspace surfaces on the view's title bar. Keep in step with SHEETS in src/vscode/extension.ts. */
const SHEETS: ReadonlyArray<readonly [string, string]> = [['artifacts', 'Artifacts'], ['activity', 'Activity'], ['usage', 'Usage']]
/** Additional workspace surfaces reachable from the Command Palette and header panels menu. */
const EXTRA_SHEETS: ReadonlyArray<readonly [string, string]> = [
  ['subagents', 'Subagents'],
  ['swarm', 'Immortals Board'],
  ['extensions', 'Skills & Tools'],
  ['agents', 'Agents'],
  ['schedules', 'Scheduled Jobs'],
  ['outputs', 'Outputs'],
  ['snapshots', 'Snapshots'],
  ['background', 'Background'],
]
/** Title-bar codicons for primary surfaces. */
const SHEET_ICONS: Readonly<Record<string, string>> = { artifacts: '$(layers)', activity: '$(pulse)', usage: '$(graph)' }

/** The extension manifest VS Code and the Marketplace read. */
function manifest(extensionVersion: string): Record<string, unknown> {
  return {
    name: 'xerxes-agents',
    displayName: 'Xerxes Agents',
    description: 'Multi-agent coding with Xerxes: tasks, agents, goals, approvals and providers in VS Code, with the runtime built in.',
    version: extensionVersion,
    publisher: 'erfanzar',
    license: 'Apache-2.0',
    icon: 'media/icon.png',
    repository: { type: 'git', url: 'https://github.com/erfanzar/Xerxes-Agents' },
    homepage: 'https://github.com/erfanzar/Xerxes-Agents',
    bugs: { url: 'https://github.com/erfanzar/Xerxes-Agents/issues' },
    engines: { vscode: '^1.95.0' },
    categories: ['AI', 'Chat', 'Programming Languages'],
    keywords: ['agents', 'ai', 'coding agent', 'multi-agent', 'xerxes'],
    main: './extension.js',
    // Runs where the folder is: on the remote host under Remote-SSH, so the
    // runtime works on that machine's files.
    extensionKind: ['workspace'],
    activationEvents: ['onStartupFinished'],
    contributes: {
      viewsContainers: {
        activitybar: [{ id: 'xerxes', title: 'Xerxes', icon: 'media/xerxes.svg' }],
      },
      views: {
        xerxes: [{ type: 'webview', id: 'xerxes.chat', name: 'Xerxes' }],
      },
      commands: [
        { command: 'xerxes.newTask', title: 'New Task', category: 'Xerxes', icon: '$(add)' },
        { command: 'xerxes.history', title: 'Task History', category: 'Xerxes', icon: '$(history)' },
        { command: 'xerxes.settings', title: 'Settings', category: 'Xerxes', icon: '$(settings-gear)' },
        { command: 'xerxes.sendSelection', title: 'Send Selection to Xerxes', category: 'Xerxes' },
        { command: 'xerxes.search', title: 'Search Message History', category: 'Xerxes', icon: '$(search)' },
        { command: 'xerxes.palette', title: 'Command Palette', category: 'Xerxes' },
        { command: 'xerxes.exportTranscript', title: 'Export Transcript', category: 'Xerxes', icon: '$(export)' },
        { command: 'xerxes.toggleStyle', title: 'Switch Style (Vibes / Neo)', category: 'Xerxes', icon: '$(color-mode)' },
        ...SHEETS.map(([name, title]) => ({ command: `xerxes.panel.${name}`, title, category: 'Xerxes', icon: SHEET_ICONS[name] })),
        ...EXTRA_SHEETS.map(([name, title]) => ({ command: `xerxes.panel.${name}`, title, category: 'Xerxes' })),
      ],
      configuration: {
        title: 'Xerxes',
        properties: {
          'xerxes.style': {
            type: 'string',
            // classic and shading stay listed so a saved value is still valid; both open as Vibes.
            enum: ['vibes', 'neo', 'classic', 'shading'],
            enumDescriptions: [
              'Pure obsidian and paper surfaces, frosted composer, and cobalt blue accents.',
              'Terminal-console layout with monospace typography, crisp square corners, and cobalt accents.',
              'Retired. Opens as Vibes.',
              'Retired. Opens as Vibes.',
            ],
            default: 'vibes',
            description: 'How the Xerxes view looks. High-contrast themes always keep VS Code\'s colours.',
          },
          'xerxes.theme': {
            type: 'string',
            enum: ['system', 'dark', 'light'],
            enumDescriptions: [
              'Follow VS Code\'s active light or dark theme.',
              'Always use dark mode (or a colour theme\'s dark variant).',
              'Always use light mode (or a colour theme\'s light variant).',
            ],
            default: 'system',
            description: 'Follow VS Code\'s appearance or lock light or dark mode.',
          },
          'xerxes.fontSize': {
            type: 'string',
            enum: ['11', '12', '13', '15', '17'],
            enumDescriptions: ['XS (11px)', 'S (12px)', 'M (13px)', 'L (15px)', 'XL (17px)'],
            default: '12',
            description: 'Interface text size for chrome, messages, and code readability across Xerxes.',
          },
          'xerxes.sidebarLayout': {
            type: 'string',
            enum: ['folders', 'inbox'],
            enumDescriptions: [
              'Projects — groups tasks by project folder.',
              'Inbox — flat chronological feed with Active and Settled shelves.',
            ],
            default: 'inbox',
            description: 'How tasks are organized in the Xerxes task switcher.',
          },
          'xerxes.uiScale': {
            type: 'number',
            enum: [90, 100, 110, 125, 150, 175],
            default: 100,
            description: 'UI zoom scale (%) for the Xerxes panel.',
          },
          'xerxes.sessionDensity': {
            type: 'string',
            enum: ['compact', 'comfortable', 'detailed'],
            default: 'comfortable',
            description: 'How much detail each task row shows in the Xerxes task list.',
          },
          'xerxes.terminalFont': {
            type: 'string',
            default: '',
            description: 'An installed font (e.g. MesloLGS NF) for command output and code blocks in Xerxes. Leave blank to inherit VS Code\'s editor font.',
          },
          'xerxes.colorTheme': {
            type: 'string',
            enum: [
              'xerxes',
              'obsidian',
              'rose',
              'grove',
              'ocean',
              'copper',
              'iris',
              'claude',
              'nous',
              'github',
              'catppuccin',
              'everforest',
              'solarized',
              'nous-alt',
              'midnight',
              'ember',
              'mono',
              'slate',
              'cyberpunk',
              'toxic-forest',
              'electric-night',
              'afterglow',
              'mahogany',
            ],
            default: 'obsidian',
            description: 'Colour theme for Xerxes surfaces. Obsidian is the default; Xerxes follows VS Code\'s own colours; high-contrast themes always keep VS Code\'s colours.',
          },
        },
      },
      menus: {
        'editor/context': [{ command: 'xerxes.sendSelection', when: 'editorHasSelection', group: 'xerxes@1' }],
        // Primary actions stay on the title bar; History is already the `.xv-title`
        // header button directly below the title bar, and remains in the Command Palette.
        'view/title': [
          { command: 'xerxes.newTask', when: 'view == xerxes.chat', group: 'navigation@1' },
          { command: 'xerxes.search', when: 'view == xerxes.chat', group: 'navigation@2' },
          ...SHEETS.map(([name], index) => ({ command: `xerxes.panel.${name}`, when: 'view == xerxes.chat', group: `navigation@${3 + index}` })),
          { command: 'xerxes.exportTranscript', when: 'view == xerxes.chat', group: `navigation@${3 + SHEETS.length}` },
          // Switch Style stays in the command palette and Settings, not the title bar.
          { command: 'xerxes.settings', when: 'view == xerxes.chat', group: `navigation@${4 + SHEETS.length}` },
        ],
      },
      keybindings: [
        { command: 'xerxes.sendSelection', key: 'ctrl+alt+x', mac: 'cmd+alt+x', when: 'editorTextFocus' },
      ],
    },
  }
}

/** A monochrome activity-bar mark: the dotted ring of the welcome orb. */
function activityIcon(): string {
  const dots = Array.from({ length: 16 }, (_, index) => {
    const angle = (index / 16) * Math.PI * 2
    return `<circle cx="${(12 + Math.cos(angle) * 8).toFixed(2)}" cy="${(12 + Math.sin(angle) * 8).toFixed(2)}" r="${index % 2 ? 1 : 1.4}"/>`
  }).join('')
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor">${dots}</svg>\n`
}

/** The build constants the renderer reads, as buildDesktop.ts defines them. */
async function rendererDefines(): Promise<Record<string, string>> {
  const buildId = await sourceDaemonBuildId(join(packageDirectory, 'src'))
  if (!buildId) throw new Error('could not fingerprint the daemon source')
  return {
    'process.env.NODE_ENV': JSON.stringify('production'),
    __XERXES_DESKTOP_VERSION__: JSON.stringify(await version()),
    __XERXES_DESKTOP_PROTOCOL__: String(DAEMON_PROTOCOL_VERSION),
    __XERXES_EXPECTED_DAEMON_BUILD_ID__: JSON.stringify(buildId),
  }
}

async function bunBinary(target: string, destination: string): Promise<void> {
  if (target === nativeTarget()) {
    await cp(process.execPath, destination)
    return
  }
  const asset = TARGETS[target]!
  const base = `https://github.com/oven-sh/bun/releases/download/bun-v${Bun.version}`
  // Kept per Bun version and re-verified on every use, so a dropped connection
  // costs one download, not every target of every release.
  const cache = join(distDirectory, 'bun-cache', `bun-v${Bun.version}`)
  await mkdir(cache, { recursive: true })
  const sums = new TextDecoder().decode(await cachedDownload(join(cache, 'SHASUMS256.txt'), `${base}/SHASUMS256.txt`, 'Bun checksums'))
  const expected = sums.split('\n').find(line => line.endsWith(` ${asset}.zip`))?.split(' ')[0]
  if (!expected) throw new Error(`Bun's published checksums do not list ${asset}`)
  const verified = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex') === expected
  const cached = join(cache, `${asset}.zip`)
  let archive = await cachedDownload(cached, `${base}/${asset}.zip`, `Bun ${asset}`)
  if (!verified(archive)) {
    // A cached copy that no longer matches is replaced once; a fresh download
    // that does not match is refused.
    await rm(cached, { force: true })
    archive = await cachedDownload(cached, `${base}/${asset}.zip`, `Bun ${asset}`)
    if (!verified(archive)) { await rm(cached, { force: true }); throw new Error(`Bun ${asset} did not match its published checksum`) }
  }
  const work = join(distDirectory, `vscode-bun-${asset}`)
  await rm(work, { recursive: true, force: true })
  await mkdir(work, { recursive: true })
  await writeFile(join(work, `${asset}.zip`), new Uint8Array(archive))
  const unzip = Bun.spawnSync(['unzip', '-oq', join(work, `${asset}.zip`), '-d', work])
  if (unzip.exitCode !== 0) throw new Error(`Could not unpack ${asset}: ${unzip.stderr.toString()}`)
  await cp(join(work, asset, target.startsWith('win32') ? 'bun.exe' : 'bun'), destination)
  await rm(work, { recursive: true, force: true })
}

/** The file at `path`, downloading it first when absent; transient network failures are retried. */
async function cachedDownload(path: string, url: string, what: string): Promise<Uint8Array> {
  const file = Bun.file(path)
  if (await file.exists()) return new Uint8Array(await file.arrayBuffer())
  let failure: unknown
  for (let attempt = 1; attempt <= DOWNLOAD_ATTEMPTS; attempt += 1) {
    try {
      const response = await fetch(url)
      if (!response.ok) throw new Error(`${what} download failed (${response.status})`)
      const bytes = new Uint8Array(await response.arrayBuffer())
      await Bun.write(path + '.part', bytes)
      await rename(path + '.part', path)
      return bytes
    } catch (error) {
      failure = error
      if (attempt < DOWNLOAD_ATTEMPTS) await Bun.sleep(attempt * 5_000)
    }
  }
  throw new Error(`${what} download failed after ${DOWNLOAD_ATTEMPTS} attempts: ${failure instanceof Error ? failure.message : String(failure)}`)
}

async function build(target: string): Promise<string> {
  if (!TARGETS[target]) throw new Error(`Unsupported target ${target}. Choose one of: ${Object.keys(TARGETS).join(', ')}`)
  const extensionVersion = await version()
  const out = join(distDirectory, 'vscode', target)
  await rm(out, { recursive: true, force: true })
  await mkdir(join(out, 'media'), { recursive: true })

  const host = await Bun.build({
    entrypoints: [join(packageDirectory, 'src', 'vscode', 'extension.ts')],
    outdir: out, target: 'node', format: 'cjs', minify: true,
    // VS Code supplies its API module at run time.
    external: ['vscode'],
  })
  if (!host.success) { for (const log of host.logs) console.error(log); throw new Error('extension host build failed') }
  const webview = await Bun.build({
    entrypoints: [join(packageDirectory, 'src', 'vscode', 'webview.ts')],
    outdir: join(out, 'media'), target: 'browser', format: 'iife', minify: true,
  })
  if (!webview.success) { for (const log of webview.logs) console.error(log); throw new Error('webview bridge build failed') }
  // The chat view: the renderer's conversation pieces in a VS Code layout.
  // Built as a classic IIFE (like webview.js) so VS Code / fork webviews load
  // it without CORS-preflight module-script failures over vscode-resource URLs.
  const chat = await Bun.build({
    entrypoints: [join(packageDirectory, 'src', 'vscode', 'ui', 'main.tsx')],
    outdir: join(out, 'media'), naming: 'chat.[ext]', target: 'browser', format: 'iife', minify: true,
    define: await rendererDefines(),
  })
  if (!chat.success) { for (const log of chat.logs) console.error(log); throw new Error('chat view build failed') }
  await cp(join(packageDirectory, 'src', 'vscode', 'ui', 'vscode.css'), join(out, 'media', 'vscode.css'))

  // The renderer's stylesheets and assets (buildDesktop.ts writes them).
  await cp(join(distDirectory, 'desktop', 'renderer'), join(out, 'media', 'renderer'), { recursive: true })
  await cp(join(repoRoot, 'assets', 'logo-128.png'), join(out, 'media', 'icon.png'))
  await writeFile(join(out, 'media', 'xerxes.svg'), activityIcon(), 'utf8')

  // The runtime: the CLI the panel's runtime connection launches, and Bun to run it.
  const runtime = join(out, 'runtime')
  await mkdir(runtime, { recursive: true })
  await cp(join(distDirectory, 'cli.js'), join(runtime, 'cli.js'))
  await cp(join(distDirectory, 'build-id'), join(runtime, 'build-id'))
  await copyDesktopRuntimeAssets(distDirectory, runtime)
  const bun = join(runtime, target.startsWith('win32') ? 'bun.exe' : 'bun')
  await bunBinary(target, bun)
  await chmod(bun, 0o755)
  await cp(join(packageDirectory, 'assets', 'notices', 'Bun-LICENSE.md'), join(runtime, 'Bun-LICENSE.md'))

  await writeFile(join(out, 'package.json'), JSON.stringify(manifest(extensionVersion), null, 2) + '\n', 'utf8')
  await cp(join(repoRoot, 'LICENSE'), join(out, 'LICENSE'))
  await cp(join(packageDirectory, 'src', 'vscode', 'README.md'), join(out, 'README.md'))

  const vsix = join(distDirectory, `xerxes-agents-${extensionVersion}-${target}.vsix`)
  const vsce = Bun.spawnSync([process.execPath, join(packageDirectory, 'node_modules', '@vscode', 'vsce', 'vsce'), 'package', '--target', target, '--no-dependencies', '--out', vsix], { cwd: out, stdout: 'inherit', stderr: 'inherit' })
  if (vsce.exitCode !== 0) throw new Error(`vsce package failed for ${target}`)
  return vsix
}

const args = process.argv.slice(2)
const named = args.indexOf('--target')
const targets = args.includes('--all') ? Object.keys(TARGETS) : [named >= 0 && args[named + 1] ? args[named + 1]! : nativeTarget()]
for (const target of targets) console.log(`VS Code extension ready: ${await build(target)}`)
