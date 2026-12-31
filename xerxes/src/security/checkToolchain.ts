// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { closeSync, existsSync, lstatSync, mkdirSync, openSync, readdirSync, readFileSync, readlinkSync, readSync, realpathSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { checkFolder, pythonCheck } from '../client/factory.js'

/** What an isolated check may read, beyond the system, so a compiled project can build. */
export interface CheckToolchain {
  readonly bin: string
  readonly reads: readonly string[]
  /** Package sources shared read-only. Credentials and settings beside them stay out. */
  readonly cache: readonly { readonly name: string; readonly path: string }[]
}

export interface CheckToolchainHost {
  readonly home: string
  readonly env: Readonly<Record<string, string | undefined>>
}

export interface CheckMissing {
  readonly missing: string
  /** The project file whose absence is the whole problem. A build that may write it can solve this. */
  readonly manifest?: string
}

export interface CheckPrograms {
  readonly toolchains: CheckToolchainHost
  which(command: string): string | null
}

/** One program to start, with the folders only it needs. The approved argv itself never changes. */
export interface CheckStart {
  readonly argv: readonly string[]
  readonly reads: readonly string[]
  readonly links?: readonly string[]
}

export interface CheckFolders { readonly root: string; readonly temp: string; readonly cache?: string }

/** Everything the project at one root may use. A missing tool only matters to the command that needs it. */
export interface CheckPlan {
  readonly reads: readonly string[]
  /** Symbolic links on the way to a tool. Reading one shows only where it points. */
  readonly links: readonly string[]
  readonly path: readonly string[]
  /** May also hold a PATH of its own, to add after `path`. */
  env(folders: CheckFolders): Record<string, string>
  start(argv: readonly string[], folders?: CheckFolders): CheckStart | CheckMissing
}

const isDirectory = (path: string): boolean => statSync(path, { throwIfNoEntry: false })?.isDirectory() === true
const isFile = (path: string): boolean => statSync(path, { throwIfNoEntry: false })?.isFile() === true
const readText = (path: string): string | undefined => { try { return readFileSync(path, 'utf8') } catch { return undefined } }
const list = (path: string): string[] => { try { return readdirSync(path) } catch { return [] } }
const real = (path: string): string | undefined => { try { return realpathSync(path) } catch { return undefined } }
const within = (path: string, folder: string): boolean => path === folder || path.startsWith(`${folder}/`)
const table = (value: unknown): Record<string, unknown> => value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
const toml = (source: string): Record<string, unknown> => { try { return table(Bun.TOML.parse(source)) } catch { return {} } }
const json = (source: string | undefined): Record<string, unknown> => { try { return table(JSON.parse(source ?? '')) } catch { return {} } }

// Homebrew and /usr/local hold unrelated software and its settings. Open their
// program folders and OpenSSL's public defaults, never the rest of etc or var.
const PREFIXES = ['/opt/homebrew', '/usr/local', '/home/linuxbrew/.linuxbrew']
const prefixReads = (folder: string): string[] => {
  const prefix = PREFIXES.find(p => within(folder, p) && !within(folder, '/usr/local/go'))
  if (!prefix) return []
  const openssl = list(join(prefix, 'etc')).filter(name => /^openssl@[\d.]+$/.test(name))
  return [...['Cellar', 'opt', 'lib'].map(name => join(prefix, name)), ...openssl.map(name => join(prefix, 'etc', name, 'openssl.cnf'))]
}
// Never turn an unusual install location into access to a home folder.
const coversHome = (folder: string, host: CheckToolchainHost): boolean => within(host.home, folder) || within(real(host.home) ?? host.home, folder)

/** Folders where toolchain installers put commands. A background service rarely has them on its PATH. */
export function installerPath({ home, env }: CheckToolchainHost): string {
  return [
    join(env.CARGO_HOME || join(home, '.cargo'), 'bin'), '/opt/homebrew/bin', '/usr/local/bin', '/usr/local/go/bin',
    join(home, '.local/bin'), join(home, 'Library/pnpm'), join(home, '.local/share/pnpm'),
  ].join(':')
}

// rustup's own proxy needs its writable home and may download. Resolve the
// already installed toolchain it would pick, from data only.
function rustupToolchain(root: string, host: CheckToolchainHost): { readonly name: string; readonly path?: string } {
  const folder = join(host.env.RUSTUP_HOME || join(host.home, '.rustup'))
  const pinned = readText(join(root, 'rust-toolchain.toml')) ?? readText(join(root, 'rust-toolchain'))
  const pin = pinned === undefined ? undefined : toml(pinned).toolchain
  const channel = pin && typeof pin === 'object' ? (pin as Record<string, unknown>).channel
    : pinned === undefined ? undefined : pinned.trim()
  const chosen = channel ?? toml(readText(join(folder, 'settings.toml')) ?? '').default_toolchain
  const name = typeof chosen === 'string' && /^\w[\w.-]*$/.test(chosen) ? chosen : ''
  if (!name) return { name: '' }
  const installed = join(folder, 'toolchains')
  if (!isDirectory(installed)) return { name }
  const entries = readdirSync(installed)
  const match = entries.find(entry => entry === name) ?? entries.find(entry => entry.startsWith(`${name}-`))
  return match ? { name, path: realpathSync(join(installed, match)) } : { name }
}

/** The Rust installation a check may use, or why there is none. `cargo` is the command the user installed. */
export function rustToolchain(root: string, cargo: string, host: CheckToolchainHost): CheckToolchain | CheckMissing {
  const installed = realpathSync(cargo)
  const rustup = basename(installed).startsWith('rustup') ? rustupToolchain(root, host) : undefined
  if (rustup && !rustup.path) return { missing: rustup.name ? `Rust ${rustup.name} is not installed. Install it with rustup, then try again.` : 'No Rust toolchain is selected. Choose one with rustup, then try again.' }
  const folder = rustup?.path ?? dirname(dirname(installed)), bin = join(folder, 'bin')
  if (!existsSync(join(bin, 'cargo')) || !existsSync(join(bin, 'rustc')) || coversHome(folder, host)) {
    return { missing: 'Cannot find a complete Rust installation next to cargo.' }
  }
  const cargoHome = host.env.CARGO_HOME || join(host.home, '.cargo')
  return {
    bin,
    reads: [folder, ...prefixReads(folder)],
    cache: ['registry', 'git'].flatMap(name => {
      const path = join(cargoHome, name)
      return isDirectory(path) ? [{ name, path: realpathSync(path) }] : []
    }),
  }
}

/** Build output and Cargo's own files stay out of the read-only sources. A cache folder keeps only the build output. */
export function rustCheckEnv(toolchain: CheckToolchain, temp: string, cache = temp): Record<string, string> {
  const home = join(temp, 'cargo-home')
  mkdirSync(home, { recursive: true })
  for (const { name, path: source } of toolchain.cache) if (!existsSync(join(home, name))) symlinkSync(source, join(home, name))
  return { CARGO_HOME: home, CARGO_TARGET_DIR: join(cache, 'target'), CARGO_NET_OFFLINE: 'true' }
}

// Version managers put a launcher on PATH that picks a version and may download
// it. Look at the versions they have already installed instead.
const isLauncher = (path: string): boolean => /^(?:volta(?:-shim)?|mise|asdf|rustup(?:-init)?)$/.test(basename(path)) || path.split('/').includes('shims')

const versionParts = (version: string): number[] => version.replace(/^v/, '').split(/[.-]/).map(part => Number.parseInt(part, 10) || 0)
const newest = (a: string, b: string): number => {
  const left = versionParts(a), right = versionParts(b)
  for (let i = 0; i < 3; i++) if (left[i] !== right[i]) return (right[i] ?? 0) - (left[i] ?? 0)
  return 0
}

function nodeVersions({ home, env }: CheckToolchainHost): { readonly version: string; readonly folder: string }[] {
  const fnm = env.FNM_DIR ? [env.FNM_DIR] : [join(home, '.local/share/fnm'), join(home, 'Library/Application Support/fnm'), join(home, '.fnm')]
  const folders: (readonly [string, string])[] = [
    [join(env.NVM_DIR || join(home, '.nvm'), 'versions/node'), ''],
    ...fnm.map(folder => [join(folder, 'node-versions'), 'installation'] as const),
    [join(env.VOLTA_HOME || join(home, '.volta'), 'tools/image/node'), ''],
    [join(env.MISE_DATA_DIR || join(home, '.local/share/mise'), 'installs/node'), ''],
    [join(env.ASDF_DATA_DIR || join(home, '.asdf'), 'installs/nodejs'), ''],
  ]
  return folders.flatMap(([folder, inner]) => list(folder).filter(name => /^v?\d+\.\d+\.\d+$/.test(name))
    .map(name => ({ version: name.replace(/^v/, ''), folder: join(folder, name, inner) })))
    .filter(({ folder }) => isFile(join(folder, 'bin/node')))
    .sort((a, b) => newest(a.version, b.version))
}

/** A plain version the project or its version manager asks for. Aliases such as lts/* name no installed version. */
function nodeChoice(root: string, { home, env }: CheckToolchainHost): { readonly project?: string; readonly fallback?: string } {
  const plain = (value: unknown) => typeof value === 'string' ? /^v?(\d+(?:\.\d+){0,2})$/.exec(value.trim())?.[1] : undefined
  const project = plain(table(json(readText(join(root, 'package.json'))).volta).node)
    ?? plain(readText(join(root, '.nvmrc'))) ?? plain(readText(join(root, '.node-version')))
    ?? plain(/^node(?:js)?[ \t]+(\S+)/m.exec(readText(join(root, '.tool-versions')) ?? '')?.[1])
  const fallback = plain(readText(join(env.NVM_DIR || join(home, '.nvm'), 'alias/default')))
    ?? plain(table(json(readText(join(env.VOLTA_HOME || join(home, '.volta'), 'tools/user/platform.json'))).node).runtime)
  return { ...(project ? { project } : {}), ...(fallback ? { fallback } : {}) }
}

/** The Node.js installation a check may use. `node` is the command the user installed, if there is one. */
export function nodeToolchain(root: string, node: string | null, host: CheckToolchainHost): CheckToolchain | CheckMissing {
  const versions = nodeVersions(host), { project, fallback } = nodeChoice(root, host)
  const matching = (wanted: string | undefined) => wanted ? versions.find(v => v.version === wanted || v.version.startsWith(`${wanted}.`))?.folder : undefined
  const installed = node ? real(node) : undefined
  const direct = installed && !isLauncher(installed) && basename(installed) === 'node' && basename(dirname(installed)) === 'bin' ? dirname(dirname(installed)) : undefined
  for (const candidate of [matching(project), direct, matching(fallback), versions[0]?.folder]) {
    const folder = candidate && real(candidate)
    if (!folder || coversHome(folder, host)) continue
    // Only programs and libraries: a global npmrc in etc may hold a login.
    const reads = folder === '/usr' ? [] : [join(folder, 'bin'), join(folder, 'lib'), ...prefixReads(folder)]
    return { bin: join(folder, 'bin'), reads: [...new Set(reads)].filter(existsSync), cache: [] }
  }
  return { missing: 'Cannot find Node.js. Install it, then try again.' }
}

const firstLine = (path: string): string => {
  let file: number | undefined
  try {
    file = openSync(path, 'r')
    const bytes = Buffer.alloc(256)
    return bytes.toString('latin1', 0, readSync(file, bytes, 0, bytes.length, 0)).split('\n', 1)[0]!
  } catch { return '' } finally { if (file !== undefined) closeSync(file) }
}
const runsOnNode = (path: string): boolean => /\.[cm]?js$/.test(path) || /^#!.*\bnode\b/.test(firstLine(path))

/** corepack's launcher downloads. Use the version it has already stored. */
function corepackProgram(root: string, tool: string, node: CheckToolchain, { home, env }: CheckToolchainHost): CheckStart | CheckMissing {
  const folder = env.COREPACK_HOME || join(env.XDG_CACHE_HOME || join(home, '.cache'), 'node/corepack')
  const pinned = /^(\w+)@(\d+\.\d+\.\d+[\w.-]*)/.exec(String(json(readText(join(root, 'package.json'))).packageManager ?? ''))
  const known = json(readText(join(folder, 'lastKnownGood.json')))[tool]
  const version = pinned?.[1] === tool ? pinned[2]! : typeof known === 'string' ? /^\d+\.\d+\.\d+[\w.-]*/.exec(known)?.[0] : undefined
  const at = version && real(join(folder, 'v1', tool, version))
  const bin = at && json(readText(join(at, '.corepack'))).bin
  const entry = at && (Array.isArray(bin) ? join(at, `${tool}.js`) : typeof table(bin)[tool] === 'string' ? resolve(at, table(bin)[tool] as string) : undefined)
  if (!at || !entry || !within(entry, at) || !isFile(entry)) return { missing: `${tool}${version ? ` ${version}` : ''} is not downloaded yet. Run ${tool} once in the project, then try again.` }
  return { argv: [join(node.bin, 'node'), entry], reads: [at] }
}

function packageManager(root: string, tool: string, node: CheckToolchain, programs: CheckPrograms): CheckStart | CheckMissing {
  const host = programs.toolchains, volta = join(host.env.VOLTA_HOME || join(host.home, '.volta'), 'tools/image', tool)
  const stored = list(volta).sort(newest).flatMap(version => ['js', 'cjs', 'mjs'].map(type => join(volta, version, 'bin', `${tool}.${type}`)))
  let corepack = false
  for (const candidate of [join(node.bin, tool), programs.which(tool), ...stored]) {
    const file = candidate && isFile(candidate) ? real(candidate) : undefined
    if (!file || isLauncher(file)) continue
    if (file.split('/').includes('corepack')) { corepack = true; continue }
    if (!runsOnNode(file)) return { argv: [file], reads: prefixReads(file) }
    let folder = dirname(file)
    while (folder !== dirname(folder) && !isFile(join(folder, 'package.json'))) folder = dirname(folder)
    if (folder === dirname(folder) || coversHome(folder, host)) continue
    return { argv: [join(node.bin, 'node'), file], reads: [folder] }
  }
  return corepack ? corepackProgram(root, tool, node, host) : { missing: `Cannot find ${tool}. Install it, then try again.` }
}

/** The project's own tool, as a package manager would pick it. */
function projectTool(root: string, tool: string): string | undefined {
  const file = join(root, 'node_modules/.bin', tool), target = isFile(file) ? real(file) : undefined, folder = real(root)
  return target && folder && within(target, folder) ? target : undefined
}

/** Links between a path and the real file, in the order the system follows them. */
function linksTo(path: string): string[] {
  const links: string[] = []
  for (let at = path; links.length < 32;) {
    const parts = at.split('/').slice(1)
    const index = parts.findIndex((_, i) => lstatSync(`/${parts.slice(0, i + 1).join('/')}`, { throwIfNoEntry: false })?.isSymbolicLink())
    if (index === -1) return links
    const link = `/${parts.slice(0, index + 1).join('/')}`
    links.push(link)
    at = resolve(dirname(link), readlinkSync(link), ...parts.slice(index + 1))
  }
  return links
}

/** The owner's project behind a linked checkout, where ignored environments stay. */
export function checkOwnerRoot(root: string): string {
  const link = join(root, '.git')
  if (!lstatSync(link, { throwIfNoEntry: false })?.isFile()) return root
  const target = /^gitdir: (.+?)\r?\n?$/.exec(readText(link) ?? '')?.[1]
  const entry = target && real(resolve(root, target))
  if (!entry || basename(dirname(entry)) !== 'worktrees' || basename(dirname(dirname(entry))) !== '.git') return root
  // A rewritten .git file must not open another project. Git keeps the way back outside the checkout.
  const back = readText(join(entry, 'gitdir'))?.trim()
  return back && real(resolve(entry, back)) === real(link) ? dirname(dirname(dirname(entry))) : root
}

export interface PythonEnvironment {
  readonly python: string
  readonly bin: string
  readonly reads: readonly string[]
  readonly links: readonly string[]
  readonly sites: readonly string[]
  readonly venv?: string
}

const pythonLib = (folder: string, name = ''): string | undefined => {
  const versions = list(join(folder, 'lib')).filter(entry => /^python3\.\d+t?$/.test(entry))
  const chosen = versions.find(entry => entry === name) ?? versions[0]
  return chosen && join(folder, 'lib', chosen)
}

function pythonBase(python: string, host: CheckToolchainHost): PythonEnvironment | undefined {
  const file = real(python)
  if (!file || isLauncher(file) || basename(dirname(file)) !== 'bin') return
  const folder = dirname(dirname(file))
  // Already readable. On a Mac this starts the Python in Apple's command line tools.
  if (folder === '/usr') return { python: file, bin: '/usr/bin', reads: [], links: [], sites: ['/usr/lib/python3/dist-packages'] }
  const lib = pythonLib(folder, basename(file))
  if (!lib || coversHome(folder, host)) return
  const prefix = PREFIXES.find(p => within(folder, p))
  const reads = folder.includes('.framework/Versions/') ? [folder] : [join(folder, 'bin'), join(folder, 'lib')]
  return {
    python: file, bin: dirname(file), links: linksTo(python), reads: [...reads, ...prefixReads(folder)],
    sites: [join(lib, 'site-packages'), join(lib, 'dist-packages'), ...(prefix ? [join(prefix, 'lib', basename(lib), 'site-packages')] : [])],
  }
}

/** A virtual environment and the interpreter behind it. Its pip settings stay out. */
function pythonVenv(venv: string, host: CheckToolchainHost): PythonEnvironment | undefined {
  const config = readText(join(venv, 'pyvenv.cfg')), folder = real(venv)
  if (config === undefined || !folder || coversHome(folder, host)) return
  const python = ['python', 'python3'].map(name => join(folder, 'bin', name)).find(isFile)
  const base = python && pythonBase(python, host), lib = pythonLib(folder)
  if (!python || !base || !lib) return
  const home = /^home\s*=\s*(.+?)\s*$/m.exec(config)?.[1]
  return {
    // Started by this path, not the file behind it: that is how Python finds the environment.
    python, bin: join(folder, 'bin'), venv: folder,
    reads: [...['bin', 'lib', 'lib64', 'share', 'pyvenv.cfg'].map(name => join(folder, name)).filter(existsSync), ...base.reads],
    links: [...new Set([...base.links, ...(home && isAbsolute(home) ? linksTo(home) : [])])],
    sites: [join(lib, 'site-packages'), ...(/^include-system-site-packages\s*=\s*true\s*$/mi.test(config) ? base.sites : [])],
  }
}

const hasModule = (environment: PythonEnvironment, name: string): boolean => environment.sites.some(site => existsSync(join(site, name)) || existsSync(join(site, `${name}.py`)))

/** The project's own environment, or undefined. It is ignored by Git, so it stays in the owner's project. */
export function pythonEnvironment(owner: string, host: CheckToolchainHost): PythonEnvironment | undefined {
  for (const name of ['.venv', 'venv']) {
    const found = pythonVenv(join(owner, name), host)
    if (found) return found
  }
  return undefined
}

function systemPython(programs: CheckPrograms): PythonEnvironment | undefined {
  for (const name of ['python3', 'python', '/opt/homebrew/bin/python3', '/usr/local/bin/python3', '/usr/bin/python3']) {
    const file = programs.which(name), found = file ? pythonBase(file, programs.toolchains) : undefined
    if (found) return found
  }
  return undefined
}

/** Import the checkout, not an editable install of the owner's sources. */
function pythonPath(environment: PythonEnvironment | undefined, owner: string, root: string): string {
  const paths = [root, join(root, 'src')]
  for (const site of owner === root ? [] : environment?.sites ?? []) for (const name of list(site)) {
    if (!name.endsWith('.pth')) continue
    for (const line of (readText(join(site, name)) ?? '').split(/\r?\n/)) {
      if (!isAbsolute(line) || !within(resolve(line), owner)) continue
      const inside = relative(owner, resolve(line))
      if (inside.split('/')[0] !== '.git' && !inside.includes(':')) paths.push(join(root, inside))
    }
  }
  return [...new Set(paths)].join(':')
}

function pythonStart(argv: readonly string[], project: PythonEnvironment | undefined, programs: CheckPrograms, folders: CheckFolders | undefined): CheckStart | CheckMissing {
  const check = pythonCheck(argv)!, { tool } = check
  const absent = { missing: project ? `${tool} is not installed in this project’s Python environment. Install it there, then try again.`
    : `Cannot find ${tool}. Install it in a .venv folder in the project, then try again.` }
  if (argv[0] === 'uv' && !project) return { missing: 'This project has no .venv folder. Run uv sync in it, then try again.' }
  // pytest writes its cache next to the sources unless told otherwise.
  const options = tool === 'pytest' && folders ? ['-o', `cache_dir=${join(folders.temp, 'pytest-cache')}`] : []
  // A checkout holds no ignored sources, and looking for ignore rules needs the closed .git file.
  const args = tool === 'ruff' ? [check.args[0]!, '--no-fix', '--no-respect-gitignore', ...check.args.slice(1)] : [...options, ...check.args]
  const run = (environment: PythonEnvironment): CheckStart | undefined => {
    const { reads, links } = environment
    if (tool === 'ruff') {
      const file = join(environment.bin, 'ruff')
      return isFile(file) ? { argv: [realpathSync(file), ...args], reads, links } : undefined
    }
    return tool === 'unittest' || hasModule(environment, tool) ? { argv: [environment.python, '-m', tool, ...args], reads, links } : undefined
  }
  const own = project && run(project)
  if (own) return own
  // Without the project's packages, another environment's pytest would only fail in a confusing way.
  if (argv[0] === 'uv' || (project && tool === 'pytest')) return absent
  const installed = argv[0] === tool ? programs.which(tool) : null, file = installed ? real(installed) : undefined
  if (file && !isLauncher(file)) {
    // Tool installers give each command its own environment.
    const own = pythonVenv(dirname(dirname(file)), programs.toolchains), started = own && run(own)
    if (started) return started
    if (tool === 'ruff' && !firstLine(file).startsWith('#!')) return { argv: [file, ...args], reads: prefixReads(file) }
  }
  const system = systemPython(programs)
  if (!system) return { missing: 'Cannot find Python. Install it or create a .venv folder in the project, then try again.' }
  return run(system) ?? absent
}

/** The Go installation and module sources a check may read, or why there is none. */
export function goToolchain(go: string, host: CheckToolchainHost): CheckToolchain | CheckMissing {
  const file = real(go), folder = file && !isLauncher(file) ? dirname(dirname(file)) : undefined
  if (!folder || !isFile(join(folder, 'bin/go')) || !isDirectory(join(folder, 'src/runtime')) || coversHome(folder, host)) {
    return { missing: 'Cannot find a complete Go installation next to go.' }
  }
  const { GOMODCACHE, GOPATH } = host.env
  const modules = real(GOMODCACHE || join(GOPATH?.split(':')[0] || join(host.home, 'go'), 'pkg/mod'))
  const shared = modules && isDirectory(modules) && !coversHome(modules, host) ? [{ name: 'modules', path: modules }] : []
  return { bin: join(folder, 'bin'), reads: [folder, ...prefixReads(folder)], cache: shared }
}

export function goCheckEnv(toolchain: CheckToolchain, { root, temp, cache = temp }: CheckFolders): Record<string, string> {
  const modules = toolchain.cache[0]?.path
  return {
    GOROOT: dirname(toolchain.bin), GOPATH: join(temp, 'go'), GOCACHE: join(cache, 'go-build'), ...(modules ? { GOMODCACHE: modules } : {}),
    GOPROXY: 'off', GOSUMDB: 'off', GOTOOLCHAIN: 'local', GOENV: 'off', GOTELEMETRY: 'off',
    GOFLAGS: isFile(join(root, 'vendor/modules.txt')) ? '-mod=vendor' : '-mod=readonly',
  }
}

/**
 * Commands named bun and bunx for a project's scripts. With --bun, Bun stands in
 * for node through a folder shared by every program on this computer. A check
 * cannot use that one, so these commands put a private folder first.
 */
// macOS answers names through a system service that would also let a check reach
// the internet's name servers. Only this computer's own name is answered here.
const LOCALHOST = `const dns = require('node:dns')
const own = (lookup, name, options, done) => {
  if (typeof options === 'function') { done = options; options = {} }
  if (String(name).toLowerCase() !== 'localhost') return lookup(name, options, done)
  const { family, all } = typeof options === 'number' ? { family: options } : options || {}
  const six = family === 6 || family === 'IPv6', answer = { address: six ? '::1' : '127.0.0.1', family: six ? 6 : 4 }
  process.nextTick(() => all ? done(null, [answer]) : done(null, answer.address, answer.family))
}
const { lookup } = dns, wait = dns.promises.lookup
dns.lookup = (name, options, done) => own(lookup, name, options, done)
dns.promises.lookup = (name, options) => String(name).toLowerCase() !== 'localhost' ? wait(name, options)
  : new Promise(resolve => own(lookup, name, options || {}, (_error, address, family) => resolve(Array.isArray(address) ? address : { address, family })))
require('node:module').syncBuiltinESMExports()
`
function localhostFile(temp: string): string {
  const path = join(temp, 'localhost.cjs')
  if (!existsSync(path)) writeFileSync(path, LOCALHOST)
  return path
}

function bunFolder(bun: string, temp: string): string {
  const folder = join(temp, 'bun-command'), quoted = (path: string) => `'${path.replaceAll("'", "'\\''")}'`
  if (existsSync(join(folder, 'bunx'))) return folder
  for (const link of ['run/bun', 'run/bunx', 'node/node']) {
    mkdirSync(dirname(join(folder, link)), { recursive: true })
    symlinkSync(bun, join(folder, link))
  }
  for (const name of ['bun', 'bunx']) {
    writeFileSync(join(folder, name), `#!/bin/sh\ncase " $* " in *" --bun "*) PATH=${quoted(join(folder, 'node'))}:$PATH; export PATH;; esac\nexec ${quoted(join(folder, 'run', name))} "$@"\n`, { mode: 0o755 })
  }
  return folder
}

const APPLE_TOOLS = '/Library/Developer/CommandLineTools'
// SwiftPM starts a sandbox of its own, which cannot run inside this one, and
// otherwise keeps caches and logins in the home folder.
function swiftStart(root: string, args: readonly string[], programs: CheckPrograms, folders: CheckFolders | undefined): CheckStart | CheckMissing {
  // A named folder may still be missing its package. Then Swift's own error is the answer.
  if (args[1] !== '--package-path' && !isFile(join(root, 'Package.swift'))) return { missing: 'This project has no Package.swift file. Choose a check that fits the project.', manifest: 'Package.swift' }
  const swift = programs.which('swift')
  if (!swift || !isFile(join(APPLE_TOOLS, 'usr/bin/swift'))) return { missing: 'Swift checks need Apple’s command line tools. Install them with xcode-select --install, then try again.' }
  const [action = '', ...rest] = args, temp = folders?.temp ?? '', build = join(folders?.cache ?? temp, 'swift')
  // The newer build system links through the shared temporary folder, which stays
  // closed. The native one must be told where Apple keeps the Testing library.
  const library = join(APPLE_TOOLS, 'Library/Developer'), frameworks = join(library, 'Frameworks')
  const testing = isDirectory(frameworks) ? [
    ...['-F', frameworks].flatMap(flag => ['-Xswiftc', flag]),
    ...['-F', frameworks, '-rpath', frameworks, '-rpath', join(library, 'usr/lib')].flatMap(flag => ['-Xlinker', flag]),
  ] : []
  return { reads: [], argv: [
    swift, action, '--build-system', 'native', '--disable-sandbox', '--disable-automatic-resolution', '--scratch-path', build, '--cache-path', join(temp, 'swift-cache'),
    '--config-path', join(temp, 'swift-config'), '--security-path', join(temp, 'swift-security'), ...testing, ...rest,
  ] }
}

const found = <T extends object>(value: T | CheckMissing | undefined): T | undefined => value && !('missing' in value) ? value : undefined
const NODE_RUNNERS = new Set(['npm', 'pnpm', 'yarn', 'vitest', 'jest', 'tsc'])
const PYTHON_PROJECT = ['pyproject.toml', 'setup.py', 'setup.cfg', 'pytest.ini', 'tox.ini', 'requirements.txt', 'uv.lock']

const MANIFESTS = ['Cargo.toml', 'go.mod', 'go.work', 'package.json', 'Package.swift', ...PYTHON_PROJECT]
const NOT_A_PROJECT = new Set(['node_modules', 'target', 'dist', 'build', 'vendor', 'venv', 'coverage'])
/** The project itself, then parts of it up to two folders down that have their own manifest. */
function projectFolders(root: string): string[] {
  const folders = [root]
  let level = [root], seen = 0
  for (let depth = 0; depth < 2; depth++) {
    const next: string[] = []
    for (const parent of level) {
      let entries
      try { entries = readdirSync(parent, { withFileTypes: true }) } catch { continue }
      for (const entry of entries) {
        if (!entry.isDirectory() || entry.name.startsWith('.') || NOT_A_PROJECT.has(entry.name.toLowerCase()) || ++seen > 500) continue
        next.push(join(parent, entry.name))
      }
    }
    folders.push(...next.filter(folder => MANIFESTS.some(name => existsSync(join(folder, name)))).sort())
    level = next
  }
  return folders
}

/** Resolve the project's tools from files alone. Nothing is started, installed or downloaded. */
export function checkPlan(root: string, programs: CheckPrograms): CheckPlan {
  const host = programs.toolchains, projects = projectFolders(root)
  const first = (...names: string[]) => projects.find(folder => names.some(name => existsSync(join(folder, name)))), has = (name: string) => first(name) !== undefined
  const crate = first('Cargo.toml'), cargo = crate ? programs.which('cargo') : null, rust = crate && cargo ? rustToolchain(crate, cargo, host) : undefined
  const go = has('go.mod') || has('go.work') ? programs.which('go') : null, golang = go ? goToolchain(go, host) : undefined
  let node: CheckToolchain | CheckMissing | undefined
  const nodejs = () => node ??= nodeToolchain(first('package.json') ?? root, programs.which('node'), host)
  if (has('package.json')) nodejs()
  const bun = has('package.json') ? real(programs.which('bun') ?? '') : undefined
  const pnpm = ['pnpm-lock.yaml', 'pnpm-workspace.yaml'].some(has) || String(json(readText(join(root, 'package.json'))).packageManager ?? '').startsWith('pnpm@')
  const owner = checkOwnerRoot(root)
  let python: PythonEnvironment | undefined
  for (const folder of projects) if ((python = pythonEnvironment(join(owner, relative(root, folder)), host))) break
  const pythonic = python !== undefined || PYTHON_PROJECT.some(has)
  const tools = [found(rust), found(node), found(golang)].filter(tool => tool !== undefined)
  return {
    reads: [...new Set([...tools.flatMap(tool => [...tool.reads, ...tool.cache.map(c => c.path)]), ...python?.reads ?? [], ...(bun ? [bun] : [])])],
    links: python?.links ?? [],
    path: [...(python ? [python.bin] : []), ...tools.map(tool => tool.bin)],
    env: folders => {
      const { temp, cache = temp } = folders, rustc = found(rust), gopher = found(golang)
      return {
        ...(rustc ? rustCheckEnv(rustc, temp, cache) : {}),
        ...(gopher ? goCheckEnv(gopher, folders) : {}),
        // Scripts often start bun themselves, and it may only be installed inside Xerxes.
        ...(bun ? { PATH: bunFolder(bun, temp) } : {}),
        ...(found(node) ? {
          npm_config_userconfig: join(temp, '.npmrc'), npm_config_globalconfig: join(temp, 'npmrc'), npm_config_cache: join(temp, 'npm-cache'),
          NODE_OPTIONS: `--require ${JSON.stringify(localhostFile(temp))}`,
          npm_config_offline: 'true', npm_config_update_notifier: 'false', COREPACK_ENABLE_NETWORK: '0',
        } : {}),
        // pnpm would otherwise reinstall, or download another version of itself, before it runs a script.
        ...(pnpm ? Object.fromEntries(['npm', 'pnpm'].flatMap(name => ['verify_deps_before_run', 'manage_package_manager_versions'].map(key => [`${name}_config_${key}`, 'false']))) : {}),
        ...(has('Package.swift') ? { CLANG_MODULE_CACHE_PATH: join(cache, 'swift-modules'), SWIFTPM_MODULECACHE_OVERRIDE: join(cache, 'swift-modules') } : {}),
        ...(pythonic ? {
          PYTHONPATH: pythonPath(python, owner, root), PYTHONDONTWRITEBYTECODE: '1', PYTHONNOUSERSITE: '1',
          RUFF_CACHE_DIR: join(cache, 'ruff'), MYPY_CACHE_DIR: join(cache, 'mypy'), HYPOTHESIS_STORAGE_DIRECTORY: join(temp, 'hypothesis'),
          ...(python?.venv ? { VIRTUAL_ENV: python.venv } : {}),
        } : {}),
      }
    },
    start: (argv, folders) => {
      const [runner = '', ...args] = argv, place = join(root, checkFolder(argv)?.folder ?? '')
      if (pythonCheck(argv)) return pythonStart(argv, python, programs, folders)
      if (runner === 'cargo' && args[0] === 'clippy' && rust && !('missing' in rust) && !['cargo-clippy', 'clippy-driver'].every(name => isFile(join(rust.bin, name)))) {
        return { missing: 'Clippy is not installed for this Rust toolchain. Install it with rustup component add clippy, then try again.' }
      }
      if (runner === 'cargo' && rust) return 'missing' in rust ? rust : { argv: [join(rust.bin, 'cargo'), ...args], reads: [] }
      if (runner === 'go' && golang) return 'missing' in golang ? golang : { argv: [join(golang.bin, 'go'), ...args], reads: [] }
      if (runner === 'swift') return swiftStart(root, args, programs, folders)
      if (NODE_RUNNERS.has(runner)) {
        const toolchain = nodejs()
        if ('missing' in toolchain) return toolchain
        if (['npm', 'pnpm', 'yarn'].includes(runner)) {
          const manager = packageManager(place, runner, toolchain, programs)
          return 'missing' in manager ? manager : { argv: [...manager.argv, ...args], reads: [...toolchain.reads, ...manager.reads] }
        }
        const own = projectTool(root, runner)
        if (own) return { argv: [...(runsOnNode(own) ? [join(toolchain.bin, 'node')] : []), own, ...args], reads: toolchain.reads }
        const global = packageManager(root, runner, toolchain, programs)
        return 'missing' in global ? { missing: `${runner} is missing from the isolated checkout. Install the project’s dependencies, then try again.` }
          : { argv: [...global.argv, ...args], reads: [...toolchain.reads, ...global.reads] }
      }
      const file = programs.which(runner)
      return file ? { argv: [realpathSync(file), ...args], reads: [] } : { missing: `Cannot find ${runner}. Choose a check available on this host.` }
    },
  }
}
