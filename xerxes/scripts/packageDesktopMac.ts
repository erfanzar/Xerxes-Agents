// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Wraps the compiled desktop files in a genuinely branded macOS application.
 * app.setName() changes Electron's runtime label, but macOS still identifies a
 * source launch from Electron.app by that host bundle's Info.plist. Packaging
 * replaces that outer identity so Dock, menu bar, Finder, and Activity Monitor
 * all see Xerxes Agents rather than Electron.
 */

import { existsSync } from 'node:fs'
import { chmod, cp, lstat, mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const productName = 'Xerxes Agents'
const packageDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const repositoryDirectory = resolve(packageDirectory, '..')
const outputDirectory = join(packageDirectory, 'dist')
// Keep build inputs in dist, but allow verification/release packaging away
// from a bundle currently backing a running app or daemon.
const packageOutputDirectory = process.env.XERXES_DESKTOP_PACKAGE_DIR?.trim()
  ? resolve(process.env.XERXES_DESKTOP_PACKAGE_DIR.trim()) : outputDirectory
const applicationBundle = join(packageOutputDirectory, `${productName}.app`)
/**
 * Hardened-runtime entitlements Electron needs: V8 and bun compile code at
 * run time (without allow-jit V8 cannot reserve its code range and the app
 * aborts at launch), native modules load unsigned by this team, and
 * dictation records from the microphone.
 */
const ENTITLEMENTS = join(packageDirectory, 'scripts', 'desktop.entitlements.plist')

async function run(command: string, arguments_: string[]): Promise<void> {
  const process = Bun.spawn([command, ...arguments_], { stdout: 'inherit', stderr: 'inherit' })
  const exitCode = await process.exited
  if (exitCode !== 0) throw new Error(`${command} exited with status ${exitCode}`)
}

function replacePlistString(plist: string, key: string, value: string): string {
  const expression = new RegExp(`(<key>${key}</key>\\s*<string>)[^<]*(</string>)`)
  if (!expression.test(plist)) throw new Error(`Electron Info.plist is missing ${key}`)
  return plist.replace(expression, `$1${value}$2`)
}

async function brandHelperBundles(frameworks: string): Promise<void> {
  for (const suffix of ['', ' (GPU)', ' (Plugin)', ' (Renderer)']) {
    const sourceName = `Electron Helper${suffix}`
    const productHelperName = `${productName} Helper${suffix}`
    const sourceBundle = join(frameworks, `${sourceName}.app`)
    const productBundle = join(frameworks, `${productHelperName}.app`)
    await rename(sourceBundle, productBundle)
    await rename(
      join(productBundle, 'Contents', 'MacOS', sourceName),
      join(productBundle, 'Contents', 'MacOS', productHelperName),
    )
    const plistPath = join(productBundle, 'Contents', 'Info.plist')
    let plist = await readFile(plistPath, 'utf8')
    const role = suffix.replaceAll(/[^A-Za-z]+/g, '').toLowerCase()
    plist = replacePlistString(plist, 'CFBundleIdentifier', `dev.xerxes.agents.helper${role ? `.${role}` : ''}`)
    plist = replacePlistString(plist, 'CFBundleName', productHelperName)
    await writeFile(plistPath, plist, 'utf8')
  }
}

async function createIcon(destination: string): Promise<void> {
  const source = join(repositoryDirectory, 'assets', 'logo.png')
  const iconset = join(outputDirectory, '.xerxes-agents.iconset')
  await rm(iconset, { recursive: true, force: true })
  await mkdir(iconset, { recursive: true })
  for (const size of [16, 32, 128, 256, 512]) {
    await run('sips', ['-z', String(size), String(size), source, '--out', join(iconset, `icon_${size}x${size}.png`)])
    const retina = size * 2
    await run('sips', ['-z', String(retina), String(retina), source, '--out', join(iconset, `icon_${size}x${size}@2x.png`)])
  }
  await run('iconutil', ['-c', 'icns', iconset, '-o', destination])
  await rm(iconset, { recursive: true, force: true })
}

async function packageDesktopMac(): Promise<void> {
  if (process.platform !== 'darwin') {
    console.log('skipped macOS desktop bundle packaging on this platform')
    return
  }

  const electronEntry = Bun.resolveSync('electron', packageDirectory)
  if (!electronEntry) throw new Error('desktop packaging could not resolve Electron')
  const sourceBundle = join(dirname(electronEntry), 'dist', 'Electron.app')
  const contents = join(applicationBundle, 'Contents')
  const resources = join(contents, 'Resources')
  const sourceExecutable = join(contents, 'MacOS', 'Electron')
  const productExecutable = join(contents, 'MacOS', productName)

  const packageRecord = JSON.parse(await readFile(join(packageDirectory, 'package.json'), 'utf8')) as {
    readonly version?: unknown
  }
  const version = typeof packageRecord.version === 'string' ? packageRecord.version : ''
  if (!version) throw new Error('desktop packaging needs package.json version')

  await mkdir(packageOutputDirectory, { recursive: true })
  await rm(applicationBundle, { recursive: true, force: true })
  // Keep the framework's relative symlinks (Versions/Current, …) as they are:
  // cp otherwise rewrites them to absolute paths into node_modules, and
  // codesign then rejects the framework as having unsealed contents.
  await cp(sourceBundle, applicationBundle, { recursive: true, verbatimSymlinks: true })
  await rename(sourceExecutable, productExecutable)
  await brandHelperBundles(join(contents, 'Frameworks'))
  await rm(join(resources, 'app'), { recursive: true, force: true })
  await cp(join(outputDirectory, 'desktop'), join(resources, 'app'), { recursive: true })
  // A branded .app cannot find the runtime from a workspace-relative path: the
  // bundle's main is Resources/app, not <checkout>/dist/desktop. Copy the
  // compiled CLI next to it so the packaged shell can launch a daemon for any
  // chosen workspace without XERXES_TUI_BUN_DAEMON.
  const runtimeDirectory = join(resources, 'runtime')
  await rm(runtimeDirectory, { recursive: true, force: true })
  await cp(join(outputDirectory, 'cli.js'), join(runtimeDirectory, 'cli.js'))
  // The source fingerprint stamped by writeBuildId: daemons spawned from this
  // bundled runtime announce it, matching the fingerprint the renderer build
  // baked in — without it every packaged daemon trips the compatibility
  // banner by construction.
  await cp(join(outputDirectory, 'build-id'), join(runtimeDirectory, 'build-id'))
  // These assets are loaded from disk, so the CLI bundler cannot include them.
  // Keep missing build outputs fatal rather than shipping a partially working app.
  await copyDesktopRuntimeAssets(outputDirectory, runtimeDirectory)
  const mobileBundle = join(outputDirectory, 'mobile')
  if (existsSync(mobileBundle)) {
    await cp(mobileBundle, join(runtimeDirectory, 'mobile'), { recursive: true })
  }

  // Finder launches do not inherit a shell PATH. Ship the build runtime alongside the CLI.
  await cp(process.execPath, join(resources, 'bun'))
  await chmod(join(resources, 'bun'), 0o755)
  await cp(join(packageDirectory, 'assets', 'notices', 'Bun-LICENSE.md'), join(resources, 'Bun-LICENSE.md'))
  await writeFile(join(resources, 'Bun-version.txt'), `${Bun.version}\nSource and build instructions: https://github.com/oven-sh/bun/tree/bun-v${Bun.version}\n`)

  const iconName = 'xerxes-agents.icns'
  await createIcon(join(resources, iconName))

  const plistPath = join(contents, 'Info.plist')
  let plist = await readFile(plistPath, 'utf8')
  plist = replacePlistString(plist, 'CFBundleDisplayName', productName)
  plist = replacePlistString(plist, 'CFBundleExecutable', productName)
  plist = replacePlistString(plist, 'CFBundleIconFile', iconName)
  plist = replacePlistString(plist, 'CFBundleIdentifier', 'dev.xerxes.agents')
  plist = replacePlistString(plist, 'CFBundleName', productName)
  plist = replacePlistString(plist, 'CFBundleShortVersionString', version)
  plist = replacePlistString(plist, 'CFBundleVersion', version)
  const insertRootPlistString = (xml: string, key: string, value: string): string => {
    if (xml.includes(`<key>${key}</key>`)) return replacePlistString(xml, key, value)
    const rootClose = xml.lastIndexOf('</dict>')
    if (rootClose === -1) throw new Error('Electron Info.plist is missing root </dict>')
    return `${xml.slice(0, rootClose)}  <key>${key}</key>\n  <string>${value}</string>\n${xml.slice(rootClose)}`
  }
  plist = insertRootPlistString(
    plist,
    'NSMicrophoneUsageDescription',
    'Record speech only when you choose Dictate, then transcribe it into your draft.',
  )
  plist = insertRootPlistString(plist, 'NSUserNotificationAlertStyle', 'banner')
  await writeFile(plistPath, plist, 'utf8')

  // Modifying a vendor-signed Electron.app invalidates its outer signature.
  // Release signing needs a Developer ID Application certificate; with one
  // available (keychain or XERXES_SIGN_IDENTITY) we sign for real with the
  // hardened runtime so Gatekeeper can verify downloads, and notarize when
  // App Store Connect credentials are present. Without them the bundle falls
  // back to an ad-hoc deep signature, which is launchable locally but will
  // be quarantine-blocked for anyone downloading it — the release notes must
  // then carry the `xattr -dr com.apple.quarantine` workaround.
  const identity =
    process.env.XERXES_SIGN_IDENTITY?.trim() || (await developerIdIdentity())
  if (identity) {
    await signForRelease(applicationBundle, identity)
    const notarized = await notarizeIfPossible(applicationBundle)
    if (!notarized) {
      console.warn('signed but not notarized — set ASC key credentials to notarize')
    }
  } else {
    // An ad-hoc signature is pinned to this build's hash, so macOS treats every
    // update as a new app and forgets its Screen Recording and Accessibility
    // grants. A local certificate that stays the same across builds keeps them
    // on this Mac (create it once with `bun run --cwd xerxes signing:local`).
    const local = await localSigningIdentity()
    if (local) {
      await run('codesign', ['--force', '--deep', '--sign', local, applicationBundle])
      console.warn(`signed with the local identity "${LOCAL_SIGNING_NAME}" — permissions persist on this Mac; downloads still need a Developer ID`)
    } else {
      await run('codesign', ['--force', '--deep', '--sign', '-', applicationBundle])
      console.warn('no Developer ID or local signing identity — ad-hoc signed; macOS forgets privacy permissions on every update and downloads will be quarantine-blocked')
    }
  }
  console.log(`packaged ${applicationBundle}`)
}

/** Common name of the self-signed certificate created by scripts/createLocalSigningIdentity.ts. */
export const LOCAL_SIGNING_NAME = 'Xerxes Agents Local Signing'

/**
 * SHA-1 of the local signing identity in a `security find-identity -p codesigning`
 * listing. A self-signed certificate is reported as not trusted, so the listing
 * must be the full one (without -v); codesign signs with it regardless.
 */
export function parseLocalSigningIdentity(listing: string): string | undefined {
  for (const line of listing.split('\n')) {
    const match = /^\s*\d+\)\s+([0-9A-F]{40})\s+"([^"]+)"/.exec(line)
    if (match && match[2] === LOCAL_SIGNING_NAME) return match[1]
  }
  return undefined
}

async function localSigningIdentity(): Promise<string | undefined> {
  try {
    const proc = Bun.spawn(['security', 'find-identity', '-p', 'codesigning'], { stdout: 'pipe', stderr: 'ignore' })
    const listing = await new Response(proc.stdout).text()
    await proc.exited
    return parseLocalSigningIdentity(listing)
  } catch {
    return undefined
  }
}

/** First "Developer ID Application" identity in the keychain, if any. */
async function developerIdIdentity(): Promise<string | undefined> {
  try {
    const proc = Bun.spawn(['security', 'find-identity', '-v', '-p', 'codesigning'], {
      stdout: 'pipe',
      stderr: 'ignore',
    })
    const listing = await new Response(proc.stdout).text()
    await proc.exited
    return listing
      .split('\n')
      .find(line => line.includes('Developer ID Application'))
      ?.match(/"([^"]+)"/)?.[1]
  } catch {
    return undefined
  }
}

/**
 * Notarize and staple when App Store Connect credentials exist. Accepts
 * either key profile (XERXES_NOTARY_KEY_PROFILE, stored via
 * `notarytool store-credentials`) or explicit key/id/issuer env triple.
 * Returns false when no credentials are configured.
 */
/**
 * Hardened-runtime signing, inside out. `codesign --deep` re-signs nested
 * bundles but not the plain dylibs in a framework's Libraries folder, which
 * then keep Electron's team ID: under the hardened runtime dyld refuses to
 * load them ("different Team IDs") and the app dies at launch. The bundled
 * bun is re-signed too, since notarization needs every executable under this
 * identity. Every piece gets the entitlements, and the app itself is signed
 * last without --deep so the helpers keep theirs.
 */
async function signForRelease(applicationBundle: string, identity: string): Promise<void> {
  const sign = (target: string) => run('codesign', [
    '--force', '--options', 'runtime', '--timestamp', '--entitlements', ENTITLEMENTS, '--sign', identity, target,
  ])
  const frameworks = join(applicationBundle, 'Contents', 'Frameworks')
  for (const entry of await readdir(frameworks, { recursive: true })) {
    const file = join(frameworks, String(entry))
    if (file.endsWith('.dylib') && (await lstat(file)).isFile()) await sign(file)
  }
  const nested = await readdir(frameworks)
  for (const entry of nested) if (entry.endsWith('.app')) await sign(join(frameworks, entry))
  for (const entry of nested) if (entry.endsWith('.framework')) await sign(join(frameworks, entry))
  await sign(join(applicationBundle, 'Contents', 'Resources', 'bun'))
  await sign(applicationBundle)
}

async function notarizeIfPossible(applicationBundle: string): Promise<boolean> {
  const profile = process.env.XERXES_NOTARY_KEY_PROFILE?.trim()
  const keyPath = process.env.XERXES_ASC_KEY_PATH?.trim()
  const keyId = process.env.XERXES_ASC_KEY_ID?.trim()
  const issuer = process.env.XERXES_ASC_ISSUER_ID?.trim()
  const authArgs = profile
    ? ['--keychain-profile', profile]
    : keyPath && keyId && issuer
      ? ['--key', keyPath, '--key-id', keyId, '--issuer', issuer]
      : undefined
  if (!authArgs) return false

  const archive = `${applicationBundle}.zip`
  await run('ditto', ['-c', '-k', '--keepParent', applicationBundle, archive])
  try {
    await run('xcrun', ['notarytool', 'submit', archive, '--wait', ...authArgs])
    await run('xcrun', ['stapler', 'staple', applicationBundle])
    return true
  } finally {
    await rm(archive, { force: true })
  }
}

/** Preserve runtime files resolved dynamically from the packaged CLI directory. */
export async function copyDesktopRuntimeAssets(source: string, destination: string): Promise<void> {
  for (const asset of ['skills', 'default', 'sandboxShim.ts']) {
    await cp(join(source, asset), join(destination, asset), { recursive: true })
  }
}

if (import.meta.main) await packageDesktopMac()
