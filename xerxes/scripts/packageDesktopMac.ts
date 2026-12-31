// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Wraps the compiled desktop files in a branded macOS .app bundle with signing & notarization. */

import { existsSync } from 'node:fs'
import { chmod, cp, lstat, mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'

import { DIST_DIR, PACKAGE_DIR, readPackageVersion, REPO_ROOT, runCommand } from './buildCommon.js'
import { buildFfmpeg, checkFfmpegTools, FFMPEG_RUNTIME_DIR, FFMPEG_TOOLS, installFfmpeg, signatureProblems } from './ffmpegBundle.js'
import { validatePackagedVoice } from './phononToolchain.js'
import { TINYASR_HELPER, tinyAsrProblems } from './tinyAsrToolchain.js'

const productName = 'Xerxes Agents'
const packageOutputDirectory = process.env.XERXES_DESKTOP_PACKAGE_DIR?.trim() ? resolve(process.env.XERXES_DESKTOP_PACKAGE_DIR.trim()) : DIST_DIR
const applicationBundle = join(packageOutputDirectory, `${productName}.app`)
const ENTITLEMENTS = join(PACKAGE_DIR, 'scripts', 'desktop.entitlements.plist')

/** Common name of the self-signed certificate created by scripts/createLocalSigningIdentity.ts. */
export const LOCAL_SIGNING_NAME = 'Xerxes Agents Local Signing'

const run = (cmd: string, args: string[]): Promise<void> => runCommand([cmd, ...args])

function replacePlistString(plist: string, key: string, value: string): string {
  const expr = new RegExp(`(<key>${key}</key>\\s*<string>)[^<]*(</string>)`)
  if (!expr.test(plist)) throw new Error(`Electron Info.plist is missing ${key}`)
  return plist.replace(expr, `$1${value}$2`)
}

async function brandHelperBundles(frameworks: string): Promise<void> {
  for (const suffix of ['', ' (GPU)', ' (Plugin)', ' (Renderer)']) {
    const srcName = `Electron Helper${suffix}`, dstName = `${productName} Helper${suffix}`
    const dstBundle = join(frameworks, `${dstName}.app`)
    await rename(join(frameworks, `${srcName}.app`), dstBundle)
    await rename(join(dstBundle, 'Contents/MacOS', srcName), join(dstBundle, 'Contents/MacOS', dstName))
    const plistPath = join(dstBundle, 'Contents/Info.plist')
    const role = suffix.replaceAll(/[^A-Za-z]+/g, '').toLowerCase()
    let plist = await readFile(plistPath, 'utf8')
    plist = replacePlistString(plist, 'CFBundleIdentifier', `dev.xerxes.agents.helper${role ? `.${role}` : ''}`)
    plist = replacePlistString(plist, 'CFBundleName', dstName)
    await writeFile(plistPath, plist, 'utf8')
  }
}

async function createIcon(destination: string): Promise<void> {
  const source = join(REPO_ROOT, 'assets/logo.png')
  const iconset = join(DIST_DIR, '.xerxes-agents.iconset')
  await rm(iconset, { recursive: true, force: true })
  await mkdir(iconset, { recursive: true })
  await Promise.all([16, 32, 128, 256, 512].flatMap(s => [
    run('sips', ['-z', String(s), String(s), source, '--out', join(iconset, `icon_${s}x${s}.png`)]),
    run('sips', ['-z', String(s * 2), String(s * 2), source, '--out', join(iconset, `icon_${s}x${s}@2x.png`)]),
  ]))
  await run('iconutil', ['-c', 'icns', iconset, '-o', destination])
  await rm(iconset, { recursive: true, force: true })
}

async function packageDesktopMac(): Promise<void> {
  if (process.platform !== 'darwin') { console.log('skipped macOS desktop bundle packaging on this platform'); return }
  const electronEntry = Bun.resolveSync('electron', PACKAGE_DIR)
  if (!electronEntry) throw new Error('desktop packaging could not resolve Electron')
  const contents = join(applicationBundle, 'Contents'), resources = join(contents, 'Resources')
  const version = await readPackageVersion(PACKAGE_DIR, 'desktop packaging')
  // Refuse to wrap a desktop build that silently lost the Phonon voice.
  const voiceBuild = await validatePackagedVoice(join(DIST_DIR, 'desktop'))
  if (!voiceBuild.phonon) console.warn(`Packaging a deliberate fallback-voice build: ${voiceBuild.reason}`)
  else await requireTinyAsr(join(DIST_DIR, 'desktop'))
  // LGPL ffmpeg and ffprobe for local media, built (or reused from the cache) before the bundle is touched.
  const ffmpeg = await buildFfmpeg()

  await mkdir(packageOutputDirectory, { recursive: true })
  await rm(applicationBundle, { recursive: true, force: true })
  await cp(join(dirname(electronEntry), 'dist/Electron.app'), applicationBundle, { recursive: true, verbatimSymlinks: true })
  await rename(join(contents, 'MacOS/Electron'), join(contents, 'MacOS', productName))
  await brandHelperBundles(join(contents, 'Frameworks'))
  await rm(join(resources, 'app'), { recursive: true, force: true })
  await cp(join(DIST_DIR, 'desktop'), join(resources, 'app'), { recursive: true })

  const runtimeDir = join(resources, 'runtime')
  await rm(runtimeDir, { recursive: true, force: true })
  await cp(join(DIST_DIR, 'cli.js'), join(runtimeDir, 'cli.js'))
  await cp(join(DIST_DIR, 'build-id'), join(runtimeDir, 'build-id'))
  await copyDesktopRuntimeAssets(DIST_DIR, runtimeDir)
  if (existsSync(join(DIST_DIR, 'mobile'))) await cp(join(DIST_DIR, 'mobile'), join(runtimeDir, 'mobile'), { recursive: true })
  await buildUpdateHelper(runtimeDir)
  await installFfmpeg(ffmpeg, runtimeDir, resources)

  await cp(process.execPath, join(resources, 'bun'))
  await chmod(join(resources, 'bun'), 0o755)
  await cp(join(PACKAGE_DIR, 'assets/notices/Bun-LICENSE.md'), join(resources, 'Bun-LICENSE.md'))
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
  const insertRoot = (xml: string, key: string, val: string): string => {
    if (xml.includes(`<key>${key}</key>`)) return replacePlistString(xml, key, val)
    const close = xml.lastIndexOf('</dict>')
    if (close === -1) throw new Error('Electron Info.plist is missing root </dict>')
    return `${xml.slice(0, close)}  <key>${key}</key>\n  <string>${val}</string>\n${xml.slice(close)}`
  }
  plist = insertRoot(plist, 'NSMicrophoneUsageDescription', 'Use the microphone when you start dictation or live voice. Live voice transcribes audio on this Mac.')
  plist = insertRoot(plist, 'NSUserNotificationAlertStyle', 'banner')
  await writeFile(plistPath, plist, 'utf8')

  const identity = process.env.XERXES_SIGN_IDENTITY?.trim() || (await findIdentity(['-v'], line => line.includes('Developer ID Application') ? line.match(/"([^"]+)"/)?.[1] : undefined))
  if (identity) {
    await signForRelease(applicationBundle, identity)
    await checkSignedFfmpeg(applicationBundle)
    if (!(await notarizeIfPossible(applicationBundle))) console.warn('signed but not notarized — set ASC key credentials to notarize')
  } else {
    const local = await findIdentity([], line => parseLocalSigningIdentity(line))
    if (local) {
      await signFfmpeg(applicationBundle, local, false)
      await run('codesign', ['--force', '--deep', '--sign', local, applicationBundle])
      console.warn(`signed with the local identity "${LOCAL_SIGNING_NAME}" — permissions persist on this Mac; downloads still need a Developer ID`)
    } else {
      await signFfmpeg(applicationBundle, '-', false)
      await run('codesign', ['--force', '--deep', '--sign', '-', applicationBundle])
      console.warn('no Developer ID or local signing identity — ad-hoc signed; macOS forgets privacy permissions on every update and downloads will be quarantine-blocked')
    }
    await checkSignedFfmpeg(applicationBundle)
  }
  console.log(`packaged ${applicationBundle}`)
}

/** Only a deliberate fallback build may lack Built-In ASR with its English and Persian models. */
async function requireTinyAsr(directory: string): Promise<void> {
  const problems = await tinyAsrProblems(directory)
  if (problems.length) throw new Error(['The desktop build is missing a complete Built-In ASR. Rebuild with `bun scripts/buildDesktop.ts`.', ...problems].join('\n'))
}

/** Sign the FFmpeg tools before the bundle seal (`--deep` does not reach Resources). Hardened runtime and
 * no entitlements: they JIT nothing and load only macOS libraries, so library validation holds. */
async function signFfmpeg(bundle: string, identity: string, timestamp: boolean): Promise<void> {
  const dir = join(bundle, 'Contents/Resources/runtime', FFMPEG_RUNTIME_DIR)
  for (const tool of FFMPEG_TOOLS) {
    await run('codesign', ['--force', '--options', 'runtime', timestamp ? '--timestamp' : '--timestamp=none', '--sign', identity, join(dir, tool)])
  }
}

/** After the seal: both tools verify strictly, keep the hardened runtime, and still run and report the LGPL. */
async function checkSignedFfmpeg(bundle: string): Promise<void> {
  const dir = join(bundle, 'Contents/Resources/runtime', FFMPEG_RUNTIME_DIR)
  const problems = [...await signatureProblems(dir), ...await checkFfmpegTools(dir)]
  if (problems.length) throw new Error(['The bundled FFmpeg tools failed their post-signing checks.', ...problems].join('\n'))
}

/** SHA-1 of the local signing identity in a `security find-identity -p codesigning` listing. */
export function parseLocalSigningIdentity(listing: string): string | undefined {
  for (const line of listing.split('\n')) {
    const match = /^\s*\d+\)\s+([0-9A-F]{40})\s+"([^"]+)"/.exec(line)
    if (match && match[2] === LOCAL_SIGNING_NAME) return match[1]
  }
  return undefined
}

async function findIdentity(extraFlags: readonly string[], pick: (line: string) => string | undefined): Promise<string | undefined> {
  try {
    const proc = Bun.spawn(['security', 'find-identity', ...extraFlags, '-p', 'codesigning'], { stdout: 'pipe', stderr: 'ignore' })
    const listing = await new Response(proc.stdout).text()
    await proc.exited
    for (const line of listing.split('\n')) { const found = pick(line); if (found) return found }
    return undefined
  } catch { return undefined }
}

async function signForRelease(bundle: string, identity: string): Promise<void> {
  const sign = (target: string) => run('codesign', ['--force', '--options', 'runtime', '--timestamp', '--entitlements', ENTITLEMENTS, '--sign', identity, target])
  const frameworks = join(bundle, 'Contents/Frameworks')
  for (const entry of await readdir(frameworks, { recursive: true })) {
    const file = join(frameworks, String(entry))
    if (file.endsWith('.dylib') && (await lstat(file)).isFile()) await sign(file)
  }
  const nested = await readdir(frameworks)
  for (const entry of nested) if (entry.endsWith('.app')) await sign(join(frameworks, entry))
  for (const entry of nested) if (entry.endsWith('.framework')) await sign(join(frameworks, entry))
  const phonon = join(bundle, 'Contents/Resources/app/xerxes-phonon')
  await validatePackagedVoice(join(bundle, 'Contents/Resources/app'), { release: true })
  await run('codesign', ['--force', '--options', 'runtime', '--timestamp', '--sign', identity, phonon])
  await requireTinyAsr(join(bundle, 'Contents/Resources/app'))
  await run('codesign', ['--force', '--options', 'runtime', '--timestamp', '--sign', identity, join(bundle, 'Contents/Resources/app', TINYASR_HELPER)])
  const speech = join(bundle, 'Contents/Resources/app/xerxes-speech')
  if (existsSync(speech)) await run('codesign', ['--force', '--options', 'runtime', '--timestamp', '--sign', identity, speech])
  // Notarization rejects any native library that is not signed by us.
  const speechEngine = join(bundle, 'Contents/Resources/app/speech')
  if (existsSync(speechEngine)) {
    for (const entry of await readdir(speechEngine, { recursive: true })) {
      if (/\.(dylib|node)$/.test(entry)) await run('codesign', ['--force', '--options', 'runtime', '--timestamp', '--sign', identity, join(speechEngine, entry)])
    }
  }
  await signFfmpeg(bundle, identity, true)
  await sign(join(bundle, 'Contents/Resources/bun'))
  await sign(bundle)
}

async function notarizeIfPossible(bundle: string): Promise<boolean> {
  const profile = process.env.XERXES_NOTARY_KEY_PROFILE?.trim()
  const keyPath = process.env.XERXES_ASC_KEY_PATH?.trim(), keyId = process.env.XERXES_ASC_KEY_ID?.trim(), issuer = process.env.XERXES_ASC_ISSUER_ID?.trim()
  const authArgs = profile ? ['--keychain-profile', profile] : keyPath && keyId && issuer ? ['--key', keyPath, '--key-id', keyId, '--issuer', issuer] : undefined
  if (!authArgs) return false
  const archive = `${bundle}.zip`
  await run('ditto', ['-c', '-k', '--keepParent', bundle, archive])
  try {
    await run('xcrun', ['notarytool', 'submit', archive, '--wait', ...authArgs])
    await run('xcrun', ['stapler', 'staple', bundle])
    return true
  } finally { await rm(archive, { force: true }) }
}

/** Independent owner-confirmed update helper; sealed by the bundle signature and digest-checked before use. */
export async function buildUpdateHelper(runtimeDir: string): Promise<void> {
  const out = await Bun.build({ entrypoints: [join(PACKAGE_DIR, 'src/update/helperMain.ts')], target: 'bun', format: 'esm', minify: true, outdir: runtimeDir, naming: 'update-helper.js' })
  if (!out.success || !existsSync(join(runtimeDir, 'update-helper.js'))) throw new Error(`update helper build failed: ${out.logs.map(l => String(l)).join('; ').slice(0, 400)}`)
}

/** Preserve runtime files resolved dynamically from the packaged CLI directory. */
export async function copyDesktopRuntimeAssets(source: string, destination: string): Promise<void> {
  for (const asset of ['skills', 'default', 'sandboxShim.ts']) {
    await cp(join(source, asset), join(destination, asset), { recursive: true })
  }
}

if (import.meta.main) await packageDesktopMac()
