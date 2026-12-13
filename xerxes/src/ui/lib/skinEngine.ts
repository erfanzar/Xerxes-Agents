// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, extname, join, resolve } from 'node:path'

const HEX_COLOR_RE = /^#?([0-9a-fA-F]{6})$/
const SAFE_SKIN_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_-]*$/
const SAFE_SKIN_KEY_RE = /^[A-Za-z][A-Za-z0-9_-]*$/
const DEFAULT_SKIN_NAME = 'default'
const SKIN_FILE_SUFFIXES = ['.yaml', '.skin'] as const

export const ROLE_NAMES = Object.freeze(['primary', 'accent', 'warn', 'error', 'tool_name', 'system', 'muted', 'diff_add', 'diff_del'] as const)
export type SkinRoleName = (typeof ROLE_NAMES)[number]
export type RgbColor = readonly [red: number, green: number, blue: number]

export const DEFAULT_ROLE_COLORS: Readonly<Record<SkinRoleName, string>> = Object.freeze({
  primary: '#4f86ff', accent: '#2fd4c4', warn: '#f0b429', error: '#e0556b',
  tool_name: '#a9c7ff', system: '#c77dff', muted: '#7b97b5', diff_add: '#3fb950', diff_del: '#e0556b',
})

export const DEFAULT_BRANDING: Readonly<Record<string, string>> = Object.freeze({
  agent_name: 'Xerxes-Agents',
  welcome: 'The court awaits your word.',
  goodbye: 'The lamps are dimmed. Until the court reconvenes.',
  response_label: 'xerxes',
  prompt_symbol: '❯',
  help_header: 'Royal decrees',
  spinner_verbs: 'inscribing,consulting,surveying,summoning,gilding,marshalling,decreeing,unrolling',
})

export const BUILTIN_SKINS: Readonly<Record<string, Readonly<Record<string, string>>>> = Object.freeze({
  default: DEFAULT_ROLE_COLORS,
  classic: Object.freeze({ primary: '#f7c948', accent: '#3ddc97', warn: '#ffb86c', error: '#ff6b6b', tool_name: '#6bb1ff', system: '#a695e7', muted: '#999999' }),
  'high-contrast': Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#ffffff', accent: '#00ffff', muted: '#cccccc' }),
  dim: Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#bcbcbc', accent: '#808080', muted: '#444444' }),
  ares: Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#ff5e57', accent: '#ff9f1a', warn: '#feca57', tool_name: '#ff7675' }),
  mono: Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#eeeeee', accent: '#bbbbbb', warn: '#bbbbbb', error: '#bbbbbb', tool_name: '#bbbbbb', system: '#bbbbbb', muted: '#666666', diff_add: '#dddddd', diff_del: '#888888' }),
  slate: Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#90a4ae', accent: '#80cbc4', warn: '#ffcc80', tool_name: '#82b1ff', system: '#b39ddb', muted: '#546e7a' }),
  daylight: Object.freeze({ ...DEFAULT_ROLE_COLORS, primary: '#222831', accent: '#0f4c75', warn: '#fb7e21', error: '#c0392b', tool_name: '#0073e6', system: '#3742fa', muted: '#999999' }),
})

export const BUILTIN_BRANDING: Readonly<Record<string, Readonly<Record<string, string>>>> = Object.freeze({
  classic: Object.freeze({ agent_name: 'Xerxes', welcome: 'Welcome to Xerxes', goodbye: 'see you next session', response_label: 'xerxes', prompt_symbol: '›', help_header: 'Slash commands', spinner_verbs: 'thinking,planning,working,searching,reading,assembling' }),
  ares: Object.freeze({ ...DEFAULT_BRANDING, agent_name: 'Ares', response_label: 'ares', spinner_verbs: 'calculating,striking,charging,advancing' }),
  mono: Object.freeze({ ...DEFAULT_BRANDING, prompt_symbol: '>' }),
})

export class SkinValidationError extends Error {
  constructor(message: string) { super(message); this.name = 'SkinValidationError' }
}

export class SkinNotFoundError extends Error {
  constructor(name: string) { super(`skin not found: ${name}`); this.name = 'SkinNotFoundError' }
}

export function hexToRgb(hexColor: string): RgbColor {
  if (typeof hexColor !== 'string') throw new SkinValidationError(`invalid hex color: ${String(hexColor)}`)
  const m = HEX_COLOR_RE.exec(hexColor.trim())
  if (!m) throw new SkinValidationError(`invalid hex color: ${JSON.stringify(hexColor)}`)
  const h = m[1]!
  return [Number.parseInt(h.slice(0, 2), 16), Number.parseInt(h.slice(2, 4), 16), Number.parseInt(h.slice(4, 6), 16)]
}

export const hexToAnsiForeground = (hexColor: string): string => { const [r, g, b] = hexToRgb(hexColor); return `\u001b[38;2;${r};${g};${b}m` }
export const hexToAnsiBackground = (hexColor: string): string => { const [r, g, b] = hexToRgb(hexColor); return `\u001b[48;2;${r};${g};${b}m` }

export interface SkinSnapshot { readonly branding: Readonly<Record<string, string>>; readonly name: string; readonly roles: Readonly<Record<string, string>> }
export interface SkinOptions { readonly branding?: Readonly<Record<string, string>>; readonly name: string; readonly roles?: Readonly<Record<string, string>> }

export class Skin {
  readonly branding: Readonly<Record<string, string>>
  readonly name: string
  readonly roles: Readonly<Record<string, string>>

  constructor({ name, roles = DEFAULT_ROLE_COLORS, branding = DEFAULT_BRANDING }: SkinOptions) {
    this.name = validateSkinName(name)
    this.roles = freezeSkinRecord(roles, 'role')
    this.branding = freezeSkinRecord(branding, 'branding')
  }

  color(role: string): string {
    return (Object.hasOwn(this.roles, role) ? this.roles[role] : undefined)
      ?? (Object.hasOwn(DEFAULT_ROLE_COLORS, role) ? DEFAULT_ROLE_COLORS[role as SkinRoleName] : undefined)
      ?? '#ffffff'
  }

  foreground(role: string): string { return hexToAnsiForeground(this.color(role)) }

  label(key: string): string {
    return (Object.hasOwn(this.branding, key) ? this.branding[key] : undefined)
      ?? (Object.hasOwn(DEFAULT_BRANDING, key) ? DEFAULT_BRANDING[key] : undefined)
      ?? ''
  }

  spinnerVerbs(): string[] {
    const verbs = this.label('spinner_verbs').split(',').map(v => v.trim()).filter(Boolean)
    return verbs.length ? verbs : ['working']
  }

  toObject(): SkinSnapshot {
    return Object.freeze({ name: this.name, roles: Object.freeze({ ...this.roles }), branding: Object.freeze({ ...this.branding }) })
  }
}

export interface SkinFileSystem {
  createDirectory(path: string): void
  isDirectory(path: string): boolean
  isFile(path: string): boolean
  readDirectory(path: string): readonly string[]
  readTextFile(path: string): string
  writeTextFile(path: string, contents: string): void
}

export const bunSkinFileSystem: SkinFileSystem = Object.freeze({
  createDirectory(path: string): void { mkdirSync(path, { recursive: true }) },
  isDirectory(path: string): boolean { try { return statSync(path).isDirectory() } catch { return false } },
  isFile(path: string): boolean { try { return statSync(path).isFile() } catch { return false } },
  readDirectory(path: string): readonly string[] { return readdirSync(path) },
  readTextFile(path: string): string { return readFileSync(path, 'utf8') },
  writeTextFile(path: string, contents: string): void { writeFileSync(path, contents, 'utf8') },
})

export interface SkinEngineOptions {
  readonly baseDirectory?: string
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fileSystem?: SkinFileSystem
  readonly homeDirectory?: string
}

export function skinDirectory(environment: Readonly<Record<string, string | undefined>> = process.env, homeDirectory = homedir()): string {
  const configured = environment.XERXES_HOME?.trim()
  return join(configured ? resolve(configured) : join(homeDirectory, '.xerxes'), 'skins')
}

const builtinSkinCache = new Map<string, Skin>()
const diskSkinCache = new Map<string, { mtimeMs: number; ctimeMs: number; size: number; skin: Skin }>()

export class SkinEngine {
  readonly baseDirectory: string
  private activeName = DEFAULT_SKIN_NAME
  private readonly fileSystem: SkinFileSystem

  constructor({ baseDirectory, environment = process.env, fileSystem = bunSkinFileSystem, homeDirectory }: SkinEngineOptions = {}) {
    this.baseDirectory = baseDirectory ? resolve(baseDirectory) : skinDirectory(environment, homeDirectory)
    this.fileSystem = fileSystem
  }

  available(): string[] {
    const names = new Set(Object.keys(BUILTIN_SKINS))
    if (this.fileSystem === bunSkinFileSystem) {
      try {
        for (const entry of readdirSync(this.baseDirectory, { withFileTypes: true })) {
          const suffix = extname(entry.name)
          if (!(SKIN_FILE_SUFFIXES as readonly string[]).includes(suffix)) continue
          const isRegular = entry.isFile() || (entry.isSymbolicLink() && bunSkinFileSystem.isFile(join(this.baseDirectory, entry.name)))
          if (!isRegular) continue
          const name = basename(entry.name, suffix)
          if (SAFE_SKIN_NAME_RE.test(name) && name.length <= 80) names.add(name)
        }
      } catch { /* missing or unreadable directory */ }
      return [...names].sort()
    }
    if (!this.fileSystem.isDirectory(this.baseDirectory)) return [...names].sort()
    for (const entry of this.fileSystem.readDirectory(this.baseDirectory)) {
      const suffix = extname(entry)
      if (!(SKIN_FILE_SUFFIXES as readonly string[]).includes(suffix) || !this.fileSystem.isFile(join(this.baseDirectory, entry))) continue
      const name = basename(entry, suffix)
      if (SAFE_SKIN_NAME_RE.test(name) && name.length <= 80) names.add(name)
    }
    return [...names].sort()
  }

  load(name: string): Skin {
    const normalized = validateSkinName(name)
    const builtInRoles = BUILTIN_SKINS[normalized]
    if (builtInRoles) {
      let cached = builtinSkinCache.get(normalized)
      if (!cached) {
        cached = new Skin({ name: normalized, roles: builtInRoles, branding: BUILTIN_BRANDING[normalized] ?? DEFAULT_BRANDING })
        builtinSkinCache.set(normalized, cached)
      }
      return cached
    }
    for (const suffix of SKIN_FILE_SUFFIXES) {
      const filePath = join(this.baseDirectory, `${normalized}${suffix}`)
      if (this.fileSystem === bunSkinFileSystem) {
        let st
        try { st = statSync(filePath) } catch { continue }
        if (!st.isFile()) continue
        const hit = diskSkinCache.get(filePath)
        if (hit && hit.mtimeMs === st.mtimeMs && hit.ctimeMs === st.ctimeMs && hit.size === st.size) return hit.skin
        const skin = parseSkinDocument(normalized, readFileSync(filePath, 'utf8'))
        if (diskSkinCache.size >= 32) diskSkinCache.delete(diskSkinCache.keys().next().value!)
        diskSkinCache.set(filePath, { mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, size: st.size, skin })
        return skin
      }
      if (this.fileSystem.isFile(filePath)) return parseSkinDocument(normalized, this.fileSystem.readTextFile(filePath))
    }
    throw new SkinNotFoundError(normalized)
  }

  save(skin: Skin): string {
    this.fileSystem.createDirectory(this.baseDirectory)
    const filePath = join(this.baseDirectory, `${validateSkinName(skin.name)}.yaml`)
    const lines = [
      ...Object.entries(skin.roles).map(([k, v]) => `${k}: ${v}`),
      ...Object.entries(skin.branding).filter(([, v]) => Boolean(v)).map(([k, v]) => `${k}: ${v}`),
    ]
    this.fileSystem.writeTextFile(filePath, `${lines.join('\n')}\n`)
    diskSkinCache.delete(filePath)
    return filePath
  }

  setActive(name: string): Skin { const skin = this.load(name); this.activeName = skin.name; return skin }
  active(): Skin { return this.load(this.activeName) }
}

export function parseSkinDocument(name: string, contents: string): Skin {
  if (typeof contents !== 'string') throw new SkinValidationError('skin document must be text')
  const roles: Record<string, string> = { ...DEFAULT_ROLE_COLORS }, branding: Record<string, string> = { ...DEFAULT_BRANDING }
  for (const rawLine of contents.split(/\r\n?|\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const sep = line.indexOf(':')
    if (sep < 0) continue
    const key = line.slice(0, sep).trim()
    const value = line.slice(sep + 1).trim().replace(/^"+|"+$/g, '').replace(/^'+|'+$/g, '')
    if (!value) continue
    validateSkinKey(key); validateSkinValue(value, key)
    if (Object.hasOwn(DEFAULT_BRANDING, key)) branding[key] = value
    else { hexToRgb(value); roles[key] = value }
  }
  return new Skin({ name, roles, branding })
}

let activeSkin: Skin | undefined

export function getActiveSkin({ engine, environment = process.env }: { readonly engine?: SkinEngine; readonly environment?: Readonly<Record<string, string | undefined>> } = {}): Skin {
  if (activeSkin) return activeSkin
  const requested = environment.XERXES_SKIN?.trim() || DEFAULT_SKIN_NAME
  const skinEngine = engine ?? new SkinEngine({ environment })
  try { activeSkin = skinEngine.load(requested) } catch (err) {
    if (!(err instanceof SkinNotFoundError) && !(err instanceof SkinValidationError)) throw err
    activeSkin = skinEngine.load(DEFAULT_SKIN_NAME)
  }
  return activeSkin
}

export function setActiveSkin(skin: Skin | string, engine = new SkinEngine()): Skin {
  if (typeof skin === 'string') return (activeSkin = engine.load(skin))
  if (!(skin instanceof Skin)) throw new SkinValidationError('active skin must be a Skin or skin name')
  return (activeSkin = skin)
}

export const activeForeground = (role: string): string => getActiveSkin().foreground(role)

function freezeSkinRecord(values: Readonly<Record<string, string>>, kind: 'branding' | 'role'): Readonly<Record<string, string>> {
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries(values)) {
    validateSkinKey(k); validateSkinValue(v, k)
    if (kind === 'role') hexToRgb(v)
    out[k] = v
  }
  return Object.freeze(out)
}

function validateSkinKey(key: string): void {
  if (!SAFE_SKIN_KEY_RE.test(key)) throw new SkinValidationError(`invalid skin key: ${JSON.stringify(key)}`)
}

function validateSkinName(name: string): string {
  if (typeof name !== 'string') throw new SkinValidationError('skin name must be a string')
  const n = name.trim()
  if (!n || n.length > 80 || !SAFE_SKIN_NAME_RE.test(n)) throw new SkinValidationError(`invalid skin name: ${JSON.stringify(name)}`)
  return n
}

function validateSkinValue(value: string, key: string): void {
  if (typeof value !== 'string' || value.includes('\u0000') || /[\r\n]/.test(value)) throw new SkinValidationError(`invalid skin value for ${key}`)
}
