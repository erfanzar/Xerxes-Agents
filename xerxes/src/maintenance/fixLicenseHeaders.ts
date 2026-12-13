// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'
import { extname, join, relative, resolve } from 'node:path'

import { errorMessage, readUtf8Text, writeTextFile, type WriteOptions } from './io.js'

export const CANONICAL_COPYRIGHT_LINE = '# Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).'
export const LICENSE_URL_LINE = '#     https://www.apache.org/licenses/LICENSE-2.0'
export const LICENSE_TRAILER_MARKER = 'Unless required by applicable law'
export const LICENSE_TRAILER = `#\n# Unless required by applicable law or agreed to in writing, software\n# distributed under the License is distributed on an "AS IS" BASIS,\n# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n# See the License for the specific language governing permissions and\n# limitations under the License.`

const COPYRIGHT = /^# Copyright 2026 (?:The )?Xerxes-Agents Author(?: @erfanzar \(Erfan Zare Chavoshi\))?\.?$/gmu
const EXTENSIONS = new Set(['.py', '.sh', '.yml', '.yaml'])
const FILE_NAMES = new Set(['Dockerfile'])
const SKIPPED_DIRS = new Set(['.git', '.pytest_cache', '.ruff_cache', '.venv', '__pycache__', 'build', 'dist', 'node_modules'])

export interface LicenseFix { fixes: readonly ('copyright' | 'trailer')[]; path: string }
export interface LicenseHeaderRun extends LicenseFix { changed: boolean }

export async function fixLicenseHeaders(root: string, options: WriteOptions = {}): Promise<LicenseHeaderRun[]> {
  const files = await targetFiles(resolve(root))
  const changes: LicenseHeaderRun[] = []
  for (let i = 0; i < files.length; i += 32) {
    const batch = await Promise.all(files.slice(i, i + 32).map(async path => {
      let source: string
      try { source = await readUtf8Text(path) } catch { return undefined }
      const fixed = fixLicenseText(source)
      if (!fixed.fixes.length || fixed.text === source) return undefined
      await writeTextFile(path, fixed.text, options)
      return { changed: options.dryRun !== true, fixes: fixed.fixes, path }
    }))
    for (const item of batch) if (item) changes.push(item)
  }
  return changes.sort((a, b) => a.path.localeCompare(b.path))
}

export function fixLicenseText(source: string): { fixes: readonly ('copyright' | 'trailer')[]; text: string } {
  const fixes: ('copyright' | 'trailer')[] = []
  let text = source.replace(COPYRIGHT, CANONICAL_COPYRIGHT_LINE)
  if (text !== source) fixes.push('copyright')
  if (text.includes(LICENSE_URL_LINE) && !text.includes(LICENSE_TRAILER_MARKER)) {
    const nl = text.indexOf('\n', text.indexOf(LICENSE_URL_LINE))
    const ins = nl === -1 ? text.length : nl + 1
    text = `${text.slice(0, ins)}${nl === -1 ? '\n' : ''}${LICENSE_TRAILER}\n${text.slice(ins)}`
    fixes.push('trailer')
  }
  return { fixes, text }
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  try {
    let atomic = true, dryRun = false, root = resolve(process.cwd())
    for (let i = 0; i < args.length; i += 1) {
      const arg = args[i]!
      if (arg === '--help' || arg === '-h') { console.log('Usage: bun fixLicenseHeaders.ts [--root <directory>] [--dry-run] [--no-atomic]'); return 0 }
      if (arg === '--dry-run') dryRun = true
      else if (arg === '--no-atomic') atomic = false
      else if (arg === '--root') { const v = args[++i]; if (v === undefined) throw new Error('--root requires a directory path.'); root = resolve(v) }
      else throw new Error(`Unknown option: ${arg}`)
    }
    const changes = await fixLicenseHeaders(root, { atomic, dryRun })
    console.log(`${dryRun ? 'Files that would change' : 'Files changed'}: ${changes.length}`)
    for (const c of changes) console.log(`  ${relative(root, c.path) || c.path}  [${c.fixes.join(', ')}]`)
    return 0
  } catch (e) { console.error(`fix-license-headers: ${errorMessage(e)}`); return 1 }
}
if (import.meta.main) process.exitCode = await main()

async function targetFiles(root: string): Promise<string[]> {
  const files: string[] = [], dirs = [root]
  while (dirs.length) {
    const dir = dirs.pop()!
    for (const e of (await readdir(dir, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      const p = join(dir, e.name)
      if (e.isDirectory()) { if (!SKIPPED_DIRS.has(e.name)) dirs.push(p) }
      else if (e.isFile() && (FILE_NAMES.has(e.name) || EXTENSIONS.has(extname(e.name)))) files.push(p)
    }
  }
  return files
}
