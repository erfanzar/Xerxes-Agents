// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { installCatalogSkill, SKILL_CATALOG, skillCatalogRows, skillPageUrl, type SkillCatalogEntry } from '../src/extensions/skillCatalog.js'

let root = ''
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), 'xerxes-catalog-')) })
afterEach(async () => { await rm(root, { recursive: true, force: true }) })

const commit = 'a'.repeat(40)
const blob = (content: string): string => createHash('sha1').update(`blob ${Buffer.byteLength(content)}\0`).update(content).digest('hex')
function listed(files: Record<string, string>, executable: readonly string[] = []): SkillCatalogEntry {
  return { name: 'sample', title: 'Sample', description: 'A sample.', category: 'Design', repo: 'owner/repo', path: 'skills/.hidden/sample', commit, license: 'MIT',
    files: Object.entries(files).map(([path, content]) => executable.includes(path) ? [path, blob(content), Buffer.byteLength(content), 1] : [path, blob(content), Buffer.byteLength(content)]) }
}
const SKILL = '---\nname: sample\ndescription: A sample skill\n---\nRead reference/a b.md first.\n'
const files = { 'SKILL.md': SKILL, 'reference/a b.md': 'Notes', 'scripts/run': '#!/bin/sh\n' }
const serve = (content: Record<string, string>, seen: string[] = []) => async (url: string) => {
  seen.push(url)
  const path = decodeURIComponent(url.split('/sample/')[1] ?? '')
  return content[path] === undefined ? new Response('', { status: 404 }) : new Response(content[path])
}

test('installs the pinned files and keeps scripts executable', async () => {
  const seen: string[] = []
  const path = await installCatalogSkill('sample', { root, reserved: [], entries: [listed(files, ['scripts/run'])], download: serve(files, seen) })
  expect(path).toBe(join(root, 'sample'))
  expect(await readFile(join(path, 'reference/a b.md'), 'utf8')).toBe('Notes')
  expect((await stat(join(path, 'scripts/run'))).mode & 0o111).toBeGreaterThan(0)
  expect((await stat(join(path, 'SKILL.md'))).mode & 0o111).toBe(0)
  expect(seen.sort()[0]).toBe(`https://raw.githubusercontent.com/owner/repo/${commit}/skills/.hidden/sample/SKILL.md`)
  expect(seen).toContain(`https://raw.githubusercontent.com/owner/repo/${commit}/skills/.hidden/sample/reference/a%20b.md`)
})

test('refuses a changed file, a missing file, a path outside the folder and a skill the user has', async () => {
  const entries = [listed(files)]
  const failing = (options: Partial<Parameters<typeof installCatalogSkill>[1]>) => installCatalogSkill('sample', { root, reserved: [], entries, download: serve(files), ...options })
  await expect(failing({ download: serve({ ...files, 'reference/a b.md': 'Other' }) })).rejects.toThrow('is not the file that was checked')
  await expect(failing({ download: serve({ 'SKILL.md': SKILL }) })).rejects.toThrow('GitHub answered 404')
  await expect(failing({ download: async () => { throw new TypeError('fetch failed') } })).rejects.toThrow('Could not reach GitHub')
  await expect(failing({ entries: [listed({ '../../escape.md': 'x' })], download: async () => new Response('x') })).rejects.toThrow('outside its folder')
  await expect(failing({ reserved: ['sample'] })).rejects.toThrow('already have')
  await expect(installCatalogSkill('nope', { root, reserved: [] })).rejects.toThrow('not in the skill list')
  expect(existsSync(join(root, 'sample'))).toBe(false)
})

test('every listed skill is pinned, unique and small enough to install', () => {
  expect(SKILL_CATALOG).toHaveLength(100)
  expect(new Set(SKILL_CATALOG.map(entry => entry.name.toLowerCase())).size).toBe(100)
  for (const entry of SKILL_CATALOG) {
    expect(entry.name).toMatch(/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}$/)
    expect(entry.commit).toMatch(/^[0-9a-f]{40}$/)
    expect(entry.repo).toMatch(/^[\w.-]+\/[\w.-]+$/)
    expect(entry.license).not.toBe('')
    expect(entry.description.length).toBeLessThanOrEqual(110)
    expect(entry.files.some(([path]) => path === 'SKILL.md')).toBe(true)
    expect(entry.files.length).toBeLessThanOrEqual(500)
    expect(entry.files.reduce((sum, file) => sum + file[2], 0)).toBeLessThan(16 * 1_048_576)
    for (const [path, hash] of entry.files) { expect(path.split('/')).not.toContain('..'); expect(hash).toMatch(/^[0-9a-f]{40}$/) }
    expect(skillPageUrl(entry)).toStartWith(`https://github.com/${entry.repo}/tree/${entry.commit}`)
  }
})

test('rows say what is installed and leave the file lists out', () => {
  const rows = skillCatalogRows(new Set(['pdf']))
  expect(rows.find(row => row.name === 'pdf')).toMatchObject({ installed: true })
  expect(rows.find(row => row.name === 'docx')).toMatchObject({ installed: false })
  expect(typeof rows[0]!.files).toBe('number')
})
