// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { rm, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { loadConfiguredLsp } from '../src/lsp/configured.js'
import { withTempDir } from './support/tempWorkspace.js'

test('user LSP configuration is explicit, bounded, validated, and does not echo invalid contents', () => withTempDir(async home => {
  const path = join(home, 'lsp.json')
  const missing = loadConfiguredLsp(home); expect(missing.configured).toBe(false); await missing.close()
  await writeFile(join(home, '.lsp.json'), JSON.stringify({ servers: [{ command: 'do-not-launch' }] }))
  const wsOnly = loadConfiguredLsp(home); expect(wsOnly.configured).toBe(false); await wsOnly.close()
  await writeFile(path, '{sensitive-value')
  try { loadConfiguredLsp(home); throw new Error('expected rejection') } catch (e) { expect(String(e)).toContain('valid UTF-8 JSON'); expect(String(e)).not.toContain('sensitive-value') }
  await writeFile(path, Buffer.from([0xff])); expect(() => loadConfiguredLsp(home)).toThrow('UTF-8')
  await writeFile(path, ' '.repeat(1024 * 1024 + 1)); expect(() => loadConfiguredLsp(home)).toThrow('1 MiB')
  await writeFile(path, JSON.stringify({ servers: [{ name: 'fixture', command: 'not-launched-until-requested', languageId: 'typescript', extensions: ['.ts'] }] }))
  const cfg = loadConfiguredLsp(home); expect(cfg.configured).toBe(true); await cfg.close()
  await rm(path); await symlink(join(home, '.lsp.json'), path); expect(() => loadConfiguredLsp(home)).toThrow('regular file')
}, 'xerxes-lsp-config-'))
