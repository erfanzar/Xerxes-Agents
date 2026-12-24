// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Test preload: every run gets a throwaway Xerxes home.
 *
 * A runtime built without an explicit directory falls back to the real
 * `~/.xerxes`. Two runner tests did exactly that, and every suite run left
 * fixture sessions ("Hello from the real loop.") in the developer's live
 * sidebar. Pointing XERXES_HOME at a temp directory for the whole process
 * makes forgetting a directory harmless instead of polluting real state.
 * A test that needs the unset default passes its own environment.
 */

import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const home = mkdtempSync(join(tmpdir(), 'xerxes-test-home-'))
process.env.XERXES_HOME = home
// Choosing Claude Code installs it when missing; a test must never reach the
// network or the developer's Bun globals. Installer tests inject their runner.
process.env.XERXES_AUTO_INSTALL_CLAUDE_CODE = '0'
process.env.XERXES_AUTO_INSTALL_CODEX = '0'
// Nor may a test daemon install CuaDriver in the developer's /Applications.
process.env.XERXES_AUTO_INSTALL_CUA_DRIVER = '0'
// A daemon started by a test (and its children) would otherwise run the
// developer's `claude update` at every start.
process.env.XERXES_CLAUDE_CODE_AUTOUPDATE = '0'
process.on('exit', () => { rmSync(home, { recursive: true, force: true }) })
