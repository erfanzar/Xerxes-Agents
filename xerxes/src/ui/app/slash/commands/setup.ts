// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { launchXerxesCommand } from '../../../lib/externalCli.js'
import { withTerminalSuspended } from '../../../lib/terminalRuntime.opentui.js'
import { runExternalSetup } from '../../setupHandoff.js'
import type { SlashCommand } from '../types.js'
import { nativeCmd, words } from './helpers.js'

export const setupCommands: SlashCommand[] = [
  nativeCmd('init', 'inspect the repo and create project instructions, specialists, skills and commands', 'Repository setup', { group: 'tools' }),
  {
    name: 'setup', help: 'run full setup wizard (launches `xerxes setup`)',
    run: (arg, ctx) => void runExternalSetup({ args: ['setup', ...words(arg)], ctx, done: 'setup complete — starting session…', launcher: launchXerxesCommand, suspend: withTerminalSuspended })
  }
]
