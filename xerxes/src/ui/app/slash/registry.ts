// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { acpCommands } from './commands/acp.js'
import { agentRetryCommands } from './commands/agentRetry.js'
import { attachCommands } from './commands/attach.js'
import { coreCommands } from './commands/core.js'
import { creditsCommands } from './commands/credits.js'
import { daemonCommands } from './commands/daemon.js'
import { debugCommands } from './commands/debug.js'
import { fileCommands } from './commands/files.js'
import { integrationCommands } from './commands/integrations.js'
import { maintenanceCommands } from './commands/maintenance.js'
import { opsCommands } from './commands/ops.js'
import { presetCommands } from './commands/presets.js'
import { sessionCommands } from './commands/session.js'
import { setupCommands } from './commands/setup.js'
import { sideQuestionCommands } from './commands/sideQuestion.js'
import { superagentCommands } from './commands/superagent.js'
import { swarmCommands } from './commands/swarm.js'
import type { SlashCommand } from './types.js'

// Keep `agentRetryCommands` last so its retry-aware `/agents` shadows ops's stock entry.
export const SLASH_COMMANDS: SlashCommand[] = [
  ...coreCommands, ...creditsCommands, ...sessionCommands, ...sideQuestionCommands,
  ...superagentCommands, ...maintenanceCommands, ...opsCommands, ...swarmCommands,
  ...presetCommands, ...fileCommands, ...daemonCommands, ...setupCommands,
  ...debugCommands, ...integrationCommands, ...acpCommands, ...attachCommands,
  ...agentRetryCommands
]
const byName = new Map<string, SlashCommand>(
  SLASH_COMMANDS.flatMap(cmd => [cmd.name, ...(cmd.aliases ?? [])].map(n => [n, cmd] as const))
)
export const findSlashCommand = (name: string) => byName.get(name.toLowerCase())
