// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelsDev } from "./llms/modelsDev.js";
import { maintainClaudeCode } from "./llms/claudeCodeMaintenance.js";
import { DaemonWorkspaces, type WorkspaceResources } from './daemon/workspaceResources.js';
import { assertLegacyDaemonReleased } from './daemon/legacyDaemon.js';
import { WorkspaceTurnRunner } from './daemon/workspaceTurnRunner.js';
import { createHash } from 'node:crypto';
import { acquireCronLease, releaseCronLease } from './cron/lease.js';
import { ManagedPlugins } from "./extensions/managedPlugins.js";
import { version } from "../package.json" with { type: "json" };
import { mkdir, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseAgentIntelligenceConfig } from "./agents/intelligence.js";
import { renderDelegationModels } from "./agents/delegationModels.js";
import { calcCost } from "./llms/providerRegistry.js";
import { getActiveSession } from "./runtime/sessionContext.js";
import type { WorkflowPreflightPorts } from "./runtime/preflight.js";
import { AcpAgentRunner } from "./acp/runner.js";
import {
  ACP_HELP,
  parseAcpCommandOptions,
  type AcpPermissionMode,
} from "./acp/command.js";
import { writeAcpRegistryFile } from "./acp/registry.js";
import { AcpServer } from "./acp/server.js";
import { serveACPStdio } from "./acp/transport.js";
import { loadAgentDefinitions, resolveAgentDefinition } from "./agents/definitions.js";
import { AgentPresetRoster } from "./agents/presets.js";
import { ConfigurationError } from "./core/errors.js";
import {
  BunDiscordGatewayWebSocketPort,
  FetchDiscordGatewayRestPort,
} from "./channels/discordGateway.js";
import { FetchDiscordApplicationRestPort } from "./channels/discordApplications.js";
import {
  canonicalProfileName,
  resolvedProfileContextLimit,
  resolvedProfileMaxOutputTokens,
  ProfileStore,
} from "./bridge/profiles.js";
import {
  createDaemonChannelManager,
  daemonChannelWebhookOptions,
} from "./daemon/channels.js";
import { daemonConfigPath, loadSystemDaemonConfig, type DaemonConfig } from "./daemon/config.js";
import type { DaemonInteractionBoard } from "./daemon/interactions.js";
import { daemonPaths, isBuildScopedDaemonSocket, recallMemoryDirectory, xerxesHome } from "./daemon/paths.js";
import { createProductionInteractionBoard } from "./daemon/productionInteractions.js";
import { agentProvider, profileAcceptsModel, sessionProvider } from './daemon/sessionProvider.js';
import { createAccountFailover } from './daemon/accountFailoverWiring.js';
import { parseFailoverSettings } from './runtime/accountFailover.js';
import { BoundaryRegistry, createOutboundGateFactory, createSessionBoundaryFactory } from './daemon/sessionBoundary.js';
import { outboundApprovalPort } from './daemon/outboundGate.js';
import { createTurnRouter } from './daemon/turnRouting.js';
import { createEscalationFactory } from './daemon/turnEscalation.js';
import { createHybridPlacement } from './daemon/hybridPlanTool.js';
import { buildLeanSystemPrompt, localDay, parsePromptProfileConfig, readLeanProjectInstructions, selectLeanTools, type PromptProfileRoute } from './runtime/leanPrompt.js';
import { formatModelCardReport, modelCardReport } from './runtime/modelCardReport.js';
import { RunSafety, RunSafetyRegistry } from './runtime/runSafety.js';
import { enableLocalOnly, environmentBeforeLocalOnly, isLocalUrl, localOnlyActive, parseLocalOnlyConfig } from './runtime/localOnly.js';
import { parseChecksConfig, renderFindings } from './runtime/resultChecks.js';
import { registerConfiguredAdvisor } from './daemon/advisorWiring.js';
import { defaultEscalationMode } from './runtime/escalationPolicy.js';
import { resolveReplyBudget } from './runtime/replyBudget.js';
import { parseAutoReviewConfig } from './security/autoReview.js';
import { runCascadingTurn, type CascadeHooks, type CascadeStep } from './runtime/cascade.js';
import { deriveDataTrust, parseDataBoundaryConfig } from './security/dataBoundary.js';
import { RemoteProviderBindings } from "./daemon/remoteProviderBindings.js";
import { DEFAULT_PERMISSION_MODE, type PermissionBroker, type PermissionMode } from "./streaming/permissions.js";
import { openAiOutputTokens, runtimeConnection, runtimePermissionMode, type RuntimeConnection } from "./daemon/runtimeConnection.js";
import { resolveMaxOutputTokens } from "./llms/outputTokens.js";
import { InMemoryDaemonRuntime, type DaemonSession } from "./daemon/runtime.js";
import { daemonBuildIdForEntry } from "./daemon/sourceBuild.js";
import { compactionCompletionPort } from "./daemon/server.js";
import { runStorageHygiene } from "./daemon/storageHygiene.js";
import { DaemonSubagentEventBus } from "./daemon/subagentEvents.js";
import { nativeSubagentWorktrees } from "./runtime/subagentWorktrees.js";
import { createNativeSubagentHost, subagentRetryWirePayload, type NativeSubagentHostOptions } from "./daemon/subagentHost.js";
import { requestDaemonControl } from "./daemon/controlClient.js";
import {
  parseSwarmCommand,
  renderSwarmChannelsText,
  renderSwarmStatusText,
} from "./daemon/swarmCommand.js";
import { DaemonSwarmHost } from "./daemon/swarmHost.js";
import type { SwarmBoardMessage, SwarmStatusSnapshot } from "./swarm/types.js";
import { registerSwarmTools } from "./tools/swarmTools.js";
import { AgentTurnRunner, formatSubagentResults, SessionPromptSnapshots } from "./daemon/turnRunner.js";
import {
  defaultSkillDiscoveryRoots,
  SkillRegistry,
  trustedHashWorkspaceSkills,
} from "./extensions/skills.js";
import { DeclarativeToolForge } from "./extensions/declarativeForge.js";
import { agentProviderResolver, agentProviderRouteResolver, providerRouteIdentity } from "./daemon/agentProvider.js";
import { AgentSettingsStore } from "./agents/settingsStore.js";
import { workspaceShellHooks } from "./extensions/workspaceHooks.js";
import {
  ToolRegistry,
  type ToolExecutionContext,
} from "./executors/toolRegistry.js";
import { compactMessagesIfNeeded, compactionSummaryBudgets, precompactArchivePath } from "./daemon/compactionRunner.js";
import { compactionSettingsPath, DEFAULT_AUTO_COMPACT_THRESHOLD, optionalCompactionThreshold, readCompactionSetting } from "./context/compactionThreshold.js";
import { recordCompaction } from "./context/compactionHistory.js";
import { FILE_READS_METADATA_KEY, fileStateTracker } from "./tools/fileState.js";
import { AuditEmitter } from "./audit/emitter.js";
import { JSONLSinkCollector } from "./audit/collector.js";
import { CONTEXT_CALIBRATION_METADATA_KEY, contextCalibrationRatio, estimateContextTokens } from "./context/windowUsage.js";
import { createLlmClient } from "./llms/client.js";
import { profileSessionOptions } from "./auth/profileSessionOptions.js";
import type { ChatMessage } from "./types/messages.js";
import type { SpawnedAgentSnapshot } from "./operators/subagents.js";
import { mergePersistedSubagentSnapshots } from "./agents/subagentPersistence.js";
import { AgentMemory, projectMemoryDirectoryFor } from "./memory/agentMemory.js";
import { ProjectSync } from './memory/projectSync.js';
import { recordTrustedSkillContent } from './extensions/skillsGuard.js';
import { getAgentSelfMemory } from "./memory/agentSelfMemory.js";
import {
  BrowserManager,
  registerBrowserManagerTools,
} from "./operators/browser.js";
import {
  ensureDaemonCompanionClis,
  INSTALL_HELP,
  InstallCommandError,
  runInstallCommand,
} from "./runtime/companionInstall.js";
import { bootstrap, bootstrapSubagentsForAgent } from "./runtime/bootstrap.js";
import {
  hasDoctorFailures,
  printDoctorReport,
  runAllDoctorChecks,
} from "./runtime/doctor.js";
import { CliWriter, createCliStyle, detectColorDepth } from "./runtime/cliStyle.js";
import { resolveTuiEntry } from "./runtime/distribution.js";
import { registerInteractionModeTool } from "./runtime/interactionModeTool.js";
import { goalPolicyPrompt, registerGoalTools } from "./runtime/goalTools.js";
import { findGoalEvidenceExecution, findLatestGoalEvidenceExecution, successfulGoalEvidence } from './runtime/goalEvidence.js';
import { GovernedMemoryStore } from './memory/governedMemoryStore.js';
import { LessonStore, MAX_LESSON_EVIDENCE_SUMMARY, lessonIdsInContext, renderApprovedLessonsForTurn } from './memory/lessons.js';
import { LessonSharing } from './memory/lessonSharing.js';
import { createRepoIdentityResolver } from './memory/repoIdentity.js';
import { MODEL_FACING_LEARNING_TOOLS, registerLessonTools } from './tools/lessonTools.js';
import { createSignInReadinessProbe } from './daemon/providerReadiness.js';
import { runtimeSettingsFile } from './daemon/runMode.js';
import { registerReflectionTools } from './tools/reflectionTools.js';
import { ReflectionProposalStore, reflectionModeFor, type ReflectionApplier } from './runtime/reflection.js';
import { createReflectionApplier } from './runtime/reflectionApplier.js';
import { SkillBundleStore, addLearningToolsToBuiltinAgents, registerSessionSearchTool, registerSkillCatalogTools } from './tools/agentMetaTools.js';
import { archiveSessionSearchPort } from './daemon/archiveSearch.js';
import { registerClaudeNotebookTools } from './tools/claudeTools/notebook.js';
import type { TurnReflectionInput } from './daemon/turnRunner.js';
import { extractAgentOption, extractOutputFormatOption, parseValueOptions, type OutputFormat } from "./runtime/commandOptions.js";
import {
  extractNoSaveOption,
  newOneShotSessionId,
  OneShotSessionRecorder,
  oneShotTranscriptStore,
  parseOneShotSaveConfig,
  userHookRunnerForCwd,
} from "./runtime/oneShotSession.js";
import {
  defaultMaxNetworkRetries,
  getProviderConfig as providerConfigFor,
  parseProviderNetworkConfig,
  resolveProvider as resolveProviderName,
} from "./llms/providerRegistry.js";
import { ProcessRegistry } from "./runtime/processRegistry.js";
import { TerminalRegistry } from "./runtime/terminalRegistry.js";
import { formatBytes, hostMemoryGuardPorts, MemoryGuard, memoryGuardSupported, readMemoryGuardSettings, resolveMemoryLimitBytes } from "./runtime/memoryGuard.js";
import { ReactionMailbox } from "./runtime/reactionMailbox.js";
import { RunHistory } from "./runtime/runHistory.js";
import { GoalTokenLedger } from './runtime/goalTokenLedger.js';
import { closeModelUsageLedger, openModelUsageLedger } from './runtime/modelUsageLedger.js';
import { restoreRecoveredModelCallScopes } from './runtime/recoveredModelCallScopes.js';
import { resolveSubagentRetryRequest } from './daemon/subagentRetryOwnership.js';
import { TerminalMonitors } from "./runtime/terminalMonitors.js";
import { registerScheduleTools, type ScheduleToolHost } from "./tools/scheduleTools.js";
import { inheritedSelectionValidator, profileInventoryHost, profileSelectionValidator } from './runtime/profileInventory.js';
import { addModelInventoryToBuiltinAgents, type ModelInventoryHost } from './tools/modelInventoryTools.js';
import { registerMonitorTools } from "./tools/monitorTools.js";
import { nativeFileMonitorSource } from "./runtime/fileMonitorSource.js";
import { daemonMonitorWebhookHub } from "./daemon/monitorWebhooks.js";
import { nativeWebSocketMonitorSource } from "./runtime/websocketMonitorSource.js";
import { addMcpToolsToBuiltinAgents, registerMcpTools } from "./tools/mcpTools.js";
import { addPluginToolsToBuiltinAgents, toolListAdmits } from "./agents/toolPatterns.js";
import { registerPluginManageTool } from "./tools/pluginManage.js";
import { MCPManager } from "./mcp/manager.js";
import { EditFeedback } from "./runtime/editFeedback.js";
import { LspSettingsStore } from "./lsp/settingsStore.js";
import { lspSettingsView, saveLspSettings } from "./lsp/settings.js";
import { loadConfiguredLsp } from "./lsp/configured.js";
import { createPythonCompletion } from "./lsp/pythonCompletion.js";
import { ruffFormat } from "./lsp/ruffFormat.js";
import { addLspToolToBuiltinAgents, registerConfiguredLspTool } from "./tools/lspTools.js";
import { startConfiguredMcpServers } from "./mcp/configured.js";
import { McpSettingsStore } from "./mcp/settingsStore.js";
import { PtySessionManager } from "./operators/pty.js";
import { BackgroundCommandManager } from "./tools/backgroundCommands.js";
import { DaemonTranscriptStore } from "./session/daemonTranscript.js";
import {
  UPDATE_HELP,
  UpdateCommandError,
  runUpdateCommand,
} from "./runtime/update.js";
import { runSetupCommand } from "./runtime/setupCommand.js";
import { runWorkspaceCommand } from "./runtime/workspaceCommand.js";
import { runScheduleCommand } from "./runtime/scheduleCommand.js";
import { runMemoryCommand, type MemoryCommandOptions } from "./runtime/memoryCommand.js";
import { runCapabilityCommand } from "./runtime/capabilityCommand.js";
import { runTelemetryCommand, type TelemetryCommandOptions } from "./runtime/telemetryCommand.js";
import { runStatusCommand } from "./runtime/statusCommand.js";
import { runChannelsCommand } from "./runtime/channelsCommand.js";
import { runSandboxCommand } from "./runtime/sandboxCommand.js";
import { withTerminalWatchdog } from "./ui/lib/terminalModes.js";
import {
  DEFAULT_EXPORT_FORMAT,
  EXPORT_FORMATS,
  buildSessionExport,
  formatSessionExport,
  listSavedSessions,
  savedSessionSummary,
  selectSavedSession,
} from "./runtime/sessionExport.js";
import { MacOSComputerUseHost } from "./tools/computerUse/host.js";
import { registerCreatorForgeTool } from "./tools/creatorForge.js";
import { registerAgentPresetTools } from "./tools/agentPresets.js";
import { googleSearchFromEnv, registerGoogleSearchTool } from "./tools/googleSearch.js";
import {
  createLlmPlanGenerator,
  registerClaudeAgentTools,
  registerClaudeSkillTool,
  registerClaudeWorkflowTools,
  registerCoreTools,
  extraToolOptions,
  mediaToolsFromEnv,
  parseExtraTools,
} from "./tools/index.js";
import { createMemoryToolContextResolver, type MemoryToolContextResolver } from "./tools/memoryToolContext.js";
import { createAgentState } from "./streaming/events.js";
import { runTurn } from "./streaming/loop.js";
import { runBundledSkillCli } from "./skills/cli.js";
import { AuthCommandError, runAuthCommand } from "./auth/command.js";
import { bridgeDurableTaskLifecycle } from "./tasks/durableTaskBridge.js";
import { DurableTaskRuntime } from "./tasks/durableTaskRuntime.js";
import { ASK_USER_OPTIONS_SCHEMA, ASK_USER_POLICY } from "./tools/askUserPolicy.js";
import { probeLoadedWindows, systemWindowFetch } from "./local/loadedWindow.js";
import { systemEngineRecoveryFor } from "./local/systemEngineRecovery.js";

/**
 * Command list for `--help`, grouped by what the reader is trying to do.
 *
 * Kept as data rather than a formatted blob so the renderer can align the
 * description column and colour the invocations; a single template string could
 * do neither, which is why the old help was a flat wall of usage lines.
 */
const HELP_GROUPS: readonly {
  readonly commands: readonly (readonly [invocation: string, description: string])[];
  readonly title: string;
}[] = [
  {
    title: "Ask",
    commands: [
      ["xerxes", "open the interactive terminal interface"],
      ["xerxes [prompt]", "run one turn and exit"],
      ["xerxes immortals [<task>|status|channels|kill <name|all>|stop]", "coordinate a parallel multi-agent Immortals force (alias: swarm)"],
      ["xerxes --agent <name|path> [prompt]", "run one turn as a named or file-defined agent"],
      ["xerxes --resume <session_id> [prompt]", "continue an earlier session"],
      ["xerxes superagent [message]", "open the TUI in a full-screen chat with XERXES, the Hub superagent (alias: --superagent)"],
    ],
  },
  {
    title: "Serve",
    commands: [
      ["xerxes daemon", "run the local project daemon"],
      ["xerxes acp", "speak the Agent Client Protocol over stdio"],
      ["xerxes telegram --token <token>", "run the Telegram channel gateway"],
      ["xerxes discord --token <token> --application-id <id>", "run the Discord channel gateway"],
      ["xerxes slack --token <token> [--signing-secret <secret>]", "run the Slack channel gateway"],
      ["xerxes whatsapp --access-token <token> --phone-number-id <id>", "run the WhatsApp channel gateway"],
      ["xerxes email --smtp-user <u> --smtp-password <p> [--smtp-host <h>] [--smtp-port <p>]", "run the email channel gateway"],
      ["xerxes signal --rest-url <url> --sender-number <number>", "run the Signal channel gateway"],
    ],
  },
  {
    title: "Maintain",
    commands: [
      ["xerxes auth login codex", "sign in to ChatGPT and use its Codex plan"],
      ["xerxes auth login copilot", "sign in to GitHub and use Copilot models"],
      ["xerxes auth login anthropic|kimi|openrouter|xai|radius", "authorize subscription or gateway OAuth sessions"],
      ["xerxes local setup|start|stop|status|doctor [--engine llama-server|lmstudio]", "run local-model on this machine with llama.cpp or LM Studio"],
      ["xerxes local-model [model]", "show a model's settings card and what overrides it"],
      ["xerxes doctor", "check the host, providers, and configuration"],
      ["xerxes usage [claude|codex|kimi|zai] [--json]", "show subscription 5-hour/weekly quota windows"],
      ["xerxes update [--check] [--git] [--dry-run] [--apply]", "report or apply an update"],
      ["xerxes install --cloud-code [--force] [--dry-run]", "install a companion integration"],
      ["xerxes export [session]", "write a session transcript to disk"],
      ["xerxes skill <skill> [arguments]", "run a bundled skill"],
      ["xerxes plugins secret set|unset|list <plugin> [NAME]", "store a plugin secret (read without echo) or list names only"],
      ["xerxes setup [--provider <p>] [--model <m>] [--api-key <k>] [--permission-mode <mode>]", "create an initial provider configuration"],
      ["xerxes workspace create|exec|read|write|destroy --id <id>", "manage a local sandbox workspace"],
      ["xerxes schedule create|fire|list --project-dir <path> [--socket <path>]", "manage jobs in the running project's /schedules daemon"],
      ["xerxes schedule create --schedule 'interval:600' --objective <prompt>", "create an enabled job; --timezone <IANA> and --paused true are optional"],
      ["xerxes schedule inspect|disable|enable|remove|fire|cancel --id <job-id>", "inspect, pause, resume, remove, run, or cancel a schedule"],
      ["xerxes memory record|review|classify|correct|expire|list", "manage governed memory records"],
      ["xerxes capability register|unregister|list|diff --id <id>", "manage capability manifests"],
      ["xerxes telemetry record|list|benchmark|inject", "record events, benchmark, or inject failures"],
      ["xerxes status [--directory <dir>]", "show subsystem health snapshot"],
      ["xerxes hub [run|start|stop|restart|status|workspaces]", "manage the independent workspace Hub"],
      ["xerxes rc [--relay <https://...>] [--no-confirm]", "remote control this machine from your phone via E2EE Cloudflare relay"],
      ["xerxes channels list", "show supported channel gateways"],
      ["xerxes sandbox status", "report local sandbox availability"],
    ],
  },
];

const IMMORTALS_CLI_HELP = [
  "Xerxes Immortals — parallel multi-agent coordination on a shared message board",
  "",
  "Usage:",
  "  xerxes immortals <task>                                       run a one-shot Immortals coordinator session",
  "  xerxes immortals status [--project-dir <d>] [--socket <p>] [--session <id>]",
  "                                                                show Immortals status from the running daemon",
  "  xerxes immortals channels [--project-dir <d>] [--socket <p>] [--session <id>]",
  "                                                                list Immortals board channels from the daemon",
  "  xerxes immortals kill <name|all> [--project-dir <d>] [--socket <p>] [--session <id>]",
  "                                                                stop a worker, group, or all living workers",
  "  xerxes immortals stop [--project-dir <d>] [--socket <p>] [--session <id>]",
  "                                                                stop all living Immortals workers",
  "  xerxes immortals board                                        open the TUI (or show status if non-interactive)",
  "",
  "Legacy alias: `xerxes swarm ...` is accepted identically.",
].join("\n");

/** Render `--help` with aligned descriptions and coloured invocations. */
function renderHelp(writer: CliWriter): void {
  writer.heading(`Xerxes ${version}`);
  writer.hint("Bun-native coding agent and multi-agent runtime.");
  const widest = Math.max(
    ...HELP_GROUPS.flatMap((group) => group.commands.map(([invocation]) => invocation.length)),
  );
  for (const group of HELP_GROUPS) {
    writer.line();
    writer.line(writer.style.bold(group.title));
    for (const [invocation, description] of group.commands) {
      // Pad before colouring: escape sequences have no width, so padding a
      // styled string would align by byte count and leave the column ragged.
      writer.line(`  ${writer.command(invocation.padEnd(widest))}  ${writer.style.dim(description)}`);
    }
  }
  writer.line();
  writer.line(writer.style.bold("Also"));
  writer.line(`  ${writer.command("--help".padEnd(widest))}  ${writer.style.dim("show this message")}`);
  writer.line(`  ${writer.command("-v, --version".padEnd(widest))}  ${writer.style.dim("print the version and exit")}`);
  writer.line(`  ${writer.command("--".padEnd(widest))}  ${writer.style.dim("send everything after this marker verbatim as the prompt")}`);
  writer.line();
  writer.hint(
    "Browser tools attach only to an explicitly supplied Chromium CDP endpoint; use /browser in the TUI\n"
      + "or the daemon browser command to connect.",
  );
}

/**
 * Mid-turn overflow rescue summary when the window is unknown. With a known
 * window, `compactionSummaryBudgets(..., { midTurn: true })` scales it.
 */
const OVERFLOW_SUMMARY_MAX_TOKENS = 2_048;

const { agent: cliAgentReference, rest: agentlessArguments } = extractAgentOption(
  Bun.argv.slice(2),
);
const { format: cliOutputFormat, rest: formatlessArguments } = extractOutputFormatOption(agentlessArguments);
const { noSave: cliNoSave, rest: cliArguments } = extractNoSaveOption(formatlessArguments);
const [argument, ...argumentsAfterCommand] = cliArguments;

/**
 * Commands that own their runtime (or never start a turn) cannot adopt a
 * one-shot agent; accepting the flag there would silently ignore it.
 */
const NON_ONESHOT_COMMANDS: ReadonlySet<string> = new Set([
  "skill",
  "local-model",
  "bonsai",
  "auth",
  "doctor",
  "usage",
  "plugins",
  "install",
  "update",
  "export",
  "local",
  "setup",
  "workspace",
  "schedule",
  "memory",
  "capability",
  "telemetry",
  "status",
  "channels",
  "sandbox",
  "daemon",
  "telegram",
  "discord",
  "slack",
  "whatsapp",
  "email",
  "signal",
  "acp",
  "-r",
  "--resume",
  "superagent",
  "--superagent",
]);
if (
  cliAgentReference !== undefined &&
  argument !== undefined &&
  NON_ONESHOT_COMMANDS.has(argument)
) {
  throw new Error(
    `The --agent option is only supported for one-shot prompts, not '${argument}'`,
  );
}

/**
 * A bare token that looks like a flag (`-x`, `--model`) rather than prompt text.
 *
 * Negative numbers and dash-led words without a letter (e.g. `-42`, `---`) stay
 * prompt-eligible; only single- or double-dash letter-initial tokens read as
 * flags the dispatcher never recognized.
 */
function isFlagLikeToken(word: string): boolean {
  return /^-{1,2}[A-Za-z]/.test(word);
}

/**
 * Join free-form prompt words into one prompt, rejecting unrecognized flags.
 *
 * Dash-led tokens before any `--` separator are treated as mistyped flags and
 * rendered through the standard usage-error reporter instead of being sent to
 * the provider as prompt text; everything after the separator joins verbatim.
 *
 * `command` is the invocation prefix shown in the escape-hatch hint. For the
 * bare one-shot form the bun launcher itself consumes one leading `--`, so the
 * leading-flag hint there tells writers to repeat the separator; every other
 * form (e.g. after `--resume <id>`) keeps its first argument slot occupied and
 * therefore passes a mid-position separator straight through.
 */
function parsePromptArguments(words: readonly string[], command: string): string {
  const separator = words.indexOf("--");
  const flagged = (separator === -1 ? words : words.slice(0, separator))
    .find(isFlagLikeToken);
  if (flagged !== undefined) {
    const doubledNote = command === "xerxes" && flagged === words[0]
      ? " — write the separator twice, because bun consumes the first one"
      : "";
    reportCommandUsageError(
      new Error(
        `Unknown option '${flagged}'. To send dash-led text as a prompt, put it after '--'${doubledNote}: ${command} -- ${flagged}`,
      ),
      "xerxes --help",
    );
  }
  return (
    separator === -1 ? [...words] : [...words.slice(0, separator), ...words.slice(separator + 1)]
  ).join(" ").trim();
}

/**
 * A turn cannot start because no provider connection is configured.
 *
 * A missing profile is a setup problem, not a crash, so callers render this
 * through {@link reportCommandUsageError} rather than letting it surface as an
 * unhandled stack trace.
 */
class RuntimeConnectionRequiredError extends Error {}

/** Render a typed command error as two clean stderr lines and exit; never dump a stack. */
function reportCommandUsageError(error: Error, helpCommand: string): never {
  // Errors go to stderr, so the styler is built against stderr's TTY state
  // rather than stdout's: `xerxes update > log` should still colour the error a
  // human is watching, and `2>&1 | cat` should still be plain.
  const errorWriter = new CliWriter({
    style: createCliStyle(detectColorDepth({ isTTY: Boolean(process.stderr.isTTY) })),
    write: (line) => console.error(line),
  });
  // The literal "error" label is kept alongside the glyph: it is the
  // conventional, greppable prefix, and a glyph alone would be invisible to
  // anything filtering a log.
  errorWriter.status("fail", "error", error.message);
  errorWriter.hint(`run '${helpCommand}' for usage.`);
  process.exit(1);
}

/** Image generation through OpenRouter's chat-modality surface, when a key exists. */
function generateImageToolOptions(workspaceRoot: string): {
  resolveApiKey: () => string;
  workspaceRoot: string;
} {
  return {
    resolveApiKey: () => process.env.OPENROUTER_API_KEY?.trim() ?? "",
    workspaceRoot,
  };
}

/**
 * Real observations for large-workflow preflight, shared by the daemon, ACP
 * and one-shot agent-tool setups so the three cannot drift apart. Quota is not
 * wired: preflight reports it as skipped rather than guessing.
 */
function workflowPreflightPorts(profileStore: ProfileStore, workspaceRoot: string): WorkflowPreflightPorts {
  return {
    // Worktree isolation allocates git worktrees (nativeSubagentWorktrees),
    // which needs the active workspace to be inside a git checkout.
    worktreeAvailable: () => {
      const cwd = getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot;
      const probe = Bun.spawnSync(["git", "-C", cwd, "rev-parse", "--is-inside-work-tree"], { stdout: "pipe", stderr: "ignore" });
      return probe.exitCode === 0 && probe.stdout.toString().trim() === "true";
    },
    resolveModel: (profile?: string) => {
      if (!profile) return "ok";
      return profileStore.get(profile) ? "ok" : `no provider profile named ${JSON.stringify(profile)} is configured (see /provider list)`;
    },
  };
}

if (argument === "--help" || argument === "-h") {
  renderHelp(new CliWriter());
  process.exit(0);
} else if (argument === "--version" || argument === "-v" || argument === "-V") {
  console.log(version);
  process.exit(0);
} else if (argument === "hub") {
  const { runHubCli } = await import("./hub/cli.js");
  process.exit(await runHubCli(argumentsAfterCommand));
} else if (argument === "superagent" || argument === "--superagent") {
  // Dash-led words are unknown flags, not message text (same contract as --resume).
  const message = parsePromptArguments(argumentsAfterCommand, "xerxes superagent");
  await runTui("", { superagent: true, ...(message ? { query: message } : {}) });
} else if (argument === "rc") {
  const { runRcCli } = await import("./hub/rc.js");
  process.exit(await runRcCli(argumentsAfterCommand));
} else if (argument === "skill") {
  process.exit(await runBundledSkillCli(argumentsAfterCommand));
} else if (argument === "provider-account-login") {
  const accountId = argumentsAfterCommand[0]?.trim();
  if (!accountId) throw new Error("provider-account-login requires an account id");
  const { ProviderAccountRegistry } = await import("./auth/providerAccountRegistry.js");
  const { openInBrowser } = await import("./auth/codexLogin.js");
  const registry = new ProviderAccountRegistry();
  try {
    await registry.login(accountId, openInBrowser, url => {
      // Public PKCE authorize URL only; credentials never cross this channel.
      process.stdout.write(JSON.stringify({ type: "authorization_url", url }) + "\n");
    });
    process.exit(0);
  } catch (error) {
    try { await registry.discard(accountId); }
    catch (cleanup) { console.error(`Could not remove temporary login files: ${cleanup instanceof Error ? cleanup.message : String(cleanup)}`); }
    // A desktop settings panel needs the actionable message, not a minified stack.
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  }
} else if (argument === "auth") {
  try {
    process.exit(await runAuthCommand(argumentsAfterCommand));
  } catch (error) {
    if (error instanceof AuthCommandError) {
      reportCommandUsageError(error, "xerxes auth --help");
    }
    throw error;
  }
} else if (argument === "doctor") {
  const json = argumentsAfterCommand.includes("--json")
  const report = runAllDoctorChecks();
  if (json) {
    console.log(JSON.stringify(report, null, 2))
  } else {
    printDoctorReport(report);
  }
  process.exit(hasDoctorFailures(report) ? 1 : 0);
} else if (argument === "plugins") {
  const { runPluginSecretCli, readHiddenLine } = await import("./extensions/pluginSecretCli.js");
  process.exit(await runPluginSecretCli(argumentsAfterCommand, xerxesHome(), {
    readSecret: readHiddenLine,
    print: line => console.log(line),
    error: line => console.error(line),
  }));
} else if (argument === "usage") {
  const json = argumentsAfterCommand.includes("--json");
  const provider = argumentsAfterCommand.find((value) => !value.startsWith("-"));
  const { collectSubscriptionUsage, formatUsageReport } = await import("./auth/usage.js");
  const collection = await collectSubscriptionUsage(provider);
  if (json) {
    console.log(JSON.stringify(collection, null, 2));
  } else {
    for (const report of collection.reports) console.log(formatUsageReport(report));
    for (const failure of collection.errors) console.error(`${failure.provider}: ${failure.message}`);
    if (!collection.reports.length && !collection.errors.length) {
      console.log("No subscription providers configured; see xerxes auth login --help.");
    }
  }
  process.exit(collection.errors.length && !collection.reports.length ? 1 : 0);
} else if (argument === "install") {
  if (
    argumentsAfterCommand.includes("--help") ||
    argumentsAfterCommand.includes("-h")
  ) {
    console.log(INSTALL_HELP);
  } else {
    try {
      await runInstallCommand(argumentsAfterCommand);
    } catch (error) {
      if (error instanceof InstallCommandError) {
        reportCommandUsageError(error, "xerxes install --help");
      }
      throw error;
    }
  }
} else if (argument === "update") {
  if (
    argumentsAfterCommand.includes("--help") ||
    argumentsAfterCommand.includes("-h")
  ) {
    console.log(UPDATE_HELP);
  } else {
    try {
      await runUpdateCommand(argumentsAfterCommand);
    } catch (error) {
      if (error instanceof UpdateCommandError) {
        reportCommandUsageError(error, "xerxes update --help");
      }
      throw error;
    }
  }
} else if (argument === "setup") {
  const options = parseValueOptions(argumentsAfterCommand, "setup", [
    "--provider",
    "--model",
    "--api-key",
    "--permission-mode",
    "--profile",
    "--target",
  ]);
  const target = options.get("--target") ?? `${xerxesHome()}/config/setup.yaml`;
  const answers: Record<string, unknown> = {}
  for (const [flag, key] of [
    ["--provider", "provider"],
    ["--model", "model"],
    ["--api-key", "api_key"],
    ["--permission-mode", "permission_mode"],
  ] as const) {
    const value = options.get(flag)
    if (value !== undefined) answers[key] = value
  }
  const profile = options.get("--profile")
  try {
    await runSetupCommand({ targetPath: target, answers, ...(profile === undefined ? {} : { profile }) })
    console.log(`Wrote setup configuration to ${target}`)
    process.exit(0)
  } catch (error) {
    reportCommandUsageError(error instanceof Error ? error : new Error(String(error)), "xerxes setup --help")
  }
} else if (argument === "workspace") {
  const action = argumentsAfterCommand[0]
  if (
    action !== "create" &&
    action !== "exec" &&
    action !== "read" &&
    action !== "write" &&
    action !== "destroy"
  ) {
    reportCommandUsageError(new Error("workspace requires action: create|exec|read|write|destroy"), "xerxes workspace --help")
  }
  const knownFlags = new Set(["--id", "--working-dir", "--path", "--content"]);
  const options = new Map<string, string>()
  const command: string[] = []
  // `--` ends option parsing, so the command being run inside the workspace can
  // carry its own flags. Without it every `-`-prefixed token was claimed as a
  // workspace option and `xerxes workspace exec --id w ls -la` died on `-la`.
  let parsingOptions = true
  for (let index = 1; index < argumentsAfterCommand.length; index += 1) {
    const flag = argumentsAfterCommand[index]
    if (flag === undefined) continue
    if (parsingOptions && flag === "--") {
      parsingOptions = false
      continue
    }
    if (!parsingOptions || !flag.startsWith("-")) {
      command.push(flag)
      continue
    }
    if (!knownFlags.has(flag)) {
      reportCommandUsageError(new Error(`Unknown workspace option: ${flag}`), "xerxes workspace --help")
    }
    const value = argumentsAfterCommand[index + 1]
    // Only a MISSING value is an error. Rejecting anything starting with `-`
    // also rejected legitimate values: negative numbers, and paths or content
    // that begin with a dash.
    if (value === undefined) {
      reportCommandUsageError(new Error(`workspace option ${flag} requires a value`), "xerxes workspace --help")
    }
    options.set(flag, value)
    index += 1
  }
  const id = options.get("--id")
  if (typeof id !== "string" || id.length === 0) {
    reportCommandUsageError(new Error("workspace requires --id"), "xerxes workspace --help")
  }
  const result = await runWorkspaceCommand({
    action,
    id,
    ...optionalOptions(options, {
      workingDir: "--working-dir",
      path: "--path",
      content: "--content",
    }),
    command,
  })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "workspace command failed"), "xerxes workspace --help")
  }
  if (result.stdout) console.log(result.stdout)
  if (result.stderr) console.error(result.stderr)
  if (result.content !== undefined) console.log(result.content)
  process.exit(result.exitCode ?? 0)
} else if (argument === "schedule") {
  const action = argumentsAfterCommand[0]
  if (
    action !== "create" &&
    action !== "disable" &&
    action !== "enable" &&
    action !== "remove" &&
    action !== "fire" &&
    action !== "inspect" &&
    action !== "cancel" &&
    action !== "list"
  ) {
    reportCommandUsageError(new Error("schedule requires action: create|disable|enable|remove|fire|inspect|cancel|list"), "xerxes schedule --help")
  }
  const options = parseValueOptions(argumentsAfterCommand.slice(1), "schedule", [
    "--id",
    "--owner",
    "--schedule",
    "--objective",
    "--delivery-id",
    "--directory",
    "--project-dir",
    "--socket",
    "--timezone",
    "--paused",
  ]);
  const paused = options.get("--paused");
  if (paused !== undefined && paused !== "true" && paused !== "false") {
    reportCommandUsageError(new Error("--paused must be true or false"), "xerxes schedule --help");
  }
  const result = await runScheduleCommand({
    action,
    ...(paused === undefined ? {} : { paused: paused === "true" }),
    ...optionalOptions(options, {
      id: "--id",
      owner: "--owner",
      schedule: "--schedule",
      objective: "--objective",
      deliveryId: "--delivery-id",
      projectDirectory: "--project-dir",
      socketPath: "--socket",
      timezone: "--timezone",
    }),
    ...optionalOptions(options, { directory: "--directory" }),
  })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "schedule command failed"), "xerxes schedule --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "memory") {
  const action = argumentsAfterCommand[0]
  if (
    action !== "record" &&
    action !== "review" &&
    action !== "classify" &&
    action !== "correct" &&
    action !== "expire" &&
    action !== "list"
  ) {
    reportCommandUsageError(new Error("memory requires action: record|review|classify|correct|expire|list"), "xerxes memory --help")
  }
  const options = parseValueOptions(argumentsAfterCommand.slice(1), "memory", [
    "--id",
    "--content",
    "--source",
    "--agent-id",
    "--sensitivity",
    "--original-id",
    "--new-id",
    "--reason",
    "--directory",
  ]);
  const sensitivity = options.get("--sensitivity") as MemoryCommandOptions["sensitivity"];
  const result = await runMemoryCommand({
    action,
    ...optionalOptions(options, {
      id: "--id",
      content: "--content",
      source: "--source",
      agentId: "--agent-id",
      originalId: "--original-id",
      newId: "--new-id",
      reason: "--reason",
    }),
    ...(sensitivity === undefined ? {} : { sensitivity }),
    ...optionalOptions(options, { directory: "--directory" }),
  })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "memory command failed"), "xerxes memory --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "capability") {
  const action = argumentsAfterCommand[0]
  if (
    action !== "register" &&
    action !== "unregister" &&
    action !== "list" &&
    action !== "diff"
  ) {
    reportCommandUsageError(new Error("capability requires action: register|unregister|list|diff"), "xerxes capability --help")
  }
  const options = parseValueOptions(argumentsAfterCommand.slice(1), "capability", [
    "--id",
    "--file",
    "--manifest-json",
    "--from-snapshot",
    "--to-snapshot",
    "--directory",
  ]);
  const result = await runCapabilityCommand({
    action,
    id: options.get("--id"),
    file: options.get("--file"),
    manifestJson: options.get("--manifest-json"),
    fromSnapshot: options.get("--from-snapshot"),
    toSnapshot: options.get("--to-snapshot"),
    directory: options.get("--directory"),
  })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "capability command failed"), "xerxes capability --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "telemetry") {
  const action = argumentsAfterCommand[0]
  if (
    action !== "record" &&
    action !== "list" &&
    action !== "benchmark" &&
    action !== "inject"
  ) {
    reportCommandUsageError(new Error("telemetry requires action: record|list|benchmark|inject"), "xerxes telemetry --help")
  }
  const options = parseValueOptions(argumentsAfterCommand.slice(1), "telemetry", [
    "--event",
    "--data",
    "--name",
    "--iterations",
    "--target",
    "--operation",
    "--mode",
    "--probability",
    "--latency-ms",
    "--error-message",
    "--directory",
  ]);
  const result = await runTelemetryCommand({
    action,
    event: options.get("--event"),
    data: options.get("--data"),
    name: options.get("--name"),
    iterations: options.get("--iterations") !== undefined ? Number(options.get("--iterations")) : undefined,
    target: options.get("--target") as TelemetryCommandOptions['target'],
    operation: options.get("--operation"),
    mode: options.get("--mode") as TelemetryCommandOptions['mode'],
    probability: options.get("--probability") !== undefined ? Number(options.get("--probability")) : undefined,
    latencyMs: options.get("--latency-ms") !== undefined ? Number(options.get("--latency-ms")) : undefined,
    errorMessage: options.get("--error-message"),
    directory: options.get("--directory"),
  })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "telemetry command failed"), "xerxes telemetry --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "status") {
  const options = parseValueOptions(argumentsAfterCommand, "status", ["--directory"]);
  const result = await runStatusCommand({ directory: options.get("--directory") })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "status command failed"), "xerxes status --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "channels") {
  const action = argumentsAfterCommand[0]
  if (action !== "list") {
    reportCommandUsageError(new Error("channels requires action: list"), "xerxes channels --help")
  }
  const result = await runChannelsCommand(action)
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "channels command failed"), "xerxes channels --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "sandbox") {
  const action = argumentsAfterCommand[0]
  if (action !== "status") {
    reportCommandUsageError(new Error("sandbox requires action: status"), "xerxes sandbox --help")
  }
  const result = await runSandboxCommand({ action })
  if (!result.ok) {
    reportCommandUsageError(new Error(result.error ?? "sandbox command failed"), "xerxes sandbox --help")
  }
  if (result.message) console.log(result.message)
  process.exit(0)
} else if (argument === "local-model" || argument === "bonsai") {
  process.exit(runLocalModelCardCommand(argumentsAfterCommand));
} else if (argument === "export") {
  await runExport(argumentsAfterCommand);
} else if (argument === "local") {
  // Managed llama.cpp runtime (off until the user runs a subcommand).
  const { runLocalCli } = await import("./local/cliEntry.js");
  process.exit(await runLocalCli(argumentsAfterCommand));
} else if (argument === "daemon") {
  const options = parseValueOptions(argumentsAfterCommand, "daemon", [
    "--pid-file",
    "--project-dir",
    "--socket",
  ]);
  const projectDirectory = options.get("--project-dir");
  const config = loadSystemDaemonConfig({
    ...(projectDirectory ? { projectDirectory } : {}),
  });
  applyLocalOnly(config);
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file") ?? (options.has("--socket") ? undefined : daemonPaths(projectDirectory).pidPath);
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "telegram") {
  const options = parseValueOptions(argumentsAfterCommand, "telegram", [
    "--host",
    "--pid-file",
    "--port",
    "--project-dir",
    "--socket",
    "--token",
  ]);
  const token =
    options.get("--token") ?? process.env.TELEGRAM_BOT_TOKEN?.trim();
  if (!token)
    throw new Error("telegram requires --token or TELEGRAM_BOT_TOKEN");
  const projectDirectory = options.get("--project-dir");
  const config = telegramDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    token,
    options.get("--host"),
    options.get("--port"),
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "discord") {
  const options = parseValueOptions(argumentsAfterCommand, "discord", [
    "--application-id",
    "--pid-file",
    "--project-dir",
    "--public-key",
    "--socket",
    "--token",
    "--transport",
  ]);
  const token =
    options.get("--token") ?? process.env.DISCORD_BOT_TOKEN?.trim();
  if (!token)
    throw new Error("discord requires --token or DISCORD_BOT_TOKEN");
  const applicationId = options.get("--application-id");
  if (!applicationId)
    throw new Error("discord requires --application-id");
  const transport = options.get("--transport") ?? "gateway";
  if (transport !== "gateway" && transport !== "webhook")
    throw new Error('discord --transport must be "gateway" or "webhook"');
  const projectDirectory = options.get("--project-dir");
  const config = discordDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    token,
    applicationId,
    options.get("--public-key"),
    transport,
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "slack") {
  const options = parseValueOptions(argumentsAfterCommand, "slack", [
    "--pid-file",
    "--project-dir",
    "--signing-secret",
    "--socket",
    "--token",
  ]);
  const token =
    options.get("--token") ?? process.env.SLACK_BOT_TOKEN?.trim();
  if (!token)
    throw new Error("slack requires --token or SLACK_BOT_TOKEN");
  const projectDirectory = options.get("--project-dir");
  const config = slackDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    token,
    options.get("--signing-secret"),
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "whatsapp") {
  const options = parseValueOptions(argumentsAfterCommand, "whatsapp", [
    "--access-token",
    "--app-secret",
    "--phone-number-id",
    "--pid-file",
    "--project-dir",
    "--socket",
  ]);
  const accessToken =
    options.get("--access-token") ?? process.env.WHATSAPP_ACCESS_TOKEN?.trim();
  if (!accessToken)
    throw new Error("whatsapp requires --access-token or WHATSAPP_ACCESS_TOKEN");
  const phoneNumberId = options.get("--phone-number-id");
  if (!phoneNumberId)
    throw new Error("whatsapp requires --phone-number-id");
  const projectDirectory = options.get("--project-dir");
  const config = whatsappDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    accessToken,
    phoneNumberId,
    options.get("--app-secret"),
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "email") {
  const options = parseValueOptions(argumentsAfterCommand, "email", [
    "--from",
    "--pid-file",
    "--project-dir",
    "--smtp-host",
    "--smtp-password",
    "--smtp-port",
    "--smtp-user",
    "--socket",
  ]);
  const smtpHost = options.get("--smtp-host") ?? "localhost";
  const smtpPortRaw = options.get("--smtp-port");
  const smtpPort = smtpPortRaw === undefined ? 25 : Number(smtpPortRaw);
  if (!Number.isFinite(smtpPort) || smtpPort < 1 || smtpPort > 65_535)
    throw new Error("email --smtp-port must be an integer between 1 and 65535");
  const smtpUser = options.get("--smtp-user");
  if (!smtpUser)
    throw new Error("email requires --smtp-user");
  const smtpPassword = options.get("--smtp-password");
  if (!smtpPassword)
    throw new Error("email requires --smtp-password");
  const projectDirectory = options.get("--project-dir");
  const config = emailDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    smtpHost,
    smtpPort,
    smtpUser,
    smtpPassword,
    options.get("--from"),
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "signal") {
  const options = parseValueOptions(argumentsAfterCommand, "signal", [
    "--pid-file",
    "--project-dir",
    "--rest-url",
    "--sender-number",
    "--socket",
  ]);
  const restBaseUrl = options.get("--rest-url") ?? process.env.SIGNAL_REST_URL?.trim();
  if (!restBaseUrl)
    throw new Error("signal requires --rest-url or SIGNAL_REST_URL");
  const senderNumber = options.get("--sender-number");
  if (!senderNumber)
    throw new Error("signal requires --sender-number");
  const projectDirectory = options.get("--project-dir");
  const config = signalDaemonConfig(
    loadSystemDaemonConfig({
      ...(projectDirectory ? { projectDirectory } : {}),
    }),
    restBaseUrl,
    senderNumber,
  );
  const socketPath =
    options.get("--socket") ?? daemonPaths(projectDirectory).socketPath;
  const pidPath = options.get("--pid-file");
  await runDaemon(config, projectDirectory, socketPath, pidPath);
  process.exit(0);
} else if (argument === "acp") {
  await runAcp(argumentsAfterCommand);
} else if (argument === "immortals" || argument === "swarm") {
  await runImmortalsCli(argumentsAfterCommand);
} else if (argument === "-r" || argument === "--resume") {
  const sessionId = argumentsAfterCommand[0]?.trim();
  if (!sessionId || sessionId.startsWith("-")) {
    throw new Error(
      sessionId
        ? `The --resume option requires a session ID, not the flag ${sessionId}`
        : "The --resume option requires a session ID",
    );
  }
  // Same contract as the one-shot catch-all: dash-led words here are
  // unrecognized flags, not prompt text — `--resume abc --model gpt-4 hi`
  // must not silently resume with '--model gpt-4 hi' as the turn's prompt.
  // Unlike that form, this one keeps '--resume' in argv's first slot, so a
  // single separator survives and needs no doubling.
  const prompt = parsePromptArguments(
    argumentsAfterCommand.slice(1),
    "xerxes --resume <session_id>",
  );
  if (prompt) {
    await runResumedOneShot(sessionId, prompt);
  } else {
    await runTui(sessionId);
  }
} else if (argument === undefined) {
  const prompt = process.stdin.isTTY ? "" : await readStandardInput();
  if (prompt) {
    await runOneShotOrUsageError(prompt, cliAgentReference);
  } else if (cliAgentReference !== undefined) {
    throw new Error(
      "The --agent option requires a prompt: xerxes --agent <name|path> <prompt>",
    );
  } else if (process.stdin.isTTY) {
    await runTui();
  } else {
    throw new Error("No prompt was provided on standard input");
  }
} else {
  // The catch-all owns free-form prompts, so a dash-prefixed token here is
  // almost certainly a mistyped or unsupported flag — sending it to the
  // provider as prompt text used to silently produce an answer to nobody.
  const prompt = parsePromptArguments([argument, ...argumentsAfterCommand], "xerxes");
  if (!prompt) {
    throw new Error(
      "No prompt was provided. Put prompt text after '--' when it begins with a dash",
    );
  }
  await runOneShotOrUsageError(prompt, cliAgentReference);
}

async function runDaemon(config: DaemonConfig, projectDirectory: string | undefined, socketPath: string, pidPath: string | undefined): Promise<void> {
  const leasePath = join(xerxesHome(), 'daemon', 'owners', createHash('sha256').update(socketPath).digest('hex') + '.json');
  const claim = { ownerKey: socketPath };
  if (!acquireCronLease(leasePath, claim).held) return;
  try { await runDaemonOwned(config, projectDirectory, socketPath, pidPath); }
  finally { releaseCronLease(leasePath, claim); }
}

async function runDaemonOwned(
  config: DaemonConfig,
  projectDirectory: string | undefined,
  socketPath: string,
  pidPath: string | undefined,
): Promise<void> {
  const { DaemonServer } = await import("./daemon/server.js");
  const remoteProviderBindings = new RemoteProviderBindings();
  const profileStore = new ProfileStore();
  const interactions = createProductionInteractionBoard({
    onApprovalStoreError: (error) => {
      console.error(`Could not persist approval decision: ${errorMessage(error)}`);
    },
  });
  const browserManager = new BrowserManager();
  const workspaces = new DaemonWorkspaces({
    ...mcpHostOptions(projectDirectory ?? config.projectDirectory),
    ...(socketPath === daemonPaths(projectDirectory).socketPath && !process.env.XERXES_DAEMON_SOCKET
      ? { beforeOpen: assertLegacyDaemonReleased } : {}),
  });
  const { mcpManager, skillRegistry, agentPresetRoster } = await workspaces.get(projectDirectory ?? config.projectDirectory);
  const managedPlugins = new ManagedPlugins(join(xerxesHome(), "managed-plugins.json"));
  // A bad plugin manifest or module must not keep the daemon from starting:
  // with no daemon, `/plugins disable` cannot reach it and every session is
  // stuck until the manifest is hand-edited.
  try {
    await managedPlugins.load();
    for (const entry of managedPlugins.inventory()) {
      if (entry.loadError) console.error(`Managed plugin ${entry.name} (${entry.module}) was not loaded: ${entry.loadError}`);
    }
  } catch (error) {
    console.error(`Managed plugins were not loaded: ${errorMessage(error)}`);
  }
  const declarativeForge = new DeclarativeToolForge();

  // Shared by the tool registry that starts the processes and the RPC surface
  // that lists them. One instance is the whole point: a second registry would
  // be a second, permanently empty view of the same shells.
  const runHistory = new RunHistory(join(xerxesHome(), "runs", "history.sqlite"));
  const goalTokenLedger = new GoalTokenLedger(join(xerxesHome(), 'runs', 'goal-tokens.sqlite'));
  openModelUsageLedger(join(xerxesHome(), 'usage', 'model-usage.sqlite'));
  const goalTokenOwner = crypto.randomUUID();
  const reactionMailbox = new ReactionMailbox(join(xerxesHome(), "runs", "reactions.sqlite"));
  const monitorWebhookHub = daemonMonitorWebhookHub(config, process.env);
  const terminals = new TerminalRegistry({ runHistory });
  let announceMonitorEvent: ConstructorParameters<typeof TerminalMonitors>[2];
  const resolveMonitorWorkspace = (owner: string, label: string): string => {
    const activeScope = getActiveSession<{ id?: string; cwd?: string }>();
    if (activeScope?.cwd && activeScope.id === owner) {
      return activeScope.cwd;
    }
    const baseOwner = owner.includes(':swarm:') ? owner.split(':swarm:', 1)[0]! : owner;
    const session = runtime.listSessions().find(candidate => candidate.id === owner || candidate.id === baseOwner);
    if (!session) throw new Error(`${label} monitor owner session is unavailable`);
    return session.cwd;
  };
  const monitors = new TerminalMonitors(terminals, runHistory, (monitor, event) => announceMonitorEvent?.(monitor, event), undefined, reactionMailbox, {
    source: nativeFileMonitorSource,
    resolveWorkspace: owner => resolveMonitorWorkspace(owner, 'File'),
  }, {
    source: nativeWebSocketMonitorSource,
    resolveWorkspace: owner => resolveMonitorWorkspace(owner, 'WebSocket'),
  }, monitorWebhookHub ? {
    source: monitorWebhookHub,
    resolveWorkspace: owner => resolveMonitorWorkspace(owner, 'Webhook'),
  } : undefined);
  const buildId = await daemonBuildIdForEntry(
    import.meta.dir,
    fileURLToPath(import.meta.url),
  );
  // Forward reference: the runtime is built before the server that announces
  // its events, and the server needs the runtime. Same shape as `finishDaemon`
  // below.
  let announceModeChange: ((sessionId: string) => void) | undefined;
  // The runtime builds the one PTY, background-command, and LSP managers; share
  // them with both the daemon RPC surface and native swarm workers.
  let ptySessions: PtySessionManager | undefined;
  let sharedBackgroundCommands: BackgroundCommandManager | undefined;
  let sharedLspManager: ReturnType<typeof loadConfiguredLsp> | undefined;
  const learning = createLearningServices(projectDirectory ?? config.projectDirectory, skillRegistry);
  const runtime = daemonRuntime(
    config,
    projectDirectory,
    profileStore,
    interactions,
    browserManager,
    {
      ...(buildId ? { buildId } : {}),
      remoteProviderBindings,
      learning,
      reflection: input => daemon.reflectAfterTurn(input),
      onSessionModeChange: (sessionId) => announceModeChange?.(sessionId),
      exposePtySessions: (manager) => { ptySessions = manager; },
      exposeSwarmToolHosts: (hosts) => {
        sharedBackgroundCommands = hosts.backgroundCommands;
        sharedLspManager = hosts.lspManager;
      },
      workspaces,
      skillRegistry,
      managedPlugins,
      mcpManager,
      declarativeForge,
      agentPresetRoster,
      terminals,
      runHistory,
      goalTokenLedger,
      goalTokenOwner,
      monitors,
      schedules: (sessionId, action, params, signal) => daemon.scheduleToolRequest(sessionId, action, params, signal, true),
      validateProviderSelection: (profile, model, effort, signal) => daemon.validateAgentProviderSelection(profile, model, effort, signal),
      modelInventory: (sessionId, params, signal) => daemon.modelInventoryToolRequest(sessionId, params, signal),
    },
  );
  const channelManager = createDaemonChannelManager(config, runtime, {
    discordApplicationRest: new FetchDiscordApplicationRestPort(),
    discordGatewayPorts: {
      rest: new FetchDiscordGatewayRestPort(),
      webSocket: new BunDiscordGatewayWebSocketPort(),
    },
    environment: process.env,
    interactions,
    ...(projectDirectory === undefined ? {} : { projectDirectory }),
  });
  let finishDaemon: (() => void) | undefined;
  const daemonLifetime = new Promise<void>((resolveLifetime) => {
    finishDaemon = resolveLifetime;
  });
  const finish = () => { finishDaemon?.(); };
  // MCP: connect the servers configured in ~/.xerxes/mcp.json so their
  // status is real (session.status.mcp_status) and /reload-mcp works.
  // Per-server failures are recorded on the manager and logged — one broken
  // server must not stop the daemon.
  // The limit one agent command's process tree may reach before it is stopped.
  const memoryGuardFile = join(xerxesHome(), "daemon", "memory-guard.json");
  let memoryGuardSettings = await readMemoryGuardSettings(memoryGuardFile);
  let daemonRef: InstanceType<typeof DaemonServer> | undefined;
  const swarmHost = new DaemonSwarmHost({
    profileStore,
    modelInventoryHost: (sessionId, params, signal) => {
      if (!daemonRef) throw new Error("Daemon is still initializing");
      return daemonRef.modelInventoryToolRequest(sessionId, params, signal);
    },
    scheduleHost: (sessionId, action, params, signal) => {
      if (!daemonRef) throw new Error("Daemon is still initializing");
      return daemonRef.scheduleToolRequest(sessionId, action, params, signal, true);
    },
    ...(sharedBackgroundCommands ? { backgroundCommands: sharedBackgroundCommands } : {}),
    ptySessions: () => ptySessions,
    terminalRegistry: terminals,
    terminalMonitors: monitors,
    ...(sharedLspManager ? { lspManager: sharedLspManager } : {}),
    mcpManager: (cwd) => workspaces.peek(cwd)?.mcpManager ?? mcpManager,
    permissionMode: (session) => {
      if (session?.interactionMode === "plan") return "plan";
      return runtimePermissionMode(session?.permissionMode ?? runtime.status().permission_mode) ?? DEFAULT_PERMISSION_MODE;
    },
    skillRegistryForWorkspace: (cwd) => workspaces.peek(cwd)?.skillRegistry ?? skillRegistry,
    sessionLookup: (sessionId) => runtime.listSessions().find((item) => item.id === sessionId),
    defaultModel: () => String(runtime.status().model ?? profileStore.active()?.model ?? ""),
    resolveWorkerLlm: (session, member) => {
      if (session) {
        const remote = remoteProviderBindings.client(session, member.model);
        if (remote) return remote;
      }
      const profile = (session ? sessionProvider(profileStore, session, member.model) : undefined)
        ?? profileStore.list().find((candidate) => candidate.model === member.model)
        ?? profileStore.active();
      if (profile && (profile.api_key || profile.provider === "ollama" || profile.provider === "openai-codex" || profile.provider === "claude-code" || profile.provider === "github-copilot")) {
        return createLlmClient(
          member.model,
          { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url },
          profileSessionOptions(profile),
        );
      }
      const conn = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() });
      if (conn) {
        return createLlmClient(member.model, {
          ...(conn.provider ? { provider: conn.provider } : {}),
          ...(conn.apiKey ? { api_key: conn.apiKey } : {}),
          ...(conn.baseUrl ? { base_url: conn.baseUrl } : {}),
          ...(conn.responsesApi ? { responses_api: true } : {}),
        });
      }
      return runtime.defaultLlmClient?.();
    },
    onCoordinatorModelSwitch: async (sessionId, modelInfo) => {
      const target = runtime.listSessions().find((item) => item.id === sessionId);
      if (target) {
        target.model = modelInfo.id;
        target.modelPinned = true;
        await runtime.flushSessions();
      }
    },
  });
  const daemon = new DaemonServer({
    learning,
    swarmHost,
    memoryGuard: { settingsFile: memoryGuardFile, applied: settings => { memoryGuardSettings = settings; } },
    compactionSettingsFile: compactionSettingsPath(xerxesHome()),
    goalRearmFile: join(xerxesHome(), "daemon", "goal-rearm.json"),
    remoteProviderBindings,
    providerReadiness: createSignInReadinessProbe(),
    // The desktop's "On this Mac" setup: the same command as `xerxes local`, loaded on first use.
    localSetup: async (argv, io) => {
      const [{ runLocalCommand }, { systemLocalCommandPorts }] = await Promise.all([import("./local/command.js"), import("./local/cliEntry.js")]);
      return runLocalCommand([...argv], systemLocalCommandPorts(io));
    },
    // The launch environment: fully local mode exports XERXES_LOCAL_ONLY itself, which is not the user's override.
    modeSettings: { file: runtimeSettingsFile(daemonConfigPath(xerxesHome())), loaded: config.runtime, env: environmentBeforeLocalOnly() },
    workspaceResources: cwd => workspaces.get(cwd),
    workspaceRelease: cwd => workspaces.release(cwd),
    autoSnapshotTurns: true,
    managedPlugins,
    agentSettingsDefaults: config.runtime.agent_intelligence,
    modelCardContext: () => ({ runtime: config.runtime, env: process.env }),
    socketPath,
    runtime,
    // Sessions created without an explicit project_dir belong to THIS
    // project, not to wherever the daemon process happened to start.
    ...(projectDirectory ? { projectDirectory } : {}),
    interactions,
    browserManager,
    terminalRegistry: terminals,
    ...(ptySessions ? { ptySessions } : {}),
    reactionMailbox,
    runHistory,
    goalTokenLedger,
    goalTokenOwner,
    monitors,
    ...(monitorWebhookHub ? { monitorWebhookServer: monitorWebhookHub } : {}),
    profileStore,
    autoDiscoverModelCapabilities: true,
    // LM Studio and llama-server do not list their loaded window in /v1/models.
    localWindowProbe: input => probeLoadedWindows(input, systemWindowFetch),
    skillRegistry,
    declarativeForge,
    agentPresetRoster,
    mcpManager,
    onRestart: finish,
    mcpSettingsStore: new McpSettingsStore(join(xerxesHome(), "mcp.json")),
    onShutdown: finish,
    // Only a process-owning host may claim uncaughtException/unhandledRejection,
    // which is why the server leaves them off by default. This IS that host, and
    // without them a crash loses the whole in-flight turn.
    crashHandlers: true,
    ...(() => {
      const envIdleExit = process.env.XERXES_DAEMON_IDLE_EXIT_MS?.trim();
      const parsedIdleExit = envIdleExit !== undefined && envIdleExit !== "" ? Number(envIdleExit) : undefined;
      const idleExitMs = parsedIdleExit !== undefined && Number.isFinite(parsedIdleExit)
        ? (parsedIdleExit > 0 ? Math.trunc(parsedIdleExit) : undefined)
        : (isBuildScopedDaemonSocket(socketPath) ? 120_000 : undefined);
      const envEvict = process.env.XERXES_DAEMON_IDLE_SESSION_EVICT_MS?.trim();
      const parsedEvict = envEvict !== undefined && envEvict !== "" ? Number(envEvict) : undefined;
      const idleSessionEvictMs = parsedEvict !== undefined && Number.isFinite(parsedEvict)
        ? (parsedEvict > 0 ? Math.trunc(parsedEvict) : undefined)
        : 10 * 60 * 1000;
      return {
        ...(idleExitMs === undefined ? {} : { idleExitMs }),
        ...(idleSessionEvictMs === undefined ? {} : { idleSessionEvictMs }),
      };
    })(),
    websocket: websocketOptions(config),
    ...(channelManager.hasConfiguredChannels ? { channelManager } : {}),
    ...(channelManager.hasWebhookChannels()
      ? { channelWebhook: daemonChannelWebhookOptions(config) }
      : {}),
    ...(pidPath ? { pidPath } : {}),
  });
  daemonRef = daemon;
  announceModeChange = (sessionId) => daemon.notifySessionModeChanged(sessionId);
  announceMonitorEvent = (monitor, event) => daemon.notifyMonitorEvent(monitor, event);
  // A detached daemon must outlive the terminal, SSH session, or parent app
  // that launched it: install SIGHUP ignore and broken-pipe guards BEFORE
  // daemon.start() so there is zero startup race window while sockets open.
  const ignoreSighup = (): void => {};
  const ignoreBrokenPipe = (error: NodeJS.ErrnoException): void => {
    if (error?.code === "EPIPE" || error?.code === "ERR_STREAM_DESTROYED") return;
  };
  if (process.platform !== "win32") {
    process.on("SIGHUP", ignoreSighup);
  }
  process.stderr?.on("error", ignoreBrokenPipe);
  process.stdout?.on("error", ignoreBrokenPipe);
  let memoryGuard: MemoryGuard | undefined;
  try {
    await daemon.start();
    // Stop any agent command whose process tree outgrows the memory limit: a
    // leaking test suite once took a 16 GB Mac past 17 GB and froze it.
    if (memoryGuardSupported()) {
      memoryGuard = new MemoryGuard({
        rootPid: process.pid,
        limitBytes: () => resolveMemoryLimitBytes(memoryGuardSettings),
        ports: hostMemoryGuardPorts(),
        exclude: () => {
          const excluded = new Set<number>(terminals.pidsLabelled("User shell"));
          for (const pid of daemon.activeAcpProcessPids()) excluded.add(pid);
          return excluded;
        },
        onStop: stop => daemon.broadcast("notification", {
          level: "warning",
          message: `Memory guard stopped \`${stop.command.slice(0, 160)}\`: it used ${formatBytes(stop.bytes)}, over the ${formatBytes(stop.limitBytes)} limit. Change the limit in Settings → General.`,
        }),
      });
      memoryGuard.start();
    }
    // Model capabilities come from providers and models.dev at runtime
    // (nothing is bundled); warm the shared catalog in the background.
    void modelsDev.load();
    // Ensure Claude Code, Codex, and Antigravity (agy) CLIs are always installed
    // wherever the Xerxes daemon runs (non-blocking, single-flight).
    void ensureDaemonCompanionClis({
      environment: process.env,
      bunExecutable: process.execPath,
    }).then(outcomes => {
      for (const [name, outcome] of Object.entries(outcomes)) {
        if (outcome.status === 'installed') {
          console.error(`Companion CLI installed (${name}): ${outcome.path}`);
        } else if (outcome.status === 'failed') {
          console.error(`Companion CLI auto-install failed (${name}): ${outcome.error}`);
        }
      }
    });
    // Keep the Claude Code CLI current when a profile uses it.
    void maintainClaudeCode({ inUse: profileStore.list().some(profile => profile.provider === 'claude-code') }).then(outcome => {
      if (outcome.action === 'failed') console.error(`Claude Code update failed: ${outcome.error}`);
      else if (outcome.action === 'updated' || outcome.action === 'installed') console.error(`Claude Code ${outcome.action}: ${outcome.output}`);
    });
    await channelManager.startConfigured();
  } catch (error) {
    // Cleanup must not replace the startup error or skip the remaining owners.
    for (const cleanup of [
      () => channelManager.stopAll(),
      () => daemon.stop(),
      () => workspaces.close(),
      () => reactionMailbox.close(),
      () => runHistory.close(),
      () => goalTokenLedger.close(),
      () => closeModelUsageLedger(),
    ]) {
      try { await cleanup(); }
      catch (cleanupError) { console.error("Daemon startup cleanup failed:", cleanupError); }
    }
    if (process.platform !== "win32") {
      process.off("SIGHUP", ignoreSighup);
    }
    process.stderr?.off("error", ignoreBrokenPipe);
    process.stdout?.off("error", ignoreBrokenPipe);
    throw error;
  }
  console.error("Xerxes Bun daemon listening on " + socketPath);
  // `once` dropped every signal after the first, so an operator whose first
  // SIGTERM caught a turn that would not settle had no second chance short of
  // SIGKILL. `finish` is already idempotent; the hard exit lives in stop().
  process.on("SIGINT", finish);
  process.on("SIGTERM", finish);
  try {
    await daemonLifetime;
  } finally {
    if (process.platform !== "win32") {
      process.off("SIGHUP", ignoreSighup);
    }
    process.off("SIGINT", finish);
    process.off("SIGTERM", finish);
    try {
      memoryGuard?.stop();
      await daemon.stop();
      await workspaces.close();
      reactionMailbox.close();
      runHistory.close();
      goalTokenLedger.close();
      closeModelUsageLedger();
    } finally {
      process.stderr?.off("error", ignoreBrokenPipe);
      process.stdout?.off("error", ignoreBrokenPipe);
    }
  }
}

function telegramDaemonConfig(
  config: DaemonConfig,
  token: string,
  host: string | undefined,
  port: string | undefined,
): DaemonConfig {
  const existing = config.channels.telegram ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  const normalizedHost = host?.trim();
  const normalizedPort = telegramPort(port);
  return {
    ...config,
    control: {
      ...config.control,
      ...(normalizedHost ? { websocket_host: normalizedHost } : {}),
      ...(normalizedPort === undefined
        ? {}
        : { websocket_port: normalizedPort }),
    },
    channels: {
      ...config.channels,
      telegram: {
        ...existing,
        type: "telegram",
        enabled: true,
        settings: { ...settings, token },
      },
    },
  };
}

function telegramPort(value: string | undefined): number | undefined {
  if (value === undefined) return undefined;
  if (!/^\d+$/.test(value))
    throw new Error("telegram --port must be an integer between 0 and 65535");
  const port = Number.parseInt(value, 10);
  if (port < 0 || port > 65_535)
    throw new Error("telegram --port must be an integer between 0 and 65535");
  return port;
}

function discordDaemonConfig(
  config: DaemonConfig,
  token: string,
  applicationId: string,
  publicKey: string | undefined,
  transport: 'gateway' | 'webhook',
): DaemonConfig {
  const existing = config.channels.discord ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  return {
    ...config,
    channels: {
      ...config.channels,
      discord: {
        ...existing,
        type: "discord",
        enabled: true,
        settings: {
          ...settings,
          token,
          applicationId,
          ...(publicKey === undefined ? {} : { publicKey }),
          transport,
        },
      },
    },
  };
}

function slackDaemonConfig(
  config: DaemonConfig,
  botToken: string,
  signingSecret: string | undefined,
): DaemonConfig {
  const existing = config.channels.slack ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  return {
    ...config,
    channels: {
      ...config.channels,
      slack: {
        ...existing,
        type: "slack",
        enabled: true,
        settings: {
          ...settings,
          botToken,
          ...(signingSecret === undefined ? {} : { signingSecret }),
        },
      },
    },
  };
}

function whatsappDaemonConfig(
  config: DaemonConfig,
  accessToken: string,
  phoneNumberId: string,
  appSecret: string | undefined,
): DaemonConfig {
  const existing = config.channels.whatsapp ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  return {
    ...config,
    channels: {
      ...config.channels,
      whatsapp: {
        ...existing,
        type: "whatsapp",
        enabled: true,
        settings: {
          ...settings,
          accessToken,
          phoneNumberId,
          ...(appSecret === undefined ? {} : { appSecret }),
        },
      },
    },
  };
}

function emailDaemonConfig(
  config: DaemonConfig,
  smtpHost: string,
  smtpPort: number,
  smtpUser: string,
  smtpPassword: string,
  fromAddress: string | undefined,
): DaemonConfig {
  const existing = config.channels.email ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  return {
    ...config,
    channels: {
      ...config.channels,
      email: {
        ...existing,
        type: "email",
        enabled: true,
        settings: {
          ...settings,
          smtpHost,
          smtpPort,
          smtpUser,
          smtpPassword,
          ...(fromAddress === undefined ? {} : { fromAddress }),
          requireImapTransport: true,
        },
      },
    },
  };
}

function signalDaemonConfig(
  config: DaemonConfig,
  restBaseUrl: string,
  senderNumber: string,
): DaemonConfig {
  const existing = config.channels.signal ?? {};
  const settings = isRecord(existing.settings) ? existing.settings : {};
  return {
    ...config,
    channels: {
      ...config.channels,
      signal: {
        ...existing,
        type: "signal",
        enabled: true,
        settings: {
          ...settings,
          restBaseUrl,
          senderNumber,
        },
      },
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface ExportCommandOptions {
  readonly allProjects: boolean;
  readonly format: string;
  readonly includeArchive: boolean;
  readonly list: boolean;
  readonly output: string | undefined;
  readonly projectDirectory: string | undefined;
  readonly session: string;
  readonly storeDirectory: string | undefined;
}

/**
 * One-shot runs never ask. A call that would ask is refused, and the run says
 * which one and why on stderr, where scripts read errors.
 */
function oneShotPermissionBroker(): PermissionBroker {
  return {
    request: async (request) => {
      process.stderr.write(
        `Refused without asking: ${request.description.split("\n")[0]}\n`
          + "One-shot runs don't ask for approval. Run the task in the TUI, or set runtime.permission_mode to accept-all.\n",
      );
      return "reject";
    },
  };
}

/** The run's safety floor in auto mode; in other modes, or when it cannot start, none (and the run says so). */
async function oneShotRunSafety(mode: PermissionMode, sessionId: string, workspaceRoot: string): Promise<RunSafety | undefined> {
  // Fully local mode needs the floor's command sandbox in every mode.
  if (mode !== "auto" && !localOnlyActive()) return undefined;
  try {
    const runSafety = await new RunSafetyRegistry().forSession(sessionId, workspaceRoot);
    if (runSafety.sandboxUnavailable) {
      process.stderr.write(`Commands are refused in this run: ${runSafety.sandboxUnavailable}.\n`);
    }
    return runSafety;
  } catch (error) {
    process.stderr.write(`The safety floor did not start, so writes and commands are refused: ${error instanceof Error ? error.message : String(error)}\n`);
    return undefined;
  }
}

/**
 * Fully local mode (`runtime/localOnly.ts`): turned on before any client,
 * tool or MCP server is built, because clients keep the fetch they start with.
 */
function applyLocalOnly(config: DaemonConfig): void {
  if (parseLocalOnlyConfig(config.runtime, process.env)) enableLocalOnly();
}

/** `xerxes local-model [model]`: the settings card; `bonsai` remains a legacy alias. */
function runLocalModelCardCommand(args: readonly string[]): number {
  if (args.length > 1 || args[0]?.startsWith("-")) {
    console.error("Usage: xerxes local-model [model]");
    return args[0] === "--help" || args[0] === "-h" ? 0 : 2;
  }
  const config = loadSystemDaemonConfig();
  const active = new ProfileStore().active();
  const model = args[0] ?? active?.model ?? (typeof config.runtime.model === "string" ? config.runtime.model : "");
  // The active profile's settings apply only to the model it serves.
  const profile = active && (args[0] === undefined || args[0] === active.model) ? active : undefined;
  if (!model) {
    console.error("No model is configured. Run `xerxes setup`, or name one: xerxes local-model <model>");
    return 1;
  }
  const report = modelCardReport({
    model,
    runtime: config.runtime,
    env: process.env,
    ...(profile ? { profile } : {}),
    samplingSet: { ...config.runtime, ...(profile?.sampling ?? {}) },
  });
  console.log(formatModelCardReport(report));
  console.log("\nThe running daemon also knows the window the engine loaded: use /local-model there.");
  return 0;
}

async function runExport(args: readonly string[]): Promise<void> {
  try {
    const options = parseExportOptions(args);
    const scope = {
      ...(options.storeDirectory === undefined
        ? {}
        : { storeDir: options.storeDirectory }),
      ...(options.projectDirectory === undefined
        ? {}
        : { projectDir: options.projectDirectory }),
    };
    if (options.list) {
      printExportSessionList(
        (await listSavedSessions(scope)).map(savedSessionSummary),
      );
      return;
    }
    const saved = await selectSavedSession(options.session, scope);
    const exportRecord = await buildSessionExport(saved, {
      includeArchive: options.includeArchive,
    });
    const rendered = formatSessionExport(exportRecord, options.format);
    if (options.output === undefined) {
      process.stdout.write(rendered);
      return;
    }
    const output = resolve(options.output);
    await mkdir(dirname(output), { recursive: true });
    await writeFile(output, rendered, "utf8");
    console.log(
      "Exported session " + exportRecord.session.id + " to " + output,
    );
  } catch (error) {
    console.error("Export failed: " + errorMessage(error));
    process.exitCode = 1;
  }
}

function parseExportOptions(args: readonly string[]): ExportCommandOptions {
  let allProjects = false;
  let format = DEFAULT_EXPORT_FORMAT;
  let includeArchive = true;
  let list = false;
  let output: string | undefined;
  let projectDirectory: string | undefined;
  let session = "";
  let storeDirectory: string | undefined;
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (argument === undefined) continue;
    if (argument === "--all-projects") {
      allProjects = true;
      continue;
    }
    if (argument === "--list") {
      list = true;
      continue;
    }
    if (argument === "--no-archive") {
      includeArchive = false;
      continue;
    }
    if (argument === "--format") {
      format = requiredCommandValue(args, ++index, argument);
      continue;
    }
    if (argument === "--project") {
      projectDirectory = requiredCommandValue(args, ++index, argument);
      continue;
    }
    if (argument === "--session") {
      session = requiredCommandValue(args, ++index, argument);
      continue;
    }
    if (argument === "--store-dir") {
      storeDirectory = requiredCommandValue(args, ++index, argument);
      continue;
    }
    if (argument === "--output" || argument === "-o") {
      output = requiredCommandValue(args, ++index, argument);
      continue;
    }
    if (argument.startsWith("-")) {
      throw new Error("Unknown export option: " + argument);
    }
    if (session) {
      throw new Error("Only one session selector may be provided");
    }
    session = argument;
  }
  if (!EXPORT_FORMATS.includes(format as (typeof EXPORT_FORMATS)[number])) {
    throw new Error("Unsupported export format: " + format);
  }
  return {
    allProjects,
    format,
    includeArchive,
    list,
    output,
    projectDirectory: allProjects
      ? undefined
      : (projectDirectory ?? process.cwd()),
    session,
    storeDirectory,
  };
}

function requiredCommandValue(
  args: readonly string[],
  index: number,
  flag: string,
): string {
  const value = args[index]?.trim();
  if (!value || value.startsWith("-")) {
    throw new Error(flag + " requires a value");
  }
  return value;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function printExportSessionList(
  sessions: readonly ReturnType<typeof savedSessionSummary>[],
): void {
  if (!sessions.length) {
    console.log("No saved Xerxes sessions found.");
    return;
  }
  for (const session of sessions) {
    console.log(
      session.id +
        "  " +
        session.messages +
        " message(s), " +
        session.turn_count +
        " turn(s), updated " +
        session.updated_at,
    );
    const title = session.title.replace(/\n/g, " ").trim();
    if (title) console.log("  title: " + title);
    if (session.project_dir) console.log("  project: " + session.project_dir);
  }
}

async function readStandardInput(): Promise<string> {
  return (await new Response(Bun.stdin.stream()).text()).trim();
}

async function runTui(
  resumeSessionId = "",
  launch: { readonly superagent?: boolean; readonly query?: string } = {},
): Promise<void> {
  if (!process.stdin.isTTY) {
    throw new Error("The interactive TUI requires a terminal");
  }
  const entry = resolveTuiEntry(import.meta.dir);
  if (!entry) {
    throw new Error(
      "The OpenTUI bundle is missing. Run bun run build:ui or reinstall Xerxes.",
    );
  }
  const projectDirectory = resolve(process.cwd());
  const environment: Record<string, string | undefined> = {
    ...process.env,
    XERXES_CWD: projectDirectory,
    XERXES_PROJECT_DIR: projectDirectory,
  };
  // Build identity belongs to this executable. Never let a stale exported
  // environment value make a newly installed TUI accept an older daemon.
  const buildId = await daemonBuildIdForEntry(
    import.meta.dir,
    fileURLToPath(import.meta.url),
  );
  if (buildId) {
    environment.XERXES_DAEMON_BUILD_ID = buildId;
    environment.XERXES_EXPECTED_DAEMON_BUILD_ID = buildId;
  }
  if (resumeSessionId) environment.XERXES_TUI_RESUME = resumeSessionId;
  if (launch.superagent) {
    environment.XERXES_TUI_SUPERAGENT = "1";
    // The first message goes to the superagent, never to the workspace session.
    if (launch.query) environment.XERXES_TUI_SUPERAGENT_QUERY = launch.query;
    else delete environment.XERXES_TUI_SUPERAGENT_QUERY;
  } else {
    delete environment.XERXES_TUI_SUPERAGENT;
    delete environment.XERXES_TUI_SUPERAGENT_QUERY;
  }
  if (
    !environment.XERXES_TUI_BUN_DAEMON?.trim() &&
    !environment.XERXES_BUN_DAEMON?.trim()
  ) {
    environment.XERXES_TUI_BUN_DAEMON = fileURLToPath(import.meta.url);
  }
  const exitCode = await withTerminalWatchdog(async () => {
    const child = Bun.spawn([process.execPath, entry], {
      cwd: projectDirectory,
      env: environment,
      stderr: "inherit",
      stdin: "inherit",
      stdout: "inherit",
    });

    return child.exited;
  });
  if (exitCode !== 0) {
    console.error(
      `Xerxes TUI exited unexpectedly (code ${exitCode}); terminal state was restored.`,
    );
    process.exitCode = exitCode;
  }
}

/**
 * Whether the model is shown the deferred tool surface rather than all of it.
 *
 * OFF by default, on the evidence. Deferral shrinks a request from 76 schemas
 * to ~16, which is the right direction — but measured against a real provider
 * it broke delegation outright. The same prompt, same model, same daemon:
 *
 *   deferral off  — 18.4s, 1 tool call, 20 subagent events, correct answer
 *   deferral on   — 300s, 122 tool calls, 0 subagent events, no answer at all
 *
 * Told about the hidden tools through the catalog layer, the model still
 * thrashed instead of searching once and proceeding. A surface that is large
 * but works beats a small one that does not, so the machinery and its catalog
 * stay — reachable with XERXES_DEFERRED_TOOL_LOADING=1 — and the default goes
 * back to the behaviour that demonstrably completes work.
 */
interface HeadlessCascadeInput {
  readonly runtime: Record<string, unknown>;
  readonly sessionId: string;
  readonly workspaceRoot: string;
  readonly model: string;
  /** Whether the model runs on this machine. */
  readonly local: () => boolean;
  readonly tools: ToolRegistry;
  readonly advisorRegistered: boolean;
  readonly agentId: string;
}

/**
 * The cascade for a headless run (one-shot, ACP): the same result checks,
 * escalation ladder and advisor consult as the daemon, for one session, so a
 * benchmark that drives the CLI measures the same harness. Invalid settings
 * throw here, before the run starts.
 */
function headlessCascadeHooks(input: HeadlessCascadeInput): CascadeHooks {
  const session = { id: input.sessionId, cwd: input.workspaceRoot };
  const escalate = createEscalationFactory<typeof session>({
    runtime: () => input.runtime,
    boundaryMode: () => parseDataBoundaryConfig(input.runtime, process.env, { root: input.workspaceRoot }).mode,
    advisorAvailable: () => input.advisorRegistered,
    defaultMode: () => defaultEscalationMode({ runtime: input.runtime, env: process.env, model: input.model, local: input.local }),
  });
  const checks = parseChecksConfig(input.runtime, process.env);
  return {
    checks: () => checks,
    escalate: findings => escalate(session, findings),
    ...(input.advisorRegistered ? {
      consultAdvisor: (request, signal) => input.tools.execute({
        id: `escalation-advisor-${crypto.randomUUID()}`,
        type: 'function',
        function: { name: 'AskAdvisor', arguments: { question: request.question, context: request.context, kind: 'answer' } },
      }, { agentId: input.agentId, metadata: {}, sessionId: input.sessionId }, signal),
    } : {}),
  };
}

/** One line per thing a checked attempt has to tell the user, for a terminal. */
function cascadeStepLines(step: CascadeStep): string[] {
  const lines: string[] = [];
  if (step.checkError !== undefined) lines.push(`Result checks did not run: ${step.checkError}`);
  if (step.escalationError !== undefined) lines.push(`Escalation did not run: ${step.escalationError}`);
  if (step.findings.length) lines.push(renderFindings(step.findings));
  if (step.escalation) lines.push(step.escalation.message);
  if (step.advisor?.answered === true) lines.push('Escalation: the advisor answered; the model retries with its advice.');
  if (step.advisor?.answered === false) lines.push(`Advisor consult failed: ${step.advisor.error}`);
  return lines;
}

/** A checked attempt as a JSON record for --output-format json and stream-json. */
function cascadeStepRecord(step: CascadeStep): Record<string, unknown> {
  return {
    checks: step.checksMode,
    findings: step.findings.map(finding => ({ ...finding })),
    ...(step.escalation ? { escalation: step.escalation.action } : {}),
    ...(step.advisor ? { advisor: step.advisor.answered ? 'answered' : 'failed' } : {}),
    retried: step.feedback !== undefined,
  };
}

/** What the prompt-profile rule needs to know about a sub-agent's model. */
function childPromptRoute(profileStore: Pick<ProfileStore, 'active'>, model: string): PromptProfileRoute {
  const contextLimit = resolvedProfileContextLimit(profileStore.active(), model);
  return { model, ...(contextLimit === undefined ? {} : { contextLimit }) };
}

function deferredToolLoadingEnabled(
  settings: Readonly<Record<string, unknown>>,
): boolean {
  const configured = settings.deferred_tool_loading ?? settings.deferredToolLoading;
  if (typeof configured === "boolean") return configured;
  const override = (process.env.XERXES_DEFERRED_TOOL_LOADING ?? "").trim().toLowerCase();
  if (override === "0" || override === "false" || override === "off") return false;
  if (override === "1" || override === "true" || override === "on") return true;
  return false;
}

/**
 * Build an options object that OMITS absent flags rather than setting them to
 * undefined.
 *
 * With exactOptionalPropertyTypes on, `{ id: undefined }` is not the same as
 * `{}` — and the difference is real at runtime too, wherever a callee uses
 * `'id' in options` or Object.keys. Spreading this keeps every CLI command's
 * option object honest without repeating the ternary per field.
 */
function optionalOptions<K extends string>(
  parsed: ReadonlyMap<string, string | undefined>,
  fields: Readonly<Record<K, string>>,
): Partial<Record<K, string>> {
  const result: Partial<Record<K, string>> = {};
  for (const [key, flag] of Object.entries(fields) as [K, string][]) {
    const value = parsed.get(flag);
    if (value !== undefined) result[key] = value;
  }
  return result;
}

function mcpHostOptions(workspace: string) {
  return {
    home: xerxesHome(), workspace,
    allowWorkspace: /^(1|true|yes|on)$/i.test(process.env.XERXES_ALLOW_WORKSPACE_CONFIG ?? ''),
    report: (message: string) => console.error(`mcp: ${message}`),
  };
}

function createLearningServices(workspaceRoot: string, registry?: SkillRegistry): {
  store: ReflectionProposalStore; applier: ReflectionApplier; lessons: LessonStore; sharing: LessonSharing; projectSync: ProjectSync;
} {
  const activeWorkspace = () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot;
  const skillsDirectory = join(xerxesHome(), 'skills');
  const skills = new SkillBundleStore({ directory: skillsDirectory, ...(registry ? { registry } : {}) });
  const memory = new GovernedMemoryStore({ directory: join(xerxesHome(), 'governed-memory') });
  const resolveRepo = createRepoIdentityResolver();
  const lessons = new LessonStore({ memory, resolveRepo });
  const sharing = new LessonSharing({ memory, lessons, report: message => console.error(`lessons: ${message}`) });
  const store = new ReflectionProposalStore({ directory: join(xerxesHome(), 'reflection') });
  const projectSync = new ProjectSync({
    // The same directory the daemon's AgentMemory uses for a session in this folder.
    memoryDirectory: cwd => projectMemoryDirectoryFor(cwd),
    skillsDirectory,
    stateDirectory: join(xerxesHome(), 'project-sync'),
    sharing,
    resolveRepo,
    learnedSkills: async cwd => (await store.list(cwd))
      .filter(record => record.status === 'applied' && (record.proposal.kind === 'skill_create' || record.proposal.kind === 'skill_update'))
      .map(record => record.proposal.target),
    trustSkill: (path, content) => recordTrustedSkillContent(path, content, { skillsDirectory }),
  });
  return {
    store,
    applier: createReflectionApplier({ skills, activeWorkspace }),
    lessons, sharing, projectSync,
  };
}

function daemonRuntime(
  config: DaemonConfig,
  projectDirectory: string | undefined,
  profileStore: ProfileStore,
  interactions?: DaemonInteractionBoard,
  browserManager?: BrowserManager,
  host: {
    readonly remoteProviderBindings?: RemoteProviderBindings;
    readonly learning?: ReturnType<typeof createLearningServices>;
    readonly reflection?: (input: TurnReflectionInput) => Promise<{ id: string; summary: string } | undefined>;
    readonly workspaces?: DaemonWorkspaces;
    readonly buildId?: string;
    /** Announce a model-driven interaction-mode change to attached clients. */
    readonly onSessionModeChange?: (sessionId: string, mode: string) => void;
    /** Receives the runtime's PTY manager once it exists. */
    readonly exposePtySessions?: (manager: PtySessionManager) => void;
    /** Shares the runtime's background-command and LSP managers with swarm workers. */
    readonly exposeSwarmToolHosts?: (hosts: {
      readonly backgroundCommands: BackgroundCommandManager;
      readonly lspManager: ReturnType<typeof loadConfiguredLsp>;
    }) => void;
    readonly skillRegistry?: SkillRegistry;
    readonly managedPlugins?: ManagedPlugins;
    readonly mcpManager?: MCPManager;
    readonly declarativeForge?: DeclarativeToolForge;
    readonly agentPresetRoster?: AgentPresetRoster;
    readonly terminals?: TerminalRegistry;
    readonly runHistory?: RunHistory;
    readonly goalTokenLedger?: GoalTokenLedger;
    readonly goalTokenOwner?: string;
    readonly monitors?: TerminalMonitors;
    readonly schedules?: ScheduleToolHost;
    readonly modelInventory?: ModelInventoryHost;
    readonly validateProviderSelection?: NativeSubagentHostOptions['validateProviderSelection'];
  } = {},
): InMemoryDaemonRuntime {
  // One safety floor per session, kept across settings reloads (see runtime/runSafety.ts).
  const runSafetyRegistry = new RunSafetyRegistry();
  const workspaceRoot = projectDirectory ?? config.projectDirectory;
  const learning = host.learning ?? createLearningServices(workspaceRoot, host.skillRegistry);
  const lspManager = loadConfiguredLsp(xerxesHome());
  const lspSettingsStore = new LspSettingsStore(join(xerxesHome(), "lsp.json"));
  // Editor completion: installed on first use under ~/.xerxes/lsp, never at startup.
  const pythonCompletion = createPythonCompletion(xerxesHome());
  const hooksForWorkspace = workspaceShellHooks({
    home: xerxesHome(),
    allowWorkspace: process.env.XERXES_ALLOW_WORKSPACE_CONFIG === "1"
      || /^(true|yes|on)$/i.test(process.env.XERXES_ALLOW_WORKSPACE_CONFIG ?? ""),
    reportError: error => console.error(`hooks: ${error}`),
  });
  const home = xerxesHome();
  const transcriptStore = new DaemonTranscriptStore({
    currentProjectDirectory: workspaceRoot,
    directory: join(home, "sessions"),
    workspaceRoot: join(home, "agents"),
    compressSnapshots: true,
    reclaimCoveredJournal: true,
  });
  // Background lossless storage hygiene: shrinks legacy `.json` transcripts,
  // covered `.jsonl` crash journals, old `.precompact.jsonl`, and stale swap files.
  const hygieneTimer = setTimeout(() => {
    void runStorageHygiene({ homeDir: home }).catch(() => undefined);
  }, 5_000);
  hygieneTimer.unref?.();
  const agentMemories = new Map<string, AgentMemory>();
  const memoryToolContext = memoryToolContextResolver(workspaceRoot);
  const memoryForProject = (root: string): AgentMemory => {
    const normalizedRoot = resolve(root);
    const existing = agentMemories.get(normalizedRoot);
    if (existing) return existing;
    const memory = new AgentMemory({ projectRoot: normalizedRoot });
    agentMemories.set(normalizedRoot, memory);
    return memory;
  };
  const initialConnection = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() });
  const initialProfile = profileStore.active();
  // Default `all`: with `goals` only goal endings reflected, so ordinary long sessions never did.
  const reflection = process.env.XERXES_REFLECTION?.trim() || config.runtime.reflection || 'all';
  const reflectionChosen = Boolean(process.env.XERXES_REFLECTION?.trim() || config.runtime.reflection);
  if (reflection !== 'goals' && reflection !== 'all' && reflection !== 'off') {
    throw new ConfigurationError('reflection', 'runtime.reflection / XERXES_REFLECTION must be goals, all or off');
  }
  const savedCompactionThreshold = readCompactionSetting(compactionSettingsPath(home));
  const initialSettings: Record<string, unknown> = {
    provider_profile: initialProfile && initialConnection && profileAcceptsModel(initialProfile, initialConnection.model) && !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key) ? initialProfile.name : undefined,
    ...config.runtime,
    // What a person chose in Settings wins over config.json.
    ...(savedCompactionThreshold === undefined ? {} : { auto_compact_threshold: savedCompactionThreshold }),
    reflection,
    ...(initialConnection
      ? {
          model: initialConnection.model,
          permission_mode: initialConnection.permissionMode,
          ...(initialConnection.apiKey
            ? { api_key: initialConnection.apiKey }
            : {}),
          ...(initialConnection.baseUrl
            ? { base_url: initialConnection.baseUrl }
            : {}),
          ...(initialConnection.provider
            ? { provider: initialConnection.provider }
            : {}),
          ...(initialConnection.maxTokens === undefined
            ? {}
            : { max_tokens: initialConnection.maxTokens }),
          ...(initialConnection.temperature === undefined
            ? {}
            : { temperature: initialConnection.temperature }),
          ...(initialConnection.topK === undefined
            ? {}
            : { top_k: initialConnection.topK }),
          ...(initialConnection.topP === undefined
            ? {}
            : { top_p: initialConnection.topP }),
          ...(typeof config.runtime.responses_api === "boolean"
            ? { responses_api: config.runtime.responses_api }
            : config.runtime.responses_api === "true"
              ? { responses_api: true }
              : config.runtime.responses_api === "false"
                ? { responses_api: false }
                : {}),
        }
      : {}),
  };
  // Off by default: an always-on JSONL sink is a surprise disk writer. Every
  // downstream call is optional-chained, so enabling it is purely additive —
  // but until something constructs one the daemon emits no audit record at all.
  // The sink buffers writes, so the runtime `shutdown` hook below must close it:
  // without that barrier a fast exit could drop queued records (policy denials
  // included) after the turn already reported them.
  const auditEmitter = process.env.XERXES_AUDIT?.trim()
    ? new AuditEmitter({
      collector: new JSONLSinkCollector(join(xerxesHome(), "audit", "events.jsonl")),
    })
    : undefined;
  const subagentEvents = new DaemonSubagentEventBus();
  // Built once, outside the runner factory. Every settings change rebuilds the
  // registry, and a per-registry manager took every running background process
  // with it — the `proc_id` the model was polling stopped resolving mid-build.
  const backgroundCommands = new BackgroundCommandManager(
    new ProcessRegistry(),
    host.terminals,
  );
  // Persistent interactive PTYs (pty_open/pty_write/...). Built once for the
  // same reason as backgroundCommands: a per-registry manager would orphan
  // live terminals on every settings rebuild. Mirrors into the terminals
  // panel so the user can watch and type.
  const ptySessions = new PtySessionManager({
    ...(host.terminals === undefined ? {} : { terminals: host.terminals }),
    workspaceRoot,
    activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd,
  });
  host.exposePtySessions?.(ptySessions);
  host.exposeSwarmToolHosts?.({ backgroundCommands, lspManager });
  // Both process-owning managers share the daemon teardown contract; the
  // runtime accepts one lifecycle object, so compose them here.
  const processLifecycle = {
    disposeAll: async () => {
      await Promise.all([backgroundCommands.disposeAll(), ptySessions.disposeAll()]);
    },
    disposeOwner: async (owner: string) => {
      await Promise.all([
        backgroundCommands.disposeOwner(owner),
        ptySessions.disposeOwner(owner),
      ]);
    },
  };
  const subagentHosts = new Map<string, ReturnType<typeof createNativeSubagentHost>>();
  // One data boundary per workspace for the main conversation and its subagents.
  const boundaryRegistry = new BoundaryRegistry();
  let runtime: InMemoryDaemonRuntime | undefined;
  let activeToolCount = 0;
  // One for the host's lifetime: settings changes rebuild runners, and each
  // session's prompt must stay byte-identical across those rebuilds.
  const promptSnapshots = new SessionPromptSnapshots();
  const computerUseHost = new MacOSComputerUseHost();
  const createWorkspaceRunner = (settings: Readonly<Record<string, unknown>>, workspaceRoot: string, resources: WorkspaceResources) => {
    let subagentHost = subagentHosts.get(workspaceRoot);
    const configuredConnection = runtimeConnection(
      { ...config, runtime: { ...config.runtime, ...settings } },
      profileStore.active(),
      { claudeCodeChosen: profileStore.activeIsExplicit() },
    );
    const nativeConnection = configuredConnection;
    if (!nativeConnection && !host.remoteProviderBindings) {
      subagentHost?.invalidateAll();
      activeToolCount = 0;
      return undefined;
    }
    // Empty means unconfigured, never a substitute model or provider. A bound
    // session supplies its own exact model and client before any model call.
    const connection: RuntimeConnection = nativeConnection ?? {
      model: "",
      permissionMode: runtimePermissionMode(settings.permission_mode ?? config.runtime.permission_mode) ?? DEFAULT_PERMISSION_MODE,
    };
    const globalResponsesApi = typeof settings.responses_api === "boolean"
      ? settings.responses_api
      : settings.responses_api === "true"
        ? true
        : settings.responses_api === "false"
          ? false
          : config.runtime.responses_api === true || config.runtime.responses_api === "true";
    const maxTokens = connection.maxTokens;
    const maxOutputTokens = (candidate: string): number | undefined =>
      resolvedProfileMaxOutputTokens(profileStore.active(), candidate);
    // Deferred schema loading. The model gets the always-loaded core plus
    // whatever ToolSearchTool has already revealed in this transcript, instead
    // of the entire surface on every request — measured at 76 schemas, which is
    // well past where models start confusing neighbouring tools and borrowing
    // one tool's argument shape for another.
    //
    // Escape hatch rather than a hard-coded truth: discovery becomes
    // load-bearing when this is on, so a host that hits a gap can put the full
    // surface back without a rebuild.
    const tools = new ToolRegistry({
      deferredToolLoading: deferredToolLoadingEnabled({
        ...config.runtime,
        ...settings,
      }),
    });
    host.managedPlugins?.registerTools(tools);
    if (host.managedPlugins) {
      registerPluginManageTool(tools, host.managedPlugins, () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot);
      // Trusted `.xerxes/plugins/<name>/` modules of this workspace only. The
      // scan runs in the background and publishes into this registry when done.
      host.managedPlugins.project.registerTools(tools, workspaceRoot);
      void host.managedPlugins.project.refresh(workspaceRoot).catch(error => {
        console.error(`Project plugins in ${workspaceRoot} were not loaded: ${errorMessage(error)}`);
      });
    }
    const computerUseTool = computerUseHost.toolOptions({
      ...config.runtime,
      ...settings,
    });
    if (host.monitors) registerMonitorTools(tools, host.monitors);
    const mcpTools = resources.mcpManager ? registerMcpTools(tools, resources.mcpManager) : [];
    registerConfiguredLspTool(tools, lspManager, () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot);
    if (host.schedules) registerScheduleTools(tools, host.schedules);
    const extraTools = parseExtraTools({ ...config.runtime, ...settings }, process.env);
    // Vision, speech and transcription are opt-in: XERXES_MEDIA_BASE_URL and
    // XERXES_MEDIA_API_KEY name a dedicated endpoint; local mode never sends media out.
    const mediaTools = localOnlyActive() ? undefined : mediaToolsFromEnv(process.env);
    const corePaths = registerCoreTools(tools, {
      ...extraToolOptions(extraTools),
      ...(mediaTools === undefined ? {} : { mediaTools }),
      ...(host.modelInventory ? { modelInventory: host.modelInventory } : {}),
      workspaceRoot,
      activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd,
      // Oversized tool results spill here and the model is told to read them
      // back; without this ReadFile refused its own runtime's file.
      readOnlyRoots: [join(xerxesHome(), "tool-results")],
      backgroundCommands,
      ptySessions,
      // Fully local mode: no web or image tools, which only reach other hosts.
      ...(localOnlyActive() ? { includeWebTools: false } : { generateImageTool: generateImageToolOptions(workspaceRoot) }),
      ...(host.terminals === undefined ? {} : { terminals: host.terminals }),
      ...(host.monitors ? { completionWatch: (owner: string, terminalId: string) => host.monitors!.start(owner, {
        terminalId, trigger: "completion", durationMs: 86_400_000, maxEvents: 1,
        reaction: { maxReactions: 1 },
      }) } : {}),
      ...(computerUseTool === undefined ? {} : { computerUseTool }),
      agentMemoryTools: {
        resolveMemory: (context) => {
          const projectRoot = context.metadata.project_root;
          return memoryForProject(
            typeof projectRoot === "string" ? projectRoot : workspaceRoot,
          );
        },
        resolveSelfMemory: (context) => {
          const projectRoot = context.metadata.project_root;
          return getAgentSelfMemory(
            context.agentId ?? "default",
            typeof projectRoot === "string" ? projectRoot : workspaceRoot,
          );
        },
      },
      ...(extraTools.has("memory") ? { memoryTools: { resolveContext: memoryToolContext.resolve } } : {}),
    });
    // General web search is opt-in: both GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID
    // must be set, and fully local mode never reaches another host.
    const googleSearch = localOnlyActive() ? undefined : googleSearchFromEnv(process.env);
    if (googleSearch) registerGoogleSearchTool(tools, googleSearch);
    // Same workspace-safe path resolver as the core file tools.
    registerClaudeNotebookTools(tools, corePaths);
    if (host.declarativeForge) {
      registerCreatorForgeTool(tools, host.declarativeForge);
    }
    if (resources.agentPresetRoster) {
      registerAgentPresetTools(tools, resources.agentPresetRoster, {
        onChanged: () => { runtime?.reload({}); },
      });
    }
    if (browserManager) {
      registerBrowserManagerTools(tools, browserManager);
    }
    if (interactions) {
      registerDaemonQuestionTool(tools);
    }
    if (resources.skillRegistry) {
      registerClaudeSkillTool(tools, resources.skillRegistry, "default", () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot);
      // Read-only catalog for the knowledge-curator preset (skills_list, skill_view).
      registerSkillCatalogTools(tools, resources.skillRegistry);
    }
    // Same-session goals: the model states lifecycle through typed calls
    // instead of the runtime inferring it from English phrases in the prose.
    registerGoalTools(tools, {
      sessionId: (context) => String(context.sessionId ?? ""),
      metadata: (context) => context.metadata,
      // Authority is a property of the turn, written by the turn runner.
      isHumanTurn: (context) => context.metadata.goal_turn_human !== false,
      currentRound: (context) =>
        typeof context.metadata.goal_turn_round === "number"
          ? context.metadata.goal_turn_round
          : undefined,
      evidenceExecution: (context, toolCallId) => findGoalEvidenceExecution(runtime?.listSessions().find(session => session.id === context.sessionId)?.toolExecutions ?? [], toolCallId),
      latestEvidenceExecution: (context, toolName) => findLatestGoalEvidenceExecution(runtime?.listSessions().find(session => session.id === context.sessionId)?.toolExecutions ?? [], toolName),
      goalCreated: (context, goal) => host.goalTokenLedger?.initialize(String(context.sessionId ?? ''), goal.id, true),
      tokenUsage: (context, goal) => host.goalTokenLedger?.inspect(String(context.sessionId ?? ''), goal.id) ?? null,
      validateResume: (context, goal) => {
        if (goal.maxTotalTokens === undefined) return;
        if (!host.goalTokenLedger || !host.goalTokenOwner) throw new Error('Goal token ledger is unavailable');
        host.goalTokenLedger.assertAdmission(String(context.sessionId ?? ''), goal.id, host.goalTokenOwner, goal.maxTotalTokens);
      },
    });
    // Evidence-gated lessons: the same governed log the
    // `xerxes memory` command reviews, isolated per workspace by the store.
    // Tool-call evidence is verified with the goal-evidence rule, never trusted
    // from the model.
    registerReflectionTools(tools, {
      store: learning.store, applier: learning.applier,
      activeWorkspace: () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot,
    });
    registerLessonTools(tools, {
      store: () => learning.lessons,
      activeWorkspace: () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot,
      resolveToolCall: (sessionId, toolCallId) => {
        const executions = runtime?.listSessions().find(session => session.id === sessionId)?.toolExecutions ?? [];
        const row = (toolCallId ? findGoalEvidenceExecution(executions, toolCallId) : findLatestGoalEvidenceExecution(executions)) as Record<string, unknown> | undefined;
        if (!row) return undefined;
        const id = String(row.toolCallId ?? row.tool_call_id ?? "");
        const result = typeof row.result === "string" ? row.result : "";
        return { id, name: String(row.name ?? ""), ok: successfulGoalEvidence(row, id), summary: result.length > MAX_LESSON_EVIDENCE_SUMMARY ? `${result.slice(0, MAX_LESSON_EVIDENCE_SUMMARY)}… [${result.length} chars]` : result };
      },
    });
    // Compaction archives replaced history verbatim; this lets the model read
    // it back instead of relying on the summary alone. Own session only.
    registerSessionSearchTool(tools, archiveSessionSearchPort({
      liveMessages: (sessionId) => runtime?.listSessions().find(session => session.id === sessionId)?.messages,
      archivePath: (sessionId) => {
        try { return precompactArchivePath(transcriptStore.pathFor(sessionId)); } catch { return undefined; }
      },
    }));
    registerInteractionModeTool(tools, {
      async setMode({ context, mode }) {
        const activeRuntime = runtime;
        const session = activeRuntime
          ?.listSessions()
          .find((candidate) => candidate.id === context.sessionId);
        if (!activeRuntime || !session) {
          throw new Error("SetInteractionModeTool requires an active daemon session");
        }
        const changed = await activeRuntime.setSessionMode(
          session.sessionKey,
          mode,
        );
        if (!changed) {
          throw new Error("SetInteractionModeTool could not update the active daemon session");
        }
        return {
          mode,
          planMode: changed.planMode,
          contextDeltaRecorded: true,
        };
      },
    });
    const agentDefinitions = loadAgentDefinitions({ cwd: workspaceRoot });
    addMcpToolsToBuiltinAgents(agentDefinitions, mcpTools);
    addLspToolToBuiltinAgents(agentDefinitions, lspManager);
    if (host.modelInventory) addModelInventoryToBuiltinAgents(agentDefinitions);
    // session_search and the lesson tools are registered above for every
    // session; without this no built-in agent could see them.
    addLearningToolsToBuiltinAgents(agentDefinitions, MODEL_FACING_LEARNING_TOOLS);
    // Installed plugin tools (plugin_*) reach the shipped full-access agents;
    // the main-session profiles may also manage plugins, with approval.
    addPluginToolsToBuiltinAgents(agentDefinitions, { manage: host.managedPlugins !== undefined });
    // Fail fast on a dead endpoint: runtime.provider_network (or env) sets the
    // connect timeout and retry cap; loopback routes default to 3 retries.
    const daemonProviderNetwork = parseProviderNetworkConfig({ ...config.runtime, ...settings });
    const daemonMaxNetworkRetries = daemonProviderNetwork.maxNetworkRetries ?? defaultMaxNetworkRetries(connection.baseUrl);
    const accountOptions = profileSessionOptions({ ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}), ...(connection.isolatedAuth ? { isolated_auth: true } : {}) });
    const llm = nativeConnection ? createLlmClient(connection.model, {
      ...(connection.apiKey ? { api_key: connection.apiKey } : {}),
      ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
      ...(connection.provider ? { provider: connection.provider } : {}),
      ...(connection.responsesApi ? { responses_api: true } : {}),
    }, { ...accountOptions, connectTimeoutMs: daemonProviderNetwork.connectTimeoutMs }) : { async *stream(): AsyncGenerator<never> { throw new Error("Configure a remote provider or authorize a local provider connection before starting a turn"); } };
    // Fallback model chain (Claude Code fallback-model parity): configured via
    // XERXES_FALLBACK_MODEL or runtime.fallback_model; the fallback client
    // reuses the primary connection's credentials and routing.
    const fallbackSetting = settings.fallback_model ?? config.runtime.fallback_model;
    const fallbackModel = process.env.XERXES_FALLBACK_MODEL?.trim()
      || (typeof fallbackSetting === "string" ? fallbackSetting.trim() : "")
      || undefined;
    const subagentOptions = {
      // Children compact at the same point as their parent session.
      autoCompactThreshold: optionalCompactionThreshold(settings.auto_compact_threshold) ?? DEFAULT_AUTO_COMPACT_THRESHOLD,
      ...(connection.reasoningEffort ? { reasoningEffort: connection.reasoningEffort } : {}),
      ...(resources.skillRegistry ? { skillRegistry: resources.skillRegistry } : {}),
      ...(host.remoteProviderBindings ? { resolveSourceClient: (sourceId: string, model: string, profile?: string) => {
        const session = runtime?.listSessions().find(candidate => candidate.id === sourceId);
        if (!session) throw new Error('Subagent source session is unavailable; reopen the parent chat');
        return host.remoteProviderBindings!.sourceClient(session, model, profile);
      } } : {}),
      resolveSourceProvider: (sourceId: string, model: string): string | undefined => {
        const session = runtime?.listSessions().find(candidate => candidate.id === sourceId);
        if (!session) throw new Error('Subagent source session is unavailable; reopen the parent chat');
        if (!session.metadata.provider_profile && (config.runtime.provider || config.runtime.base_url || config.runtime.api_key)) return undefined;
        return agentProvider(profileStore, session, model)?.name;
      },
      resolveSourceWorkspace: (sourceId: string): string => {
        const session = runtime?.listSessions().find(candidate => candidate.id === sourceId);
        if (!session) throw new Error('Subagent source session is unavailable; reopen the parent chat');
        return session.cwd;
      },
      dataBoundaryFor: (root: string) => boundaryRegistry.boundaryFor(root, { ...config.runtime, ...settings }),
      trustOfProfile: (profile: string | undefined, _model: string) => {
        const named = profile ? profileStore.get(profile) : undefined;
        return deriveDataTrust(named ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined));
      },
      sourceTrust: (sourceId: string) => {
        const session = runtime?.listSessions().find(candidate => candidate.id === sourceId);
        return session ? sessionDataTrust(session) : 'cloud';
      },
      // A child works under its conversation's safety floor: same output
      // folder, same locked inputs, same command sandbox.
      runSafetyFor: (sourceId: string, outputFolder: string) => runSafetyRegistry.forSession(sourceId, outputFolder),
      restoreModelCallScopes: (snapshot: SpawnedAgentSnapshot) =>
        restoreRecoveredModelCallScopes(snapshot.modelCallBindings, snapshot.sourceAgentId, {
          readSession: (id) => runtime?.listSessions().find(session => session.id === id),
          ledger: host.goalTokenLedger,
          ownerId: host.goalTokenOwner,
        }),
      worktreeForWorkspace: nativeSubagentWorktrees,
      validateInheritedSelection: nativeConnection ? inheritedSelectionValidator(connection) : async () => { throw new Error("Configure a remote provider or authorize a local provider connection before delegating work"); },
      ...(host.validateProviderSelection ? { validateProviderSelection: host.validateProviderSelection } : {}),
      // Children get the lean prompt by the same rule as the main turn.
      promptProfileFor: (model: string) => parsePromptProfileConfig({ ...config.runtime, ...settings }, process.env, undefined, childPromptRoute(profileStore, model)),
      resolveProviderProfile: agentProviderResolver(profileStore),
      resolveProviderRoute: agentProviderRouteResolver(profileStore),
      ...(nativeConnection ? { inheritedProviderRoute: providerRouteIdentity(connection.model, connection) } : {}),
      ...(host.runHistory ? { runHistory: host.runHistory } : {}),
      agentDefinitions,
      contextLimit: (model: string) => resolvedProfileContextLimit(profileStore.active(), model),
      cwd: workspaceRoot,
      // The durable attempt log. Its runtime, bridge, and every consumer branch
      // were written and tested, and nothing ever constructed one — so in
      // production `durableTaskBridge` was always undefined and every guarded
      // recording branch in the manager was dead.
      durableTaskBridge: bridgeDurableTaskLifecycle(
        new DurableTaskRuntime({ directory: join(xerxesHome(), "tasks") }),
      ),
      eventBus: subagentEvents,
      ...(resources.skillRegistry?.markdownIndex()
        ? { skills: resources.skillRegistry.markdownIndex() }
        : {}),
      llm,
      ...(maxTokens === undefined ? {} : { maxTokens }),
      maxOutputTokens,
      model: connection.model,
      permissionMode: connection.permissionMode,
      ...(connection.temperature === undefined
        ? {}
        : { temperature: connection.temperature }),
      ...(connection.topK === undefined ? {} : { topK: connection.topK }),
      toolExecutor: tools,
      tools: tools.definitions(),
      currentTools: () => tools.definitions(),
      ...(connection.topP === undefined ? {} : { topP: connection.topP }),
      transcriptStore,
      disposeProcessOwner: processLifecycle.disposeOwner,
    };
    if (subagentHost) {
      subagentHost.reconfigure(subagentOptions);
    } else {
      subagentHost = createNativeSubagentHost(subagentOptions);
      subagentHosts.set(workspaceRoot, subagentHost);
    }
    registerClaudeAgentTools(tools, {
      availableAgents: bootstrapSubagentsForAgent(agentDefinitions),
      intelligence: new AgentSettingsStore(join(xerxesHome(), "daemon", "agent-settings.sqlite")).read().settings ?? parseAgentIntelligenceConfig(config.runtime.agent_intelligence),
      backgroundAgents: subagentHost.turnCoordinator,
      manager: subagentHost.managerPort,
      workflowPreflight: workflowPreflightPorts(profileStore, workspaceRoot),
      estimateCostUsd: (model, usage, providerProfile) => {
        const profile = providerProfile ? profileStore.get(providerProfile) : undefined;
        const reported = profile?.model_capabilities?.[model]?.cost;
        return calcCost(model, usage.input, usage.output, {
          ...(profile ? { provider: profile.provider, baseUrl: profile.base_url } : {}),
          ...(reported ? { reported: { ...(reported.input === undefined ? {} : { input: reported.input }), ...(reported.output === undefined ? {} : { output: reported.output }), ...(reported.cache_read === undefined ? {} : { cacheRead: reported.cache_read }), ...(reported.cache_write === undefined ? {} : { cacheWrite: reported.cache_write }) } } : {}),
          ...(usage.cacheRead ? { cacheReadTokens: usage.cacheRead } : {}),
          ...(usage.cacheWrite ? { cacheWriteTokens: usage.cacheWrite } : {}),
        });
      },
    });
    // AskAdvisor (off by default): registered only when advisor.profile or
    // XERXES_ADVISOR_PROFILE names a provider profile.
    const advisorRegistered = registerConfiguredAdvisor(tools, {
      runtime: { ...config.runtime, ...settings },
      profiles: profileStore,
      workspaceRoot,
      reportError: message => console.error(message),
    });
    // Deterministic multi-agent orchestration: PlanTool decomposes an explicit
    // objective into dependency-ordered steps and executes them through the
    // same managed subagent pool (depth caps, cohort join, persistence).
    registerClaudeWorkflowTools(tools, {
      ...(agentDefinitions.size ? { agentDefinitions: [...agentDefinitions.values()] } : {}),
      ...(resources.skillRegistry ? { skillRegistry: resources.skillRegistry } : {}),
      planGenerator: {
        generate: (request, signal) => {
          const active = getActiveSession<DaemonSession>();
          const model = active?.model || connection.model;
          const localClient = active ? host.remoteProviderBindings?.client(active, model) : undefined;
          const profile = !localClient && active && (active.metadata.provider_profile || !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key)) ? sessionProvider(profileStore, active, model) : undefined;
          const planner = localClient ?? (profile ? createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)) : llm);
          return createLlmPlanGenerator(planner, { model }).generate(request, signal);
        },
      },
      // Hybrid placement (off unless runtime.hybrid_plans / XERXES_HYBRID_PLANS is on).
      hybridPlacement: createHybridPlacement({
        runtime: () => ({ ...config.runtime, ...settings }),
        cwd: () => getActiveSession<DaemonSession>()?.cwd ?? workspaceRoot,
        profiles: profileStore,
      }),
      subagentManager: subagentHost.managerPort,
    });
    // Report what a request actually carries, not what is registered. With
    // deferred loading on those differ by design, and the status line claiming
    // the full registry would hide the very thing this setting changes.
    activeToolCount = tools.definitionsForTranscript([]).length;
    const contextLimit = resolvedProfileContextLimit(profileStore.active(), connection.model);
    const managedPluginHost = host.managedPlugins;
    // Where a session's model runs: a loopback server is `local`.
    const sessionDataTrust = (session: DaemonSession) => {
      const model = session.model || connection.model;
      const pinned = session.metadata.provider_profile || !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key);
      const profile = pinned ? sessionProvider(profileStore, session, model) : undefined;
      return deriveDataTrust(profile ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined));
    };
    return new AgentTurnRunner({
      lessonsForTurn: async (session, userText, signal) => {
        signal.throwIfAborted();
        if (!userText.trim()) return '';
        await learning.sharing.syncBeforeTurn(session.cwd, signal);
        // Over-fetch: the renderer drops pending lessons, duplicate text and lessons the
        // conversation already shows, then keeps 5. The rendered block is persisted with the
        // user message, so replayed requests stay byte-identical for prefix caching.
        const lessons = await learning.lessons.recall(userText, session.cwd, { limit: 30 });
        signal.throwIfAborted();
        return renderApprovedLessonsForTurn(lessons, { inContext: lessonIdsInContext(session.messages) });
      },
      ...(host.reflection ? { reflection: host.reflection } : {}),
      // Unless the user chose `all`, a local session reflects on goal endings only.
      reflectionMode: session => reflectionModeFor({
        configured: runtime?.status().reflection ?? settings.reflection,
        chosen: reflectionChosen,
        // An unresolvable profile keeps the configured mode; the turn reports that error itself.
        trust: () => {
          if (session === undefined) return 'cloud';
          try { return sessionDataTrust(session); } catch { return 'cloud'; }
        },
      }),
      promptSnapshots,
      // The project-plugin scan starts in the background when this runner is
      // built; a turn waits briefly for it so its first step can call them.
      ...(managedPluginHost ? { beforeTurn: (session: DaemonSession) => managedPluginHost.project.whenReady(session.cwd || workspaceRoot) } : {}),
      ...(host.remoteProviderBindings ? { remoteProviderBindings: host.remoteProviderBindings } : {}),
      // runtime.account_failover (on|off, default on) and runtime.account_failover_threshold (default 95).
      accountFailover: createAccountFailover({ profiles: profileStore, settings: () => parseFailoverSettings({ ...config.runtime, ...settings }) }),
      resolveSessionProvider: (session, model) => {
        if (!session.metadata.provider_profile && (config.runtime.provider || config.runtime.base_url || config.runtime.api_key)) return { llm };
        const profile = sessionProvider(profileStore, session, model);
        if (!profile) return { llm };
        return {
          llm: createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
          createLlmForModel: candidate => createLlmClient(candidate, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
          providerOverrides: { provider: profile.provider, base_url: profile.base_url },
          contextLimit: resolvedProfileContextLimit(profile, model),
          maxOutputTokens: candidate => resolvedProfileMaxOutputTokens(profile, candidate),
        };
      },
      ...(contextLimit === undefined ? {} : { contextLimit }),
      // The profile's provider, carried explicitly so nothing downstream has
      // to infer it from the model id. An OpenRouter id like
      // `stealth/ox-alpha` has a vendor before the slash, not a routing
      // prefix, and inferring one threw on every turn.
      providerOverrides: {
        ...(connection.provider ? { provider: connection.provider } : {}),
        ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
      },
      agentDefinitions,
      agentMemory: (session) => memoryForProject(
        session.metadata.session_kind === "subagent" &&
        typeof session.metadata.project_root === "string" &&
        session.metadata.project_root.trim()
          ? session.metadata.project_root
          : session.cwd,
      ),
      // Same project root the turn hands its tools as metadata.project_root,
      // so the notes agent_memory_sync_context writes are the ones read back.
      agentSelfMemory: (session) => getAgentSelfMemory(
        session.agentId,
        session.metadata.session_kind === "subagent" &&
        typeof session.metadata.project_root === "string" &&
        session.metadata.project_root.trim()
          ? session.metadata.project_root
          : session.cwd,
      ),
      bootstrapSystemPrompt: ({ agentId, session, model, tools: runnerTools }) =>
        bootstrap({
          cwd: session.cwd,
          ...(resources.skillRegistry?.markdownIndex()
            ? { skills: resources.skillRegistry.markdownIndex() }
            : {}),
          model,
          subagents: bootstrapSubagentsForAgent(agentDefinitions, agentId),
          ...(runnerTools === undefined ? {} : { tools: runnerTools }),
        }).then((result) => result.systemPrompt),
      llm,
      hookRunnerForSession: session => hooksForWorkspace(session.cwd),
      // Data boundary (off by default): a mode in runtime.data_boundary or
      // XERXES_DATA_BOUNDARY gates file reads, shell and writes per session.
      // The safety floor: inputs locked, outputs in the project folder, and
      // exec_command in the OS sandbox. Used by turns in auto mode only.
      runSafetyForSession: (session, outputFolder) => runSafetyRegistry.forSession(session.id, outputFolder),
      recoverEngineFor: systemEngineRecoveryFor(config.runtime, process.env),
      // A reply that reasons past its budget without acting is stopped and
      // asked again (runtime.reply_budget; Bonsai's model card sets one).
      replyBudgetFor: (candidate: string) => resolveReplyBudget({ ...config.runtime, ...settings }, candidate),
      // Automatic approval review in auto mode (runtime.auto_review; off by default):
      // prompts go to a reviewer model first, and any failure falls back to the user.
      autoReviewFor: () => parseAutoReviewConfig(({ ...config.runtime, ...settings } as Record<string, unknown>).auto_review),
      dataBoundaryForSession: createSessionBoundaryFactory<DaemonSession>({
        runtime: () => ({ ...config.runtime, ...settings }),
        trustOf: sessionDataTrust,
        registry: boundaryRegistry,
      }),
      maxNetworkRetries: daemonMaxNetworkRetries,
      // Lean prompt (off by default): the session's profile field wins, then
      // XERXES_PROMPT_PROFILE, then runtime.prompt_profile.
      // Unset everywhere, the route decides: a Bonsai model, or a known window of
      // 32K or less, gets lean. A routed turn uses the route's profile and model.
      promptProfileForSession: (session, turn) => {
        const model = session.model || connection.model;
        const pinned = session.metadata.provider_profile || !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key);
        let profile: ReturnType<typeof sessionProvider>;
        try {
          profile = turn.profile ? profileStore.get(turn.profile) : pinned ? sessionProvider(profileStore, session, model) : undefined;
        } catch { profile = undefined; }
        return parsePromptProfileConfig({ ...config.runtime, ...settings }, process.env, profile?.prompt_profile, {
          model: turn.model,
          ...(turn.contextLimit === undefined ? {} : { contextLimit: turn.contextLimit }),
        });
      },
      // Result checks after a turn: runtime.checks / XERXES_RESULT_CHECKS.
      // `warn` (the default) only notifies the user; `enforce` tells the model.
      resultChecksForSession: () => parseChecksConfig({ ...config.runtime, ...settings }, process.env),
      // Outbound gate (off unless a data_boundary mode is set): private mode
      // refuses cloud requests, approve_outbound asks with Send/Deny, and every
      // decision is logged by size and hash. No UI board means fail closed.
      outboundGateForSession: createOutboundGateFactory<DaemonSession>({
        runtime: () => ({ ...config.runtime, ...settings }),
        routeOf: (session, model) => {
          const pinned = session.metadata.provider_profile || !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key);
          const profile = pinned ? sessionProvider(profileStore, session, model) : undefined;
          return {
            trust: deriveDataTrust(profile ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)),
            provider: profile?.name ?? connection.provider ?? 'provider',
          };
        },
        ...(interactions ? { approve: outboundApprovalPort((sessionId, question, signal) => interactions.ask(sessionId, question, signal)) } : {}),
      }),
      // Policy routing (off unless runtime.routing / XERXES_ROUTING is set):
      // the data boundary decides which routes are allowed, the router picks.
      routeForSession: createTurnRouter<DaemonSession>({
        runtime: () => ({ ...config.runtime, ...settings }),
        profiles: profileStore,
        boundaryMode: session => parseDataBoundaryConfig({ ...config.runtime, ...settings }, process.env, { root: session.cwd }).mode,
        buildProvider: (profile, model) => ({
          llm: createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
          createLlmForModel: candidate => createLlmClient(candidate, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
          providerOverrides: { provider: profile.provider, base_url: profile.base_url },
          contextLimit: resolvedProfileContextLimit(profile, model),
          maxOutputTokens: candidate => resolvedProfileMaxOutputTokens(profile, candidate),
        }),
      }),
      // Escalation (off unless runtime.escalation.mode / XERXES_ESCALATION is on):
      // failed result checks step from a local retry to the advisor to a stop.
      // The cascade. Unset, it is on for a local model (where a failed check
      // is cheap to retry and the doc's "escalation by rule" applies) and when
      // advisor.auto_on_check_fail asks for it; runtime.escalation.mode or
      // XERXES_ESCALATION decides otherwise.
      escalationForSession: createEscalationFactory<DaemonSession>({
        runtime: () => ({ ...config.runtime, ...settings }),
        boundaryMode: session => parseDataBoundaryConfig({ ...config.runtime, ...settings }, process.env, { root: session.cwd }).mode,
        advisorAvailable: () => advisorRegistered,
        defaultMode: session => defaultEscalationMode({
          runtime: { ...config.runtime, ...settings },
          env: process.env,
          model: session.model || connection.model,
          local: () => sessionDataTrust(session) === 'local',
        }),
      }),
      ...(advisorRegistered ? {
        consultAdvisor: (session: DaemonSession, request: { readonly question: string; readonly context: string }, signal: AbortSignal) =>
          tools.execute({
            id: `escalation-advisor-${crypto.randomUUID()}`,
            type: 'function',
            function: { name: 'AskAdvisor', arguments: { question: request.question, context: request.context, kind: 'answer' } },
          }, { agentId: session.agentId, metadata: session.metadata, sessionId: session.id }, signal),
      } : {}),
      ...(fallbackModel === undefined ? {} : {
        fallbackModel,
        createLlmForModel: (candidate: string) => createLlmClient(candidate, {
          ...(connection.apiKey ? { api_key: connection.apiKey } : {}),
          ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
          ...(connection.provider ? { provider: connection.provider } : {}),
          ...(connection.responsesApi ? { responses_api: true } : {}),
        }, accountOptions),
      }),
      ...(maxTokens === undefined ? {} : { maxTokens }),
      // The runner checks the actual attempt route, not the daemon's startup
      // provider, before reading this live OpenAI-only setting.
      maxTokensProvider: (model: string, session: DaemonSession) => {
        const profile = session.metadata.provider_profile ? sessionProvider(profileStore, session, model) : profileStore.active();
        const value = (runtime?.settings() ?? settings).max_tokens ?? profile?.sampling.max_tokens;
        return typeof value === "number" ? value : undefined;
      },
      maxOutputTokens,
      model: connection.model,
      permissionMode: connection.permissionMode,
      ...(connection.reasoningEffort === undefined
        ? {}
        : { reasoningEffort: connection.reasoningEffort }),
      subagentCoordinator: subagentHost.turnCoordinator,
      delegationModels: session => renderDelegationModels(
        // Fully local mode offers sub-agents only models served on this machine.
        localOnlyActive() ? profileStore.list().filter(profile => isLocalUrl(profile.base_url ?? "")) : profileStore.list(),
        typeof session.metadata.provider_profile === "string"
          ? canonicalProfileName(session.metadata.provider_profile)
          : profileStore.active()?.name,
      ),
      subagentEvents,
      ...(connection.temperature !== undefined
        ? { temperature: connection.temperature }
        : {}),
      ...(connection.thinking === undefined ? {} : { thinking: connection.thinking }),
      ...(connection.thinkingBudget === undefined
        ? {}
        : { thinkingBudget: connection.thinkingBudget }),
      ...(connection.topK !== undefined ? { topK: connection.topK } : {}),
      tools: tools.definitions(),
      toolExecutor: tools,
      // Per-tool usage-policy sections ride with the visible tool surface.
      toolRegistry: tools,
      // The call's arguments ride along so invocation-scoped refinement can
      // widen one axis (a read-only exec_command may run concurrently) without
      // ever loosening the permissioned axes.
      toolCapabilities: (name, agentId, args) => tools.capabilities(name, agentId, args),
      // Spill oversized tool results outside the user's repo. The bootstrap
      // prompt has always claimed this happens; supplying the root is what
      // makes the claim true.
      toolResultDirectory: join(xerxesHome(), "tool-results"),
      // The daemon is the one host where a per-edit typecheck earns its cost:
      // it turns "the change compiles" from a claim into a reported fact.
      editDiagnostics: process.env.XERXES_EDIT_DIAGNOSTICS?.trim() !== "0",
      createEditFeedback: cwd => new EditFeedback(cwd, undefined, lspManager.configured ? lspManager.forWorkspace(cwd) : undefined),
      ...(auditEmitter ? { auditEmitter } : {}),
      // Compaction as a mid-turn recovery, not only a between-turn chore: the
      // loop can retry an overflowed round once, but only if something is
      // willing to shrink the history for it.
      autoCompactThreshold: () => optionalCompactionThreshold(runtime?.status().auto_compact_threshold) ?? DEFAULT_AUTO_COMPACT_THRESHOLD,
      reduceContext: async (messages, signal, session) => {
        // The turn's own session decides the provider, exactly as it does for the turn.
        const active = session;
        const model = active?.model || connection.model;
        const localClient = active ? host.remoteProviderBindings?.client(active, model) : undefined;
        const profile = !localClient && active && (active.metadata.provider_profile || !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key)) ? sessionProvider(profileStore, active, model) : undefined;
        const compactionLlm = localClient ?? (profile ? createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(globalResponsesApi ? { responses_api: true } : {}) }, profileSessionOptions(profile)) : llm);
        // PreCompact hook before any message is dropped (Claude Code parity).
        const hookRunner = hooksForWorkspace(active.cwd || workspaceRoot);
        if (hookRunner.hasHooks("on_compact")) {
          await hookRunner.run("on_compact", {
            message_count: messages.length,
            model,
            trigger: "context_overflow",
          });
        }
        const priced = messages as unknown as Readonly<Record<string, unknown>>[];
        const before = estimateContextTokens(priced, { model });
        const contextWindow = localClient ? undefined : resolvedProfileContextLimit(profile ?? profileStore.active(), model);
        const overflowOutput = localClient ? undefined : resolvedProfileMaxOutputTokens(profile ?? profileStore.active(), model);
        const [overflowSummaryTokens = OVERFLOW_SUMMARY_MAX_TOKENS] = compactionSummaryBudgets(contextWindow, {
          midTurn: true,
          ...(overflowOutput === undefined ? {} : { maxOutputTokens: overflowOutput }),
        });
        const toolOverhead = contextWindow ? estimateContextTokens([], { model, toolSchemas: tools.definitions() as unknown as readonly Readonly<Record<string, unknown>>[] }) : 0;
        const calibration = active ? contextCalibrationRatio(active.metadata, model) : 1;
        const midTurnBudget = contextWindow
          ? Math.max(4096, Math.floor((contextWindow - overflowSummaryTokens - Math.min(toolOverhead, Math.floor(contextWindow * 0.35))) / calibration))
          : undefined;
        const outcome = await compactMessagesIfNeeded({
          model,
          completion: compactionCompletionPort(compactionLlm, model, undefined, signal, localClient ? undefined : profile?.provider),
          summaryBudgets: [overflowSummaryTokens],
          messages: priced,
          reason: "mid-turn-auto-compact",
          // A failed summary sheds old tool outputs (archived first) rather than ending the turn.
          deterministicFallback: true,
          // In compaction's units: the plain estimate after tool overhead, before the calibration the turn's meter applies.
          ...(midTurnBudget ? { maxContextTokens: midTurnBudget } : {}),
          ...(active ? { archivePath: precompactArchivePath(transcriptStore.pathFor(active.id)) } : {}),
        });
        // `ContextMessage` is deliberately `Record<string, unknown>` so
        // compaction survives provider-specific fields it does not model.
        // It only drops or replaces whole messages, so the typed shape the
        // loop handed in is preserved through the round trip.
        if (!outcome.compacted) {
          if (outcome.reason === "unchanged" || outcome.reason === "below-threshold") {
            // History is already minimal (e.g. immediately after /compact); do not
            // record a failure or kill the turn.
            return { messages, tokensFreed: 0, nothingToCompact: true };
          }
          const reason = outcome.error ?? `Compaction ${outcome.reason}; history retained`;
          if (active) active.metadata.last_compaction_failure = { reason, at: new Date().toISOString() };
          throw new Error(`Automatic context compaction failed: ${reason}. Original conversation retained.`);
        }
        signal?.throwIfAborted();
        if (active) {
          recordCompaction(active.metadata, outcome.stamp);
          fileStateTracker.clearSession(active.id);
          active.metadata[FILE_READS_METADATA_KEY] = [];
          // Retiring pre-compaction history invalidates any previous calibration ratio
          // (e.g. a 3.5x ratio measured on screenshot-heavy turns before compaction).
          delete active.metadata[CONTEXT_CALIBRATION_METADATA_KEY];
        }
        const reduced = outcome.messages as unknown as ChatMessage[];
        const after = estimateContextTokens(reduced as unknown as Readonly<Record<string, unknown>>[], { model });
        return {
          messages: reduced,
          tokensFreed: Math.max(0, before - after),
          tokensBefore: outcome.stamp.tokens_before,
          tokensAfter: outcome.stamp.tokens_after,
        };
      },
      ...(connection.topP !== undefined ? { topP: connection.topP } : {}),
      ...(interactions ? { interactions } : {}),
    });
  };
  const runnerFactory = (settings: Readonly<Record<string, unknown>>) => host.workspaces
    ? new WorkspaceTurnRunner(host.workspaces, (cwd, resources) => createWorkspaceRunner(settings, cwd, resources))
    : createWorkspaceRunner(settings, workspaceRoot, {
      skillRegistry: host.skillRegistry ?? new SkillRegistry(),
      mcpManager: host.mcpManager ?? new MCPManager(),
      agentPresetRoster: host.agentPresetRoster ?? new AgentPresetRoster({ projectDirectory: workspaceRoot }),
    });
  runtime = new InMemoryDaemonRuntime(undefined, {
    lspSettings: () => lspSettingsView(lspSettingsStore.read()),
    saveLspSettings: (request, signal) => saveLspSettings(lspManager, lspSettingsStore, request, signal),
    lspHealth: cwd => lspManager.health(cwd),
    releaseLsp: (cwd, name) => lspManager.release(cwd, name),
    completeCode: (cwd, request, signal) => pythonCompletion.complete(cwd, request, signal),
    formatCode: (cwd, request, signal) => ruffFormat(cwd, request, signal),
    ...(host.buildId ? { buildId: host.buildId } : {}),
    currentProjectDirectory: workspaceRoot,
    runtimeSettings: initialSettings,
    transcriptStore,
    statusInventory: () => ({
      activeSubagents: [...subagentHosts.values()].flatMap(host => host.manager.listTasks()).filter(task => task.status === "pending" || task.status === "running").length,
      skills: host.skillRegistry?.all().length ?? 0,
      tools: activeToolCount,
    }),
    backgroundCommands: processLifecycle,
    shutdown: async () => {
      host.monitors?.close();
      // Children first: their final events still belong in this session's
      // audit log, so the audit sink is only closed after they settle.
      try { await Promise.all([...subagentHosts.values()].map(host => host.manager.shutdown())); }
      finally {
        try { await computerUseHost.dispose(); }
        finally {
          try { await lspManager.close(); }
          finally {
            try { await pythonCompletion.close(); }
            finally { await auditEmitter?.close(); }
          }
        }
      }
    },
    onSessionEvict: sessionId => {
      host.monitors?.disposeOwner(sessionId);
      for (const host of subagentHosts.values()) host.cancelSource(sessionId);
      memoryToolContext.prune(sessionId);
    },
    // Esc/Ctrl+C stops the parent turn only. Delegated agents keep running
    // and report to the next turn; the interrupt notice counts them. They
    // stop through subagent.interrupt, TaskStopTool, eviction or shutdown.
    runningSubagents: sessionId => [...subagentHosts.values()].reduce((total, host) => total + host.manager.listTasks()
      .filter(task => task.sourceId === sessionId && (task.status === 'running' || task.status === 'pending')).length, 0),
    // A mode change the MODEL made has to reach the clients too. Without this
    // the session left plan mode while every TUI kept rendering — and gating
    // on — the old mode, which is indistinguishable from the switch failing.
    ...(host.onSessionModeChange
      ? { onSessionModeChange: host.onSessionModeChange }
      : {}),
    // First-class retry of a dead subagent under its stable identity
    // (`subagent.retry` RPC, `/agents retry`, agents-panel `r` key). The host
    // continues the persisted conversation when one survives; without an
    // active provider connection there is no runner to resume with.
    subagentRetry: async (request) => {
      const ownedSession = request.sessionKey ? runtime?.sessionStatus(request.sessionKey) : undefined;
      const host = ownedSession ? subagentHosts.get(resolve(ownedSession.cwd)) : undefined;
      if (!host) {
        return {
          ok: false,
          error:
            "subagent retry requires an active provider connection; configure a profile and try again",
        };
      }
      try {
        const owned = resolveSubagentRetryRequest(request, key => runtime?.sessionStatus(key));
        const snapshot = await host.retry(owned.task, owned.options);
        return { ok: true, agent: subagentRetryWirePayload(snapshot) };
      } catch (error) {
        return { ok: false, error: errorMessage(error) };
      }
    },
    // Stop delegated children (`subagent.interrupt`, the desktop agents-panel
    // stop button and the TUI agents panel — previously an always-error
    // unknown method). A named task narrows the cancel to exactly that child;
    // clients address children by id OR stable name (the TUI panel prefers
    // the name), so both are matched, strictly within the requesting
    // session's own children. Unnamed, every live child of the session.
    // Interrupt is a pause, not a reclaim: handles stay inspectable and
    // retryable like Esc mid-turn. `found` is the client contract for "the
    // request targeted a stoppable child" — clients reject the stop UI when
    // it is absent.
    subagentSteer: async (request) => {
      const ownedSession = request.sessionKey ? runtime?.sessionStatus(request.sessionKey) : undefined;
      const host = ownedSession ? subagentHosts.get(resolve(ownedSession.cwd)) : undefined;
      if (!ownedSession || !host) {
        return {
          ok: false,
          error:
            "subagent steering requires an active provider connection; configure a profile and try again",
        };
      }
      try {
        // Ownership is the whole security story here: a connection may only
        // steer children of its own session. Resolving by `sourceId` first —
        // the same narrowing subagentInterrupt uses — means a caller cannot
        // reach another session's child by guessing a task id.
        const named = request.task.trim();
        const task = host.manager
          .listTasks()
          .find(candidate =>
            candidate.sourceId === ownedSession.id
            && (candidate.id === named || candidate.name === named));
        if (!task) return { ok: true, delivered: false };
        return { ok: true, delivered: host.steer(task.id, request.message) };
      } catch (error) {
        return { ok: false, error: errorMessage(error) };
      }
    },
    subagentInterrupt: async (request) => {
      const ownedSession = request.sessionKey ? runtime?.sessionStatus(request.sessionKey) : undefined;
      const host = ownedSession ? subagentHosts.get(resolve(ownedSession.cwd)) : undefined;
      if (!ownedSession || !host) {
        return {
          ok: false,
          error:
            "subagent interrupt requires an active provider connection; configure a profile and try again",
        };
      }
      try {
        if (request.task) {
          const named = request.task.trim();
          const task = host.manager
            .listTasks()
            .find(candidate =>
              candidate.sourceId === ownedSession.id
              && (candidate.id === named || candidate.name === named));
          if (!task || (task.status !== 'pending' && task.status !== 'running')) {
            return { ok: true, found: false };
          }
          const cancelled = host.manager.cancel(task.id);
          return { ok: true, found: true, interrupted: cancelled ? 1 : 0 };
        }
        const interrupted = host.interruptSource(ownedSession.id);
        return { ok: true, found: interrupted > 0, interrupted };
      } catch (error) {
        return { ok: false, error: errorMessage(error) };
      }
    },
    liveSubagentIds: () => [...subagentHosts.values()].flatMap(host => host.manager.listTasks())
      .filter(task => task.status === 'running' || task.status === 'pending')
      .map(task => task.id),
    refreshSubagents: session => {
      const owned = [...subagentHosts.values()].flatMap(host =>
        host.managerPort.listHandles().filter(snapshot => snapshot.sourceAgentId === session.id),
      );
      if (owned.length) mergePersistedSubagentSnapshots(session.metadata, owned);
    },
    // An interaction-mode change (set_mode / set_plan_mode /
    // SetInteractionModeTool) must never cancel this session's running
    // subagents: mode only re-scopes the parent turn's next tool surface,
    // while delegated children keep the permission ceiling they were
    // spawned with. Children are reclaimed only when their owning session
    // is evicted (above) or the daemon shuts down.
    turnRunnerFactory: runnerFactory,
    hookRunnerForSession: session => hooksForWorkspace(session.cwd),
    ...(interactions ? { interactions } : {}),
  });
  return runtime;
}

function websocketOptions(
  config: DaemonConfig,
): import("./daemon/websocketGateway.js").DaemonWebSocketGatewayOptions {
  const port = websocketPortSetting(config.control.websocket_port);
  return {
    host: stringSetting(config.control.websocket_host) || "127.0.0.1",
    port,
    ...(stringSetting(config.control.auth_token)
      ? { authToken: stringSetting(config.control.auth_token) }
      : {}),
  };
}

/** Port served when configuration stays silent about the WebSocket control channel. */
const DEFAULT_WEBSOCKET_PORT = 11_996;

/**
 * Resolve the WebSocket control-channel port.
 *
 * Absent settings fall back to {@link DEFAULT_WEBSOCKET_PORT}; an explicit but
 * invalid value is a configuration error rather than a silent fallback onto the
 * default port, which would strand every client that was told a different port
 * and make the misconfiguration undiagnosable. Digit strings stay accepted so
 * historically valid string configs keep working; their values are range-checked
 * like numbers. Wording mirrors the core config's integer field parser.
 */
function websocketPortSetting(value: unknown): number {
  if (value === undefined) return DEFAULT_WEBSOCKET_PORT;
  const parsed = typeof value === "number"
    ? value
    : typeof value === "string" && /^\d+$/.test(value)
      ? Number.parseInt(value, 10)
      : Number.NaN;
  if (!Number.isInteger(parsed)) {
    throw new ConfigurationError("control.websocket_port", "must be a finite integer");
  }
  if (parsed < 0 || parsed > 65_535) {
    throw new ConfigurationError("control.websocket_port", "must be between 0 and 65535");
  }
  return parsed;
}

function stringSetting(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

/** The runner intercepts this schema and routes it through the daemon reply board. */
function registerDaemonQuestionTool(registry: ToolRegistry): void {
  registry.replace(
    {
      type: "function",
      function: {
        name: "AskUserQuestionTool",
        description:
          ASK_USER_POLICY + " The turn blocks until they answer.",
        parameters: {
          type: "object",
          properties: {
            question: {
              type: "string",
              description: "Question shown to the user.",
            },
            options: ASK_USER_OPTIONS_SCHEMA,
          },
          required: ["question"],
        },
      },
    },
    () => {
      throw new Error(
        "AskUserQuestionTool requires a daemon interaction board",
      );
    },
  );
}

async function acpServer(
  config: DaemonConfig,
  projectDirectory: string | undefined,
  requestedPermissionMode: AcpPermissionMode | undefined,
): Promise<{
  readonly server: AcpServer;
  readonly shutdown: () => Promise<void>;
}> {
  const profileStore = new ProfileStore();
  const connection = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() });
  if (!connection) {
    throw new Error(
      "ACP requires a configured runtime connection or active provider profile",
    );
  }
  // The --permission-mode flag wins; otherwise runtime.permission_mode, else auto.
  const defaultPermissionMode = requestedPermissionMode ?? connection.permissionMode;
  const workspaceRoot = projectDirectory ?? config.projectDirectory;
  const mcpManager = new MCPManager();
  const lspManager = loadConfiguredLsp(xerxesHome());
  const computerUseHost = new MacOSComputerUseHost();
  try {
  await startConfiguredMcpServers(mcpManager, mcpHostOptions(workspaceRoot));
  const tools = new ToolRegistry();
  const mcpTools = registerMcpTools(tools, mcpManager);
  registerConfiguredLspTool(tools, lspManager, () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot);
  const skillRegistry = new SkillRegistry({ workspaceTrust: trustedHashWorkspaceSkills() });
  await skillRegistry.refresh(...defaultSkillDiscoveryRoots({ cwd: workspaceRoot }));
  const memoryToolContext = memoryToolContextResolver(workspaceRoot);
  const acpComputerUseTool = computerUseHost.toolOptions(config.runtime);
  const extraTools = parseExtraTools(config.runtime, process.env);
  registerCoreTools(tools, {
    ...extraToolOptions(extraTools),
    modelInventory: profileInventoryHost(profileStore, new AgentSettingsStore(join(xerxesHome(), 'daemon', 'agent-settings.sqlite'))),
    workspaceRoot,
    activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd,
    // Fully local mode: no web or image tools, which only reach other hosts.
    ...(localOnlyActive() ? { includeWebTools: false } : { generateImageTool: generateImageToolOptions(workspaceRoot) }),
    ...(acpComputerUseTool === undefined ? {} : { computerUseTool: acpComputerUseTool }),
    agentMemoryTools: {
      memory: new AgentMemory({ projectRoot: workspaceRoot }),
      resolveSelfMemory: (context) =>
        getAgentSelfMemory(context.agentId ?? "default", typeof context.metadata.project_root === "string" ? context.metadata.project_root : workspaceRoot),
    },
    ...(extraTools.has("memory") ? { memoryTools: { resolveContext: memoryToolContext.resolve } } : {}),
  });
  registerCreatorForgeTool(tools, new DeclarativeToolForge());
  registerAgentPresetTools(tools, new AgentPresetRoster({ projectDirectory: workspaceRoot }));
  registerClaudeSkillTool(tools, skillRegistry);
  // AskAdvisor when advisor.profile is set, as in the daemon and one-shot.
  const advisorRegistered = registerConfiguredAdvisor(tools, {
    runtime: config.runtime,
    profiles: profileStore,
    workspaceRoot,
    reportError: message => console.error(message),
  });
  const definitions = loadAgentDefinitions({ cwd: workspaceRoot });
  addMcpToolsToBuiltinAgents(definitions, mcpTools);
  addLspToolToBuiltinAgents(definitions, lspManager);
  addModelInventoryToBuiltinAgents(definitions);
  const agent = definitions.get("default");
  const agentId = agent?.name ?? "default";
  const selfMemory = getAgentSelfMemory(agentId, workspaceRoot);
  const model = agent?.model || connection.model;
  const maxTokens = connection.maxTokens;
  const maxOutputTokens = (candidate: string): number | undefined =>
    resolvedProfileMaxOutputTokens(profileStore.active(), candidate);
  const effectiveMaxTokens = openAiOutputTokens(model, { provider: connection.provider, base_url: connection.baseUrl })
    ? resolveMaxOutputTokens(maxTokens, maxOutputTokens(model))
    : (maxTokens === -1 ? undefined : maxTokens) ?? maxOutputTokens(model);
  const acpProviderNetwork = parseProviderNetworkConfig(config.runtime);
  const llm = createLlmClient(connection.model, {
    ...(connection.apiKey ? { api_key: connection.apiKey } : {}),
    ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
    ...(connection.provider ? { provider: connection.provider } : {}),
    ...(connection.responsesApi ? { responses_api: true } : {}),
  }, { ...profileSessionOptions({ ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}), ...(connection.isolatedAuth ? { isolated_auth: true } : {}) }), connectTimeoutMs: acpProviderNetwork.connectTimeoutMs });
  const subagentHost = createNativeSubagentHost({
    ...(connection.reasoningEffort ? { reasoningEffort: connection.reasoningEffort } : {}),
    skillRegistry,
    // Children get the lean prompt by the same rule as the main turn.
    promptProfileFor: (model: string) => parsePromptProfileConfig(config.runtime, process.env, undefined, childPromptRoute(profileStore, model)),
    worktreeForWorkspace: nativeSubagentWorktrees,
    resolveProviderProfile: agentProviderResolver(profileStore),
    resolveProviderRoute: agentProviderRouteResolver(profileStore),
    inheritedProviderRoute: providerRouteIdentity(connection.model, connection),
    validateProviderSelection: profileSelectionValidator(profileStore),
    validateInheritedSelection: inheritedSelectionValidator(connection),
    agentDefinitions: definitions,
    contextLimit: candidate => resolvedProfileContextLimit(profileStore.active(), candidate),
    cwd: workspaceRoot,
    eventBus: new DaemonSubagentEventBus(),
    ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}),
    llm,
    ...(maxTokens === undefined ? {} : { maxTokens }),
    maxOutputTokens,
    model,
    permissionMode: defaultPermissionMode,
    ...(connection.temperature === undefined
      ? {}
      : { temperature: connection.temperature }),
    ...(connection.topK === undefined ? {} : { topK: connection.topK }),
    toolExecutor: tools,
    tools: tools.definitions(),
    ...(connection.topP === undefined ? {} : { topP: connection.topP }),
  });
  registerClaudeAgentTools(tools, {
    availableAgents: bootstrapSubagentsForAgent(definitions, agentId),
    intelligence: new AgentSettingsStore(join(xerxesHome(), "daemon", "agent-settings.sqlite")).read().settings ?? parseAgentIntelligenceConfig(config.runtime.agent_intelligence),
    backgroundAgents: subagentHost.turnCoordinator,
    manager: subagentHost.managerPort,
    workflowPreflight: workflowPreflightPorts(profileStore, workspaceRoot),
  });
  const agentTools = agentToolDefinitions(tools.definitions(), agent);
  // The daemon's prompt-profile rule: lean for Bonsai models and small windows.
  const activeProfile = config.runtime.provider || config.runtime.base_url || config.runtime.api_key ? undefined : profileStore.active();
  const lean = parsePromptProfileConfig(config.runtime, process.env, activeProfile?.prompt_profile, childPromptRoute(profileStore, model)) === "lean";
  const selectedTools = lean ? selectLeanTools(agentTools) : agentTools;
  const systemPrompt = lean
    ? buildLeanSystemPrompt({ cwd: workspaceRoot, model, date: localDay(new Date()), toolNames: selectedTools.map(tool => tool.function.name), projectInstructions: await readLeanProjectInstructions(workspaceRoot) })
    : joinSystemPrompts(
        (await bootstrap({
          cwd: workspaceRoot,
          ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}),
          model,
          subagents: bootstrapSubagentsForAgent(definitions, agentId),
          tools: selectedTools,
        })).systemPrompt,
        agent?.systemPrompt,
        await selfMemory.systemPromptAddendum(),
      );
  const acpRunSafety = new RunSafetyRegistry();
  const runner = new AcpAgentRunner({
    // The safety floor in auto mode, one per ACP session and folder.
    runSafetyFor: (sessionId: string, cwd: string) => acpRunSafety.forSession(sessionId, cwd),
    recoverEngineFor: (candidate: string) => systemEngineRecoveryFor(config.runtime, process.env)({ baseUrl: connection.baseUrl, model: candidate }),
    replyBudgetFor: (candidate: string) => resolveReplyBudget(config.runtime, candidate),
    // The daemon's cascade, one ladder per ACP session.
    cascadeFor: (sessionId: string, cwd: string) => ({
      hooks: headlessCascadeHooks({
        runtime: config.runtime,
        sessionId,
        workspaceRoot: cwd,
        model,
        local: () => deriveDataTrust(activeProfile ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)) === "local",
        tools,
        advisorRegistered,
        agentId,
      }),
    }),
    ...(process.env.XERXES_EDIT_DIAGNOSTICS?.trim() === "0" ? {} : { createEditFeedback: (cwd: string) => new EditFeedback(cwd, undefined, lspManager.configured ? lspManager.forWorkspace(cwd) : undefined) }),
    llm,
    model,
    agentId,
    ...(systemPrompt ? { systemPrompt } : {}),
    ...(effectiveMaxTokens === undefined ? {} : { maxTokens: effectiveMaxTokens }),
    defaultPermissionMode,
    // The same user hooks the daemon runs, per ACP session working directory.
    hookRunnerForCwd: userHookRunnerForCwd({ home: xerxesHome() }),
    maxNetworkRetries: acpProviderNetwork.maxNetworkRetries
      ?? defaultMaxNetworkRetries(connection.baseUrl ?? providerConfigFor(resolveProviderName(connection.model, {
        ...(connection.provider ? { provider: connection.provider } : {}),
      })).baseUrl),
    subagentCoordinator: subagentHost.turnCoordinator,
    ...(connection.temperature !== undefined
      ? { temperature: connection.temperature }
      : {}),
    ...(connection.topK !== undefined ? { topK: connection.topK } : {}),
    tools: selectedTools,
    toolExecutor: tools,
    ...(connection.topP !== undefined ? { topP: connection.topP } : {}),
  });
  return {
    server: new AcpServer({ runner, onSessionClose: sessionId => subagentHost.cancelSource(sessionId) }),
    shutdown: async () => {
      try { await subagentHost.manager.shutdown(); }
      finally {
        try { await computerUseHost.dispose(); }
        finally { try { await lspManager.close(); } finally { await mcpManager.disconnectAll(); } }
      }
    },
  };
  } catch (error) {
    try { await computerUseHost.dispose(); }
    finally { try { await lspManager.close(); } finally { await mcpManager.disconnectAll(); } }
    throw error;
  }
}

async function runAcp(args: readonly string[]): Promise<void> {
  const options = parseAcpCommandOptions(args);
  if (options.help) {
    console.log(ACP_HELP);
    return;
  }
  if (options.writeRegistry) {
    const path = await writeAcpRegistryFile();
    console.log(`Wrote ACP registry manifest: ${path}`);
    return;
  }
  const config = loadSystemDaemonConfig({
    ...(options.projectDirectory
      ? { projectDirectory: options.projectDirectory }
      : {}),
  });
  applyLocalOnly(config);
  const runtime = await acpServer(
    config,
    options.projectDirectory,
    options.permissionMode,
  );
  try {
    await serveACPStdio(runtime.server, Bun.stdin.stream(), (line) => {
      process.stdout.write(line);
    });
  } finally {
    await runtime.shutdown();
  }
}

async function runImmortalsCli(args: readonly string[]): Promise<void> {
  if (args.includes("--help") || args.includes("-h")) {
    console.log(IMMORTALS_CLI_HELP);
    process.exit(0);
  }
  let projectDirectory: string | undefined;
  let socketPath: string | undefined;
  let sessionId: string | undefined;
  const positional: string[] = [];
  let parsingOptions = true;
  for (let index = 0; index < args.length; index += 1) {
    const token = args[index];
    if (token === undefined) continue;
    if (parsingOptions && token === "--") {
      parsingOptions = false;
      continue;
    }
    if (parsingOptions && (token === "--project-dir" || token === "--socket" || token === "--session")) {
      const value = args[index + 1];
      if (value === undefined) {
        reportCommandUsageError(
          new Error(`immortals option ${token} requires a value`),
          "xerxes immortals --help",
        );
      }
      if (token === "--project-dir") projectDirectory = value;
      else if (token === "--socket") socketPath = value;
      else sessionId = value;
      index += 1;
      continue;
    }
    if (parsingOptions && isFlagLikeToken(token)) {
      reportCommandUsageError(
        new Error(`Unknown immortals option '${token}'. Put dash-led task text after '--'.`),
        "xerxes immortals --help",
      );
    }
    positional.push(token);
  }

  if (positional.length === 0) {
    if (process.stdin.isTTY && process.stdout.isTTY && !socketPath && !projectDirectory && !sessionId) {
      await runTui();
      return;
    }
    console.log(IMMORTALS_CLI_HELP);
    process.exit(0);
  }

  const parsed = parseSwarmCommand(positional.join(" "));
  if (parsed.kind === "invalid-kill") {
    reportCommandUsageError(
      new Error('Specify a worker name or "all".'),
      "xerxes immortals --help",
    );
  }

  if (parsed.kind === "status" && parsed.openBoard && process.stdin.isTTY && process.stdout.isTTY && !socketPath && !projectDirectory && !sessionId) {
    await runTui();
    return;
  }

  if (parsed.kind === "activate") {
    await runOneShotOrUsageError(parsed.task, cliAgentReference, { activateImmortals: true });
    return;
  }

  const resolvedSocket = socketPath ?? daemonPaths(projectDirectory).socketPath;
  const sessionParams = sessionId ? { session_id: sessionId } : {};
  try {
    if (parsed.kind === "status") {
      const [rawStatus, rawBoard] = await Promise.all([
        requestDaemonControl(resolvedSocket, "swarm.status", sessionParams),
        requestDaemonControl(resolvedSocket, "swarm.board", { ...sessionParams, limit: 15 }),
      ]);
      const status = rawStatus as unknown as SwarmStatusSnapshot;
      const messages = Array.isArray(rawBoard.messages)
        ? (rawBoard.messages as unknown as SwarmBoardMessage[])
        : [];
      console.log(renderSwarmStatusText(status, messages));
      process.exit(0);
    }
    if (parsed.kind === "channels") {
      const rawStatus = await requestDaemonControl(resolvedSocket, "swarm.status", sessionParams);
      const status = rawStatus as unknown as SwarmStatusSnapshot;
      console.log(renderSwarmChannelsText(status.channels ?? [], status.title));
      process.exit(0);
    }
    const killedRes = await requestDaemonControl(resolvedSocket, "swarm.kill", {
      ...sessionParams,
      name: parsed.target,
    });
    const killed = Array.isArray(killedRes.killed)
      ? killedRes.killed.filter((item): item is string => typeof item === "string")
      : [];
    const text = killed.length > 0
      ? `Killed Immortals worker(s): ${killed.join(", ")}`
      : parsed.target.toLowerCase() === "all"
        ? "No living Immortals workers to stop."
        : `No living Immortals worker matched "${parsed.target}".`;
    console.log(text);
    process.exit(0);
  } catch (error) {
    reportCommandUsageError(
      error instanceof Error ? error : new Error(String(error)),
      "xerxes immortals --help",
    );
  }
}

/**
 * Run a one-shot turn, rendering a missing provider configuration as a clean
 * usage error.
 *
 * Without this, `xerxes "hi"` with no configured profile died with an unhandled
 * stack trace; that is setup guidance, not a crash report. Every other failure
 * still propagates untouched.
 */
async function runOneShotOrUsageError(
  prompt: string,
  agentReference?: string,
  options: { readonly activateImmortals?: boolean } = {},
): Promise<void> {
  try {
    await runOneShot(prompt, agentReference, {
      outputFormat: cliOutputFormat,
      noSave: cliNoSave,
      ...(options.activateImmortals === true ? { activateImmortals: true } : {}),
    });
  } catch (error) {
    if (error instanceof RuntimeConnectionRequiredError) {
      reportCommandUsageError(error, "xerxes --help");
    }
    throw error;
  }
}

async function runOneShot(
  prompt: string,
  agentReference?: string,
  options: { readonly outputFormat?: OutputFormat; readonly noSave?: boolean; readonly activateImmortals?: boolean } = {},
): Promise<void> {
  const config = loadSystemDaemonConfig();
  applyLocalOnly(config);
  const profileStore = new ProfileStore();
  const connection = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() });
  if (!connection) {
    throw new RuntimeConnectionRequiredError(
      "One-shot execution requires a configured runtime connection or active provider profile",
    );
  }
  // Parsed before any work starts so an invalid setting fails fast.
  const saveRun = options.noSave !== true && parseOneShotSaveConfig(config.runtime);
  const providerNetwork = parseProviderNetworkConfig(config.runtime);
  const workspaceRoot = config.projectDirectory;
  const mcpManager = new MCPManager();
  const lspManager = loadConfiguredLsp(xerxesHome());
  const computerUseHost = new MacOSComputerUseHost();
  let oneShotSwarmHost: DaemonSwarmHost | undefined;
  try {
  await startConfiguredMcpServers(mcpManager, mcpHostOptions(workspaceRoot));
  const tools = new ToolRegistry();
  const mcpTools = registerMcpTools(tools, mcpManager);
  registerConfiguredLspTool(tools, lspManager, () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot);
  const skillRegistry = new SkillRegistry({ workspaceTrust: trustedHashWorkspaceSkills() });
  await skillRegistry.refresh(...defaultSkillDiscoveryRoots({ cwd: workspaceRoot }));
  const memoryToolContext = memoryToolContextResolver(workspaceRoot);
  const agentMemory = new AgentMemory({ projectRoot: workspaceRoot });
  const computerUseTool = computerUseHost.toolOptions(config.runtime);
  const extraTools = parseExtraTools(config.runtime, process.env);
  registerCoreTools(tools, {
    ...extraToolOptions(extraTools),
    modelInventory: profileInventoryHost(profileStore, new AgentSettingsStore(join(xerxesHome(), 'daemon', 'agent-settings.sqlite'))),
    workspaceRoot,
    activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd,
    // Fully local mode: no web or image tools, which only reach other hosts.
    ...(localOnlyActive() ? { includeWebTools: false } : { generateImageTool: generateImageToolOptions(workspaceRoot) }),
    ...(computerUseTool === undefined ? {} : { computerUseTool }),
    agentMemoryTools: {
      memory: agentMemory,
      resolveSelfMemory: (context) =>
        getAgentSelfMemory(context.agentId ?? "default", typeof context.metadata.project_root === "string" ? context.metadata.project_root : workspaceRoot),
    },
    ...(extraTools.has("memory") ? { memoryTools: { resolveContext: memoryToolContext.resolve } } : {}),
  });
  registerCreatorForgeTool(tools, new DeclarativeToolForge());
  registerAgentPresetTools(tools, new AgentPresetRoster({ projectDirectory: workspaceRoot }));
  registerClaudeSkillTool(tools, skillRegistry);
  // AskAdvisor when advisor.profile (or XERXES_ADVISOR_PROFILE) is set, as in
  // the daemon: the cascade's advisor step needs it.
  const advisorRegistered = registerConfiguredAdvisor(tools, {
    runtime: config.runtime,
    profiles: profileStore,
    workspaceRoot,
    reportError: message => console.error(message),
  });
  const definitions = loadAgentDefinitions({ cwd: workspaceRoot });
  addMcpToolsToBuiltinAgents(definitions, mcpTools);
  addLspToolToBuiltinAgents(definitions, lspManager);
  addModelInventoryToBuiltinAgents(definitions);
  // An explicit --agent reference swaps the session's persona, tool surface,
  // and model for the named catalog entry or the referenced YAML/Markdown file;
  // without one the catalog's "default" agent keeps its historical role.
  const agent =
    agentReference === undefined
      ? definitions.get("default")
      : resolveAgentDefinition(agentReference, {
          builtinDefinitions: definitions,
          cwd: workspaceRoot,
        });
  const selfMemory = getAgentSelfMemory(agent?.name ?? "default", workspaceRoot);
  const model = agent?.model || connection.model;
  const maxTokens = connection.maxTokens;
  const maxOutputTokens = (candidate: string): number | undefined =>
    resolvedProfileMaxOutputTokens(profileStore.active(), candidate);
  const effectiveMaxTokens = openAiOutputTokens(model, { provider: connection.provider, base_url: connection.baseUrl })
    ? resolveMaxOutputTokens(maxTokens, maxOutputTokens(model))
    : (maxTokens === -1 ? undefined : maxTokens) ?? maxOutputTokens(model);
  const llm = createLlmClient(model, {
    ...(connection.apiKey ? { api_key: connection.apiKey } : {}),
    ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
    ...(connection.provider ? { provider: connection.provider } : {}),
    ...(connection.responsesApi ? { responses_api: true } : {}),
  }, { ...profileSessionOptions({ ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}), ...(connection.isolatedAuth ? { isolated_auth: true } : {}) }), connectTimeoutMs: providerNetwork.connectTimeoutMs });
  // A refused or hung endpoint gives up after a bounded number of retries:
  // fewer for a local server, which either answers or is down.
  const oneShotBaseUrl = connection.baseUrl
    ?? providerConfigFor(resolveProviderName(model, {
      ...(connection.provider ? { provider: connection.provider } : {}),
    })).baseUrl;
  const maxNetworkRetries = providerNetwork.maxNetworkRetries ?? defaultMaxNetworkRetries(oneShotBaseUrl);
  const recoverEngine = systemEngineRecoveryFor(config.runtime, process.env)({ baseUrl: oneShotBaseUrl, model });
  const subagentHost = createNativeSubagentHost({
    ...(connection.reasoningEffort ? { reasoningEffort: connection.reasoningEffort } : {}),
    skillRegistry,
    // Children get the lean prompt by the same rule as the main turn.
    promptProfileFor: (model: string) => parsePromptProfileConfig(config.runtime, process.env, undefined, childPromptRoute(profileStore, model)),
    worktreeForWorkspace: nativeSubagentWorktrees,
    resolveProviderProfile: agentProviderResolver(profileStore),
    resolveProviderRoute: agentProviderRouteResolver(profileStore),
    inheritedProviderRoute: providerRouteIdentity(connection.model, connection),
    validateProviderSelection: profileSelectionValidator(profileStore),
    validateInheritedSelection: inheritedSelectionValidator(connection),
    agentDefinitions: definitions,
    contextLimit: candidate => resolvedProfileContextLimit(profileStore.active(), candidate),
    cwd: workspaceRoot,
    eventBus: new DaemonSubagentEventBus(),
    ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}),
    llm,
    ...(maxTokens === undefined ? {} : { maxTokens }),
    maxOutputTokens,
    model,
    permissionMode: connection.permissionMode,
    ...(connection.temperature === undefined
      ? {}
      : { temperature: connection.temperature }),
    ...(connection.topK === undefined ? {} : { topK: connection.topK }),
    toolExecutor: tools,
    tools: tools.definitions(),
    ...(connection.topP === undefined ? {} : { topP: connection.topP }),
  });
  registerClaudeAgentTools(tools, {
    availableAgents: bootstrapSubagentsForAgent(definitions, agent?.name ?? 'default'),
    intelligence: new AgentSettingsStore(join(xerxesHome(), "daemon", "agent-settings.sqlite")).read().settings ?? parseAgentIntelligenceConfig(config.runtime.agent_intelligence),
    backgroundAgents: subagentHost.turnCoordinator,
    manager: subagentHost.managerPort,
    workflowPreflight: workflowPreflightPorts(profileStore, workspaceRoot),
  });
  const sessionId = saveRun ? newOneShotSessionId() : `oneshot-${crypto.randomUUID()}`;
  oneShotSwarmHost = new DaemonSwarmHost({
    profileStore,
    fallbackLlm: llm,
    defaultModel: () => model,
    permissionMode: () => connection.permissionMode,
    lspManager,
    mcpManager,
    modelInventoryHost: profileInventoryHost(profileStore, new AgentSettingsStore(join(xerxesHome(), 'daemon', 'agent-settings.sqlite'))),
    skillRegistryForWorkspace: () => skillRegistry,
  });
  const oneShotSwarmManager = await oneShotSwarmHost.ensureSession({
    id: sessionId,
    cwd: workspaceRoot,
    model,
  });
  const immortalsActivation = options.activateImmortals === true
    ? await oneShotSwarmHost.activateCoordinator({
        id: sessionId,
        cwd: workspaceRoot,
        model,
        enabled: true,
      })
    : undefined;
  const oneShotSwarmRegistration = registerSwarmTools(tools, {
    swarm: oneShotSwarmManager,
  });
  const agentTools = agentToolDefinitions(tools.definitions(), agent);
  // The daemon's prompt-profile rule: lean for Bonsai models and small
  // windows unless prompt_profile says otherwise.
  const activeProfile = config.runtime.provider || config.runtime.base_url || config.runtime.api_key ? undefined : profileStore.active();
  const lean = parsePromptProfileConfig(config.runtime, process.env, activeProfile?.prompt_profile, childPromptRoute(profileStore, model)) === "lean";
  const baseSelectedTools = lean ? selectLeanTools(agentTools) : agentTools;
  const selectedTools = [
    ...baseSelectedTools,
    ...oneShotSwarmRegistration.visibleDefinitions().filter(
      def => !baseSelectedTools.some(existing => existing.function.name === def.function.name),
    ),
  ];
  // The safety floor in auto mode: inputs locked, new files in the working
  // folder, commands in the OS sandbox. Without it every write and command is refused.
  const runSafety = await oneShotRunSafety(connection.permissionMode, "oneshot", workspaceRoot);
  const systemPrompt = lean
    ? joinSystemPrompts(
        buildLeanSystemPrompt({
          cwd: workspaceRoot,
          model,
          date: localDay(new Date()),
          toolNames: selectedTools.map(tool => tool.function.name),
          commandSandbox: runSafety?.commandSandbox() !== undefined,
          localOnly: localOnlyActive(),
          projectInstructions: await readLeanProjectInstructions(workspaceRoot),
        }),
        // An explicit --agent keeps its role; the default agent's long prompt is what lean replaces.
        agentReference === undefined ? undefined : agent?.systemPrompt,
        immortalsActivation?.prompt_overlay,
      )
    : joinSystemPrompts(
        (await bootstrap({
          cwd: workspaceRoot,
          ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}),
          model,
          subagents: bootstrapSubagentsForAgent(definitions, agent?.name ?? "default"),
          tools: selectedTools,
        })).systemPrompt,
        agent?.systemPrompt,
        await agentMemory.toPromptSection(),
        await selfMemory.systemPromptAddendum(),
        immortalsActivation?.prompt_overlay,
      );
  const feedback = process.env.XERXES_EDIT_DIAGNOSTICS?.trim() === "0" ? undefined : new EditFeedback(workspaceRoot, undefined, lspManager.configured ? lspManager.forWorkspace(workspaceRoot) : undefined);
  // A saved run is a normal daemon session (same store and format), so
  // `xerxes --resume <id> "prompt"` continues it after an interruption.
  const state = createAgentState();
  const recorder = saveRun
    ? new OneShotSessionRecorder({
        store: oneShotTranscriptStore(xerxesHome(), workspaceRoot),
        sessionId,
        cwd: workspaceRoot,
        agentId: agent?.name ?? "default",
        model,
        agentsRoot: join(xerxesHome(), "agents"),
        permissionMode: connection.permissionMode,
        ...(systemPrompt ? { systemPrompt } : {}),
      })
    : undefined;
  // Only on a terminal: scripts read stderr for errors, and --output-format
  // json already reports session_id.
  if (recorder && process.stderr.isTTY) process.stderr.write(`session: ${sessionId}\n`);
  // The same user hooks the daemon runs (before_tool_call, PreToolUse, …).
  const hookRunner = userHookRunnerForCwd({ home: xerxesHome() })(workspaceRoot);
  // Ctrl-C ends the turn through its signal, so the partial run is saved
  // before the process exits; a second Ctrl-C exits at once.
  const interrupt = new AbortController();
  const onSigint = () => {
    if (interrupt.signal.aborted) process.exit(130);
    interrupt.abort(new DOMException("Interrupted", "AbortError"));
  };
  process.on("SIGINT", onSigint);
  const subagentCohort = subagentHost.turnCoordinator.begin(sessionId);
  const outputFormat: OutputFormat = options.outputFormat ?? "text";
  let pendingAgentEventSnapshots: readonly SpawnedAgentSnapshot[] = [];
  let wroteText = false;
  let terminalProviderError: string | undefined;
  // json buffers the whole reply; stream-json mirrors every event as NDJSON.
  let bufferedText = "";
  let lastUsage: Record<string, unknown> | undefined;
  let stopReason: string | undefined;
  const writeStreamJson = (record: Record<string, unknown>) => {
    process.stdout.write(`${JSON.stringify(record)}\n`);
  };
  // Read before the run starts, so an invalid runtime.reply_budget fails here.
  const replyBudget = resolveReplyBudget(config.runtime, model);
  // The daemon's cascade: checks after each attempt, and while escalation
  // hands back feedback the model runs again in this same run.
  const cascadeHooks: CascadeHooks = {
    ...headlessCascadeHooks({
      runtime: config.runtime,
      sessionId,
      workspaceRoot,
      model,
      local: () => deriveDataTrust(activeProfile ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)) === "local",
      tools,
      advisorRegistered,
      agentId: agent?.name ?? "default",
    }),
    // Under accept-all the user chose to let the run change anything.
    ...(runSafety && connection.permissionMode !== "accept-all" ? { inputFindings: () => runSafety.inputFindings() } : {}),
  };
  const cascadeSteps: Record<string, unknown>[] = [];
  const reportCascadeStep = (step: CascadeStep) => {
    if (!step.findings.length && !step.escalation && !step.checkError && !step.escalationError) return;
    const record = cascadeStepRecord(step);
    cascadeSteps.push(record);
    if (outputFormat === "stream-json") writeStreamJson({ type: "cascade", ...record });
    // Text and json keep stdout for the answer; the user still sees why it retried.
    else for (const line of cascadeStepLines(step)) process.stderr.write(`${line}\n`);
  };
  try {
    for await (const event of runCascadingTurn(
      {
        model,
        state,
        userMessage: prompt,
        permissionMode: connection.permissionMode,
        sessionId,
        ...(agent?.name ? { agentId: agent.name } : {}),
        ...(systemPrompt ? { systemPrompt } : {}),
        ...(effectiveMaxTokens === undefined ? {} : { maxTokens: effectiveMaxTokens }),
        ...(connection.temperature !== undefined
          ? { temperature: connection.temperature }
          : {}),
        ...(connection.topK !== undefined ? { topK: connection.topK } : {}),
        tools: selectedTools,
        ...(connection.topP !== undefined ? { topP: connection.topP } : {}),
        replyBudget,
      },
      {
        awaitAgentEvents: async (signal) => {
          pendingAgentEventSnapshots = await subagentCohort.waitForResults(signal);
          return formatSubagentResults(pendingAgentEventSnapshots);
        },
        acknowledgeAgentEvents: () => {
          if (!pendingAgentEventSnapshots.length) return;
          subagentHost.turnCoordinator.consume(pendingAgentEventSnapshots);
          pendingAgentEventSnapshots = [];
        },
        llm,
        hookRunner,
        maxNetworkRetries,
        permissionBroker: oneShotPermissionBroker(),
        ...(runSafety ? { runSafety } : {}),
        ...(recoverEngine ? { recoverEngine } : {}),
        toolExecutor: feedback ? feedback.wrap(tools) : tools,
      },
      { hooks: cascadeHooks, projectRoot: workspaceRoot, onStep: reportCascadeStep },
      interrupt.signal,
    )) {
      // Save at every completed step so an interrupted run can be resumed.
      if (recorder && (event.type === "tool_end" || event.type === "turn_done")) recorder.schedule(state);
      if (event.type === "text") {
        wroteText = true;
        if (outputFormat === "stream-json") {
          writeStreamJson({ text: event.text, type: "text" });
        } else if (outputFormat === "json") {
          bufferedText += event.text;
        } else {
          process.stdout.write(event.text);
        }
      } else if (outputFormat === "stream-json" && (event.type === "tool_start" || event.type === "tool_end")) {
        writeStreamJson({ ...(event as unknown as Record<string, unknown>), type: event.type });
      } else if (event.type === "usage_update") {
        lastUsage = { ...(event as unknown as Record<string, unknown>) };
        delete lastUsage.type;
      } else if (event.type === "turn_done") {
        stopReason = (event as unknown as Record<string, unknown>).stopReason as string | undefined;
      } else if (event.type === "provider_retry" && event.final) {
        terminalProviderError = event.error;
        console.error(`Provider error: ${event.error}`);
      }
    }
  } finally {
    process.off("SIGINT", onSigint);
    subagentCohort.close();
    await runSafety?.dispose();
    try {
      // Also on an interruption or failure: the partial run stays resumable.
      if (recorder) {
        try { await recorder.flush(state); }
        catch (error) { console.error(`Could not save session ${sessionId}: ${error instanceof Error ? error.message : String(error)}`); }
      }
    } finally {
      oneShotSwarmRegistration.dispose();
      await oneShotSwarmHost.close();
      await subagentHost.manager.shutdown();
    }
  }
  if (interrupt.signal.aborted) {
    if (recorder) process.stderr.write(`interrupted; resume with: xerxes --resume ${sessionId} "<prompt>"\n`);
    process.exitCode = 130;
  }
  const diagnosticReport = await feedback?.report();
  if (diagnosticReport) {
    const text = "\n\n" + diagnosticReport;
    if (outputFormat === "json") bufferedText += text;
    else if (outputFormat === "stream-json") writeStreamJson({ type: "text", text });
    else { process.stdout.write(text); wroteText = true; }
  }
  if (outputFormat === "json") {
    writeStreamJson({
      is_error: terminalProviderError !== undefined,
      model,
      response: bufferedText,
      session_id: sessionId,
      type: "result",
      ...(stopReason === undefined ? {} : { stop_reason: stopReason }),
      ...(lastUsage === undefined ? {} : { usage: lastUsage }),
      ...(cascadeSteps.length ? { cascade: cascadeSteps } : {}),
    });
  } else if (outputFormat === "stream-json") {
    writeStreamJson({
      is_error: terminalProviderError !== undefined,
      session_id: sessionId,
      type: "result",
      ...(stopReason === undefined ? {} : { stop_reason: stopReason }),
      ...(lastUsage === undefined ? {} : { usage: lastUsage }),
    });
  } else if (wroteText) {
    process.stdout.write("\n");
  }
  // A terminal provider failure still yields a text event, so scripts and CI
  // must learn about it through the exit code rather than stdout alone.
  if (terminalProviderError !== undefined) process.exitCode = 1;
  } finally {
    try { await oneShotSwarmHost?.close(); }
    finally {
      try { await computerUseHost.dispose(); }
      finally { try { await lspManager.close(); } finally { await mcpManager.disconnectAll(); } }
    }
  }
}

/**
 * Submit a non-interactive turn against an explicitly persisted daemon session.
 *
 * This intentionally creates no interaction board: approvals are set to accept-all,
 * and question tools are not advertised, so a piped CLI invocation can never wait
 * for a TUI/daemon client to answer it.
 */
async function runResumedOneShot(
  sessionId: string,
  prompt: string,
): Promise<void> {
  const projectDirectory = resolve(process.cwd());
  const config = loadSystemDaemonConfig({ projectDirectory });
  applyLocalOnly(config);
  const mcpManager = new MCPManager();
  try {
  await startConfiguredMcpServers(mcpManager, mcpHostOptions(projectDirectory));
  const runtime = daemonRuntime(
    config,
    projectDirectory,
    new ProfileStore(),
    undefined,
    undefined,
    {
      mcpManager,
      declarativeForge: new DeclarativeToolForge(),
      agentPresetRoster: new AgentPresetRoster({ projectDirectory }),
    },
  );
  let wroteText = false;
  let turnFailed = false;
  try {
    // The same rule as a new one-shot run: the configured mode (auto unless
    // set), and nothing waits for an approval nobody can give.
    runtime.reload({ permission_mode: runtimePermissionMode(config.runtime.permission_mode) ?? DEFAULT_PERMISSION_MODE });
    const session = await runtime.openSession(sessionId, undefined, {
      cwd: projectDirectory,
      resume: true,
    });
    await runtime.submitTurn(session.sessionKey, prompt, (event) => {
      if (event.type === "text_part") {
        // Provider deltas are byte-for-byte text fragments. Trimming each one
        // removes meaningful leading spaces and joins adjacent streamed words.
        const text =
          typeof event.payload.text === "string" ? event.payload.text : "";
        if (text) {
          wroteText = true;
          process.stdout.write(text);
        }
        return;
      }
      if (event.type === "approval_request") {
        const description = stringSetting(event.payload.description) || stringSetting(event.payload.tool_name) || "a tool call";
        process.stderr.write(`Refused without asking: ${description.split("\n")[0]}\nOne-shot runs don't ask for approval. Run the task in the TUI, or set runtime.permission_mode to accept-all.\n`);
        return;
      }
      if (event.type === "notification" && event.payload.level === "error") {
        turnFailed = true;
        const message = stringSetting(event.payload.message);
        if (message) {
          console.error(`Provider error: ${message}`);
        }
      }
    });
  } finally {
    await runtime.shutdown();
  }
  if (wroteText) process.stdout.write("\n");
  // Turn failures surface as error-level notification events only; without a
  // failing exit code a broken resumed run looks successful to scripts.
  if (turnFailed) process.exitCode = 1;
  } finally {
    await mcpManager.disconnectAll();
  }
}

function agentToolDefinitions(
  definitions: readonly import("./types/toolCalls.js").ToolDefinition[],
  agent: import("./agents/definitions.js").AgentDefinition | undefined,
): readonly import("./types/toolCalls.js").ToolDefinition[] {
  if (!agent) return definitions;
  const listed = new Set(agent.tools);
  const allowed =
    agent.allowedTools === null ? undefined : new Set(agent.allowedTools);
  const excluded = new Set(agent.excludeTools);
  return definitions.filter((definition) => {
    const name = definition.function.name;
    return (
      !excluded.has(name) &&
      (!allowed || toolListAdmits(allowed, name)) &&
      (listed.size === 0 || toolListAdmits(listed, name))
    );
  });
}

function joinSystemPrompts(
  ...sections: Array<string | undefined>
): string | undefined {
  const prompt = sections
    .filter((section): section is string => Boolean(section?.trim()))
    .join("\n\n");
  return prompt || undefined;
}

function memoryToolContextResolver(defaultProjectRoot: string): MemoryToolContextResolver {
  return createMemoryToolContextResolver({
    directory: recallMemoryDirectory(),
    defaultProjectRoot,
  });
}
