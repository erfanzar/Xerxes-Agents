// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export {
  COORDINATOR_NAME, isSwarmKillSignal, isSwarmParkSignal, MAIN_CHANNEL, SWARM_OPEN_BOARD_MARKDOWN,
  SwarmKillSignal, SwarmParkSignal, USER_BOARD_AUTHOR, WILDCARD_CHANNEL,
  type SwarmActivateResult, type SwarmAddInput, type SwarmAddResult,
  type SwarmApplyWinnerPatchOptions, type SwarmApplyWinnerPatchResult,
  type SwarmBoardMessage, type SwarmBoardMessageKind,
  type SwarmCandidateComparisonResult, type SwarmCandidateInput,
  type SwarmChannelActionInput, type SwarmChannelActionResult, type SwarmChannelOp,
  type SwarmChannelRecord, type SwarmChannelSummary, type SwarmCompareCandidatesOptions,
  type SwarmCoordinatorWakeEvent, type SwarmEventListener,
  type SwarmExportedMemberPatch, type SwarmExportMemberPatchOptions,
  type SwarmForkMessagesPort, type SwarmInspectMessage, type SwarmKillInput, type SwarmKillResult,
  type SwarmLifecycleEvent, type SwarmLifecycleEventKind,
  type SwarmMemberActivitySnapshot, type SwarmMemberInspectResult, type SwarmMemberPatchInspection,
  type SwarmMemberRecord, type SwarmMemberRole, type SwarmMemberSnapshot, type SwarmMemberState,
  type SwarmModelCatalogPort, type SwarmModelInfo,
  type SwarmOverviewSnapshot, type SwarmOverviewUpdateInput, type SwarmOverviewUpdateResult,
  type SwarmPostMessageInput, type SwarmPostMessageResult, type SwarmRankedCandidatePatch,
  type SwarmReadBoardInput, type SwarmReadBoardResult, type SwarmRosterStatusEntry,
  type SwarmStatusSnapshot, type SwarmSwitchModelInput, type SwarmSwitchModelResult,
  type SwarmTitleInput, type SwarmTitleResult, type SwarmUserPostInput,
  type SwarmWaitInput, type SwarmWaitResult, type SwarmWorkerErrorInfo,
  type SwarmWorkerToolActivity, type SwarmWorkerWakeReason,
  type SwarmWorkspaceAllocation, type SwarmWorkspaceCleanupRequest, type SwarmWorkspaceCreateRequest,
  type SwarmWorkspaceMode, type SwarmWorkspacePatchApplyRequest, type SwarmWorkspacePatchInspection,
  type SwarmWorkspacePatchInspectRequest, type SwarmWorkspacePort,
} from './types.js'

export {
  assertValidChannelName, CHANNEL_NAME_PATTERN, computeChannelSummaries, createMainChannel,
  defaultChannelsForRole, memberCanSeeChannel, memberExplicitlySubscribedToChannel,
  normalizeWorkerChannelList, roleHasWildcardChannels,
} from './channels.js'

export {
  assertValidWorkerName, canManageWorker, expandPlannedWorkers, isMonitorName, isNarratorName,
  isReservedMemberName, MEMBER_NAME_PATTERN, memberMatchesGroupPrefix, resolveTargetMembers,
  roleForMemberName, suggestReplacementName, toMemberSnapshot, type PlannedWorkerSlice,
} from './roster.js'

export {
  defaultSwarmStorageDirectory, formatNarratorFeedbackText, parseBoardPostText,
  resolvePersistedSwarmDirectory, SwarmBoardStore,
  type LoadedSwarmSnapshot, type ParsedBoardPost, type PersistedSwarmState,
} from './board.js'

export {
  applyWorkspacePatch, assertSafePatchPaths, checkWorkspacePatchApplicable,
  createDefaultSwarmWorkspacePort, hasConflictMarkersInText, inspectIsolatedWorkspacePatch,
  type DefaultSwarmWorkspaceOptions,
} from './workspaces.js'

export {
  CoordinatorWaitHub, doesMessageReviveStoppedWorker, doesMessageWakeCoordinator,
  doesMessageWakeWorker, formatBoardWakeNotice, formatWorkerErrorWakeNotice,
  isQuotaOrCapacityError, type CoordinatorWaitOutcome,
} from './wakeup.js'

export {
  buildSwarmCoordinatorActivationNotice, buildSwarmCoordinatorPromptOverlay,
  buildSwarmWorkerPromptOverlay, buildWorkerModelSwitchPrompt,
  buildWorkerStartupPrompt, buildWorkerWakePrompt,
} from './prompts.js'

export {
  createRunTurnWorkerRunner, sanitizeForkedMessages,
  type CreateRunTurnWorkerRunnerOptions, type SwarmWorkerRunnerPort,
  type SwarmWorkerTurnInput, type SwarmWorkerTurnResult,
} from './runner.js'

export { SwarmManager, type SwarmManagerOptions } from './manager.js'
