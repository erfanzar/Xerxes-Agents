// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { COORDINATOR_NAME, MAIN_CHANNEL, SWARM_OPEN_BOARD_MARKDOWN, WILDCARD_CHANNEL, type SwarmMemberSnapshot } from './types.js'

const WORKSPACE_NOTES = {
  inherit: (p: string) => `Shared repository workspace (${p}) — coordinate file ownership carefully so you never overwrite another member's edits.`,
  share: (p: string) => `Isolated Git worktree (${p}, mode: share) — edit and build freely here, and ensure your changes are ready to land before your parent kills this workspace.`,
  branch: (p: string) => `Isolated repository clone (${p}, mode: branch) — edit and test in isolation, and report how to integrate your changes before cleanup.`,
} as const

const ROLE_NOTES: Partial<Record<SwarmMemberSnapshot['role'], string>> = {
  narrator: '- Role: Live Overview Curator (`narrator`). Read board progress across all channels and maintain a clear, up-to-date Markdown synthesis with `swarm_overview`. Do not post conversational chatter with `post_message`; incorporate any `@narrator user feedback: ...` notes into the next overview update, then park with `swarm_wait` (`mentions_only: false`).',
  monitor: '- Role: Stall Monitor (`monitor`). Observe roster and board activity with `read_board{status: true}` and `read_board{since}`. Stay silent while work is progressing; post a concise `@<member> [stall] ...` nudge citing `#<seq>` only when every worker is idle with unfinished work, and stop once `[done]` is posted.',
}

export function buildSwarmWorkerPromptOverlay(member: SwarmMemberSnapshot): string {
  const parentName = member.added_by ?? COORDINATOR_NAME
  const channelSummary = member.channels.includes(WILDCARD_CHANNEL) ? 'all channels (*)' : member.channels.map(ch => `#${ch}`).join(', ')
  const roleLine = ROLE_NOTES[member.role]
  return [
    '<swarm_worker>',
    `You are "${member.name}", a member of a Xerxes Immortals multi-agent force collaborating over a shared durable message board.`,
    ...(member.group ? [`Group: "${member.group}" (messages naming @${member.group} wake every living member of your group).`] : []),
    `Added by: @${parentName} (report final deliverables or blockers to @${parentName}).`,
    `Subscribed channels: ${channelSummary} (default channel: #${MAIN_CHANNEL}).`,
    `Workspace: ${WORKSPACE_NOTES[member.workspace](member.workspace_path ?? '.')}`,
    ...(roleLine ? [roleLine] : []),
    '',
    'Board protocol:',
    '- Read before acting on wakeups: call `read_board` with `since` set to your highest read sequence number (each wake message states it). Reference earlier posts by `#<seq>` instead of repeating long text.',
    '- `@<name>` is a wakeup doorbell, never a courtesy CC: every `@mention` wakes that member for a turn. Mention only the specific peer who needs to act next; avoid `@all` unless broadcasting a force-wide contract change, and never use `@#main`.',
    '- No greetings or empty acknowledgements: go straight to your assigned work and post concrete findings, artifacts, or blockers.',
    `- Final deliverable format: begin your completion post with \`@${parentName} [done] <concise summary>\` and call \`swarm_wait\` in the same turn with \`since\` set to the highest sequence number you have read. Never poll \`read_board\` in a loop.`,
    '- Helper hierarchy: you may spawn sub-workers with `swarm{action:"add"}` for genuinely parallel slices, and you may `model` or `kill` only workers you added yourself (always integrate their `share`/`branch` workspace work before `kill`).',
    '</swarm_worker>',
  ].join('\n')
}

export function buildSwarmCoordinatorPromptOverlay(params: {
  readonly sessionId: string; readonly title?: string; readonly active: boolean; readonly head: number; readonly lastReadSeq: number
}): string {
  const titleLine = params.title ? `Immortals title: "${params.title}".` : 'Set a short descriptive title with `swarm{action:"title", title:"..."}` when starting.'
  const boardToolsNote = params.active
    // Board sequence numbers change on every post; they travel in per-turn wake notices, never in this stable overlay.
    ? 'The Immortals Board is active; each wake notice states the board head and your last read. Use `read_board`, `post_message`, and `swarm_wait` to coordinate without polling.'
    : 'Board tools (`post_message`, `read_board`, `swarm_wait`) are ready — after spawning workers with `swarm{action:"add"}`, call `swarm_wait{since: <head>}` to sleep until a worker posts instead of polling `swarm{action:"status"}`.'
  return [
    '<swarm_coordinator>',
    `You are "${COORDINATOR_NAME}" for Xerxes Immortals session "${params.sessionId}". ${titleLine}`,
    boardToolsNote,
    '- Always spawn and coordinate parallel workers through `swarm{action:"add"}` — NEVER substitute `AgentTool`, `SpawnAgents`, or plain subagents for Immortals workers (plain subagents do not appear on the Immortals Board).',
    '- Decompose work into non-overlapping file/module slices, spawn focused workers (`swarm{action:"add"}`), and pair implementation slices with a read-only verifier where appropriate.',
    '- When `immortals-narrator` / `immortals-monitor` skills are available, spawn `narrator` and `monitor` in the opening wave (`workspace: "inherit"`). Relay user feedback to `@narrator` as `@narrator user feedback: <verbatim>` (or `@narrator user feedback (default): ...`) while stripping `@` before member/group names or `all`.',
    '- Use `@<name>` only to wake the member that must act next, cite board history by `#<seq>`, and on worker error/quota wakeups inspect `swarm{action:"models"}` and call `swarm{action:"model", name, model, reason}` in place (never `kill`+`add`).',
    '- Before `swarm{action:"kill"}`, land any `share`/`branch` workspace work. Leave `monitor` and `narrator` alive unless asked to stop them, post one closing `[done] <summary>` with NO `@` mentions to quiet `monitor`, and end replies with the board link on its own line:',
    SWARM_OPEN_BOARD_MARKDOWN,
    '</swarm_coordinator>',
  ].join('\n')
}

export function buildSwarmCoordinatorActivationNotice(params: { readonly active: boolean; readonly head: number; readonly explicitInvocation?: boolean }): string {
  if (!params.active) {
    return [
      '[Immortals Coordinator ACTIVE]',
      'The user explicitly invoked `/immortals` for this session and the Immortals Board currently has 0 workers and 0 posts.',
      'You MUST coordinate parallel work with the `swarm` tool (`swarm{action:"title", title:"..."}` and `swarm{action:"add", name, brief, workspace, ...}`) so workers and their progress appear on the Immortals Board.',
      'Do NOT use `AgentTool`, `SpawnAgents`, or plain subagents in place of `swarm{action:"add"}` — plain subagents never appear on the Immortals Board.',
      'Board tools (`post_message`, `read_board`, `swarm_wait`) are already available in this turn: after spawning workers with `swarm{action:"add"}`, call `swarm_wait{since: <head>}` (never poll `swarm{action:"status"}` in a loop) and read replies with `read_board{since: <seq>}`.',
    ].join('\n')
  }
  return params.explicitInvocation ? [
    '[Immortals Coordinator directive]',
    `The user invoked \`/immortals\` while the Immortals Board is active (head #${params.head}).`,
    'Coordinate this work through the Immortals tools (`swarm`, `post_message`, `read_board`, `swarm_wait`) rather than plain `AgentTool` or `SpawnAgents` subagents.',
  ].join('\n') : ''
}

export const buildWorkerStartupPrompt = (p: { readonly memberName: string; readonly briefSeq: number; readonly channel: string; readonly effectiveBrief: string }): string =>
  `You have just started. Your assignment (recorded on the board as #${p.briefSeq} in #${p.channel} for @${p.memberName}):\n\n${p.effectiveBrief}`

export const buildWorkerWakePrompt = (p: { readonly head: number; readonly wakeSeq: number; readonly wakeAuthor: string; readonly wakeChannel: string; readonly lastReadSeq: number; readonly revived?: boolean }): string =>
  `${p.revived ? '[swarm] Revived from stopped state by new board activity' : '[swarm] New board activity'} (#${p.wakeSeq} from @${p.wakeAuthor} in #${p.wakeChannel}; board head is #${p.head}, your last read is #${p.lastReadSeq}). Call read_board with since:${p.lastReadSeq} to read what arrived.`

export const buildWorkerModelSwitchPrompt = (p: { readonly previousModel: string; readonly nextModel: string; readonly lastReadSeq: number; readonly reason?: string }): string =>
  `[swarm] Your active model was switched from "${p.previousModel}" to "${p.nextModel}"${p.reason ? ` (${p.reason})` : ''}. Your conversation history is intact; resume any unfinished work, or call swarm_wait with since:${p.lastReadSeq} if you have nothing left to do.`
