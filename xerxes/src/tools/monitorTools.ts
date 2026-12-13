// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolExecutionContext, ToolRegistry } from '../executors/toolRegistry.js'
import type { TerminalMonitors } from '../runtime/terminalMonitors.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, optionalString, requiredString } from './inputs.js'
import { sBool, sEnum, sInt, sStr, toolDef } from './schemaKit.js'

const WATCH_PROPS = {
  duration_seconds: sInt(undefined, { minimum: 1, maximum: 86400, default: 3600 }), max_events: sInt(undefined, { minimum: 1, maximum: 1000, default: 50 }),
  react: sBool(undefined, { default: false }), max_reactions: sInt(undefined, { minimum: 1, maximum: 10, default: 3 }),
  reaction_timeout_seconds: sInt('Optional wall-clock limit for one reaction. Omit it to let a reaction run until the watch expires.', { minimum: 1, maximum: 86400 }),
  max_total_tokens: sInt(undefined, { minimum: 1, maximum: Number.MAX_SAFE_INTEGER }),
}
const MATCH_PROP = sStr(undefined, { minLength: 1, maxLength: 1024 })
const watchOpts = (args: JsonObject) => ({
  durationMs: optionalInteger(args, 'duration_seconds', 3600) * 1000, maxEvents: optionalInteger(args, 'max_events', 50),
  ...(args.react === true ? { reaction: {
    ...(args.max_total_tokens === undefined ? {} : { maxTotalTokens: optionalInteger(args, 'max_total_tokens', 1) }),
    maxReactions: optionalInteger(args, 'max_reactions', 3),
    ...(args.reaction_timeout_seconds === undefined ? {} : { maxDurationMs: optionalInteger(args, 'reaction_timeout_seconds', 1) * 1000 }),
  } } : {}),
})

export function registerMonitorTools(registry: ToolRegistry, monitors: TerminalMonitors): void {
  const definitions: ToolDefinition[] = [
    toolDef('monitor_terminal', 'Watch a terminal owned by this session. Use trigger=completion to receive its exit result and final output once (including if it just finished); match is then unnecessary. Otherwise watch future output for a case-insensitive literal match. Matching lines are deduplicated, recorded in Runs, and announced to attached users without polling the model. Set react=true only when the user requested automatic investigation or action on matches. This starts bounded background model turns; notification-only is the default. The watch expires or stops after max_events; stopping it does not kill the command. A watch on a success marker stays silent if the process crashes, and silence is not success: to learn how a run ended, add a trigger=completion watch.', {
      terminal_id: sStr(), trigger: sEnum(['output', 'completion'], undefined, { default: 'output' }), match: MATCH_PROP, ...WATCH_PROPS,
      max_total_tokens: sInt('Lifetime measured-token admission threshold across reactions, including child and auxiliary calls. Requires react=true. In-flight calls may overshoot; unknown usage blocks further reactions.', { minimum: 1, maximum: Number.MAX_SAFE_INTEGER }),
    }, ['terminal_id']),
    toolDef('monitor_file', 'Watch metadata changes to one existing regular file inside this session workspace. Records bounded changed/deleted/recreated events without reading contents or polling the model. Atomic file replacement is observed; rapid changes may coalesce. Files outside the workspace and symlink escapes are rejected. After daemon restart, the interrupted watch reports an observation gap; create a new watch to continue. Set react=true only for user-requested automatic investigation, subject to bounded reaction budgets.', { file_path: sStr(undefined, { minLength: 1, maxLength: 8192 }), ...WATCH_PROPS }, ['file_path']),
    toolDef('monitor_websocket', 'Watch a server-pushed WebSocket text feed for a case-insensitive literal match. Matching messages are deduplicated and recorded in Runs without polling the model. Supports wss:// or loopback ws://; URL credentials, queries and fragments are rejected. No authentication headers or application subscription messages are sent. Frames are bounded; binary messages fail visibly. Reconnects are bounded and record observation gaps, because missed messages cannot be recovered generically. Set react=true only for user-requested automatic investigation, subject to reaction limits.', { websocket_url: sStr(undefined, { minLength: 1, maxLength: 4096 }), match: MATCH_PROP, ...WATCH_PROPS }, ['websocket_url', 'match']),
    toolDef('list_monitor_sources', 'List named webhook sources configured by this host. Returns names only, never authentication secrets. Use a configured name with monitor_webhook.', {}),
    toolDef('monitor_webhook', 'Watch a named, host-configured authenticated webhook source for a case-insensitive literal match. Call list_monitor_sources first to discover names. Only signed deliveries are accepted; matching events are recorded without polling the model. Deliveries while detached or offline are not recovered. Secrets are configured through host environment variables, never tool arguments. Set react=true only for user-requested automatic investigation; notification-only is the default.', { webhook_name: sStr(undefined, { pattern: '^[a-zA-Z0-9_-]{1,64}$' }), match: MATCH_PROP, ...WATCH_PROPS }, ['webhook_name', 'match']),
    toolDef('list_monitors', 'Inspect this session’s terminal, file, WebSocket and webhook watches and retained events. Do not poll this in a loop: monitors react to source events automatically.', {}),
    toolDef('stop_monitor', 'Stop one watch owned by this session without stopping its source process.', { monitor_id: sStr() }, ['monitor_id']),
  ]
  for (const def of definitions) {
    const name = def.function.name
    registry.register(def, async (args, context: ToolExecutionContext) => {
      const session = context.sessionId?.trim()
      if (!session) throw new Error('Monitor tools require an authenticated session context')
      if (args.max_total_tokens !== undefined && args.react !== true) throw new Error('Token threshold requires automatic reactions')
      if (args.react === true && context.metadata.goal_turn_human !== true) throw new Error('Automatic reactions require a direct user turn')
      const trigger = optionalString(args, 'trigger') ?? 'output'
      if (trigger !== 'output' && trigger !== 'completion') throw new Error('Invalid monitor trigger')
      switch (name) {
        case 'list_monitor_sources': return JSON.stringify({ webhooks: monitors.webhookSources(session) })
        case 'monitor_webhook': return JSON.stringify(await monitors.startWebhook(session, { name: requiredString(args, 'webhook_name'), match: requiredString(args, 'match'), ...watchOpts(args) }))
        case 'list_monitors': return JSON.stringify(monitors.list(session))
        case 'stop_monitor': return JSON.stringify(monitors.stop(session, requiredString(args, 'monitor_id')))
        case 'monitor_websocket': return JSON.stringify(await monitors.startWebSocket(session, { url: requiredString(args, 'websocket_url'), match: requiredString(args, 'match'), ...watchOpts(args) }))
        case 'monitor_file': return JSON.stringify(await monitors.startFile(session, { path: requiredString(args, 'file_path'), ...watchOpts(args) }))
        default: return JSON.stringify(monitors.start(session, { terminalId: requiredString(args, 'terminal_id'), trigger, match: optionalString(args, 'match') ?? '', ...watchOpts(args) }))
      }
    }, 'default', { concurrencySafe: true, destructive: false, openWorld: name === 'monitor_websocket' || name === 'monitor_webhook', readOnly: name === 'list_monitors' || name === 'list_monitor_sources', maxResultBytes: 64_000 })
  }
}
