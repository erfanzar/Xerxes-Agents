// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { AgentPresetRoster } from '../src/agents/presets.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { AGENT_PRESET_INSPECT_TOOL_NAME, AGENT_PRESET_TOOL_NAME, CREATOR_RUNTIME_TOOL_NAME, registerAgentPresetTools } from '../src/tools/agentPresets.js'
import { withTempDir } from './support/tempWorkspace.js'

test('creator preset tools are creator-local and author validated user presets', async () => {
  await withTempDir(async home => {
    const roster = new AgentPresetRoster({ home, projectDirectory: home }), tools = new ToolRegistry()
    let changes = 0
    registerAgentPresetTools(tools, roster, { onChanged: () => { changes++ } })
    expect(tools.get(AGENT_PRESET_INSPECT_TOOL_NAME, 'default')).toBeDefined()
    expect(tools.get(AGENT_PRESET_TOOL_NAME, 'creator')).toBeDefined()
    expect(tools.get(CREATOR_RUNTIME_TOOL_NAME, 'creator')).toBeDefined()
    const creatorCtx = { agentId: 'creator', metadata: { project_root: home } }, signal = new AbortController().signal
    const inspect = tools.get(AGENT_PRESET_INSPECT_TOOL_NAME, 'creator')!
    const listed = await inspect({ action: 'list' }, creatorCtx, signal) as { presets: Array<{ id: string }> }
    expect(listed.presets.some(r => r.id === 'creator')).toBe(true)
    await expect(Promise.resolve().then(() => inspect({ action: 'list' }, { agentId: 'default', metadata: { project_root: home } }, signal))).rejects.toThrow('does not declare')
    const author = tools.get(AGENT_PRESET_TOOL_NAME, 'creator')!
    const copied = await author({ action: 'copy', from: 'creator', id: 'custom-agent', name: 'Custom Agent' }, creatorCtx, signal) as { preset: { id: string; manageable: boolean } }
    expect(copied.preset).toMatchObject({ id: 'custom-agent', manageable: true })
    expect(changes).toBe(1)
    expect(roster.validate('custom-agent').broken).toBeUndefined()
    expect(roster.definition('custom-agent')?.tools).toContain(AGENT_PRESET_TOOL_NAME)
  }, 'xerxes-preset-tools-')
})
