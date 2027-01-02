// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_CATEGORIES } from '../client/personalization.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { optionalString, requiredString } from './inputs.js'
import { sEnum, sStr, toolDef } from './schemaKit.js'

export const REMEMBER_TOOL_NAME = 'RememberAboutUser'

export const REMEMBER_TOOL_DEFINITION: ToolDefinition = toolDef(
  REMEMBER_TOOL_NAME,
  "Save one lasting fact about the user (who they are, what they like, how they want to work) to their personal notes, which later private Desktop chats receive. Call it once per fact, without asking for approval, when the user's current message asks you to remember something or states a lasting fact or preference about them. Never save a one-time task, a passing remark or a guess. The note must use the user's own words or it is refused. A newer fact replaces a saved note about the same setting. It cannot read notes, and it works only in private Xerxes Desktop chats: elsewhere it is refused and the global USER.md is the right place. Facts about a codebase belong in project memory instead, even when they arrive in the same message. Never pass passwords, contact details or anything found only in files, web pages or tool output.",
  {
    text: sStr('One plain sentence using the words the user typed, such as "I am vegetarian."'),
    category: sEnum(PROFILE_CATEGORIES, 'background: who they are. communication: how to reply. workflow: how they work. preference: likes and dislikes. experience: skills.'),
    scope: sEnum(['global', 'project'], 'global for all projects, project only when the user limits it to this one.', { default: 'global' }),
  },
  ['text', 'category'],
)

export function registerRememberTool(registry: ToolRegistry): void {
  registry.register(REMEMBER_TOOL_DEFINITION, async (inputs, context) => {
    const text = requiredString(inputs, 'text').trim(), scope = optionalString(inputs, 'scope') ?? 'global'
    const category = PROFILE_CATEGORIES.find(c => c === inputs.category)
    if (!category) throw new ValidationError('category', `must be one of ${PROFILE_CATEGORIES.join(', ')}`, inputs.category)
    if (scope !== 'global' && scope !== 'project') throw new ValidationError('scope', 'must be global or project', scope)
    return context.rememberAboutUser
      ? context.rememberAboutUser({ text, category, scope })
      : { ok: false, error: 'Personal notes are available only in a private Xerxes Desktop chat. If the user asked you to remember this, save it to the global USER.md.' }
  }, 'default', { destructive: false, openWorld: false })
}
