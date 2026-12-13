// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { postJson, providerUrl, putJson, type ChannelFetch } from './http.js'

const DISCORD_API_BASE = 'https://discord.com/api/v10/'
export const DISCORD_EPHEMERAL_MESSAGE_FLAG = 1 << 6

export interface DiscordApplicationCommandOption {
  readonly description: string; readonly name: string; readonly required?: boolean; readonly type: number
}
export interface DiscordApplicationCommand {
  readonly description: string; readonly name: string; readonly options?: readonly DiscordApplicationCommandOption[]; readonly type?: 1
}
export interface DiscordApplicationCommandRequest {
  readonly applicationId: string; readonly botToken: string; readonly commands: readonly DiscordApplicationCommand[]
}
export interface DiscordGuildApplicationCommandRequest extends DiscordApplicationCommandRequest { readonly guildId: string }
export interface DiscordInteractionAcknowledgement {
  readonly content: string; readonly ephemeral?: boolean; readonly interactionId: string; readonly interactionToken: string
}
export interface DiscordApplicationRestPort {
  acknowledgeInteraction(request: DiscordInteractionAcknowledgement): Promise<void>
  replaceGlobalCommands(request: DiscordApplicationCommandRequest): Promise<void>
  replaceGuildCommands(request: DiscordGuildApplicationCommandRequest): Promise<void>
}

/** Native Discord application-command REST client. */
export class FetchDiscordApplicationRestPort implements DiscordApplicationRestPort {
  private readonly apiBaseUrl: string
  private readonly fetchImplementation: ChannelFetch

  constructor(options: { readonly apiBaseUrl?: string; readonly fetchImplementation?: ChannelFetch } = {}) {
    this.apiBaseUrl = options.apiBaseUrl ?? DISCORD_API_BASE
    this.fetchImplementation = options.fetchImplementation ?? fetch
  }

  async replaceGlobalCommands(req: DiscordApplicationCommandRequest): Promise<void> {
    await putJson(this.endpoint('applications', req.applicationId, 'commands'), {
      body: req.commands, fetchImplementation: this.fetchImplementation,
      headers: { Authorization: `Bot ${reqText(req.botToken, 'Discord bot token')}` },
    })
  }

  async replaceGuildCommands(req: DiscordGuildApplicationCommandRequest): Promise<void> {
    await putJson(this.endpoint('applications', req.applicationId, 'guilds', req.guildId, 'commands'), {
      body: req.commands, fetchImplementation: this.fetchImplementation,
      headers: { Authorization: `Bot ${reqText(req.botToken, 'Discord bot token')}` },
    })
  }

  async acknowledgeInteraction(req: DiscordInteractionAcknowledgement): Promise<void> {
    await postJson(this.endpoint('interactions', req.interactionId, req.interactionToken, 'callback'), {
      body: {
        type: 4,
        data: { content: reqText(req.content, 'Discord interaction response content'), ...(req.ephemeral ? { flags: DISCORD_EPHEMERAL_MESSAGE_FLAG } : {}) },
      },
      fetchImplementation: this.fetchImplementation,
    })
  }

  private endpoint(...segments: readonly string[]): string {
    return providerUrl(this.apiBaseUrl, segments.map(s => encodeURIComponent(reqText(s, 'Discord API path segment'))).join('/'))
  }
}

function reqText(value: string, label: string): string {
  const t = value.trim()
  if (!t) throw new TypeError(`${label} is required`)
  return t
}
