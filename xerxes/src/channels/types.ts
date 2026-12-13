// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const MessageDirection = { INBOUND: 'inbound', OUTBOUND: 'outbound' } as const
export type MessageDirection = (typeof MessageDirection)[keyof typeof MessageDirection]
export type ChannelAttachment = Readonly<Record<string, unknown>>
export type ChannelMetadata = Readonly<Record<string, unknown>>

export interface ChannelMessage {
  readonly attachments: readonly ChannelAttachment[]
  readonly channel: string
  readonly channelUserId?: string
  readonly direction: MessageDirection
  readonly messageId: string
  readonly metadata: ChannelMetadata
  readonly platformMessageId?: string
  readonly replyTo?: string
  readonly roomId?: string
  readonly text: string
  readonly timestamp: Date
  readonly userId?: string
}

export interface ChannelMessageInput {
  readonly attachments?: readonly ChannelAttachment[]
  readonly channel: string
  readonly channelUserId?: string
  readonly direction?: MessageDirection
  readonly messageId?: string
  readonly metadata?: ChannelMetadata
  readonly platformMessageId?: string
  readonly replyTo?: string
  readonly roomId?: string
  readonly text: string
  readonly timestamp?: Date
  readonly userId?: string
}

export function createChannelMessage(input: ChannelMessageInput): ChannelMessage {
  return {
    text: input.text,
    channel: input.channel,
    ...(input.userId === undefined ? {} : { userId: input.userId }),
    ...(input.channelUserId === undefined ? {} : { channelUserId: input.channelUserId }),
    ...(input.roomId === undefined ? {} : { roomId: input.roomId }),
    ...(input.replyTo === undefined ? {} : { replyTo: input.replyTo }),
    messageId: input.messageId ?? crypto.randomUUID(),
    ...(input.platformMessageId === undefined ? {} : { platformMessageId: input.platformMessageId }),
    attachments: input.attachments?.map(a => ({ ...a })) ?? [],
    timestamp: input.timestamp ? new Date(input.timestamp) : new Date(),
    direction: input.direction ?? MessageDirection.INBOUND,
    metadata: { ...input.metadata },
  }
}
