// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Pure (no Node/Bun globals): shared by Hub and Desktop renderer.
export const USER_SCOPES = ['users:read', 'users:read.email', 'im:write', 'im:read', 'im:history', 'chat:write'] as const
export const isSlackConfigToken = (value: unknown): value is string => typeof value === 'string' && /^xoxe\.xoxp-[A-Za-z0-9._-]{1,1019}$/u.test(value)
export const slackAppManifest = (redirectUrl: string): string => JSON.stringify({
  display_information: { name: 'XERXES', description: 'Lets XERXES read and reply to direct messages you approve, as you.' },
  oauth_config: { redirect_urls: [redirectUrl], scopes: { user: [...USER_SCOPES] } },
  settings: { org_deploy_enabled: false, socket_mode_enabled: false, token_rotation_enabled: false },
})
