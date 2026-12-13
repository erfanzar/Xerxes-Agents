// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { CreditsViewResponse } from '../../../gatewayTypes.js'
import { openExternalUrl } from '../../../lib/openExternalUrl.js'
import type { SlashCommand } from '../types.js'
import { confirmAction, rpcCall } from './helpers.js'

export const creditsCommands: SlashCommand[] = [
  {
    name: 'credits', help: 'Show credit balance and top up',
    run: (_arg, ctx) => rpcCall<CreditsViewResponse>(ctx, 'credits.view', { session_id: ctx.sid }, view => {
      if (!view.logged_in) return ctx.transcript.sys('Not logged in — run /portal to log in.')
      const lines = ['Credits', ...view.balance_lines]
      if (view.identity_line) lines.push('', view.identity_line)
      if (view.topup_url) lines.push('', `Top up: ${view.topup_url}`)
      ctx.transcript.sys(lines.join('\n'))
      const url = view.topup_url
      if (url) confirmAction({
        confirmLabel: 'Open top-up in browser', detail: url, title: 'Add credits?',
        onConfirm: () => ctx.transcript.sys(openExternalUrl(url) ? 'Complete your top-up in the browser — credits will appear in /credits shortly.' : `Open this URL to top up: ${url}`)
      })
    })
  }
]
