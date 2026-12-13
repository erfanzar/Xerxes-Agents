// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SetupStatusResponse } from '../gatewayTypes.js'
import type { LaunchResult } from '../lib/externalCli.js'
import type { RunExternalProcess } from '../lib/terminalTypes.js'

import type { SlashHandlerContext } from './interfaces.js'
import { patchUiState } from './uiStore.js'

export interface RunExternalSetupOptions {
  args: string[]
  ctx: Pick<SlashHandlerContext, 'gateway' | 'session' | 'transcript'>
  done: string
  launcher: (args: string[]) => Promise<LaunchResult>
  suspend: (run: RunExternalProcess) => Promise<void>
}

export async function runExternalSetup({ args, ctx: { gateway, session, transcript }, done, launcher, suspend }: RunExternalSetupOptions) {
  transcript.sys(`launching \`xerxes ${args.join(' ')}\`…`)
  patchUiState({ status: 'setup running…' })
  let result: LaunchResult = { code: null }
  await suspend(async () => { result = await launcher(args) })

  const fail = (msg: string) => { transcript.sys(msg); patchUiState({ status: 'setup required' }) }
  if (result.error) return fail(`error launching xerxes: ${result.error}`)
  if (result.code !== 0) return fail(`xerxes ${args[0]} exited with code ${result.code}`)
  const setup = await gateway.rpc<SetupStatusResponse>('setup.status', {})
  if (setup?.provider_configured === false) return fail('still no provider configured')
  transcript.sys(done)
  session.newSession()
}
