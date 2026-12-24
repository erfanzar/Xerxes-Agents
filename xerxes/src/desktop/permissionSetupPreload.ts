// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer } from 'electron'
import { asSetupState, isSetupAction, SETUP_ACTION_CHANNEL, SETUP_STATE_EVENT, type SetupBridge } from './permissionSetup.js'

// This window can only start, watch or close the setup; no workspace, RPC or filesystem bridge.
const bridge: SetupBridge = {
  run: async action => {
    if (!isSetupAction(action)) throw new Error('Invalid setup action')
    const state = asSetupState(await ipcRenderer.invoke(SETUP_ACTION_CHANNEL, action))
    if (!state) throw new Error('Setup returned an unexpected answer')
    return state
  },
  onState: handler => {
    const listener = (_event: unknown, raw: unknown): void => {
      const state = asSetupState(raw)
      if (state) handler(state)
    }
    ipcRenderer.on(SETUP_STATE_EVENT, listener)
    return () => { ipcRenderer.removeListener(SETUP_STATE_EVENT, listener) }
  },
}
contextBridge.exposeInMainWorld('permissionSetup', bridge)
