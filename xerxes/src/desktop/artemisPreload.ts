// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer } from 'electron'
import { PANEL_CHANNEL, parsePanelRequest, type PanelBridge } from './artemis.js'

// This window has no workspace, RPC, filesystem, microphone, or approval bridge.
const request: PanelBridge = async input => {
  const parsed = parsePanelRequest(input)
  if (!parsed) throw new Error('Invalid Artemis request')
  return ipcRenderer.invoke(PANEL_CHANNEL, parsed)
}
contextBridge.exposeInMainWorld('askArtemis', request)
