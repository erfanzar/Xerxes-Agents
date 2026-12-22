// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer } from 'electron'
import type { LookBridge } from './screenLookShared.js'

// Only the isolated picker gets these four operations; no generic IPC or workspace access.
const picker: LookBridge = {
  model: () => ipcRenderer.invoke('look:model'),
  preview: (token, region) => ipcRenderer.invoke('look:preview', token, region),
  confirm: ticket => ipcRenderer.send('look:confirm', ticket),
  cancel: () => ipcRenderer.send('look:cancel'),
}
contextBridge.exposeInMainWorld('screenLook', picker)
