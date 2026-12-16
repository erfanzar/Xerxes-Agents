// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer } from 'electron'

// Display only. Never expose the workspace preload, raw IPC, or microphone.
contextBridge.exposeInMainWorld('observeOrb', (paint: (frame: unknown) => void) => {
  ipcRenderer.on('desktop:orb', (_event, frame: unknown) => paint(frame))
})
