// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer, webFrame } from 'electron'

import { createBridge } from './bridgeApi.js'
import { createChannelDispatcher } from './main/preloadDispatcher.js'

const dispatcher = createChannelDispatcher({
  on(channel, listener) { ipcRenderer.on(channel, listener) },
  removeListener(channel, listener) { ipcRenderer.removeListener(channel, listener) },
})

contextBridge.exposeInMainWorld('xerxes', createBridge({
  invoke: (channel, ...args) => ipcRenderer.invoke(channel, ...args),
  on: (channel, listener) => dispatcher.on(channel, listener),
  setZoomFactor: factor => webFrame.setZoomFactor(factor),
}))
