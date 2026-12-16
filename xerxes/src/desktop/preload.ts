// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { contextBridge, ipcRenderer, webFrame, webUtils } from 'electron'

import { createBridge } from './bridgeApi.js'
import { createChannelDispatcher } from './main/preloadDispatcher.js'
import { ATTACH_CHANNEL, supervisorSelection, type AttachmentListener } from './superagentDrop.js'

const selectionListeners = new Set<AttachmentListener>()
for (const type of ['dragover', 'drop', 'paste', 'change']) {
  window.addEventListener(type, event => {
    if (!selectionListeners.size) return
    supervisorSelection(event, file => webUtils.getPathForFile(file),
      (source, ext) => ipcRenderer.invoke(ATTACH_CHANNEL, source, ext),
      files => { for (const listener of selectionListeners) listener(files) })
  }, true)
}

const dispatcher = createChannelDispatcher({
  on(channel, listener) { ipcRenderer.on(channel, listener) },
  removeListener(channel, listener) { ipcRenderer.removeListener(channel, listener) },
})

contextBridge.exposeInMainWorld('xerxes', createBridge({
  onSuperagentFiles(listener: AttachmentListener) {
    if (typeof listener !== 'function') throw new TypeError('Expected an attachment listener')
    selectionListeners.add(listener)
    return () => { selectionListeners.delete(listener) }
  },
  invoke: (channel, ...args) => ipcRenderer.invoke(channel, ...args),
  on: (channel, listener) => dispatcher.on(channel, listener),
  setZoomFactor: factor => webFrame.setZoomFactor(factor),
}))
