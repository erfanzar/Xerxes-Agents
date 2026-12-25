// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'
import type { PanelBridge } from '../artemis.js'
import { applyStoredAppearance } from './appearanceSync.js'
import { ArtemisBar } from './artemisBar.js'

declare const askArtemis: PanelBridge
// Isolated storage is empty, so this is the default look. The main process adds the workspace's colours before showing the window.
applyStoredAppearance()
createRoot(document.getElementById('artemis')!).render(<ArtemisBar request={askArtemis} />)
