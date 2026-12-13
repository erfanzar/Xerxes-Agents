// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { generateImagesViaOpenRouter, OPENROUTER_IMAGES_API } from './openrouterImages.js'
import { registerImagesApiProvider } from './registry.js'

export * from './imageModels.js'
export * from './openrouterImages.js'
export * from './registry.js'
export * from './types.js'

registerImagesApiProvider({ api: OPENROUTER_IMAGES_API, generateImages: generateImagesViaOpenRouter })
