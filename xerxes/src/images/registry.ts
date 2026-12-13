// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ProviderError } from '../core/errors.js'
import type { AssistantImages, ImagesApi, ImagesApiProvider, ImagesContext, ImagesModel, ImagesOptions } from './types.js'

const providers = new Map<ImagesApi, ImagesApiProvider>()

export function registerImagesApiProvider(provider: ImagesApiProvider): void {
  const { api, generateImages: run } = provider
  providers.set(api, {
    api,
    generateImages: async (model, context, options) => {
      if (model.api !== api) throw new ProviderError('images', `mismatched api: ${model.api} expected ${api}`)
      return run(model, context, options)
    },
  })
}

export const getImagesApiProvider = (api: ImagesApi): ImagesApiProvider | undefined => providers.get(api)

export async function generateImages(model: ImagesModel, context: ImagesContext, options?: ImagesOptions): Promise<AssistantImages> {
  const provider = providers.get(model.api)
  if (!provider) throw new ProviderError('images', `no image API provider registered for api: ${model.api}`)
  return provider.generateImages(model, context, options)
}
