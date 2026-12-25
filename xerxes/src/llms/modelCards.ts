// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SamplingValues } from './samplingDefaults.js'

const GIB = 1024 ** 3

export interface PublishedSampling { readonly source: string; readonly thinking: SamplingValues; readonly instruct: SamplingValues }
export interface PinnedFile { readonly path: string; readonly sha256: string; readonly bytes: number }
export interface HuggingFaceRepo { readonly repo: string; readonly revision: string }
export const huggingFaceUrl = (source: HuggingFaceRepo, path: string): string => `https://huggingface.co/${source.repo}/resolve/${source.revision}/${path}`

export interface LlamaServerBuild {
  readonly fileName: string; readonly minMemoryBytes: number; readonly ctxSize: number
  readonly published?: HuggingFaceRepo & { readonly sha256: string; readonly bytes: number }
  readonly minLlamaCpp?: { readonly build: number; readonly version: string }
}
export interface MlxBuild extends HuggingFaceRepo { readonly dirName: string; readonly files: readonly PinnedFile[]; readonly minMemoryBytes: number; readonly minMlxLm: string }
export interface ReplyBudget { readonly maxReasoningTokens: number; readonly maxSeconds: number }
export interface LmStudioBuild { readonly modelKey: string; readonly minMemoryBytes: number }

export interface ModelCard {
  readonly id: string; readonly label: string; readonly bonsai: boolean; readonly match?: RegExp
  readonly sampling?: PublishedSampling; readonly maxOutputTokens?: number; readonly nativeContext?: number
  readonly promptProfile?: 'lean' | 'full'; readonly escalationByDefault?: boolean; readonly replyBudget?: ReplyBudget
  readonly llamaServer?: LlamaServerBuild; readonly mlx?: MlxBuild; readonly lmstudio?: LmStudioBuild
}

const BONSAI_2_INSTRUCT: SamplingValues = Object.freeze({ temperature: 0.7, topP: 0.8, topK: 20, minP: 0, presencePenalty: 1.5, repetitionPenalty: 1 })
const BONSAI_2_SMALL_SAMPLING: PublishedSampling = Object.freeze({
  source: "Prism's small-model guide",
  thinking: Object.freeze({ temperature: 1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 1, repetitionPenalty: 1 }),
  instruct: BONSAI_2_INSTRUCT,
})
const BONSAI_DEFAULTS = { bonsai: true, promptProfile: 'lean', escalationByDefault: true, replyBudget: Object.freeze({ maxReasoningTokens: 8_192, maxSeconds: 600 }) } as const

export const MODEL_CARDS: readonly ModelCard[] = Object.freeze([
  // Bonsai 2.5 27B, the agentic release (2026-11-24): same Qwen3.8-27B hybrid
  // attention and ternary format as Bonsai 2, the same published sampling, and
  // a 262K window. Listed before Bonsai 2 so local setup picks it when both fit
  // (ties keep card order). No MLX or LM Studio build yet: those engines keep
  // offering Bonsai 2.
  Object.freeze({
    ...BONSAI_DEFAULTS,
    id: 'ternary-bonsai-2.5-27b',
    label: 'Ternary local-model 2.5 27B',
    // Served as Ternary-Bonsai-2.5-27B-*.gguf, ternary-bonsai-2.5-27b or bonsai-2-5-27b.
    match: /bonsai[-_. ]?2[._-]5[-_. ]?27b/i,
    sampling: Object.freeze({
      source: "Prism's model card",
      thinking: Object.freeze({ temperature: 1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 0, repetitionPenalty: 1 }),
      instruct: BONSAI_2_INSTRUCT,
    }),
    maxOutputTokens: 32_768,
    nativeContext: 262_144,
    // Q2_0 is the packing stock llama.cpp runs, from b11556 (Prism's card: older
    // builds load it without a warning and produce garbage). PQ2_0, the packing
    // Prism benchmarks on Metal, and PTQ1_0 need Prism's fork. The version string
    // is only read from builds that report no build number.
    llamaServer: Object.freeze({
      fileName: 'Ternary-Bonsai-2.5-27B-Q2_0.gguf',
      minMemoryBytes: 20 * GIB,
      ctxSize: 32_768,
      published: Object.freeze({
        repo: 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF',
        revision: '28a7093cc25bc151cc2b284c5570f12ce343fdcf',
        sha256: '84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa',
        bytes: 7_673_194_848,
      }),
      minLlamaCpp: Object.freeze({ build: 11_556, version: '0.7.0' }),
    }),
  }),
  Object.freeze({
    ...BONSAI_DEFAULTS, id: 'ternary-bonsai-2-27b', label: 'Ternary local-model 2 27B', match: /bonsai[-_. ]?2[-_. ]?27b/i,
    sampling: Object.freeze({
      source: "Prism's model card",
      thinking: Object.freeze({ temperature: 1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 0, repetitionPenalty: 1 }),
      instruct: BONSAI_2_INSTRUCT,
    }),
    maxOutputTokens: 32_768, nativeContext: 262_144,
    llamaServer: Object.freeze({
      fileName: 'Ternary-Bonsai-2-27B-Q2_0.gguf', minMemoryBytes: 20 * GIB, ctxSize: 32_768,
      published: Object.freeze({ repo: 'prism-ml/Ternary-Bonsai-2-27B-gguf', revision: '839bd57023c1558945afea70a74fa83c054f35f9', sha256: '4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e', bytes: 7_626_008_928 }),
      minLlamaCpp: Object.freeze({ build: 11_555, version: '0.7.0' }),
    }),
    mlx: Object.freeze({
      repo: 'prism-ml/Ternary-Bonsai-2-27B-mlx-2bit', revision: '24b5937a4a104a44f790b6ccbd0c79b6fabd4299',
      dirName: 'Ternary-Bonsai-2-27B-mlx-2bit', minMemoryBytes: 16 * GIB, minMlxLm: '0.32.2',
      files: Object.freeze([
        { path: 'config.json', sha256: '238de7c512cc56a733421e3fd011d88f8260739e3d00e32c5d65b7943cc9f837', bytes: 58_145 },
        { path: 'model.safetensors', sha256: '130de5925082c168b7866b2e91b52e44abbafc99017e3ca352b77b5b55a269ed', bytes: 8_595_477_990 },
        { path: 'hadamard.json', sha256: '7132a3ec364f0bdac1f08f905f24f0ad2f14245060f592637a0396826d3b5fe6', bytes: 297_903 },
        { path: 'tokenizer.json', sha256: '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3', bytes: 12_809_320 },
        { path: 'tokenizer_config.json', sha256: 'b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27', bytes: 17_928 },
        { path: 'chat_template.jinja', sha256: 'c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041', bytes: 8_952 },
        { path: 'generation_config.json', sha256: 'e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e', bytes: 202 },
        { path: 'preprocessor_config.json', sha256: '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516', bytes: 390 },
        { path: 'video_preprocessor_config.json', sha256: '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13', bytes: 385 },
      ]),
    }),
    lmstudio: Object.freeze({ modelKey: 'ternary-bonsai-2-27b-mlx', minMemoryBytes: 16 * GIB }),
  }),
  Object.freeze({ ...BONSAI_DEFAULTS, id: 'bonsai-9b', label: 'local-model 2 9B', match: /bonsai[-_. ]?2[-_. ]?9b|(?:^|[/:])bonsai-9b(?![0-9a-z])/i, sampling: BONSAI_2_SMALL_SAMPLING, llamaServer: Object.freeze({ fileName: 'bonsai-9b.gguf', minMemoryBytes: 12 * GIB, ctxSize: 32_768 }) }),
  Object.freeze({ ...BONSAI_DEFAULTS, id: 'bonsai-2-4b', label: 'local-model 2 4B', match: /bonsai[-_. ]?2[-_. ]?4b/i, sampling: BONSAI_2_SMALL_SAMPLING }),
  Object.freeze({ ...BONSAI_DEFAULTS, id: 'bonsai-2-2b', label: 'local-model 2 2B', match: /bonsai[-_. ]?2[-_. ]?2b/i, sampling: BONSAI_2_SMALL_SAMPLING }),
  Object.freeze({ ...BONSAI_DEFAULTS, id: 'bonsai', label: 'local-model (no published card)', match: /bonsai/i }),
])

export const DEFAULT_CARD: ModelCard = Object.freeze({ id: 'default', label: 'No model card', bonsai: false })
export const modelCard = (model: string | undefined): ModelCard => (model ? MODEL_CARDS.find(c => c.match?.test(model)) ?? DEFAULT_CARD : DEFAULT_CARD)
export const localModelCards = (): readonly ModelCard[] => MODEL_CARDS.filter(c => c.llamaServer !== undefined)
