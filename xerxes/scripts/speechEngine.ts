// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Copies only the on-device speech packages this platform loads, in the layout their loaders expect. */

import { cp, mkdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { PACKAGE_DIR } from './buildCommon.js'

const ENGINES: Readonly<Record<string, string>> = {
  'darwin-arm64': 'darwin-arm64-metal', 'darwin-x64': 'darwin-x64-cpu',
  'linux-x64': 'linux-x64-cpu-vulkan', 'linux-arm64': 'linux-arm64-cpu-vulkan', 'win32-x64': 'win32-x64-cpu-vulkan',
}

/** Returns false where no prebuilt engine exists. A missing install on a supported platform is an error. */
export async function copySpeechEngine(destination: string, host = `${process.platform}-${process.arch}`): Promise<boolean> {
  const engine = ENGINES[host]
  if (!engine) return false
  const modules = join(destination, 'node_modules')
  const binding = dirname(dirname(Bun.resolveSync('transcribe-cpp', PACKAGE_DIR)))
  const koffi = dirname(Bun.resolveSync('koffi', binding))
  const copy = async (root: string, name: string, files?: readonly string[]): Promise<void> => {
    for (const file of files ?? ['']) {
      const target = join(modules, name, file)
      await mkdir(dirname(target), { recursive: true })
      await cp(join(root, file), target, { recursive: true, dereference: true })
    }
  }
  await copy(binding, 'transcribe-cpp', ['package.json', 'LICENSE', 'dist'])
  await copy(koffi, 'koffi', ['package.json', 'LICENSE.txt', 'index.js', 'src/koffi/index.js', 'src/koffi/src/static.js'])
  for (const [name, from] of [[`@transcribe-cpp/${engine}`, binding], [`@koromix/koffi-${host}`, koffi]] as const) {
    await copy(dirname(Bun.resolveSync(`${name}/package.json`, from)), name)
  }
  return true
}
