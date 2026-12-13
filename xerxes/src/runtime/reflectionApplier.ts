// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, realpath, rename, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { loadAgentSpecData } from '../agents/agentSpec.js'
import { parseYaml } from '../agents/yaml.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { SkillBundleStore } from '../tools/agentMetaTools.js'
import type { ReflectionApplier } from './reflection.js'

const isEnoent = (e: unknown): boolean => isRecord(e) && e.code === 'ENOENT'

export function createReflectionApplier(options: { readonly skills: SkillBundleStore; readonly activeWorkspace: () => string }): ReflectionApplier {
  return {
    async applySkill(request) {
      await mkdir(options.skills.directory, { recursive: true })
      const existing = request.action === 'update' ? await options.skills.get(request.name) : undefined
      return options.skills.manage({ ...request, tags: existing?.metadata.tags ?? [], version: existing?.metadata.version ?? '0.1.0' })
    },
    async applyAgent(name, yaml) {
      let temporary: string | undefined
      try {
        if (!/^[A-Za-z0-9][A-Za-z0-9_-]*$/u.test(name)) throw new Error('Agent target must be a name without path separators or ..')
        const workspace = await realpath(options.activeWorkspace()), directory = join(workspace, '.xerxes', 'agents'), target = join(directory, `${name}.yaml`)
        if (loadAgentSpecData(target, parseYaml(yaml, target)).name !== name) throw new Error(`Agent YAML name must equal approved target '${name}'.`)
        for (const path of [join(workspace, '.xerxes'), directory]) {
          try { const info = await lstat(path); if (!info.isDirectory() || info.isSymbolicLink()) throw new Error(`Agent directory must be a regular project directory: ${path}`) }
          catch (e) { if (!isEnoent(e)) throw e }
        }
        try { const info = await lstat(target); if (!info.isFile() || info.isSymbolicLink()) throw new Error('Agent target must be a regular project agent file or a new file.') }
        catch (e) { if (!isEnoent(e)) throw e }
        await mkdir(directory, { recursive: true })
        if (await realpath(directory) !== directory) throw new Error('Agent directory escapes the project agent directory.')
        temporary = join(directory, `.${name}.${crypto.randomUUID()}.tmp`)
        await writeFile(temporary, yaml, { flag: 'wx', mode: 0o600 })
        await rename(temporary, target)
        temporary = undefined
        return { ok: true, name, path: target }
      } catch (e) { return { ok: false, error: errorMessage(e) } }
      finally { if (temporary !== undefined) await unlink(temporary) }
    },
  }
}
