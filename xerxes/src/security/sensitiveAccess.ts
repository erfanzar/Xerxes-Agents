// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Files that look sensitive, for a cloud model that otherwise opens files by
 * itself: it asks the person before one is read, and before a result with
 * someone's numbers in it is sent. What they answer holds for the chat.
 */

import { readFileSync, statSync } from 'node:fs'
import { basename, dirname, extname, join, relative, resolve } from 'node:path'

import { expandHome } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import type { PermissionDecision } from '../streaming/permissions.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import type { ToolCall } from '../types/toolCalls.js'
import { canonicalPath, commandWords, CONTENT_SEARCH_TOOLS, DIRECTORY_LIST_TOOLS, insideKey, isPathLike, NAME_GLOB_TOOLS, PATH_KEYS, pathKey, SHELL_TOOLS, shellInput, toPosix, unescaped, WRITE_TOOLS, type ShellInput } from './boundaryPaths.js'
import { sensitiveName, sensitiveText } from './sensitiveText.js'
import { analyzeShellCommand, isReadOnlyInvocation } from './shellAnalysis.js'

type Call = Pick<ToolCall, 'function'>
export interface SensitiveFile {
  readonly path: string
  /** The path as the person knows it: inside the chat's folder, or the file's name. */
  readonly name: string
  /** Why it is asked about, to follow the name: `looks like tax records`. */
  readonly says?: string
}
/** One question for the person. */
export interface SensitiveAsk {
  /** The files it is about; none when a command's output cannot be traced to one. */
  readonly files: readonly SensitiveFile[]
  /** What is in a result that waits to be sent. Absent while nothing has been opened yet. */
  readonly result?: string
}
interface ChatAnswers {
  everything: boolean; turn: number
  /** Files the cloud model may read: allowed by the person, or made in this chat. */
  readonly opened: Set<string>
  /** Files the person keeps here, and the message of the chat they said so in. */
  readonly kept: Map<string, SensitiveFile & { readonly turn: number }>
  /** Names of files that a script the model ran was to make, and when that script was started. */
  readonly expected: Map<string, number>
}

/** These work with a file's name and place, and show nothing that is in it. */
const NAME_ONLY_TOOLS = new Set([...DIRECTORY_LIST_TOOLS, ...NAME_GLOB_TOOLS, 'copy_file', 'move_file', 'delete_file', 'git_status'])
const NAME_ONLY_COMMANDS = new Set(['ls', 'mv', 'cp', 'rm', 'mkdir', 'rmdir', 'touch', 'stat', 'file', 'du', 'wc', 'open', 'basename', 'dirname', 'realpath', 'test', '[', 'chmod', 'chown', 'ln', 'md5', 'shasum', 'echo', 'printf', 'cd', 'pwd', 'zip', 'tree', 'true', 'mdls'])
const GIT_SHOWS = new Set(['diff', 'show', 'grep', 'blame', 'cat-file', 'log'])
/** Files of code are not what a result with people's numbers in it came from. */
const CODE = new Set(['.py', '.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs', '.sh', '.zsh', '.bash', '.rb', '.go', '.rs', '.java', '.c', '.cc', '.cpp', '.h', '.swift', '.kt', '.php', '.pl', '.lua', '.r', '.ipynb'])
const MAX_WORDS = 2_000, MAX_MATCHES = 300, MAX_LINES = 5_000

const SCRIPT_RUNNERS = /^(?:python[\d.]*|node|bun|deno|ruby|perl|Rscript)$/, MAX_SCRIPT_BYTES = 500_000
const scriptText = (path: string): string => { try { return statSync(path).size <= MAX_SCRIPT_BYTES ? readFileSync(path, 'utf8') : '' } catch { return '' } }
const isFile = (path: string): boolean => { try { return statSync(path).isFile() } catch { return false } }

export class SensitiveAccess {
  private readonly chats = new Map<string, ChatAnswers>()
  constructor(private readonly root: string) {}

  /** A new message of the person: a file they kept here may be asked about again, in case they changed their mind. */
  newTurn(chat: string): void { const answers = this.chats.get(chat); if (answers) answers.turn += 1 }

  /** What to ask before this call runs. `later` are calls of the same round, so one question covers them all. */
  before(call: Call, chat: string, workdir?: string, later: readonly Call[] = []): SensitiveAsk | undefined {
    const answers = this.answers(chat)
    if (answers.everything) return undefined
    const files = this.unasked(call, answers, workdir)
    if (!files.length) return undefined
    for (const next of later) files.push(...this.unasked(next, answers, workdir).filter(f => !files.some(known => known.path === f.path)))
    return { files }
  }

  /** The files this call would open that the person decided, for this message, to keep here. */
  keptBy(call: Call, chat: string, workdir?: string): readonly SensitiveFile[] {
    const answers = this.answers(chat)
    if (!answers.kept.size || answers.everything) return []
    return [...this.named(call, workdir).keys()].flatMap(key => { const kept = answers.kept.get(key); return kept?.turn === answers.turn ? [kept] : [] })
  }

  /** What to ask before the result of this call is sent, now that its text is known. */
  after(call: Call, output: string, chat: string, workdir?: string): SensitiveAsk | undefined {
    const { name } = call.function, answers = this.answers(chat)
    if (!output || answers.everything || NAME_ONLY_TOOLS.has(name) || (WRITE_TOOLS.has(name) && name !== 'XlsxConvert' && name !== 'OfficeEditor' && name !== 'PdfEditor')) return undefined
    const shell = shellInput(name, call.function.arguments)
    if (shell && showsNamesOnly(shell)) return undefined
    const searches = CONTENT_SEARCH_TOOLS.has(name), runs = SHELL_TOOLS.has(name) || name === 'read_terminal_output', named = this.named(call, workdir)
    if (!searches && !runs && !named.size) return undefined
    const files = [...named].filter(([, path]) => !CODE.has(extname(path).toLowerCase())), left = files.filter(([key]) => !answers.opened.has(key))
    // Everything it names was already allowed, so what came out of it was too.
    if (files.length && !left.length) return undefined
    const says = sensitiveText(output)
    if (says) return { files: left.map(([, path]) => this.file(path)), result: `has ${says}` }
    const quoted = searches || runs ? this.quotedFiles(output, workdir, answers).filter(f => !answers.opened.has(this.key(f.path, workdir))) : []
    return quoted.length ? { files: quoted, result: `has lines from ${quoted.length === 1 ? `${quote(quoted[0]!.name)}, which ${quoted[0]!.says}` : 'files that look sensitive'}` } : undefined
  }

  answer(ask: SensitiveAsk, decision: PermissionDecision, chat: string, workdir?: string): void {
    const answers = this.answers(chat)
    if (decision === 'approve_for_session') { answers.everything = true; answers.kept.clear(); return }
    for (const file of ask.files) {
      const key = this.key(file.path, workdir)
      if (decision === 'approve') { answers.opened.add(key); answers.kept.delete(key) }
      else { answers.opened.delete(key); answers.kept.set(key, { ...file, turn: answers.turn }) }
    }
  }

  keeps(path: string, chat: string): boolean { return this.chats.get(chat)?.kept.has(pathKey(canonicalPath(path))) === true }

  /** Files kept here, to be hidden from the commands and searches of a cloud model as private folders are. */
  hidden(chat: string): readonly string[] { return [...(this.chats.get(chat)?.kept.values() ?? [])].map(f => f.path) }

  /** Whether an agent that ran this has read something sensitive, whoever's agent it is. */
  reads(call: Call, output?: string, workdir?: string): string | undefined {
    for (const path of this.named(call, workdir).values()) {
      if (this.says(path)) return this.file(path).name
      for (const answers of this.chats.values()) if (answers.kept.has(this.key(path, workdir))) return this.file(path).name
    }
    return output && sensitiveText(output) ? 'a result with personal numbers in it' : undefined
  }

  /** What to say of a file the person attaches by its name: it is asked about when the model opens it. */
  asksAbout(path: string, chat: string): boolean {
    const answers = this.answers(chat), real = canonicalPath(path), key = pathKey(real)
    return !answers.everything && !answers.opened.has(key) && (answers.kept.has(key) || this.says(real) !== undefined)
  }

  private answers(chat: string): ChatAnswers {
    let answers = this.chats.get(chat)
    if (!answers) this.chats.set(chat, answers = { everything: false, turn: 0, opened: new Set(), kept: new Map(), expected: new Map() })
    return answers
  }

  private unasked(call: Call, answers: ChatAnswers, workdir?: string): SensitiveFile[] {
    const files: SensitiveFile[] = []
    for (const [key, path] of this.named(call, workdir, answers)) {
      if (answers.opened.has(key)) continue
      if (!answers.kept.has(key) && this.madeByScript(path, answers)) continue
      const says = this.says(path) ?? answers.kept.get(key)?.says ?? (answers.kept.has(key) ? 'is one you kept on this computer' : undefined)
      if (says) files.push({ ...this.file(path), says })
    }
    return files
  }

  private says(path: string): string | undefined {
    const inside = this.inside(path)
    return sensitiveName(path, inside === undefined ? [] : dirname(inside).split(/[\\/]/).filter(part => part && part !== '.'))
  }
  private inside(path: string): string | undefined { return insideKey(pathKey(this.root), pathKey(path)) === undefined ? undefined : relative(this.root, path) }
  private file(path: string): SensitiveFile { return { path, name: toPosix(this.inside(path) || basename(path)) } }

  /** A copy of the workspace (a git worktree) has the same files under another folder; an answer covers both. */
  private key(path: string, workdir?: string): string {
    const key = pathKey(path)
    if (workdir === undefined) return key
    const copy = insideKey(pathKey(canonicalPath(workdir)), key)
    return copy === undefined ? key : `${pathKey(this.root)}/${copy}`
  }

  /**
   * The files that exist and that this call opens, by their key. With `making`, a file with a telling name that
   * this chat is about to make counts as allowed: the model that writes it knows what is in it.
   */
  private named(call: Call, workdir?: string, making?: ChatAnswers): Map<string, string> {
    const { name, arguments: inputs } = call.function, found = new Map<string, string>(), base = workdir ?? this.root
    if (NAME_ONLY_TOOLS.has(name)) return found
    const shell = shellInput(name, inputs), makes = shell ? !onlyReads(shell) : WRITE_TOOLS.has(name)
    const add = (raw: string, from: string): void => {
      const path = resolve(from, expandHome(raw))
      if (isFile(path)) { const real = canonicalPath(path); found.set(this.key(real, workdir), real) }
      else if (making && makes && this.says(path)) making.opened.add(this.key(canonicalPath(path), workdir))
    }
    if (shell) {
      if (showsNamesOnly(shell)) return found
      const start = resolve(base, expandHome(shell.workdir ?? '.')), folders = [start, ...changedFolders(shell).map(f => resolve(start, expandHome(f)))]
      for (const word of commandWords(shell).slice(0, MAX_WORDS)) for (const folder of folders) {
        if (/[*?[]/.test(word)) for (const match of matches(word, folder)) add(match, folder)
        add(word, folder)
      }
      if (making && makes) this.expect(shell, folders, workdir, making)
      return found
    }
    for (const key of PATH_KEYS) { const value = inputs[key]; if (typeof value === 'string' && value.trim() && isPathLike(value)) add(value, base) }
    if (Array.isArray(inputs.files)) {
      const repo = typeof inputs.repo_path === 'string' && inputs.repo_path.trim() ? resolve(base, expandHome(inputs.repo_path)) : base
      for (const value of inputs.files) if (typeof value === 'string' && value.trim()) { add(value, base); if (repo !== base) add(value, repo) }
    }
    if (name === 'PdfEditor' && Array.isArray(inputs.sources)) for (const s of inputs.sources) { const path = isRecord(s) ? s.path : s; if (typeof path === 'string' && path.trim()) add(path, base) }
    if (name === 'ApplyPatchTool' && typeof inputs.patch === 'string' && inputs.patch.trim()) for (const path of inspectPatchTargets(inputs.patch).allPaths) add(path, base)
    return found
  }

  /**
   * The document a script makes is named in the script, not in the command that runs it. It counts as made by the
   * chat like any other, unless the script also names a file the person was not asked about: it may be a copy of that.
   */
  private expect(given: ShellInput, folders: readonly string[], workdir: string | undefined, answers: ChatAnswers): void {
    const shell = unwrapped(given), words = commandWords(shell), texts = [shell.kind === 'argv' ? shell.args.join('\n') : shell.text, shell.stdin ?? '']
    if (!(shell.kind === 'argv' ? [shell.command] : words).some(w => SCRIPT_RUNNERS.test(basename(w)))) return
    for (const word of words.slice(0, MAX_WORDS)) if (CODE.has(extname(word).toLowerCase())) for (const folder of folders) texts.push(scriptText(resolve(folder, expandHome(word))))
    const names = [...new Set(texts.flatMap(text => [...text.matchAll(/(['"`])([^'"`\n]{1,300}\.[A-Za-z0-9]{2,5})\1/g)].map(m => m[2]!)))].slice(0, MAX_MATCHES)
    const unasked = names.some(name => folders.some(folder => {
      const path = resolve(folder, expandHome(name))
      return this.says(path) !== undefined && isFile(path) && !answers.opened.has(this.key(canonicalPath(path), workdir)) && !this.madeByScript(path, answers)
    }))
    if (!unasked) for (const name of names) { const key = basename(name).toLowerCase(); if (!answers.expected.has(key)) answers.expected.set(key, Date.now()) }
  }
  private madeByScript(path: string, answers: ChatAnswers): boolean {
    const since = answers.expected.get(basename(path).toLowerCase())
    if (since === undefined) return false
    try { return statSync(path).birthtimeMs >= since - 1_000 } catch { return false }
  }

  /** Files with telling names that a search quoted from (`path:12:text`). */
  private quotedFiles(output: string, workdir?: string, answers?: ChatAnswers): SensitiveFile[] {
    const files = new Map<string, SensitiveFile>()
    for (const line of output.split('\n', MAX_LINES)) {
      const raw = /^((?:[A-Za-z]:)?[^:]{1,1024}):/.exec(line)?.[1]
      if (!raw || files.has(raw)) continue
      const path = resolve(workdir ?? this.root, expandHome(raw))
      if (this.says(path) && isFile(path) && !(answers && this.madeByScript(path, answers))) files.set(raw, { ...this.file(canonicalPath(path)), says: this.says(path)! })
    }
    return [...files.values()]
  }
}

/** `sh -c '…'` is the command in its quotes. */
const unwrapped = (shell: ShellInput): ShellInput => shell.kind === 'argv' && /^(?:ba|z|da)?sh$/.test(basename(shell.command)) && /^-[a-z]*c$/.test(shell.args[0] ?? '') && shell.args.length === 2
  ? { ...shell, kind: 'shell', text: shell.args[1]! } : shell

function onlyReads(given: ShellInput): boolean {
  const shell = unwrapped(given)
  return shell.stdin === undefined && (shell.kind === 'argv' ? isReadOnlyInvocation(shell.command, shell.args) : analyzeShellCommand(shell.text).verdict === 'safe')
}

function showsNamesOnly(given: ShellInput): boolean {
  const shell = unwrapped(given)
  if (shell.stdin !== undefined) return false
  const parts = shell.kind === 'argv' ? [{ executable: shell.command, args: shell.args }] : analyzeShellCommand(shell.text).segments
  return parts.length > 0 && parts.every(({ executable, args }) => {
    const program = basename(executable ?? '').toLowerCase()
    if (program === 'find' || program === 'fd') return !args.some(a => /^-(?:exec|ok|x|X)/.test(a) || a.startsWith('--exec'))
    if (program === 'git') return !GIT_SHOWS.has(args.find(a => !a.startsWith('-')) ?? '')
    // `tar -O` prints what is in the archive.
    if (program === 'tar') return !args.some(a => /^-?[A-Za-z]*O/.test(a) || a === '--to-stdout')
    return NAME_ONLY_COMMANDS.has(program)
  })
}

function changedFolders(shell: ShellInput): string[] {
  const text = shell.kind === 'argv' ? shell.args.join('\n') : shell.text
  return [...text.matchAll(/(?:^|[;&|\n(])\s*cd\s+(?:"([^"\n]+)"|'([^'\n]+)'|((?:[^\s;&|\\)]|\\.)+))/g)].map(m => m[1] ?? m[2] ?? unescaped(m[3]!))
}

function matches(pattern: string, folder: string): string[] {
  if (pattern.includes('**')) return []
  const path = resolve(folder, expandHome(pattern)), from = dirname(path.slice(0, path.search(/[*?[]/)) + '.'), found: string[] = []
  try {
    for (const match of new Bun.Glob(toPosix(relative(from, path))).scanSync({ cwd: from, onlyFiles: true })) { found.push(join(from, match)); if (found.length >= MAX_MATCHES) break }
  } catch { /* not a pattern, or a folder that cannot be read */ }
  return found
}

const quote = (name: string): string => `“${name}”`
/** Lines a search found in files nobody named: each file then comes with what it looks like. */
const foundBySearch = (ask: SensitiveAsk): boolean => ask.files[0]?.says !== undefined
const listed = (files: readonly SensitiveFile[], most = 5): string => files.slice(0, most).map(f => quote(f.name)).join(', ') + (files.length > most ? ` and ${files.length - most} more` : '')

/** The question in words, for the places that show an approval as text. */
export function sensitiveQuestion(ask: SensitiveAsk): string {
  const { files, result } = ask, one = files.length === 1
  const question = result === undefined ? `Let the cloud model read ${one ? quote(files[0]!.name) : `these ${files.length} files`}?`
    : files.length && !foundBySearch(ask) ? `Send what was read from ${listed(files)} to the cloud model?` : 'Send this result to the cloud model?'
  const why = result === undefined ? files.slice(0, 5).map(f => `${one ? 'It' : quote(f.name)} ${f.says}.`).join(' ') + (files.length > 5 ? ` And ${files.length - 5} more.` : '') : `It ${result}.`
  return `${question} ${why} If not, it stays on this computer, where the local model can do this part more slowly.`
}

export type SensitiveAudience = 'person' | 'agent' | 'nobody'

/** Told to the cloud model instead of a file or a result it may not have. */
export function sensitiveRefusal(ask: SensitiveAsk, audience: SensitiveAudience): string {
  const what = ask.files.length ? listed(ask.files) : 'this result', them = ask.files.length > 1 ? 'them' : 'it'
  const handOver = `Hand the step that needs ${them} to an agent with intelligence "light", which runs on this computer: one small and complete piece, with anything it makes saved next to the file. Say in one short line that the model on their computer handles this part and that it takes longer.`
  const why = ask.result === undefined ? `${what} ${ask.files.length > 1 ? 'look' : 'looks'} sensitive` : ask.files.length && !foundBySearch(ask) ? `What was read from ${what} ${ask.result}` : `This result ${ask.result}`
  if (audience === 'agent') return `${why}, and only the main chat can ask the person about ${them}. Leave ${them} out and report that you need ${them}, so the main chat can open ${them} or ask.`
  if (audience === 'nobody') return `${why}, and there is nobody here to ask, so ${them === 'it' ? 'it stays' : 'they stay'} on this computer. ${handOver}`
  if (ask.result !== undefined && foundBySearch(ask)) return `The person keeps ${what} on this computer, so you do not get this result. Run the same search again and it leaves ${them} out. If the task needs ${them}: ${handOver}`
  return `The person keeps ${what} on this computer, so you do not get ${them}. ${ask.files.length ? handOver : 'Work with a result that has none of those numbers in it, such as totals or counts, or hand this step to an agent with intelligence "light", which runs on this computer.'} Do not look for another way in; open ${them} only if the person now asks you to.`
}
