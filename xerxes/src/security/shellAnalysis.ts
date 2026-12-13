// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ShellVerdict = 'safe' | 'unsafe' | 'unresolved'
export interface ShellSegmentAnalysis { readonly text: string; readonly executable: string | undefined; readonly args: readonly string[]; readonly verdict: ShellVerdict; readonly reason: string | undefined }
export interface ShellCommandAnalysis { readonly verdict: ShellVerdict; readonly reason: string | undefined; readonly segments: readonly ShellSegmentAnalysis[] }

const STRIPPABLE_ENV: ReadonlySet<string> = new Set(['CLICOLOR', 'CLICOLOR_FORCE', 'COLUMNS', 'FORCE_COLOR', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_COLLATE', 'LC_CTYPE', 'LC_MESSAGES', 'LC_NUMERIC', 'LC_TIME', 'LINES', 'NO_COLOR', 'TERM', 'TZ'])
const HIJACK_ENV = ['PATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'LD_AUDIT', 'DYLD_', 'PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONHOME', 'NODE_OPTIONS', 'NODE_PATH', 'BASH_ENV', 'ENV', 'SHELL', 'SHELLOPTS', 'BASH_FUNC_', 'IFS', 'PERL5OPT', 'PERL5LIB', 'RUBYOPT', 'RUBYLIB', 'GIT_EXEC_PATH', 'GIT_SSH', 'GIT_SSH_COMMAND', 'GIT_PAGER', 'GIT_EXTERNAL_DIFF', 'PAGER', 'MANPAGER', 'JAVA_TOOL_OPTIONS'] as const
const UNRESOLVABLE_BUILTINS: ReadonlySet<string> = new Set(['eval', 'source', '.', 'exec', 'command', 'builtin'])
const ALWAYS_READ_ONLY: ReadonlySet<string> = new Set(['echo', 'pwd', 'whoami', 'id', 'groups', 'locale', 'uptime', 'uname', 'wc', 'which', 'type', 'df', 'du', 'free', 'basename', 'dirname', 'nproc', 'sw_vers', 'true', 'false'])
const HOSTNAME_RO_FLAGS: ReadonlySet<string> = new Set(['-a', '--alias', '-d', '--domain', '-f', '--fqdn', '--long', '-i', '--ip-address', '-I', '--all-ip-addresses', '-s', '--short'])
const VERSION_ONLY: ReadonlySet<string> = new Set(['node', 'deno', 'ruby', 'rustc', 'java', 'javac', 'gcc', 'clang', 'make', 'tsc', 'perl', 'php'])
const VERSION_FLAGS: ReadonlySet<string> = new Set(['--version', '-v', '-V', 'version'])
const GIT_RO_SUBS: ReadonlySet<string> = new Set(['status', 'log', 'diff', 'show', 'branch', 'remote', 'tag', 'stash', 'rev-parse', 'ls-files', 'ls-tree', 'describe', 'blame', 'shortlog', 'whatchanged', 'diff-tree', 'cat-file', 'name-rev', 'count-objects', 'version'])
const GIT_FORBIDDEN_FLAGS = ['-c', '--config-env', '--exec-path', '--ext-diff', '--textconv', '--output', '--upload-pack', '--receive-pack', '--force', '-f'] as const
const GIT_WRITE_FLAGS: ReadonlySet<string> = new Set(['-d', '-D', '-m', '-M', '-c', '-C', '-u', '--delete', '--move', '--copy', '--edit-description', '--set-upstream', '--set-upstream-to', '--unset-upstream', '--create-reflog'])
const GH_RO_SUBS: ReadonlyMap<string, ReadonlySet<string>> = new Map([['pr', new Set(['list', 'view', 'status', 'diff', 'checks'])], ['issue', new Set(['list', 'view', 'status'])], ['repo', new Set(['view', 'list'])], ['run', new Set(['list', 'view'])], ['release', new Set(['list', 'view'])], ['workflow', new Set(['list', 'view'])], ['auth', new Set(['status'])], ['label', new Set(['list'])], ['gist', new Set(['list', 'view'])]])
const DOCKER_RO_SUBS: ReadonlyMap<string, ReadonlySet<string> | 'any'> = new Map<string, ReadonlySet<string> | 'any'>([
  ...(['ps', 'images', 'logs', 'inspect', 'version', 'info', 'stats', 'top', 'port', 'history', 'diff'] as const).map(k => [k, 'any'] as const),
  ['image', new Set(['ls', 'inspect', 'history'])], ['container', new Set(['ls', 'inspect', 'logs', 'stats', 'top', 'port', 'diff'])],
  ['volume', new Set(['ls', 'inspect'])], ['network', new Set(['ls', 'inspect'])], ['compose', new Set(['ps', 'config', 'logs', 'images', 'top', 'version'])],
])
const PKG_MGR_RO: ReadonlySet<string> = new Set(['list', 'ls', 'view', 'info', 'show', 'search', 'outdated', 'why', 'ping', 'root', 'prefix', 'bin', 'licenses'])
const CARGO_RO_SUBS: ReadonlySet<string> = new Set(['tree', 'metadata', 'search', 'locate-project', 'pkgid', 'verify-project', 'version'])
const GO_RO_SUBS: ReadonlySet<string> = new Set(['list', 'version', 'env', 'doc'])
const PYTHON_RO_MODS: ReadonlySet<string> = new Set(['json.tool', 'platform', 'site', 'sysconfig', 'this'])
const PIP_RO_SUBS: ReadonlySet<string> = new Set(['list', 'show', 'freeze', 'search', 'check', 'config'])
const FORBIDDEN_ARG_PREFIXES: ReadonlyMap<string, readonly string[]> = new Map([
  ['find', ['-delete', '-exec', '-execdir', '-ok', '-okdir', '-fls', '-fprint', '-fprintf', '-fprint0']], ['fd', ['-x', '-X', '--exec', '--exec-batch']],
  ['rg', ['--pre', '--hostname-bin', '--generate']], ['ag', ['--pager']], ['ack', ['--pager']], ['tree', ['-o', '--output']], ['file', ['-C', '--compile']], ['date', ['-s', '--set']],
])
const FLAG_GUARDED_BINS: ReadonlySet<string> = new Set(['ls', 'cat', 'head', 'tail', 'find', 'fd', 'rg', 'grep', 'egrep', 'fgrep', 'ag', 'ack', 'tree', 'file', 'date'])
const KNOWN_BINS: ReadonlySet<string> = new Set([...ALWAYS_READ_ONLY, ...VERSION_ONLY, ...FLAG_GUARDED_BINS, 'printf', 'hostname', 'arch', 'cd', 'top', 'git', 'gh', 'docker', 'python', 'python3', 'pip', 'pip3', 'cargo', 'npm', 'pnpm', 'yarn', 'bun', 'go'])

interface Token { readonly value: string; readonly expanded: boolean }
interface RawSegment { readonly text: string; readonly tokens: readonly Token[] }
type SplitResult = { readonly kind: 'ok'; readonly segments: readonly RawSegment[] } | { readonly kind: 'unresolved' | 'unsafe'; readonly reason: string }

export function analyzeShellCommand(command: string): ShellCommandAnalysis {
  const split = splitSegments(command)
  if (split.kind !== 'ok') return { verdict: split.kind, reason: split.reason, segments: [] }
  if (split.segments.length === 0) return { verdict: 'unsafe', reason: 'empty command', segments: [] }
  const segments = split.segments.map(analyzeSegment)
  const bad = segments.find(s => s.verdict === 'unsafe') ?? segments.find(s => s.verdict === 'unresolved')
  return bad ? { verdict: bad.verdict, reason: bad.reason, segments } : { verdict: 'safe', reason: undefined, segments }
}

export const isReadOnlyShellCommand = (command: string): boolean => analyzeShellCommand(command).verdict === 'safe'

export function isReadOnlyInvocation(executable: string, args: readonly string[]): boolean {
  const bin = executable.toLowerCase()
  if (ALWAYS_READ_ONLY.has(bin)) return true
  if (bin === 'arch') return args.length === 0 || (args.length === 1 && args[0] === '--version')
  if (bin === 'printf') return !hasPrintfVariableTarget(args)
  if (args.length === 1 && VERSION_FLAGS.has(args[0] ?? '')) return VERSION_ONLY.has(bin) || KNOWN_BINS.has(bin)
  if (VERSION_ONLY.has(bin)) return false
  if (bin === 'hostname') return args.every(a => HOSTNAME_RO_FLAGS.has(a))
  if (FLAG_GUARDED_BINS.has(bin)) return !args.some(a => (FORBIDDEN_ARG_PREFIXES.get(bin) ?? []).some(p => a === p || a.startsWith(`${p}=`) || (bin !== 'find' && p.length === 2 && p[0] === '-' && p[1] !== '-' && a.startsWith(p))))
  if (bin === 'cd') return args.filter(a => a !== '--').length <= 1
  if (bin === 'top') return args.every(a => a === '-l' || a === '-n' || a === '-b' || /^\d+$/.test(a))
  if (bin === 'git') return isReadOnlyGit(args)
  if (bin === 'gh') return GH_RO_SUBS.get(args[0] ?? '')?.has(args[1] ?? '') === true
  if (bin === 'docker') { const g = DOCKER_RO_SUBS.get(args[0] ?? ''); return g === 'any' || (g !== undefined && g.has(args[1] ?? '')) }
  if (bin === 'python' || bin === 'python3') return args[0] === '-m' && (PYTHON_RO_MODS.has(args[1] ?? '') || ((args[1] === 'pip' || args[1] === 'pip3') && isReadOnlyPip(args.slice(2))))
  if (bin === 'pip' || bin === 'pip3') return isReadOnlyPip(args)
  if (bin === 'cargo') return CARGO_RO_SUBS.has(args[0] ?? '')
  if (bin === 'go') return GO_RO_SUBS.has(args[0] ?? '') && (args[0] !== 'env' || !args.slice(1).some(a => a.startsWith('-w') || a.startsWith('-u')))
  if (bin === 'bun') return args[0] === 'pm' ? (args[1] === 'ls' || args[1] === 'bin') : PKG_MGR_RO.has(args[0] ?? '')
  return (bin === 'npm' || bin === 'pnpm' || bin === 'yarn') && PKG_MGR_RO.has(args[0] ?? '')
}

function hasPrintfVariableTarget(args: readonly string[]): boolean {
  for (const a of args) { if (a === '--' || !a.startsWith('-')) return false; if (a.startsWith('-v')) return true }
  return false
}

function isReadOnlyGit(args: readonly string[]): boolean {
  if (args.length === 0) return true
  if (args.some(a => GIT_FORBIDDEN_FLAGS.some(f => a === f || a.startsWith(`${f}=`) || (f.length === 2 && f[0] === '-' && f[1] !== '-' && a.startsWith(f))))) return false
  const sub = args[0] ?? ''
  if (!GIT_RO_SUBS.has(sub)) return false
  if (sub === 'stash') return args[1] === 'list'
  if (sub === 'tag') return args.slice(1).every(a => a === '-l' || a === '--list' || a.startsWith('--list='))
  if (sub === 'remote') return args.slice(1).every(a => a === '-v' || a === '--verbose')
  if (sub === 'branch') return args.slice(1).every(a => a.startsWith('-') && !GIT_WRITE_FLAGS.has(a) && !(a.startsWith('--') && [...GIT_WRITE_FLAGS].some(f => f.startsWith('--') && a.startsWith(`${f}=`))) && !/^-[dDmMcCu]/.test(a) && !/^-[arvl]+[dDmMcCu]/.test(a))
  return true
}

const isReadOnlyPip = (args: readonly string[]): boolean => PIP_RO_SUBS.has(args[0] ?? '') && (args[0] !== 'config' || args[1] === 'list' || args[1] === 'get' || args[1] === 'debug')

function analyzeSegment(segment: RawSegment): ShellSegmentAnalysis {
  const base = { text: segment.text, executable: undefined, args: [] as readonly string[] }
  if (segment.tokens.some(t => t.expanded)) return { ...base, verdict: 'unresolved', reason: `unquoted expansion in \`${segment.text}\`` }
  let i = 0
  while (i < segment.tokens.length) {
    const m = segment.tokens[i]!.value.match(/^([A-Za-z_][A-Za-z0-9_]*)=/)
    if (!m) break
    const name = m[1] ?? ''
    if (HIJACK_ENV.some(e => name === e || name.startsWith(e))) return { ...base, verdict: 'unsafe', reason: `${name} assignment changes which binary runs` }
    if (!STRIPPABLE_ENV.has(name)) return { ...base, verdict: 'unsafe', reason: `unrecognized environment assignment ${name}` }
    i += 1
  }
  const execTok = segment.tokens[i]
  if (!execTok) return { ...base, verdict: 'unsafe', reason: `no command in \`${segment.text}\`` }
  const executable = execTok.value.toLowerCase(), args = segment.tokens.slice(i + 1).map(t => t.value), resolved = { text: segment.text, executable, args }
  if (UNRESOLVABLE_BUILTINS.has(executable)) return { ...resolved, verdict: 'unresolved', reason: `\`${executable}\` runs a command built at runtime` }
  if (executable.includes('/')) return { ...resolved, verdict: 'unsafe', reason: `path-qualified executable \`${execTok.value}\`` }
  return isReadOnlyInvocation(executable, args) ? { ...resolved, verdict: 'safe', reason: undefined } : { ...resolved, verdict: 'unsafe', reason: `\`${segment.text}\` is not a known read-only invocation` }
}

function splitSegments(command: string): SplitResult {
  const segments: RawSegment[] = []
  let tokens: Token[] = [], segStart = 0, tokVal = '', tokStarted = false, tokExpanded = false, i = 0
  const endTok = (): void => { if (tokStarted) tokens.push({ value: tokVal, expanded: tokExpanded }); tokVal = ''; tokStarted = false; tokExpanded = false }
  const endSeg = (end: number): void => { endTok(); if (tokens.length) segments.push({ text: command.slice(segStart, end).trim(), tokens }); tokens = [] }
  while (i < command.length) {
    const ch = command[i]!
    if (ch === "'") {
      const close = command.indexOf("'", i + 1)
      if (close < 0) return { kind: 'unresolved', reason: 'unterminated single quote' }
      tokStarted = true; tokVal += command.slice(i + 1, close); i = close + 1; continue
    }
    if (ch === '"') {
      const s = scanDoubleQuoted(command, i)
      if (s.kind !== 'ok') return s
      tokStarted = true; tokVal += s.value; tokExpanded = tokExpanded || s.expanded; i = s.next; continue
    }
    if (ch === '\\') {
      const next = command[i + 1]
      if (next === undefined) return { kind: 'unresolved', reason: 'trailing backslash' }
      if (next !== '\n') { tokStarted = true; tokVal += next }
      i += 2; continue
    }
    if (ch === '`') return { kind: 'unresolved', reason: 'backtick command substitution' }
    if (ch === '(' || ch === ')') return { kind: 'unresolved', reason: 'subshell or substitution grouping' }
    if (ch === '$') {
      if (command[i + 1] === '(') return { kind: 'unresolved', reason: 'command substitution' }
      tokStarted = true; tokExpanded = true; tokVal += ch; i += 1; continue
    }
    if (ch === '<' || ch === '>') {
      if (command[i + 1] === '(') return { kind: 'unresolved', reason: 'process substitution' }
      if (ch === '<' && command[i + 1] === '<') return { kind: 'unresolved', reason: 'heredoc' }
      return { kind: 'unsafe', reason: 'redirection' }
    }
    if (ch === '\n' || ch === ';') { endSeg(i); i += 1; segStart = i; continue }
    if (ch === '&') { if (command[i + 1] === '>') return { kind: 'unsafe', reason: 'redirection' }; endSeg(i); i += command[i + 1] === '&' ? 2 : 1; segStart = i; continue }
    if (ch === '|') { endSeg(i); i += command[i + 1] === '|' || command[i + 1] === '&' ? 2 : 1; segStart = i; continue }
    if (ch === ' ' || ch === '\t' || ch === '\r') { endTok(); i += 1; continue }
    tokStarted = true; tokVal += ch; i += 1
  }
  endSeg(command.length)
  return { kind: 'ok', segments }
}

function scanDoubleQuoted(command: string, start: number): { readonly kind: 'ok'; readonly value: string; readonly expanded: boolean; readonly next: number } | { readonly kind: 'unresolved'; readonly reason: string } {
  let value = '', expanded = false, i = start + 1
  while (i < command.length) {
    const ch = command[i]!
    if (ch === '"') return { kind: 'ok', value, expanded, next: i + 1 }
    if (ch === '\\') { const next = command[i + 1]; if (next === undefined) return { kind: 'unresolved', reason: 'trailing backslash' }; value += next; i += 2; continue }
    if (ch === '`') return { kind: 'unresolved', reason: 'backtick command substitution' }
    if (ch === '$') { if (command[i + 1] === '(') return { kind: 'unresolved', reason: 'command substitution' }; expanded = true }
    value += ch; i += 1
  }
  return { kind: 'unresolved', reason: 'unterminated double quote' }
}
