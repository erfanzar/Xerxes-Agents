// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface RemoteAttachAddress { socketPath: string; projectDir: string; version?: string; buildId?: string }

/** Read-only: resolve the host's existing global daemon, never install or start one. */
export function remoteAttachProgram(workspacePath: string, sessions = false): string {
  return `
const { connect } = await import('node:net'), { createHash } = await import('node:crypto'), { homedir } = await import('node:os');
const { join, resolve } = await import('node:path'), { realpathSync } = await import('node:fs'), { execFileSync } = await import('node:child_process');
const ov = (process.env.XERXES_HOME || '').trim();
const home = ov === '~' ? homedir() : ov.startsWith('~/') || ov.startsWith('~\\\\') ? resolve(homedir(), ov.slice(2)) : ov ? resolve(ov) : join(homedir(), '.xerxes');
const socketPath = (process.env.XERXES_DAEMON_SOCKET || '').trim() || join(home, 'daemon', 'global-' + createHash('sha256').update(home, 'utf8').digest('hex').slice(0, 16) + '.sock');
let projectDir = resolve(${JSON.stringify(workspacePath)});
try { const r = execFileSync('git', ['-C', projectDir, 'rev-parse', '--show-toplevel'], { encoding:'utf8', stdio:['ignore','pipe','ignore'], timeout:2000 }).trim(); if (r) projectDir = realpathSync(r); }
catch { try { projectDir = realpathSync(projectDir); } catch {} }
const socket = connect(socketPath), results = new Map();
let buffer = '', bytes = 0, finished = false;
const finish = (msg, fail = false) => { if (finished) return; finished = true; clearTimeout(timer); socket.destroy(); if (fail) { console.error(msg); process.exitCode = 1; } else console.log(msg); };
const timer = setTimeout(() => finish('Remote read-only probe timed out.', true), 8000);
const request = (id, method, params) => socket.write(JSON.stringify({ jsonrpc:'2.0', id, method, params:{ ...params, project_dir:projectDir } }) + '\\n');
const cleanMs = v => typeof v === 'number' && Number.isFinite(v) && v > 0 ? (v > 1e11 ? Math.round(v) : Math.round(v * 1000)) : (typeof v === 'string' && v.trim() && Number.isFinite(Date.parse(v)) && Date.parse(v) > 0 ? Date.parse(v) : undefined);
const cleanProv = row => {
  const b = (row.acp_binding && typeof row.acp_binding === 'object') ? row.acp_binding : (row.saved_acp_binding && typeof row.saved_acp_binding === 'object') ? row.saved_acp_binding : null;
  if (b && String(b.transport || '').toLowerCase() === 'native') return undefined;
  const raw = (b && (b.provider || b.agent_id)) || row.acp_provider || row.acp_agent_id || '';
  if (typeof raw !== 'string') return undefined;
  const c = raw.trim().toLowerCase();
  return c && c !== 'xerxes' && /^[a-z0-9._-]{1,64}$/.test(c) ? c : undefined;
};
const cleanSessions = val => (Array.isArray(val) ? val : []).slice(0, 200).flatMap(row => {
  if (!row || typeof row !== 'object' || (row.kind || row.session_kind || 'main') !== 'main') return [];
  const id = row.id || row.session_id;
  if (typeof id !== 'string' || !/^[a-zA-Z0-9_-]{1,256}$/.test(id) || typeof row.cwd !== 'string' || !row.cwd.startsWith('/') || row.cwd.length > 4096 || /[\\x00-\\x1f\\x7f]/.test(row.cwd)) return [];
  const provider = cleanProv(row), turnStartedAt = cleanMs((row.inflight && typeof row.inflight === 'object' ? row.inflight.started_at : undefined) ?? row.turn_started_at);
  const activeAt = cleanMs(row.updated_at ?? row.last_active), branch = typeof row.branch === 'string' && row.branch.trim() && row.branch.length <= 200 && !/[\\x00-\\x1f\\x7f]/.test(row.branch) ? row.branch.trim() : undefined;
  return [{ id, cwd:row.cwd, title:typeof row.title === 'string' ? row.title.replace(/[\\x00-\\x1f\\x7f]/g, ' ').slice(0, 512) : '', status:row.active_turn_id || row.status === 'working' || row.status === 'acting' ? 'working' : row.status === 'failed' ? 'failed' : 'idle', ...(provider ? { provider } : {}), ...(turnStartedAt !== undefined ? { turnStartedAt } : {}), ...(activeAt !== undefined ? { activeAt } : {}), ...(branch ? { branch } : {}) }];
});
socket.on('connect', () => request(1, 'runtime.status', {}));
socket.on('error', e => finish(e.code === 'ENOENT' || e.code === 'ECONNREFUSED' ? 'XERXES_REMOTE_MISSING' : 'Remote read-only probe could not connect.', !(e.code === 'ENOENT' || e.code === 'ECONNREFUSED')));
socket.on('end', () => finish('Remote runtime closed its read-only probe before replying.', true));
socket.on('data', chunk => {
  if ((bytes += chunk.length) > 1024 * 1024) return finish('Remote read-only response is too large.', true);
  buffer += chunk.toString();
  for (let nl; (nl = buffer.indexOf('\\n')) >= 0;) {
    const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1);
    let f; try { f = JSON.parse(line); } catch { return finish('Invalid remote read-only response.', true); }
    if (!f || typeof f !== 'object' || Array.isArray(f)) return finish('Invalid remote read-only response.', true);
    if (![1,2,3].includes(f.id) || results.has(f.id)) continue;
    if (f.error || !f.result || typeof f.result !== 'object' || Array.isArray(f.result) || f.result.ok === false) return finish('Remote runtime rejected its read-only probe.', true);
    results.set(f.id, f.result);
    if (f.id === 1) {
      if (!${JSON.stringify(sessions)}) return finish('XERXES_REMOTE_ATTACH ' + JSON.stringify({ socketPath, projectDir, version:f.result.daemon_version, buildId:f.result.daemon_build_id }));
      request(2, 'session.list', { kind:'main', scope:'global', limit:60 }); request(3, 'session.active_list', { history_limit:0 });
    }
    if (results.size === 3) {
      const s = results.get(1);
      return finish('XERXES_REMOTE_ATTACH ' + JSON.stringify({ socketPath, projectDir, version:s.daemon_version, buildId:s.daemon_build_id }) + '\\nXERXES_REMOTE_SESSIONS ' + JSON.stringify({ saved:cleanSessions(results.get(2).sessions), live:cleanSessions(results.get(3).sessions) }));
    }
  }
});`
}

export function remoteAttachAddress(output: string): RemoteAttachAddress | null {
  const lines = output.split('\n'), matches = lines.filter(l => l.startsWith('XERXES_REMOTE_ATTACH '))
  if (!matches.length && lines.includes('XERXES_REMOTE_MISSING')) return null
  if (matches.length !== 1 || lines.includes('XERXES_REMOTE_MISSING')) throw new Error('Remote attach probe did not return a valid status')
  const value: unknown = JSON.parse(matches[0]!.slice('XERXES_REMOTE_ATTACH '.length))
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid remote attach address')
  const r = value as Record<string, unknown>
  if (typeof r.socketPath !== 'string' || !r.socketPath.startsWith('/') || r.socketPath.length > 4096 || /[:\x00-\x1f\x7f]/.test(r.socketPath)
    || typeof r.projectDir !== 'string' || !r.projectDir.startsWith('/') || r.projectDir.length > 4096 || /[\x00-\x1f\x7f]/.test(r.projectDir)
    || (r.version !== undefined && (typeof r.version !== 'string' || !/^[a-zA-Z0-9.+_-]{1,100}$/.test(r.version)))
    || (r.buildId !== undefined && (typeof r.buildId !== 'string' || !/^[a-zA-Z0-9.+_-]{1,128}$/.test(r.buildId)))) {
    throw new Error('Invalid remote attach address')
  }
  return {
    socketPath: r.socketPath, projectDir: r.projectDir,
    ...(typeof r.version === 'string' ? { version: r.version } : {}),
    ...(typeof r.buildId === 'string' ? { buildId: r.buildId } : {}),
  }
}
