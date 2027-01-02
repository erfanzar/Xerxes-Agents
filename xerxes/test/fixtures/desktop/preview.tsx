// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Isolated desktop stress fixture. Never imported by the production entry. */
import { FACTORY_STEPS, factoryJob, factoryRows, largeDiff, type FactoryStep } from './factoryJob.js'
import { connectedHost, connectedReply } from './connectedHost.js'
import { workingBackground, workingBoard, workingContext, workingFiles, workingMonitors, workingOutputs, workingSwarm, drawnTerminal, workingTerminal, workingUsage } from './workingSession.js'
import { createRoot } from 'react-dom/client'
import { useSyncExternalStore } from 'react'
import { isStyleChoice, restoreAppearance, saveAppearance } from '../../../src/desktop/renderer/appearance.js'
import { parseUnifiedDiff } from '../../../src/workspace/gitDiff.js'
import { applyBackdrop, loadBackdrop } from '../../../src/desktop/renderer/backdrop.js'
import { Shell } from '../../../src/desktop/renderer/App.js'
import { BlockBuilder, blocksFromStoredMessages } from '../../../src/desktop/renderer/blocks.js'
import { foldAgentEvent } from '../../../src/desktop/renderer/agentEvents.js'
import { store, type Snapshot } from '../../../src/desktop/renderer/store.js'
import type { DaemonEvent, TerminalDetail, XerxesBridge } from '../../../src/desktop/renderer/types.js'

const fixtureDiff = `@@ -14,17 +14,26 @@ export class SessionReconnectController {
   private attempts = 0
   private timer: Timer | undefined

-  async reconnect(): Promise<void> {
-    this.attempts += 1
-    await this.transport.open()
+  /** Reopens the saved session. A cancelled attempt never replaces it. */
+  async reconnect(signal: AbortSignal): Promise<ReconnectResult> {
+    const attempt = ++this.attempts
+    const saved = await this.store.read(this.sessionId)
+    if (!saved) return { kind: 'missing' }
+    await this.transport.open({ signal, resume: saved.cursor })
+    if (signal.aborted) return { kind: 'cancelled', attempt }
+    this.attempts = 0
+    return { kind: 'restored', cursor: saved.cursor }
   }

   dispose(): void {
     clearTimeout(this.timer)
-    this.transport.close()
+    this.timer = undefined
+    void this.transport.close()
   }
@@ -58,6 +67,9 @@ function backoff(attempt: number): number {
   const base = Math.min(30_000, 250 * 2 ** attempt)
+  // Spread retries so a daemon restart is not met by every window at once.
+  const jitter = Math.random() * base * 0.2
-  return base
+  return base + jitter
 }`
const fixtureDiffLines = parseUnifiedDiff(fixtureDiff.split('\n').map(line => line || ' ').join('\n')).lines


// A running sub-agent with a whole saved conversation (agent-0, first in the
// Activity rail): replies, reasoning, commands, an edit and a failed test.
// Opening it subscribes to live events; a few more steps then stream in.
const fixtureListeners=new Set<(event:DaemonEvent)=>void>()
let artifactRevision=1
const fixtureArtifact=()=>({id:'planfix001',title:'Plan: grouped usage',kind:'markdown',size:64,created_at:'',updated_at:'',pinned:false,version:artifactRevision,content:`# Artifact revision ${artifactRevision}`})
const fixtureAgentId='agent-0'
let fixtureAgentStep=0
const agentSay=(content:string,thinking?:string)=>({id:`${fixtureAgentStep++}:message`,messages:[{role:'assistant',content}],executions:[],thinking:thinking?[thinking]:[]})
const agentCall=(id:string,name:string,args:unknown,result?:string,ms=400)=>({id:`${fixtureAgentStep++}:tool:0`,messages:[{role:'assistant',content:'',tool_calls:[{id,type:'function',function:{name,arguments:JSON.stringify(args)}}]},...(result===undefined?[]:[{role:'tool',tool_call_id:id,content:result}])],executions:[{toolCallId:id,name,durationMs:ms}],thinking:[]})
const fixtureAgentActions:Array<{id:string;messages:unknown[];executions:unknown[];thinking:unknown[]}>=[
  {id:`${fixtureAgentStep++}:message`,messages:[{role:'user',content:'Inspect transport cancellation and reconnect behavior. Fix the reconnect path if it drops the saved session.'}],executions:[],thinking:[]},
  agentSay('I’ll start by reading the reconnect controller and its tests.','The task is about cancellation dropping the saved session. First find where reconnect resolves the session id.'),
  agentCall('ag-grep','exec_command',{cmd:'rg',args:['-n','resumeSession','src/runtime/transport']},JSON.stringify({command:['rg','-n','resumeSession','src/runtime/transport'],stdout:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts:14:  if (retry.ready) resumeSession(session.id)\n',stderr:'',exitCode:0,cwd})),
  agentCall('ag-read','ReadFile',{file_path:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts'},'export async function reconnect(signal: AbortSignal) {\n  const connection = await connect({ signal });\n  return connection;\n}\n',120),
  agentSay('`reconnect` returns before the session is restored, so a cancelled retry loses it. I’ll keep the session id across the retry.','Edit the controller so the session id is passed through, then run the recovery tests.'),
  agentCall('ag-edit','FileEditTool',{file_path:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts',old_string:'  const connection = await connect({ signal });\n  return connection;',new_string:'  const connection = await connect({ signal, sessionId });\n  if (connection.ready) await resumeSession(sessionId);\n  return connection;'},'Applied 1 replacement(s) to src/runtime/transport/connections/recovery/session-reconnect-controller.ts.',80),
  agentCall('ag-test','exec_command',{cmd:'bun',args:['test','src/runtime/transport/connections/recovery']},JSON.stringify({command:['bun','test','src/runtime/transport/connections/recovery'],stdout:'(fail) reconnect > keeps the saved session after cancel\n\n 7 pass\n 1 fail\n',stderr:'error: expect(received).toBe(expected)\nExpected: "session-0"\nReceived: undefined\n',exitCode:1,cwd}),2300),
  agentSay('One test still fails: `sessionId` is not in scope inside `reconnect`. I’ll add it as a parameter and run the suite again.'),
]
const fixtureAgentHistory=()=>({actions:[...fixtureAgentActions],has_more:false,before:null,total_actions:fixtureAgentActions.length})
const emitAgentEvent=(type:string,payload:Record<string,unknown>)=>{for(const listener of fixtureListeners)listener({type:'subagent_event',payload:{agent_id:fixtureAgentId,title:'Inspect transport cancellation and reconnect behavior',event:{type,payload}}})}
let fixtureAgentLive=false
const startFixtureAgentLive=()=>{
  if(fixtureAgentLive)return
  fixtureAgentLive=true
  const think='The parameter is missing; thread it from the caller.', reply='Adding `sessionId` to `reconnect` and re-running the recovery suite.'
  const args={cmd:'bun',args:['test','src/runtime/transport/connections/recovery']}
  setTimeout(()=>{emitAgentEvent('think_part',{think});emitAgentEvent('text_part',{text:reply,text_full:reply});fixtureAgentActions.push(agentSay(reply,think))},900)
  setTimeout(()=>{emitAgentEvent('tool_call',{id:'ag-rerun',name:'exec_command',arguments:'bun test …',arguments_full:JSON.stringify(args)});fixtureAgentActions.push(agentCall('ag-rerun','exec_command',args))},1800)
}

const patch = (value: Partial<Snapshot>) => { const port = store as unknown as { patch(value: Partial<Snapshot>): void; builder: { reset(blocks: Snapshot['blocks']): void }; turnCount: number }; if(value.blocks) port.builder.reset(value.blocks); if(value.turnCount !== undefined) port.turnCount=value.turnCount; port.patch(value) }
let fixtureFolderAttempts=0
let fixtureImageAttempts=0
let fixtureWorkMonitor=false
let fixtureCommandError=false
let fixtureAgentError=false
const cwd='/fixture/xerxes-workspace'
const session=(i:number) => ({ id:`session-${i}`,key:`session-${i}`,title:['Review transport cancellation behavior','Improve workspace file navigation','Investigate provider retry handling'][i%3]+` ${i+1}`,status:i===1?'working':i===2?'failed':'idle',age:`${i+1}m`,current:i===0,kind:'main',turns:i%5,messages:2,cwd,untitled:false })
const long='Preserve every runtime integration and saved session. Review cancellation, reconnect behavior, command discovery and deeply nested file paths. Keep navigation available while work is running. '
const skills=Array.from({length:167},(_,i)=>({name:`workspace-review-${String(i+1).padStart(3,'0')}`,description:`Review workspace behavior ${i+1}, including cancellation, keyboard access and saved sessions.`,kind:'skill',source:'fixture',enabled:true}))
let schedules=Array.from({length:12},(_,i)=>({id:`schedule-${i}`,prompt:`Review workspace ${i+1}: ${long}`,schedule:'0 8 * * 1-5',timezone:'UTC',paused:i%3===0,execution_state:'idle',next_run_at:'2026-09-14T08:00:00Z',revision:1}))
const scheduledRuns=Array.from({length:8},(_,i)=>({id:`run-${i}`,ownerSessionId:'session-0',sourceId:'schedule-0',workspace:cwd,kind:i%2===0?'schedule':'terminal',revision:1,unread:true,title:'Review workspace '+(i+1),state:i===0?'running':i%3===0?'failed':'succeeded',startedAt:Date.UTC(2026,8,12-i,8),error:i%3===0?'Provider configuration is missing a model.':null,output:Array.from({length:120},(_,line)=>`  Step ${line+1}: checked workspace state`).join('\n'),outputTruncated:false,exitCode:i%3===0?1:0}))
const base: Partial<Snapshot>={connection:'online',cwd,model:'fixture/model-long-context',currentId:'session-0',sessionKey:'session-0',currentTitle:'Review the desktop workspace',sessions:Array.from({length:40},(_,i)=>session(i)),models:Array.from({length:60},(_,i)=>({id:`fixture/model-${String(i).padStart(2,'0')}-long-context`,provider:'Fixture'})),reasoningEffort:'high',reasoningLevels:['low','medium','high','xhigh'].map(effort=>({effort,label:effort})),permissionMode:'ask',goal:`Objective: ${long.repeat(5)}\nStatus: active\nRounds: 4`,fleet:Array.from({length:8},(_,i)=>({...session(i),id:`agent-${i}`,title:['Inspect transport cancellation and reconnect behavior','Review session persistence across workspace changes','Audit file navigation and deeply nested project paths','Verify model selection and effort menu keyboard access','Check the composer with a long multiline draft','Inspect streaming and recoverable provider errors','Review settings and onboarding affordances','Check the large diff and code review gutters'][i]!,kind:'subagent',turns:0,status:i<3?'working':'done',age:''})),commands:[{name:'help',description:'Show available commands'},{name:'goal',description:'Manage the task objective'},{name:'skill',description:'Run a workspace skill'}],turnCount:4,contextTokens:62100,contextMax:262144,llmSteps:24,toolSteps:48,llmDurationMs:465000,toolDurationMs:170000,ttftMs:5900,tokensPerSecond:99.6,cacheHitRate:0.5,inputTokens:123000,daemonWarning:null,noWorkspace:false,changes:[{path:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts',adds:24,dels:8,isNew:false,hunks:[],turn:4},{path:'src/desktop/layout.ts',adds:1,dels:0,isNew:true,hunks:[],turn:4}]}
const fixtureImage = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAQCAAAAABSayKFAAAAMElEQVR42mOQU9E2tLBz9Q6KiE/NLqqob+2ZNHP+0jWbdu4/dubyzQfPGEYVjCQFAOTZBBBEiOEqAAAAAElFTkSuQmCC'
let imageAttempts = 0
const blocks: Snapshot['blocks']=[{kind:'user',id:1,text:long+'\n\n'+long+'\n\nConfirm the result with populated states.'},{kind:'agent',id:2,text:'The layout keeps navigation independent of the conversation.\n\nI am checking the following behaviors:\n\n- Persistent sidebar widths\n- Full-width multiline composer\n- File selection and code review\n\n```ts\nconst retry = await transport.reconnect({ signal });\nif (retry.ready) resumeSession(session.id);\n```\n\nAuthentication and certificate errors remain visible.\n\n```mermaid\ngraph LR; A[Plan] --> B[Build]; B --> C{Tests pass?}; C -- yes --> D[Ship]; C -- no --> B\n```\n\nThe cost grows as $O(n^2)$ in the worst case:\n\n$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$\n\n> Quoted note: reconnect must keep the saved session.',streaming:false},{kind:'agent',id:3,text:'Chat media check (synthetic): the capture below opens larger when clicked.\n\n![Gradient capture]('+fixtureImage+')\n\nRead [the Bun docs](https://bun.sh/docs) or https://example.com/guide, and open [the runner](src/streaming/loop.ts:42) in Files.\n\n![Missing file](out/missing.png)',streaming:false}]
blocks.push(
  {kind:'thinking',id:11,text:'Inspecting deeply nested transport code before changing reconnect behavior.',streaming:false},
  {kind:'tools',id:4,running:false,items:[{id:'fixture-exec',verb:'exec_command',name:'exec_command',arg:'sed -n 10,30p src/runtime/transport/connections/recovery/session-reconnect-controller.ts',state:'done',dur:'0.0s',input:JSON.stringify({cmd:'sed',args:['-n','10,30p','src/runtime/transport/connections/recovery/session-reconnect-controller.ts']}),output:JSON.stringify({command:['sed','-n','10,30p','src/runtime/transport/connections/recovery/session-reconnect-controller.ts'],stdout:'export async function reconnect(signal: AbortSignal) {\n  const connection = await connect({ signal });\n  return connection;\n}\n',stderr:'',exitCode:0,cwd})}]},
  {kind:'thinking',id:5,text:'Checking the error path with a deterministic failed operation.',streaming:false},
  {kind:'tools',id:6,running:false,items:[{id:'fixture-failure',verb:'exec_command',name:'exec_command',arg:'bun test transport',state:'failed',dur:'1.2s',input:JSON.stringify({cmd:'bun',args:['test','transport']}),output:JSON.stringify({stdout:'1 test failed\n',stderr:'Expected cancellation to preserve the saved session.\nReceived: session missing\n',exitCode:1,cwd})}]},
  {kind:'checkpoint',id:7,turn:4,adds:25,dels:8}
)
const lines=[{kind:'file',text:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts'},{kind:'hunk',text:'@@ -1,200 +1,200 @@'},...Array.from({length:200},(_,i)=>({kind:i%9===0?'add':i%11===0?'del':'context',text:(i%9===0?'+':i%11===0?'-':' ')+`  const connection${i} = await reconnectSession(session.id, { signal, preserveDraft: true });`,oldLine:i%9===0?undefined:i+1,newLine:i%11===0?undefined:i+1})),{kind:'file',text:'src/desktop/layout.ts'}, {kind:'hunk',text:'@@ -1 +1 @@'}, {kind:'add',text:'+ export const width = 760',newLine:1}]
let fixtureExportDenied=false
let specialistRows=Array.from({length:8},(_,i)=>({id:'reviewer-'+i,description:long,error:''}))
const specialistBodies:Record<string,{content:string;revision:string}>=Object.fromEntries(specialistRows.map(row=>[row.id,{content:'---\nname: '+row.id+'\ndescription: Review workspace changes.\n---\nCheck cancellation and persistence.\n',revision:'revision-1'}]))
let fixturePresets=[{id:'reviewer',name:'Workspace reviewer',description:'Review runtime changes and report verified defects.',trust:'system',is_default:true,manageable:false},{id:'unavailable',name:'Unavailable preset',description:'Exercises a file that becomes unreadable after discovery.',trust:'project',is_default:false,manageable:true}]
const presetBodies:Record<string,string>={reviewer:'# Workspace reviewer\n\nReview runtime changes and report verified defects.'}
let fixtureChannels=[{name:'fixture-gateway',adapter_name:'Fixture',enabled:false},{name:'fixture-denied',adapter_name:'Fixture',enabled:false}]
let fixtureTerminal: TerminalDetail = { id:'fixture-shell',kind:'pty',label:'Review shell',command:'bun test src/runtime/transport/connections/recovery.test.ts',cwd,running:true,startedAt:Date.now(),exitCode:null,outputChars:50,canWrite:true,canInterrupt:true,canKill:true,output:'Ready for input.\n  Whitespace is retained.\n',outputTruncated:false }
const fixtureDeliveries=[{id:'delivery-1',platform:'fixture',recipient:'test-room',state:'uncertain',attempts:1,content:'Saved run output for review.'}]
let monitorRows:Record<string,unknown>[]=[]
let goalRevision=1
let goalEvidence:unknown=undefined
let contextRevision=1
const contextControls=new Map<string,{pinned:boolean;excluded:boolean}>()
let lspRevision=1
const inboxFixture = [
  { id: 'release-brief', kind: 'briefing', priority: 'normal', source_kind: 'main', source_name: 'Xerxes', title: 'Release readiness', body: 'The reconnect fix is ready for review. The cancellation checks passed.', read: false },
  { id: 'migration-choice', kind: 'decision', priority: 'normal', source_kind: 'dot', source_name: 'Release reviewer', title: 'Keep the compatibility shim?', body: 'Two older clients still use the previous session format.', read: false },
  { id: 'build-change', kind: 'alert', priority: 'normal', source_kind: 'watch', source_name: 'Build watch', title: 'The desktop build recovered', body: 'The packaging check passed on retry.', read: true },
].map((item, index) => ({ ...item, created_at: new Date(Date.now() - index * 3_600_000).toISOString() }))
let lspServers=[{name:'typescript',enabled:true,languageId:'typescript',extensions:['.ts','.tsx'],timeoutMs:30000,configuredFields:['command','args']}]
function superagentThreadFixture() {
  const start = Date.now() - 15 * 60_000
  const at = (seconds: number) => new Date(start + seconds * 1000).toISOString()
  const summary = 'Run workspace script: echo "Review package versions" && git log --oneline -12'
  const message = 'Workspace script blocked: package publishing is blocked; use Tier-D propose_risky_action'
  const script = { tool: 'workspace.run', auto: true, confirmed_by: 'You', targets: ['Xerxes-Agents'], summary }
  return {
    ok: true, hostname: 'Fixture Mac', config: { profile: 'claude-code', model: 'opus', effort: 'high' },
    working: true, working_since: start,
    messages: [
      { id: 'initial', role: 'user', text: 'Check the release and the latest changes', at: at(0) },
      { id: 'receipt', role: 'system', text: 'Autopilot did: Run workspace script: git status (on behalf of You)', at: at(10) },
      { id: 'warning', role: 'system', text: `Autopilot needs you: this was not done: ${summary} ${message}`, at: at(695) },
      { id: 'follow-up', role: 'user', text: 'status', at: at(700) },
      { id: 'stop', role: 'system', text: 'Xerxes stopped: it could not reach its model (the model opus on profile claude-code did not answer within Infinity seconds; raise XERXES_HUB_MODEL_TIMEOUT_MS or choose a faster model)', at: at(740) },
    ],
    confirmations: [
      { ...script, id: 'ok', summary: 'Run workspace script: git status', state: 'confirmed', created_at: at(9) },
      { ...script, id: 'blocked', state: 'failed', message, created_at: at(694) },
    ],
    steps: [
      { id: 'intro', kind: 'say', state: 'done', text: 'Checking the workspace and recent changes.', at: at(2) },
      ...Array.from({ length: 14 }, (_, i) => ({ id: 'old-' + i, kind: 'tool', state: 'done', text: 'Running echo', tool: 'workspace_run', at: at(20 + i * 40) })),
      { id: 'new', kind: 'tool', state: 'done', text: 'Reading a task summary', at: at(710) },
      { id: 'current', kind: 'tool', state: 'running', text: 'Listing workspaces', at: at(860) },
    ].map(step => ({ ...step, turn_id: 'check' })),
  }
}
/** Synthetic chat for visual review (`?superagent=rich`): replies, voice, an attachment,
 * settled history, a failure, an open decision card, a live checklist and a running step. */
function richSuperagentFixture() {
  const start = Date.now() - 40 * 60_000
  const at = (seconds: number) => new Date(start + seconds * 1000).toISOString()
  const run = (id: string, summary: string, state: string, extra: Record<string, unknown> = {}) =>
    ({ id, tool: 'workspace.run', targets: ['sample-app'], summary, state, created_at: at(0), ...extra })
  const reply = [
    'Morning. Three things changed overnight:', '',
    '1. **Two pull requests merged**: the settings layout fix and the cache cleanup.',
    '2. The nightly test run passed on the second try. The first try timed out on one network test.',
    '3. The draft release notes are ready for review.', '',
    'Nothing needs you right now.',
  ].join(String.fromCharCode(10))
  return {
    ok: true, hostname: 'Fixture Mac', config: { profile: 'fixture', model: 'sample-model', effort: 'medium' },
    working: true, working_since: start + 1_810_000,
    todos: { revision: 3, items: [
      { id: 't1', content: 'Read the release notes draft', status: 'completed' },
      { id: 't2', content: 'Run the sample test suite', status: 'completed' },
      { id: 't3', content: 'Compare bundle size with the last build', status: 'in_progress' },
      { id: 't4', content: 'Summarize what still needs a decision', status: 'pending' },
    ] },
    messages: [
      { id: 'u1', role: 'user', text: 'Good morning. What changed overnight in sample-app?', at: at(0) },
      { id: 'x1', role: 'xerxes', text: reply, at: at(40) },
      { id: 'u2', role: 'user', text: 'Here is the screenshot from the tester. Does the header look clipped to you?', at: at(300), attachments: [{ id: '0123456789abcdef0123456789abcdef', kind: 'image', name: 'header-screenshot.png' }] },
      { id: 'x2', role: 'xerxes', text: 'Yes. The title is cut off at the right edge below about 700 px wide. The overflow comes from a fixed `min-width` on the toolbar. I can open a task to fix it.', at: at(330) },
      { id: 'r1', role: 'system', text: 'Autopilot did: Run workspace command: bun test (on behalf of You)', at: at(600) },
      { id: 'r2', role: 'system', text: 'Autopilot did: Run workspace command: git log --oneline -5 (on behalf of You)', at: at(640) },
      { id: 'warn', role: 'system', text: 'Xerxes stopped: it could not reach its model (timed out)', at: at(1500) },
      { id: 'u3', role: 'user', text: 'Run the tests and check the bundle size, then tell me if we can ship today.', source: 'voice', at: at(1800) },
    ],
    confirmations: [
      run('ok1', 'Run workspace command: bun test', 'confirmed', { auto: true, confirmed_by: 'You', created_at: at(599) }),
      run('ok2', 'Run workspace command: git log --oneline -5', 'confirmed', { auto: true, confirmed_by: 'You', created_at: at(639) }),
      run('open', 'Run workspace script: bun run build && du -sh dist', 'pending', { requested_by: 'Xerxes', created_at: at(1890), expires_at: new Date(Date.now() + 30 * 60_000).toISOString() }),
    ],
    steps: [
      { id: 's1', kind: 'say', state: 'done', text: 'Running the tests first, then the bundle size.', at: at(1810) },
      { id: 's2', kind: 'tool', state: 'done', text: 'Reading the release notes', at: at(1815) },
      { id: 's3', kind: 'tool', state: 'done', text: 'Running bun test', at: at(1830) },
      { id: 's4', kind: 'tool', state: 'error', text: 'Reading the size report', at: at(1860) },
      { id: 's5', kind: 'tool', state: 'running', text: 'Waiting for your confirmation', at: at(1890) },
    ].map(step => ({ ...step, turn_id: 'ship' })),
  }
}
const workingSession=new URLSearchParams(location.search).get('scenario')==='Working session'
const workingReply=(method:string,params:Record<string,unknown>):unknown=>{switch(method){
  case 'git.status':return{ok:true,repository:{root:cwd,branch:'feat/runtime-fleet-and-verification',detached:false,hasHead:true,upstream:'origin/feat/runtime-fleet-and-verification',ahead:3,behind:0,staged:[],unstaged:workingFiles,untracked:[],conflicts:[],truncated:false,counts:{staged:0,unstaged:workingFiles.length,untracked:0,conflicts:0},lines:{added:48210,removed:19764}}}
  case 'swarm.status':return workingSwarm
  case 'swarm.board':return workingBoard
  case 'outputs.list':return workingOutputs(cwd)
  case 'usage.report':return workingUsage
  case 'background.activity':return workingBackground(cwd)
  case 'monitor.list':return workingMonitors
  case 'context.inspect':return workingContext(params)
  case 'terminal.attach':return{ok:true,data:new URLSearchParams(location.search).has('drawn')?drawnTerminal:workingTerminal,running:true}
  case 'terminal.resize':case 'terminal.detach':return{ok:true}
  default:return undefined
}}
// Each `Context …` scenario shows one state of Context and memory.
const contextSamples:Record<string,Record<string,unknown>>={
  'Context run':{assembled:true,external:false,system_prompt_tokens:28_800,memory_tokens:2_600,tools_tokens:15_700,messages_tokens:112_700,tool_result_tokens:74_500,run_tokens:18_300,summary_count:14,compact_at_tokens:220_000,total_tokens:157_200,context_limit:262_100},
  'Context full':{assembled:true,external:false,system_prompt_tokens:28_800,memory_tokens:2_600,tools_tokens:15_700,messages_tokens:191_400,tool_result_tokens:120_000,summary_count:1,compact_at_tokens:240_000,total_tokens:235_900,context_limit:262_100},
  'Context no limit':{assembled:true,external:false,system_prompt_tokens:30_400,memory_tokens:3_200,tools_tokens:16_000,messages_tokens:113_600,tool_result_tokens:70_000,summary_count:14,compact_at_tokens:0,total_tokens:160_000,context_limit:0},
  'Context restart':{assembled:false,external:false,system_prompt_tokens:0,memory_tokens:0,tools_tokens:0,messages_tokens:113_400,tool_result_tokens:70_000,summary_count:14,compact_at_tokens:0,total_tokens:113_400,context_limit:262_100},
  'Context external':{assembled:false,external:true,system_prompt_tokens:0,memory_tokens:0,tools_tokens:0,messages_tokens:40_000,tool_result_tokens:0,summary_count:0,compact_at_tokens:0,total_tokens:88_000,context_limit:200_000},
}
let fixtureContext:Record<string,unknown>|null=null
const bridge: XerxesBridge={
  async imageData({ path }) {
    return path.endsWith('missing.png') && ++imageAttempts > 1
      ? { ok: true, url: fixtureImage }
      : { ok: false, error: 'File not found' }
  },
  onEvent:handler=>{fixtureListeners.add(handler);return()=>{fixtureListeners.delete(handler)}},async call<T>(method:string,params:Record<string,unknown>={}) {
  let result:unknown={ok:false,error:`Fixture does not implement ${method}`}
  if(workingSession){const reply=workingReply(method,params);if(reply!==undefined)return reply as T}
  if(method==='complete') {const query=String(params.text||'');result={completions:query.startsWith('./') ? [{label:'src/',value:'./src/',meta:'dir'},{label:'session-reconnect-controller.ts',value:'./src/runtime/transport/connections/recovery/session-reconnect-controller.ts',meta:'file'},{label:'unavailable.txt',value:'./unavailable.txt',meta:'file'}] : skills.filter(s=>s.name.includes(query.replace('/skill ','').replace('/',''))).map(s=>({label:s.name,value:`/skill ${s.name}`,meta:s.description}))}}
  else if (method === 'superagent.open') result = new URLSearchParams(location.search).get('superagent') === 'rich' ? richSuperagentFixture() : superagentThreadFixture()
  else if (method === 'superagent.list') {
    result = params.kind === 'inbox'
      ? { ok: true, items: inboxFixture, unread_count: inboxFixture.filter(item => !item.read).length }
      : { ok: true, [params.kind === 'memory' ? 'entries' : String(params.kind)]: [] }
  }
  else if (method === 'superagent.control' && typeof params.inbox_read === 'string') {
    for (const item of inboxFixture) if (params.inbox_read === 'all' || params.inbox_read === item.id) item.read = true
    result = { ok: true, unread_count: inboxFixture.filter(item => !item.read).length }
  }
  else if(method==='monitor.list')result={ok:true,monitors:monitorRows}
  else if(method==='monitor.sources')result={ok:true,webhooks:[{name:'build-events'}]}
  else if(method==='monitor.create'){
    const kind=String(params.source_kind||'terminal');const source=kind==='file'?{kind,path:params.file_path,workspace:cwd}:kind==='websocket'?{kind,url:params.websocket_url}:kind==='webhook'?{kind,name:params.webhook_name}:{kind,terminalId:params.terminal_id}
    const row={id:'watch-'+monitorRows.length,terminalId:String(params.terminal_id||''),match:String(params.match||''),state:'watching',trigger:params.trigger,source,expiresAt:Date.now()+3600000,stopAction:'stop-watch',events:[{text:'Source attached; waiting for a match.'}],...(params.react?{reactionHealth:{state:'waiting',attempts:0,maxReactions:params.max_reactions,policy:{revision:'1',maxReactions:params.max_reactions,maxDurationMs:Number(params.reaction_timeout_seconds)*1000,maxTotalTokens:params.max_total_tokens??null}}}:{})};monitorRows.push(row);result={ok:true,monitor:row}
  }
  else if(method==='monitor.inspect'||method==='monitor.stop'||method==='monitor.update'){
    const row=monitorRows.find(row=>row.id===params.monitor_id)
    if(!row)result={ok:false,error:'Monitor unavailable'}
    else if(method==='monitor.update'&&params.max_reactions===9)result={ok:false,error:'Fixture policy revision changed; refresh and retry.'}
    else{if(method==='monitor.stop'){row.state='stopped';row.stopAction=null}if(method==='monitor.update')row.reactionHealth={state:'waiting',attempts:0,maxReactions:params.max_reactions,policy:{revision:'2',maxReactions:params.max_reactions,maxDurationMs:Number(params.reaction_timeout_seconds)*1000,maxTotalTokens:params.max_total_tokens}};result={ok:true,monitor:row}}
  }
  else if(method==='goal.inspect'||method==='goal.decision') {
    if(method==='goal.decision'&&(params.session_key!==undefined||params.revision!==goalRevision||params.session_id!=='session-0'||params.goal_id!=='fixture-goal')) result={ok:false,error:'The goal changed. Refresh and review it again.'}
    else if(method==='goal.decision'&&String(params.summary).includes('reject')) result={ok:false,error:'Fixture decision rejected.'}
    else {
      if(method==='goal.decision'){goalRevision++;goalEvidence={kind:'user-decision',decisionId:'fixture-decision',summary:String(params.summary),recordedAt:Date.now()}}
      result={ok:true,session_id:'session-0',goal:{id:'fixture-goal',revision:goalRevision,objective:long,phase:'active',roundsStarted:4,maxGoalRounds:20,currentMilestone:'Verify the work before accepting it.',criteria:[{id:'tests',description:'Preserve session isolation and verify cancellation.',...(goalEvidence?{evidence:goalEvidence}:{})}]},token_usage:{inputTokens:1000,outputTokens:200,measuredCalls:2,settledCalls:2,pendingCalls:0,complete:true},continuation:null}
    }
  }
  else if(method==='context.inspect'&&fixtureContext) result=workingContext(params)
  else if(method==='context.inspect') {
    const section=String(params.section||'instructions'), offset=Number(params.offset||0)
    result={ok:true,generation:'context-'+contextRevision,controls_revision:contextRevision,note:'Fixture context; no provider request.',section,offset,next_offset:offset===0?20:null,sections:['instructions','memory','conversation','tools','compaction'].map(id=>({id,count:21,available:true,estimated_tokens:2300,provenance:'Saved session'})),entries:Array.from({length:offset===0?20:1},(_,i)=>({index:offset+i,title:'Source '+(offset+i+1),text:'Preserve source line breaks.\nThis is a retained context excerpt.',truncated:false,estimated_tokens:100,...(section==='memory'?{control:{scope:'project',path:'notes-'+(offset+i)+'.md',...(contextControls.get('notes-'+(offset+i)+'.md')||{pinned:false,excluded:false})}}:{})}))}
  }
  else if(method==='context.control') {
    if(params.path==='notes-1.md') result={ok:false,error:'Context changed; refresh before changing controls.'}
    else {const key=String(params.path),previous=contextControls.get(key)||{pinned:false,excluded:false};contextControls.set(key,{pinned:params.action==='pin'?true:params.action==='unpin'||params.action==='exclude'?false:previous.pinned,excluded:params.action==='exclude'?true:params.action==='include'||params.action==='pin'?false:previous.excluded});contextRevision++;result={ok:true,revision:contextRevision,applies_next_turn:true}}
  }
  else if(method==='lsp.settings.get') result={ok:true,revision:String(lspRevision),servers:lspServers,warnings:[]}
  else if(method==='lsp.release') result={ok:true,message:'Host released; the next request starts it lazily.'}
  else if(method==='lsp.settings.save') {
    const changes=params.changes as Record<string,unknown>|undefined
    if(params.revision!==String(lspRevision)) result={ok:false,error:'Settings changed; reload before saving.'}
    else if(changes?.command==='reject') result={ok:false,error:'Fixture rejected executable; correct it and retry.'}
    else {
      if(params.action==='remove') lspServers=lspServers.filter(row=>row.name!==params.name)
      else {
        const next={name:String(params.name),enabled:changes?.enabled===true,languageId:String(changes?.languageId),extensions:changes?.extensions as string[],timeoutMs:Number(changes?.timeoutMs),configuredFields:['command']}
        lspServers=params.action==='create'?[...lspServers,next]:lspServers.map(row=>row.name===params.name?next:row)
      }
      lspRevision++;result={ok:true,revision:String(lspRevision),servers:lspServers,warnings:[]}
    }
  }
  else if(method==='reasoning_levels')result={levels:['low','medium','high','xhigh'].map(effort=>({effort,description:effort+' reasoning'})),current:store.getSnapshot().reasoningEffort}
  else if(method==='provider_list' && params.for_model_selection)result={ok:true,profiles:[
    {name:'local',label:'Local',provider:'openai',model:'fixture/model-long-context',active:true},
    {name:'review',label:'Code review',provider:'openrouter',model:'fixture/review-model',active:false},
  ]}
  else if(method==='fetch_models' && params.profile_name)result={ok:true,
    models:[params.profile_name==='local'?'fixture/model-long-context':'fixture/review-model','shared'],
    catalog:[{id:'shared',display_name:'Shared model'},{id:'fixture/model-long-context',display_name:'Long context'}]}
  else if(method==='set_model')result=params.provider_profile==='review' && params.session_only===true && params.model==='shared'
    ?{ok:true,model:'shared'}:{ok:false,error:'Wrong profile or model'}
  else if(method==='acp.agents')result={ok:true,agents:[
    {id:'claude-code',name:'Claude Code',provider:'claude-code',transport:'claude-stream-json',available:true},
    {id:'codex',name:'Codex',provider:'codex',transport:'acp',available:true},
    {id:'antigravity',name:'Antigravity',provider:'antigravity',transport:'acp',available:true,...(params.include_models ? {models:[{id:'fast',name:'Fast model'}]} : {})},
  ],active:null}
  else if(method==='acp.connect' && params.agent_id==='antigravity')result={ok:true,binding:{
    session_id:'session-0',agent_id:'antigravity',name:'Antigravity',provider:'antigravity',transport:'acp',connected:true,cwd,
    current_model:'standard',models:[{id:'standard',name:'Standard model'},{id:'fast',name:'Fast model'}],
  }}
  else if(method==='acp.set_model' && params.model_id==='fast')result={ok:true}
  else if(method==='acp.disconnect')result={ok:true,disconnected:true}
  else if(method==='provider_list')result={ok:true,profiles:[{name:'Workspace review provider with a long descriptive name',provider:'openai',model:'fixture/model-long-context',active:true},{name:'Secondary development provider',provider:'openai',model:'fixture/review-model',active:false}]}
  else if(method==='provider_types')result={ok:true,types:[{name:'openai',base_url:'https://api.openai.com/v1',api_key_env:'OPENAI_API_KEY'}]}
  else if(method==='capabilities.list') result={skills,tools:[],plugins:[]}
  else if(method==='capabilities.inspect') result={name:params.name,description:long,instructions:'# Workspace review\n\n'+long}
  else if(method==='workspace.filePreview'){await new Promise(resolve=>setTimeout(resolve,String(params.path).includes('unavailable')?100:700));if(String(params.path).includes('unavailable'))result={ok:false,error:'Fixture file cannot be read. Choose another file.'};else result={ok:true,path:params.path,content:Array.from({length:240},(_,i)=>`export const recoveryStep${i + 1} = async (session: Session) => resumeSession(session.id);`).join('\n'),truncated:false}}
  else if(method==='workspace.list')result={ok:true,inventory:{records:[{id:'managed-1',path:'/fixture/isolated/task',branch:'task/review',taskId:'session-0'}]}}
  else if(method==='workspace.inspect')result={ok:true,review:{id:'managed-1',path:'/fixture/isolated/task',branch:'task/review',taskId:'session-0',reviewId:'review-1',base:'base-sha',head:'head-sha',status:'ready',diff:'diff --git a/src/check.ts b/src/check.ts\n--- a/src/check.ts\n+++ b/src/check.ts\n@@ -1 +1 @@\n-export const value = false\n+export const value = true\n'}}
  else if(method==='workspace.checkApply')result={ok:true,check:{reviewId:'review-1',canApply:true,destination:cwd,destinationState:'a'.repeat(64)}}
  else if(method==='workspace.apply')result={ok:false,error:'Destination changed since the check; review and check again.'}
  else if(method==='workspace.integrations')result={ok:true,inventory:{records:[{id:'integration-1',backupPath:'/fixture/backups/one',destination:cwd,status:'needs-recovery',paths:['src/check.ts']}]}}
  else if(method==='workspace.integration.inspect')result={ok:true,inspection:{id:'integration-1',files:[{path:'src/check.ts',action:'conflict',reason:'Concurrent edit will be preserved.'}]}}
  else if(method==='workspace.recover')result={ok:true,recovery:{id:'integration-1',status:'needs-recovery',conflicts:['src/check.ts']}}
  else if(method==='workspace.diff')result={kind:'diff',diff:{lines,untracked:[]}}
  else if(method==='background.activity')result={rows:fixtureWorkMonitor?[{id:'fixture-shell',kind:'shell',title:'env CHECK_MODE=full '+Array.from({length:40},(_,i)=>`--completed-xml .cache/results/verification-pass-${i}.xml`).join(' ')+' bun test',state:'running',detail:cwd,startedAt:Date.now()-320000},...Array.from({length:36},(_,i)=>({id:'old-'+i,kind:'shell',title:'bun test previous-'+i,state:i%2?'failed':'completed',detail:cwd}))]:new URLSearchParams(location.search).get('scenario')==='Background history'?[{id:'live-watch',kind:'watcher',title:'Watch source changes',state:'watching',detail:'README.md'},...Array.from({length:120},(_,i)=>({id:'old-'+i,kind:'shell',title:'Completed validation '+i,state:i%10===0?'failed':'completed',detail:cwd}))]:[]}
  else if(method==='background.status')result={shells:0,watchers:0}
  else if(method==='schedule.deliveries')result={ok:true,deliveries:fixtureDeliveries}
  else if(method==='schedule.delivery.inspect')result={ok:true,delivery:fixtureDeliveries.find(row=>row.id===params.delivery_id)}
  else if(method==='schedule.delivery.resolve'){const row=fixtureDeliveries.find(row=>row.id===params.delivery_id);if(!row||row.attempts!==params.attempts)result={ok:false,error:'Delivery changed; refresh first.'};else{row.state=params.decision==='sent'?'sent':'pending';result={ok:true}}}
  else if(method==='schedule.delivery.send')result={ok:false,error:'Fixture delivery unavailable. No message was sent.'}
  else if(method==='schedule.list')result={ok:true,jobs:schedules}
  else if(method==='schedule.preview')result=String(params.schedule).split(' ').length===5?{ok:true,next_run_at:'2026-09-14T08:00:00Z'}:{ok:false,error:'Invalid cron expression'}
  else if(method==='schedule.create'){schedules=[...schedules,{id:`schedule-${schedules.length}`,prompt:String(params.prompt),schedule:String(params.schedule),timezone:String(params.timezone),paused:false,execution_state:'idle',next_run_at:'2026-09-14T08:00:00Z',revision:1}];result={ok:true}}
  else if(method==='schedule.update'){schedules=schedules.map(job=>job.id===params.schedule_id?{...job,prompt:String(params.prompt),schedule:String(params.schedule),timezone:String(params.timezone),revision:job.revision+1}:job);result={ok:true}}
  else if(method==='schedule.pause'||method==='schedule.resume'){schedules=schedules.map(job=>job.id===params.schedule_id?{...job,paused:method==='schedule.pause'}:job);result={ok:true}}
  else if(method==='schedule.remove'){schedules=schedules.filter(job=>job.id!==params.schedule_id);result={ok:true}}
  else if(method==='run.list')result={ok:true,runs:scheduledRuns.filter(run=>(!params.kind||run.kind===params.kind)&&(!params.state||run.state===params.state)&&(!params.unread_only||run.unread)&&(typeof params.before_started_at!=='number'||run.startedAt<params.before_started_at)).slice(0,4).map(({output,...run})=>run),has_more:params.before_started_at===undefined}
  else if(method==='run.inspect'){const run=scheduledRuns.find(run=>run.id===params.run_id);result={ok:true,run:run?{...run,cancel_label:run.state==='running'?'Cancel run':null}:null}}
  else if(method==='run.acknowledge'||method==='run.cancel') {const run=scheduledRuns.find(run=>run.id===params.run_id);if(!run||run.revision!==params.revision)result={ok:false,error:'Run changed; refresh before changing it.'};else if(method==='run.cancel')result={ok:false,error:'Fixture cancellation rejected; refresh before cancelling.'};else{run.unread=false;run.revision++;result={ok:true,run}}}
  else if(method==='agentPreset.projectList')result={ok:true,agents:specialistRows}
  else if(method==='agentPreset.projectRead')result={ok:true,...specialistBodies[String(params.id)]}
  else if(method==='agentPreset.projectGenerate'){
    await new Promise(resolve=>setTimeout(resolve,1000))
    result=String(params.description).includes('reject')?{ok:false,error:'Fixture provider rejected specialist generation.'}:{ok:true,id:'generated-reviewer',content:'---\nname: generated-reviewer\ndescription: Review workspace changes.\n---\nCheck cancellation and persistence.\n'}
  }
  else if(method==='agentPreset.projectWrite'){
    await new Promise(resolve=>setTimeout(resolve,1000))
    const content=String(params.content),id=String(params.id||content.match(/name:\s*([a-z0-9-]+)/)?.[1]||'')
    if(!id||content.includes('invalid: ['))result={ok:false,error:'Invalid specialist: provide valid YAML name and description.'}
    else if(params.revision!==null&&specialistBodies[id]?.revision!==params.revision)result={ok:false,error:'Specialist changed since it was opened. Reload before saving.'}
    else {specialistBodies[id]={content,revision:'revision-'+Date.now()};if(!specialistRows.some(row=>row.id===id))specialistRows.push({id,description:'Generated reviewer',error:''});result={ok:true,id}}
  }
  else if(method==='agentPreset.list')result={ok:true,presets:fixturePresets}
  else if(method==='agentPreset.read')result=params.agent_preset==='unavailable'?{ok:false,error:'Preset file is unavailable. Refresh the list and check file permissions.'}:{ok:true,content:presetBodies[String(params.agent_preset)]||''}
  else if(method==='agentPreset.copy'){
    await new Promise(resolve=>setTimeout(resolve,1000))
    const id=String(params.agent_preset)
    if(id==='rejected-preset')result={ok:false,error:'Fixture preset location is read-only. Choose a writable destination.'}
    else if(fixturePresets.some(row=>row.id===id))result={ok:false,error:'A preset with this identifier already exists.'}
    else {fixturePresets.push({id,name:String(params.name||id),description:'Isolated editable preset',trust:'project',is_default:false,manageable:true});presetBodies[id]=presetBodies[String(params.from)]||'';result={ok:true}}
  }
  else if(method==='agentPreset.write'){
    await new Promise(resolve=>setTimeout(resolve,1000))
    if(String(params.content).includes('invalid: ['))result={ok:false,error:'Invalid preset YAML: unclosed sequence.'}
    else {presetBodies[String(params.agent_preset)]=String(params.content);result={ok:true}}
  }
  else if(method==='agentPreset.remove'){
    await new Promise(resolve=>setTimeout(resolve,600))
    if(params.agent_preset==='unavailable')result={ok:false,error:'Fixture preset cannot be removed while its files are read-only.'}
    else {fixturePresets=fixturePresets.filter(row=>row.id!==params.agent_preset);result={ok:true}}
  }
  else if(method==='agentPreset.openDocument')result={ok:true,path:'/fixture/presets/'+String(params.agent_preset)}
  else if(method==='agentPreset.select')result=params.agent_preset==='unavailable'?{ok:false,error:'This preset is unavailable for the current session.'}:{ok:true,agent_preset:params.agent_preset}
  else if(method==='agentPreset.setDefault'){fixturePresets=fixturePresets.map(row=>({...row,is_default:row.id===params.agent_preset}));result={ok:true}}
  else if(method==='session.list')result={sessions:base.sessions}
  else if(method==='session.image')result=fixtureImageAttempts++ === 0
    ? {ok:false,error:'Temporary image read error'}
    : {ok:true,session_id:params.session_id,url:fixtureImage}
  else if(method==='session.title'){
    if(params.title==='Rejected title')result={ok:false,error:'This session is read-only. Choose another session or retry after reconnecting.'}
    else {const title=String(params.title);base.sessions=base.sessions.map(row=>row.key===params.session_key?{...row,title}:row);patch({sessions:base.sessions,...(params.session_key===base.sessionKey?{currentTitle:title}:{})});result={ok:true}}
  }
  else if(method==='session.status'&&fixtureExportDenied)result={ok:false,error:'Transcript export denied by the fixture runtime.'}
  else if(method==='session.status')result={session:{id:params.session_key,title:base.sessions.find(row=>row.key===params.session_key)?.title||'Fixture export',cwd,model:base.model,mcp_status:{"fixture-files":{connected:true,tools:12,resources:2,prompts:1},"fixture-review":{connected:false,lastError:"Fixture endpoint unavailable"}},messages:2,transcript:[{role:'user',content:long},{role:'assistant',content:'Verified export fixture.\n\nWhitespace stays readable.'}]}}
  else if(method==='session.active_list')result={sessions:[]}
  else if(method==='subagent.interrupt')result={ok:false,error:'This fixture runtime does not support stopping the selected agent.'}
  else if(method==='subagent.retry')result=params.message==='deny'?{ok:false,error:'Retry denied by runtime policy'}:{ok:true,agent:{id:params.task,status:'running'}}
  else if(method==='initialize'){
    const id=String(params.resume_session_id||'session-0')
    const transcript=new URLSearchParams(location.search).has('resume-stress')
      ? Array.from({length:160},(_,i)=>({role:i%2?'assistant':'user',content:`${id} message ${i+1}\n\n${long.repeat(3)}`}))
      : undefined
    await new Promise(resolve=>setTimeout(resolve,120))
    result={session_id:id,cwd,model:base.model,session:{id,key:id,title:`Review workspace ${id}`,cwd,transcript}}
  }
  else if(method==='slash' && params.command==='/plugins list')result={ok:true,inventory:[]}
  else if(method==='slash' && params.command==='/skills catalog')result={ok:true,catalog:[]}
  else if(method==='slash' && String(params.command).startsWith('/hooks')){
    const command="'/Users/me/.agents/skills/tidy/scripts/tidy' hook",row=(id:string,event:string,rest={})=>({id,event,matcher:'',command,added:true,origin:'skill',skill:'tidy',state:'on',...rest})
    result={ok:true,choices:{saved:[],hooks:[row('1','SessionStart'),row('2','PostToolUse',{matcher:'Edit|Write'}),row('3','Stop'),row('4','SessionStart',{command:'other start --agent claude',added:false,origin:'claude-code',state:'other-app'})]},
      inspection:{errors:[],recent:[{event:'after_tool_call',hookIndex:1,status:'completed',durationMs:221}],hooks:[{event:'on_session_start',agentEvent:'SessionStart',command,matcher:null},{event:'after_tool_call',agentEvent:'PostToolUse',command,matcher:'Edit|Write'},{event:'on_stop',agentEvent:'Stop',command,matcher:null}]}}
  }
  else if(method==='slash' && params.command==='/reload-mcp')result={ok:false,error:'Fixture MCP configuration is unreadable'}
  else if(method==='slash'){const command=String(params.command||'');if(command.startsWith('/model '))patch({model:command.slice(7)});if(command.startsWith('/thinking '))patch({reasoningEffort:command.slice(10)});result={ok:true,text:command.startsWith('/goal')?base.goal:''}}
  else if(method==='context_breakdown')result={ok:true,...(fixtureContext??{system_prompt_tokens:2100,tools_tokens:10000,messages_tokens:50000,total_tokens:62100,context_limit:262144})}
  else if(method==='turn.cancel'){patch({turnActive:false,steerQueue:[]});result={ok:true}}
  else if(method==='turn.submit') {setTimeout(()=>patch({blocks:[{kind:'user',id:10,text:String(params.message||params.text||'Fixture message')},blocks[1]!],turnActive:false,turnCount:5}),0);result={ok:true}}
  else if(method==='channel.list')result={ok:true,channels_available:true,channels_configured:true,channels:fixtureChannels}
  else if(method==='channel.enable'||method==='channel.disable'){
    await new Promise(resolve=>setTimeout(resolve,1600))
    if(params.name==='fixture-denied')result={ok:false,error:'Fixture gateway credentials unavailable'}
    else {fixtureChannels=fixtureChannels.map(row=>row.name===params.name?{...row,enabled:method==='channel.enable'}:row);result={ok:true,channels:fixtureChannels}}
  }
  else if(method==='runtime.status')result={ok:true}
  // Visual-review stubs: the Source control, Terminal, Agent intelligence and Models pages render real content.
  else if(method==='git.status')result={ok:true,repository:{root:cwd,branch:'main',detached:false,hasHead:true,upstream:'origin/main',ahead:1,behind:0,staged:[{path:'src/desktop/layout.ts',status:'A'}],unstaged:[{path:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts',status:'M'}],untracked:[],conflicts:[],truncated:false,counts:{staged:1,unstaged:1,untracked:0,conflicts:0},lines:{added:25,removed:8}}}
  else if(method==='git.diff')result={ok:true,truncated:false,lines:fixtureDiffLines}
  else if(method==='terminal.open')result={ok:true,terminal_id:'fixture-shell'}
  else if(method==='artifacts.read' && params.id==='planfix001')result={ok:true,artifact:fixtureArtifact()}
  else if(method==='artifacts.read' && params.id==='docs')result={ok:false,error:'Artifact not found'}
  else if(method==='artifacts.list' && artifactRevision>1)result={ok:true,artifacts:[fixtureArtifact()]}
  else if(method==='artifacts.list')result={ok:true,artifacts:[{id:'a1b2c3d4e5',title:'Xerxes-Agents: architecture, findings & what to add',kind:'markdown',size:37900,created_at:new Date(Date.now()-17*3600e3).toISOString(),updated_at:new Date(Date.now()-17*3600e3).toISOString(),pinned:false,version:1}]}
  else if(method==='artifacts.read')result={ok:true,artifact:{id:'a1b2c3d4e5',title:'Xerxes-Agents: architecture, findings & what to add',kind:'markdown',size:37900,created_at:new Date(Date.now()-17*3600e3).toISOString(),updated_at:new Date(Date.now()-17*3600e3).toISOString(),pinned:false,version:1,content:'# Xerxes-Agents: architecture, findings, and what to add\n\n*Repository:* `~/Documents/Projects/Xerxes-Agents`\n\n| Area | Report |\n| --- | --- |\n| Entry points | `1-entry-daemon.md` |\n| Turn loop | `2-turn-llms.md` |\n\n## 1. Executive summary\n\nXerxes is a **Bun-native** agent runtime.'}}
  else if(method==='artifacts.pin')result={ok:true,artifact:{id:params.id,title:'x',kind:'markdown',size:1,created_at:'',updated_at:'',pinned:params.pinned===true,version:1}}
  else if(method==='artifacts.update')result={ok:true,artifact:{id:params.id,title:'Xerxes-Agents: architecture, findings & what to add',kind:'markdown',size:String(params.content??'').length,created_at:new Date().toISOString(),updated_at:new Date().toISOString(),pinned:false,version:2,content:String(params.content??'')}}
  else if(method==='agent.settings.get')result={ok:true,revision:1,settings:{default:'balanced',light:{provider_profile:'fixture',model:'fixture-fast',reasoning_effort:'medium'},balanced:{provider_profile:'fixture',model:'fixture-model',reasoning_effort:'high'}},profiles:[{name:'fixture',label:'Fixture',provider:'openai',model:'fixture-model'}]}
  else if(method==='run_mode.get')result={ok:true,mode:'cloud',worker:{profile:'fixture',model:'fixture-model',local:false},restart_pending:false,locked_by:[]}
  else if(method==='terminal.list')result={ok:true,terminals:[fixtureTerminal]}
  else if(method==='subagent.inspect'){
    await new Promise(resolve=>setTimeout(resolve,params.task==='live-0'?180:30))
    result=fixtureAgentError?{ok:false,error:'Agent detail read failed. Retry.'}:{ok:true,agent:{id:params.task,agent_id:'reviewer',model:'fixture/model',provider_profile:'work-profile',reasoning_effort:'high',prompt:'Review cancellation, session persistence and reconnect handling without changing unrelated work.',output:'Review started.\nInspected src/runtime/session.ts\nCancellation retains the saved transcript.\n'+Array.from({length:80},(_,i)=>'Evidence '+(i+1)+': verified boundary').join('\n')}}
    // Only agent-0 reports its own conversation; the others keep the retained-summary view.
    if(!fixtureAgentError&&params.task===fixtureAgentId&&params.history_limit!==undefined){
      result={...(result as Record<string,unknown>),history_session_id:'abcdef0123456789',history:fixtureAgentHistory()}
      startFixtureAgentLive()
    }
  }
  else if(method==='terminal.inspect')result=fixtureCommandError?{ok:false,error:'Command output is temporarily unavailable. Retry.'}:{ok:true,terminal:fixtureTerminal}
  else if(method==='terminal.control'){
    await new Promise(resolve=>setTimeout(resolve,1200))
    if(String(params.chars).includes('reject'))result={ok:false,error:'Fixture terminal input denied. The draft has not been sent.'}
    else {
      fixtureTerminal=params.action==='write'?{...fixtureTerminal,output:fixtureTerminal.output+String(params.chars)}:{...fixtureTerminal,running:false,exitCode:params.action==='interrupt'?130:143,endedAt:Date.now()}
      result={ok:true,terminal:fixtureTerminal}
    }
  }
  return result as T
}, openPath:async path=>!path.endsWith('/unavailable'), getWorkspace:async()=>cwd,relocateWorkspace:async()=>{await new Promise(resolve=>setTimeout(resolve,400));throw new Error('Work is still running in this project. Stop it, then try again')},chooseWorkspace:async()=>{await new Promise(resolve=>setTimeout(resolve,800));if(++fixtureFolderAttempts===1)throw new Error("Fixture folder access denied. Choose an accessible folder.");patch({cwd:'/fixture/second-workspace'});return true},useWorkspace:async dir=>{patch({cwd:dir});return true}}
// `?host=connected` gives the desktop-only pages a paired Hub, signed-in accounts and mixed macOS permissions.
const connected=new URLSearchParams(location.search).get('host')==='connected'
if(connected){
  const call=bridge.call.bind(bridge)
  Object.assign(bridge,connectedHost,{call:async(method:string,params?:Record<string,unknown>)=>connectedReply(method,params)??call(method,params)})
}
Object.defineProperty(window,'xerxes',{value:bridge})
;(store as unknown as {bridge:XerxesBridge}).bridge=bridge
localStorage.setItem('xerxes.desktop.setup.v1','done')
// `previewDesktop.ts --style=neo` opens the fixture in that style.
const requestedStyle=new URLSearchParams(location.search).get('style')
// The hidden verification window should exercise the same live pollers as a
// foreground window without taking focus away from the developer.
if (new URLSearchParams(location.search).has('verify')) Object.defineProperty(document, 'hasFocus', { value: () => true })
if(isStyleChoice(requestedStyle))saveAppearance({style:requestedStyle})
restoreAppearance(); applyBackdrop(loadBackdrop())
base.fleet=base.fleet?.map((row,i)=>({...row,status:i===3?"failed":row.status,agentDetails:{model:"fixture/reviewer",toolCount:12+i,summary:i<3?"Reviewing session persistence and cancellation boundaries.":"Checked the workspace behavior and recorded the findings.",error:i===3?"Permission denied while reading the protected workspace file.":"",inputTokens:4200+i*100,outputTokens:800,filesRead:["src/runtime/transport/connections/recovery/session-reconnect-controller.ts"],filesWritten:i<3?[]:["src/desktop/layout.ts"]}}));
patch({...base,blocks,...(connected?{storageScope:''}:{})})
function Preview(){return <Shell snap={useSyncExternalStore(store.subscribe,store.getSnapshot)} />}
createRoot(document.getElementById('root')!).render(<Preview/> )
const host=window as unknown as {fixture?:{onScenario(handler:(name:string)=>void):void}}
let activityBuilder = new BlockBuilder()
const scenario = (name:string) => {
  if (name === 'Live voice chat') {
    scenario('Conversation navigation')
    patch({ sessionKey: 'session-1', currentId: 'session-1', currentTitle: 'Check the reconnect behavior', voiceChatSupported: true })
    return
  }
  if (name === 'Live voice permission') {
    patch({ approval: { id: 'voice-request', action: 'read_file', description: 'Read the selected file' }, interactionHidden: false })
    return
  }
  if (name === 'Conversation navigation') {
    patch({ ...base, tab: 'activity', blocks: Array.from({ length: 32 }, (_, i) => [
      { kind: 'user' as const, id: 2 * i + 1, text: 'Review workspace ' + (i + 1) + ' and check the reconnect behavior' },
      { kind: 'agent' as const, id: 2 * i + 2, text: 'Workspace ' + (i + 1) + ' now restores the saved conversation after a reconnect. I checked the draft, pending actions and the active task in both themes.', streaming: false },
    ]).flat() })
    return
  }
  if(name==='Refresh artifact' || name==='Refresh artifact via poll') {
    artifactRevision++
    if(name==='Refresh artifact') for(const listener of fixtureListeners) listener({type:'tool_result',payload:{name:'ArtifactTool',permitted:true,result:`Updated artifact "Plan: grouped usage" (id planfix001, version ${artifactRevision}).`}})
    return
  }
  if(name==='Todo navigation') {
    patch({tab:'activity',todos:[{id:'verify',content:'Verify the return to chat',status:'in_progress'}],blocks:[...Array.from({length:35},(_,i)=>({kind:'user' as const,id:i+1,text:`Earlier message ${i+1}`})),{kind:'agent',id:36,text:'Latest fixture reply',streaming:false}]})
    return
  }
  if(name==='Artifact card') {
    artifactRevision=1
    patch({blocks:[...blocks,{kind:'tools',id:20,running:false,items:[{id:'plan-artifact',verb:'Artifact',name:'ArtifactTool',arg:'Plan: grouped usage',dur:'1s',state:'done',input:'{"action":"create","kind":"markdown"}',output:'Created artifact "Plan: grouped usage" (id planfix001, version 1)'}]}]})
    return
  }
  if(name==='Agent failure'){fixtureAgentError=true;return}
  if(name==='Agent recover'){fixtureAgentError=false;return}
  if(name==='Command failure'){fixtureCommandError=true;return}
  if(name==='Command recover'){fixtureCommandError=false;return}
  if(name==='Command disconnect'){patch({connection:'offline'});return}
  if(name==='Command reconnect'){patch({connection:'online'});return}
  if(name==='Choose workspace'){patch({noWorkspace:true,connection:'offline'});return}
  fixtureWorkMonitor=name==='Work monitor'
  if(fixtureWorkMonitor)fixtureTerminal={...fixtureTerminal,output:'Ready for input.\nRunning the workspace verification suite.\n'+Array.from({length:120},(_,i)=>i%12===0?'FAIL tests/runtime/recovery/session-reconnect.test.ts — expected retained session, received missing history':'PASS tests/runtime/persistence/checkpoint-'+i+'.test.ts · saved state retained').join('\n')}
  if (name.startsWith('Activity ')) {
    if (name === 'Activity start') {
      activityBuilder = new BlockBuilder()
      activityBuilder.push('think_part', {think: 'Checking the workspace before calling tools.'})
    }
    if (name === 'Activity tool') activityBuilder.push('tool_call', {id: 'slow-call', name: 'exec_command', arguments: {cmd: 'bun test'}})
    if (name === 'Activity notice') {
      activityBuilder.push('notification', {message: 'Background reviewer finished'})
      activityBuilder.pushAgents([{key: 'reviewer', title: 'Review workspace', status: 'working'}])
    }
    if (name === 'Activity result') activityBuilder.push('tool_result', {tool_call_id: 'slow-call', return_value: 'Verification output retained', duration_ms: 1200})
    if (name === 'Activity done') {
      activityBuilder.pushAgents([{key: 'reviewer', title: 'Review workspace', status: 'done'}])
      activityBuilder.finalize()
    }
    patch({...base, goal: '', fleet: [], turnActive: name !== 'Activity done', blocks: activityBuilder.snapshot(name !== 'Activity done')})
    return
  }
  fixtureExportDenied=name==='Export error'
  patch({...base,blocks,turnActive:false,failed:null,approval:null,question:null,interactionHidden:false,networkRetrying:false,settingsOpen:false,pickerOpen:false,modelMenuOpen:false,reasoningPickerOpen:false})
  if(name==='Model discovery replay')patch({goal:'',fleet:[],currentTitle:'Model discovery recovery',blocks:blocksFromStoredMessages([
    {role:'user',content:'Show the configured models before delegating.'},
    {role:'assistant',content:'',tool_calls:[{id:'inventory-failed',type:'function',function:{name:'list_available_models',arguments:'{"provider_profile":""}'}}]},
    {role:'tool',tool_call_id:'inventory-failed',content:'Tool execution failed: Function_list_available_models: Provider profile unavailable'},
    {role:'assistant',content:'The earlier discovery failed. Retrying after the inventory correction.'},
    {role:'assistant',content:'',tool_calls:[{id:'inventory-retry',type:'function',function:{name:'list_available_models',arguments:'{"provider_profile":""}'}}]},
    {role:'tool',tool_call_id:'inventory-retry',content:'{"ok":true,"mode":"providers","source":"configured_profiles","entries":[{"provider_profile":"fixture","configured_model":"fixture-model"}]}'},
    {role:'assistant',content:'Provider inventory is now available. No conversation model was changed.'},
  ])})
  if(name==='Work monitor')patch({goal:'',turnActive:true,fleet:[...Array.from({length:58},(_,i)=>({...session(i),id:'past-'+i,kind:'subagent',status:i%3?'completed':'failed',title:'Previous review '+i,agentDetails:{summary:'Previous attempt finished.',error:i%3?'':'Previous attempt failed',model:'fixture/model',filesRead:[],filesWritten:[]}})),...Array.from({length:3},(_,i)=>({...session(i),id:'live-'+i,kind:'subagent',status:'running',title:'Running review '+(i+1),agentDetails:{baseAgent:i===2?'test-engineer':'reviewer',model:'fixture/model',providerProfile:'work-profile',reasoningEffort:'high',goal:'Review cancellation and reconnect boundaries for task '+(i+1),summary:'Inspecting session recovery and recorded output.',error:'',filesRead:['src/runtime/session.ts'],filesWritten:[],notes:['Checking the live cancellation path.','The saved transcript survives reconnect.'],toolCalls:[{id:'inspect-'+i,name:'ReadFile',verb:'Read file',arg:'src/runtime/session.ts',input:'{}',state:'done',dur:'0.1s',output:'export const preserveSession = true;'}]}}))],blocks:[{kind:'user',id:900,text:'Review the current changes while the test command runs.'},{kind:'agents',id:901,members:Array.from({length:3},(_,i)=>({key:'call-'+i,runtimeId:'live-'+i,title:'Running review '+(i+1),status:'working'}))}]})
  if(name==='Artifacts')patch({changes:[{path:'src/runtime/transport/connections/recovery/session-reconnect-controller.ts',adds:24,dels:8,isNew:false,hunks:[],turn:1},{path:'src/desktop/layout.ts',adds:1,dels:0,isNew:true,hunks:[],turn:1}]})
  if(name==='Runtime update')patch({daemonWarning:'The workspace runtime predates this app build. Existing work is still running.',turnActive:true})
  if(name==='Runtime offline')patch({connection:'offline'})
  if(name==='Agent timeline'){
    let fleet:Snapshot['fleet']=[]
    const events=[['turn_begin',{}],['think_part',{think:'Checking cancellation before changing files.'}],['tool_call',{id:'read-1',name:'read_file',arguments:'src/runtime/transport/connections/recovery.ts'}],['tool_result',{tool_call_id:'read-1',name:'read_file',return_value:'export function recover() {\n  return connect();\n}',duration_ms:120}],['tool_call',{id:'test-1',name:'exec_command',arguments:'bun test recovery'}],['tool_result',{tool_call_id:'test-1',name:'exec_command',return_value:'Permission denied',permitted:false,duration_ms:900}],['turn_end',{status:'failed',summary:'The test command was denied by policy.'}]] as const
    for(const [type,payload] of events)fleet=foldAgentEvent(fleet,{agent_id:'timeline-agent',title:'Review transport recovery',model:'fixture/reviewer',goal:'Verify cancellation and reconnect behavior.',tool_count:2,event:{type,payload}})
    patch({fleet})
  }
  if(name==='Queued context'){
    const text='When do you think it will be finished?\nPlease include the remaining checks.'
    patch({turnActive:true,blocks:[...blocks,{kind:'user',id:90001,text,followUp:true}],queue:[{id:90001,blockId:90001,text}]})
  }
  if(name==='Welcome')patch({blocks:[],turnCount:0,goal:'',fleet:[],todos:null,plan:null,llmSteps:0,toolSteps:0,llmDurationMs:0,toolDurationMs:0,inputTokens:0,ttftMs:null,tokensPerSecond:null,cacheHitRate:null})
  if(name==='Continuation')patch({blocks:[]})
  if(name==='Research')patch({goal:'Status: active\nObjective: Compare three workspace options and prepare a decision brief.\nRounds: 2',todos:[{id:'a',content:'Read the supplied research notes',status:'completed'},{id:'b',content:'Compare the options and identify missing evidence',status:'in_progress'},{id:'c',content:'Write the decision brief',status:'pending'}],blocks:[{kind:'user',id:101,text:'Compare the three options in my notes. Explain the tradeoffs and tell me what still needs verification.'},{kind:'tools',id:102,running:false,items:[{id:'research-read',verb:'read_file',name:'read_file',arg:'research/workspace-options.md',path:'research/workspace-options.md',dur:'0.2s',state:'done',input:'{}',output:'Synthetic verification notes\nOption A: flexible membership; limited meeting space.\nOption B: dedicated rooms; annual commitment.\nOption C: remote-first; requires separate event space.'}]},{kind:'agent',id:103,text:'## Comparison from your notes\n\nThis is synthetic content for interface verification.\n\n| Option | Advantage | Open question |\n| --- | --- | --- |\n| A | Flexible membership | Can meeting rooms be reserved reliably? |\n| B | Dedicated space | What are the cancellation terms? |\n| C | Remote flexibility | What does occasional event space cost? |\n\nThe notes support a comparison, but not a final recommendation. I’m separating confirmed details from the questions that need evidence.',streaming:false}]})
  if(name==='Goal output' || name==='Long output')patch({blocks:[{kind:'tools',id:901,running:false,items:[{id:'result-preview',verb:'Get goal',name:'get_goal',arg:'{}',input:'{}',state:'done',dur:'',output:name==='Long output' ? Array.from({length:200},(_,i)=>`Line ${i+1}: ${'Verify runtime behavior. '.repeat(8)}`).join('\n') : JSON.stringify({goal:{id:'goal-example',revision:53,objective:'Finish the roadmap while preserving every runtime integration and saved session.',phase:'paused',currentMilestone:'Qualify runtime contracts and cancellation recovery; collect the full verification results.',criteria:[{id:'tls-default',description:'Keep certificate verification enabled for every runtime connection.'},{id:'session-replay',description:'Restore saved messages, todo state and tool output after reconnecting.'},{id:'desktop-layout',description:'Keep navigation and output readable at narrow and wide window sizes.'}],roundsStarted:18,maxGoalRounds:40}})}]}]})
  if(name==='Todos' || name==='Queued context')patch({todos:[{id:'1',content:'Review existing runtime contracts',status:'completed'},{id:'2',content:'Verify reconnect and cancellation behavior',status:'in_progress'},{id:'3',content:'Inspect the rebuilt desktop app at narrow and wide sizes',status:'pending'}]})
  // `Run working`, `Run waiting`, `Run no plan`, `Run finished` and `Run leftover` show each state of the Current run block.
  if(name.startsWith('Run ')&&!name.startsWith('Runtime')){
    const texts=['Read the saved session format','Reproduce the lost reply','Write a failing test','Keep the draft when the connection drops','Retry once before reporting a failure','Update the reconnect notice','Check cancellation while a command is running in another workspace on a slow connection','Inspect the rebuilt app at narrow and wide sizes','Update the changelog','Run the full check']
    const finished=name==='Run finished'||name==='Run leftover',active=name!=='Run finished'
    const todo={id:'run-todo',verb:'Update to-dos',name:'TodoWriteTool',arg:'',dur:'0.1s',state:'done' as const,input:'{}',output:'Updated'}
    const command={id:'run-command',verb:'exec_command',name:'exec_command',arg:'bun test src/runtime',dur:'12s',state:'working' as const,input:'{"cmd":"bun test src/runtime"}',output:''}
    patch({turnActive:active,turnSeconds:252,turnStartedAt:active?Date.now()-252000:null,contextTokens:62_100,contextMax:262_100,
      todos:name==='Run no plan'?null:texts.map((content,i)=>({id:String(i),content,status:finished||i<6?'completed':i===6?'in_progress':'pending'})),
      blocks:[{kind:'user',id:700,text:'Keep the conversation when the connection drops'},...(name==='Run leftover'?[]:[{kind:'tools' as const,id:701,running:false,items:[todo]}]),...(active&&name!=='Run waiting'?[{kind:'tools' as const,id:702,running:true,items:[command]}]:[])],
      ...(name==='Run waiting'?{approval:{id:'run-approval',action:'exec_command',description:'Run the full check'}}:{})})
  }
  const contextSample=contextSamples[name]
  if(contextSample){
    fixtureContext=contextSample
    patch({turnActive:name==='Context run',contextTokens:Number(contextSample.total_tokens),contextMax:Number(contextSample.context_limit)||null})
  }
  if(name==='Two images'){
    fixtureImageAttempts=0
    patch({goal:'',fleet:[],blocks:blocksFromStoredMessages([{role:'user',text:'Compare these two screenshots',content:[
      {type:'text',text:'Compare these two screenshots'},
      {type:'image_url',image_url:{url:fixtureImage}},
      {type:'text',text:'[image omitted: 690 KB]',xerxes_image_ref:`706690-${'b'.repeat(64)}`},
    ]}])})
  }
  if(name==='Wide transcript')patch({blocks:blocksFromStoredMessages([
    {role:'user',content:'Review the long output without moving the conversation sideways.'},
    {role:'assistant',content:'| Path | Result |\n| --- | --- |\n| '+ 'deep_directory_'.repeat(120) +' | Complete |\n\n```text\n'+ 'long_output_'.repeat(160)+'\n```\n\nThe conversation remains readable after this output.'},
  ])})
  if(name==='Restored labels')patch({blocks:blocksFromStoredMessages([
    {role:'user',text:'Monitor reaction · 1–8',content:'Expanded monitor evidence that belongs in the provider context.'},
    {role:'assistant',content:'The new evidence confirms that reconnecting preserves the current task.\n\nNo additional action is needed.'},
    {role:'user',text:'/skill workspace-review',content:[{type:'text',text:'Expanded internal skill instructions.'}]},
    {role:'assistant',content:'I’ll review the workspace and report specific findings.'},
  ])})
  if(name==='Approval keyboard')patch({approval:{id:'approval-fixture',action:'read_file',description:'Read a selected local file'}})
  if(name==='Plan ready')patch({turnActive:true,blocks:[...blocks,{kind:'tools',id:20,running:false,items:[{id:'plan-artifact',verb:'Artifact',name:'ArtifactTool',arg:'Plan: grouped usage',dur:'1s',state:'done',input:'{"action":"create","kind":"markdown"}',output:'Created artifact "Plan: grouped usage" (id planfix001, version 1)'}]}],approval:{id:'plan-fixture',action:'ExitPlanModeTool',toolName:'ExitPlanModeTool',description:'Leave plan mode'}})
  if(name==='Question keyboard')patch({question:{requestId:'question-fixture',items:[{id:'scope',question:'Choose the scope',options:['Selected files','Whole workspace'],allowFreeform:false},{id:'notes',question:'Any constraints?',options:[],allowFreeform:true,placeholder:'Your constraints'}]}})
  if(name==='Plan keyboard')patch({question:{requestId:'plan-keyboard',items:[{id:'answer',question:'Review the plan',options:['Approve plan — start acting','Keep planning'],allowFreeform:true}]},plan:{items:[],turn:1,markdown:'# Proposed plan\nReview the selected files before editing.'}})
  if(name==='Streaming')patch({turnActive:true,turnSeconds:42,blocks:[blocks[0]!,{...blocks[1]!,streaming:true} as Snapshot['blocks'][number]]})
  if(name==='Execution')patch({turnActive:true,blocks:[...blocks,{kind:'agents',id:8,members:(base.fleet ?? []).map(row=>({key:row.id,title:row.title,status:row.status}))},{kind:'thinking',id:9,text:'Checking the cancellation regression.',streaming:true},{kind:'tools',id:10,running:true,items:[{id:'running-test',verb:'exec_command',name:'exec_command',arg:'bun',dur:'12s',state:'working',input:JSON.stringify({cmd:'bun',args:['test','src/runtime/transport/connections/recovery/session-reconnect-controller.test.ts']}),output:''}]}]})
  if(name==='Reconnecting')patch({turnActive:true,networkRetrying:true,turnSeconds:58})
  if(name==='Error')patch({failed:{error:'Authentication failed: configure a valid provider credential in Settings.',turn:5,lastUser:long}})
  if(name==='Compaction error') {
    const error='Automatic context compaction failed: Client openai-codex: Responses API stream request failed (400): {"detail":"Bad Request"}. Original conversation retained.'
    patch({blocks:[{kind:'user',id:1,text:'Continue the goal.'},{kind:'notice',id:2,error:true,text:error},{kind:'agent',id:3,text:`[Error: ${error}]`,streaming:false}],failed:{error,turn:109,lastUser:'Continue the goal.'}})
  }
  if(name==='Onboarding')window.dispatchEvent(new Event('xerxes:setup'))
}
host.fixture?.onScenario(scenario)
window.addEventListener('keydown', event => { if(event.altKey && (event.metaKey || event.ctrlKey)) { const names=['Welcome','Populated','Streaming','Reconnecting','Error','Onboarding','Restored labels','Export error','Artifacts','Runtime update']; const name=names[Number(event.code.replace('Digit',''))-1]; if(name){event.preventDefault();scenario(name)} } })

const requestedScenario = new URLSearchParams(location.search).get('scenario'); if(requestedScenario) scenario(requestedScenario)
if(new URLSearchParams(location.search).has('workspaces')){Object.assign(host.xerxes??window.xerxes,{missingFolders:async(dirs)=>dirs.filter(d=>d.endsWith('/eMLX'))});patch({cwd:'/Users/sam/Documents/Projects/inferrax',workspaceDirectories:['eMLX','Xerxes-Agents','EasyDeL','Palace'].map(n=>'/Users/sam/Documents/Projects/'+n),contexts:[{id:-9,remote:true,alias:'build-server',label:'build-server',workspacePath:'/home/sam/EasyDeL',workspace:'/home/sam/EasyDeL',sessions:[]}]})}
// `?folder=missing` shows a thread whose project folder was renamed.
if(new URLSearchParams(location.search).get('folder')==='missing')patch({cwdMissing:true})
// `?darius=<step>` shows that point of a Darius job, `?darius=play` walks through all of them and `?darius=board` opens the job list.
const darius=new URLSearchParams(location.search).get('darius')
if(darius){
  const call=bridge.call.bind(bridge)
  const large=new URLSearchParams(location.search).has('large')
  let shown:FactoryStep=FACTORY_STEPS.find(step=>step===darius)??(darius==='board'?'reviewing':'drafting')
  const failure=new URLSearchParams(location.search).get('dariusError')??''
  const show=(step:FactoryStep)=>{shown=step;patch({factory:{selected:true,run:large?{...factoryJob[step],diff:largeDiff}:factoryJob[step],busy:false,error:failure,...(failure?{actionError:failure}:{})}})}
  const following:Readonly<Record<string,FactoryStep>>={start:'building',revise:'building',apply:'applied'}
  bridge.call=async<T,>(method:string,params:Record<string,unknown>={})=>{
    if(method!=='factory.run')return call<T>(method,params)
    if(params.action==='board')return {ok:true,board:factoryRows,truncated:false} as T
    const next=following[String(params.action)]
    if(next)show(next)
    return {ok:true,run:large?{...factoryJob[shown],diff:largeDiff}:factoryJob[shown]} as T
  }
  patch({fleet:[],connection:'online',personalizationSupported:true,navigating:null,acpConnecting:null,acpBinding:null,savedAcpBinding:null,submissionPending:false,blocks:[],approval:null,question:null,goal:'',todos:[],turnActive:false,noWorkspace:false,storageScope:'',currentId:'session-0',sessionKey:'session-0',currentTitle:'Stop discount codes being used twice',changes:[]})
  show(shown)
  if(darius==='board')patch({factoryBoard:{open:true,rows:factoryRows,truncated:false,error:''}})
  if(darius==='play'){let i=0;setInterval(()=>{i=(i+1)%FACTORY_STEPS.length;show(FACTORY_STEPS[i]!)},6000)}
}
