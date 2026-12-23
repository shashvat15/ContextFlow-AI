import { useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'

const API = (import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '')
const STORAGE_KEY = 'contextflow.conversations.v1'

type Source = {
  chunk_id: string
  document_id: string
  document_version: string
  source_name: string
  section: string | null
  start_char: number
  end_char: number
  text: string
}
type AuditEvent = { event_type: string; route: string; outcome: string; timestamp: string }
type Message = {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  provider?: string | null
  model?: string | null
  inputTokens?: number
  outputTokens?: number
  cost?: number | null
  latency?: number | null
  route?: string
  events?: AuditEvent[]
  pendingApproval?: boolean
  approvalAction?: string
  approvalStatus?: string
  threadId?: string
}
type Conversation = { id: string; title: string; updatedAt: string; messages: Message[] }
type EvaluationSummary = {
  retrieval: { cases: number; configuration: string; recall_at_1: number; recall_at_3: number; mrr: number }
  routing: { cases: number; accuracy: number }
  direct_injection: { cases: number; precision: number; recall: number; f1: number }
  answer_quality: { status: string; faithfulness: number | null; answer_relevance: number | null }
  note: string
}

function readConversations(): Conversation[] {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    return saved ? (JSON.parse(saved) as Conversation[]) : []
  } catch {
    return []
  }
}

function newConversation(): Conversation {
  return { id: crypto.randomUUID(), title: 'New conversation', updatedAt: new Date().toISOString(), messages: [] }
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = typeof payload.detail === 'string' ? payload.detail : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return payload as T
}

function App() {
  const initialConversations = readConversations()
  const [conversations, setConversations] = useState<Conversation[]>(initialConversations)
  const [activeId, setActiveId] = useState(initialConversations[0]?.id ?? '')
  const [page, setPage] = useState<'chat' | 'documents' | 'evaluations'>('chat')
  const [mode, setMode] = useState<'answer' | 'agent'>('answer')
  const [tenant, setTenant] = useState(localStorage.getItem('contextflow.tenant') ?? 'demo-team')
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [apiOnline, setApiOnline] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadNotice, setUploadNotice] = useState('')
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null)
  const [evaluationError, setEvaluationError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  const messageEnd = useRef<HTMLDivElement>(null)
  const current = conversations.find((item) => item.id === activeId)
  const messages = current?.messages ?? []

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations.slice(0, 20)))
  }, [conversations])
  useEffect(() => {
    localStorage.setItem('contextflow.tenant', tenant)
  }, [tenant])
  useEffect(() => {
    api<{ status: string }>('/health').then(() => setApiOnline(true)).catch(() => setApiOnline(false))
    api<EvaluationSummary>('/evaluation-summary').then(setEvaluation).catch((cause: Error) => setEvaluationError(cause.message))
  }, [])
  useEffect(() => messageEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }), [messages, busy])

  const title = useMemo(() => current?.title ?? 'New conversation', [current])

  function startConversation() {
    const conversation = newConversation()
    setConversations((items) => [conversation, ...items])
    setActiveId(conversation.id)
    setPage('chat')
    setError('')
  }

  function replaceMessages(id: string, next: Message[]) {
    setConversations((items) => items.map((item) => item.id === id ? {
      ...item,
      title: item.messages.length === 0 && next[0]?.role === 'user' ? next[0].content.slice(0, 48) : item.title,
      updatedAt: new Date().toISOString(),
      messages: next,
    } : item))
  }

  async function sendMessage(event?: FormEvent) {
    event?.preventDefault()
    const text = question.trim()
    if (!text || busy) return
    let conversation = current
    if (!conversation) {
      conversation = newConversation()
      setConversations((items) => [conversation!, ...items])
      setActiveId(conversation.id)
    }
    const threadId = conversation.id
    const userMessage: Message = { id: crypto.randomUUID(), role: 'user', content: text }
    const updatedMessages = [...conversation.messages, userMessage]
    replaceMessages(threadId, updatedMessages)
    setQuestion('')
    setBusy(true)
    setError('')
    try {
      let assistant: Message
      if (mode === 'answer') {
        const result = await api<{
          answer: string; sources: Source[]; provider: string | null; model: string | null
          usage: { input_tokens: number; output_tokens: number; cost_usd: number | null; latency_ms: number | null }
        }>('/ask', { method: 'POST', body: JSON.stringify({ tenant_id: tenant, question: text }) })
        assistant = {
          id: crypto.randomUUID(), role: 'assistant', content: result.answer, sources: result.sources,
          provider: result.provider, model: result.model, inputTokens: result.usage.input_tokens,
          outputTokens: result.usage.output_tokens, cost: result.usage.cost_usd, latency: result.usage.latency_ms,
        }
      } else {
        const result = await api<{
          answer?: string; sources?: Source[]; route?: string; audit_events?: AuditEvent[]
          pending_approval?: string[]; requires_approval?: boolean; approval_action?: string
        }>('/agent/chat', {
          method: 'POST',
          body: JSON.stringify({ tenant_id: tenant, thread_id: threadId, question: text }),
        })
        assistant = {
          id: crypto.randomUUID(), role: 'assistant', content: result.answer ?? 'This request is waiting for approval.',
          sources: result.sources, route: result.route, events: result.audit_events,
          pendingApproval: Boolean(result.requires_approval || result.pending_approval?.length),
          approvalAction: result.approval_action, threadId,
        }
      }
      replaceMessages(threadId, [...updatedMessages, assistant])
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : 'The request failed.'
      setError(message)
    } finally {
      setBusy(false)
    }
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void sendMessage()
    }
  }

  async function uploadFiles(files: FileList | null) {
    if (!files?.length) return
    setUploading(true)
    setUploadNotice('')
    let completed = 0
    try {
      for (const file of Array.from(files)) {
        const content = await file.text()
        await api('/documents', {
          method: 'POST',
          body: JSON.stringify({
            tenant_id: tenant,
            document_id: `${file.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-${crypto.randomUUID().slice(0, 8)}`,
            source_name: file.name,
            content,
          }),
        })
        completed += 1
      }
      setUploadNotice(`${completed} document${completed === 1 ? '' : 's'} added to ${tenant}.`)
    } catch (cause) {
      setUploadNotice(`${completed} uploaded. ${cause instanceof Error ? cause.message : 'Upload failed.'}`)
    } finally {
      setUploading(false)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  async function decideApproval(messageId: string, threadId: string, approved: boolean) {
    setBusy(true)
    setError('')
    try {
      const result = await api<{ approval_status: string; answer?: string; audit_events?: AuditEvent[] }>(
        '/agent/approval',
        { method: 'POST', body: JSON.stringify({ tenant_id: tenant, thread_id: threadId, approved }) },
      )
      setConversations((items) => items.map((item) => item.id !== threadId ? item : {
        ...item,
        messages: item.messages.map((message) => message.id !== messageId ? message : {
          ...message,
          pendingApproval: false,
          approvalStatus: result.approval_status,
          content: result.answer ?? (approved
            ? 'Approval recorded. No sensitive action executor is configured.'
            : 'The request was declined.'),
          events: result.audit_events ?? message.events,
        }),
      }))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not record approval.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark">C<span>·</span></div><div><strong>contextflow</strong><small>KNOWLEDGE SYSTEMS</small></div></div>
        <button className="new-chat" onClick={startConversation}><span>＋</span> New conversation <kbd>⌘ K</kbd></button>
        <div className="side-label">WORKSPACE</div>
        <nav className="primary-nav">
          <button className={page === 'chat' ? 'nav-item active' : 'nav-item'} onClick={() => setPage('chat')}><span className="nav-icon">◉</span> Assistant</button>
          <button className={page === 'documents' ? 'nav-item active' : 'nav-item'} onClick={() => setPage('documents')}><span className="nav-icon">▤</span> Knowledge base</button>
          <button className={page === 'evaluations' ? 'nav-item active' : 'nav-item'} onClick={() => setPage('evaluations')}><span className="nav-icon">◫</span> Evaluations</button>
        </nav>
        <div className="conversation-heading"><span>RECENT</span><button aria-label="New conversation" onClick={startConversation}>＋</button></div>
        <div className="conversation-list">
          {conversations.length === 0 && <div className="empty-history">Your conversations will appear here.</div>}
          {conversations.slice(0, 10).map((item) => (
            <button key={item.id} className={item.id === activeId ? 'history-item selected' : 'history-item'} onClick={() => { setActiveId(item.id); setPage('chat') }}>
              <span>◌</span><span className="history-title">{item.title}</span>
            </button>
          ))}
        </div>
        <div className="sidebar-bottom">
          <div className="service-status"><span className={apiOnline ? 'status-dot online' : 'status-dot'} /> API {apiOnline ? 'connected' : 'unavailable'}</div>
          <div className="profile"><div className="avatar">CF</div><div><strong>Demo workspace</strong><small>{tenant}</small></div><span className="profile-more">···</span></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><i>/</i><strong>{page === 'chat' ? 'Assistant' : page === 'documents' ? 'Knowledge base' : 'Evaluations'}</strong></div>
          <div className="top-actions"><label className="tenant-control"><span>TEAM</span><input value={tenant} aria-label="Team ID" onChange={(event) => setTenant(event.target.value)} /></label><a className="icon-action" href="http://127.0.0.1:3000" target="_blank" rel="noreferrer" title="Open Grafana">▥</a><a className="icon-action" href="http://127.0.0.1:16686" target="_blank" rel="noreferrer" title="Open traces">⌁</a><div className="avatar small-avatar">KS</div></div>
        </header>

        {page === 'chat' && <section className="chat-page">
          <div className="chat-title-row"><div><div className="eyebrow"><span className="sparkle">✳</span> CONTEXT-AWARE ASSISTANT</div><h1>{messages.length ? title : 'What can I help you find?'}</h1><p>Answers grounded in your team’s knowledge, with sources you can verify.</p></div><div className="mode-switch"><button className={mode === 'answer' ? 'chosen' : ''} onClick={() => setMode('answer')}>Grounded</button><button className={mode === 'agent' ? 'chosen' : ''} onClick={() => setMode('agent')}>Agent</button></div></div>
          <div className="message-scroll">
            {messages.length === 0 ? <div className="welcome-block"><div className="welcome-glyph">✳</div><h2>Explore your knowledge base</h2><p>Ask a question and ContextFlow will retrieve relevant documentation, then show exactly where the answer came from.</p><div className="suggestions"><button onClick={() => setQuestion('How should I rotate an exposed API key?')}>How should I rotate an exposed API key? <span>↗</span></button><button onClick={() => setQuestion('How does the token bucket handle bursts?')}>How does the token bucket handle bursts? <span>↗</span></button><button onClick={() => setQuestion('When are failed webhook deliveries retried?')}>When are failed webhook deliveries retried? <span>↗</span></button></div></div> : messages.map((message) => <MessageCard key={message.id} message={message} onApproval={decideApproval} busy={busy} />)}
            {busy && <div className="thinking-row"><div className="thinking-avatar">✳</div><div><strong>{mode === 'agent' ? 'Agent is working' : 'Searching your sources'}</strong><div className="typing-dots"><i /><i /><i /></div></div></div>}
            {error && <div className="error-banner"><strong>Couldn’t complete that request</strong><span>{error}</span></div>}
            <div ref={messageEnd} />
          </div>
          <form className="composer-wrap" onSubmit={(event) => void sendMessage(event)}>
            <div className="composer"><textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={onComposerKeyDown} placeholder="Ask a question about your knowledge base…" rows={2} disabled={busy} /><div className="composer-footer"><div className="composer-hint"><span>↵</span> to send <span className="hint-sep">·</span> shift + ↵ for new line</div><button className="send-button" disabled={!question.trim() || busy} aria-label="Send message">↑</button></div></div>
            <div className="composer-note">ContextFlow can make mistakes. Verify important details in the cited sources.</div>
          </form>
        </section>}

        {page === 'documents' && <section className="content-page"><div className="page-heading"><div className="eyebrow">KNOWLEDGE MANAGEMENT</div><h1>Knowledge base</h1><p>Upload Markdown or text documents to make them available to your team.</p></div><div className="upload-card"><div className="upload-icon">↥</div><h2>Add source documents</h2><p>Choose .md or .txt files. Documents are indexed under the current team ID.</p><button className="primary-button" disabled={uploading} onClick={() => fileInput.current?.click()}>{uploading ? 'Uploading…' : 'Choose files'}</button><input ref={fileInput} type="file" accept=".md,.txt,text/plain,text/markdown" multiple hidden onChange={(event) => void uploadFiles(event.target.files)} />{uploadNotice && <div className="upload-notice">{uploadNotice}</div>}<div className="upload-footnote">Current team <code>{tenant}</code></div></div><div className="info-card"><span className="info-symbol">i</span><div><strong>Source traceability</strong><p>Every indexed chunk keeps its document ID, version, source filename, and character range. Ask the assistant to see verified citations.</p></div></div></section>}

        {page === 'evaluations' && <EvaluationPage evaluation={evaluation} error={evaluationError} />}
      </main>
    </div>
  )
}

function MessageCard({ message, onApproval, busy }: {
  message: Message
  onApproval: (messageId: string, threadId: string, approved: boolean) => void
  busy: boolean
}) {
  const [expanded, setExpanded] = useState<string | null>(null)
  return <article className={`message ${message.role}`}>
    <div className={message.role === 'user' ? 'message-avatar user-avatar' : 'message-avatar assistant-avatar'}>{message.role === 'user' ? 'KS' : '✳'}</div>
    <div className="message-body"><div className="message-author">{message.role === 'user' ? 'You' : 'ContextFlow'}{message.route && <span className="route-chip">{message.route} route</span>}</div><div className="message-text">{message.content}</div>
      {message.role === 'assistant' && message.sources && message.sources.length > 0 && <div className="sources-block"><div className="sources-header"><span>VERIFIED SOURCES</span><span>{message.sources.length} source{message.sources.length === 1 ? '' : 's'}</span></div>{message.sources.map((source) => <div className="source-card" key={source.chunk_id}><button className="source-toggle" onClick={() => setExpanded(expanded === source.chunk_id ? null : source.chunk_id)}><span className="source-file-icon">▤</span><span className="source-main"><strong>{source.source_name}</strong><small>{source.section ?? source.document_id} · chars {source.start_char}–{source.end_char}</small></span><span className="source-cite">{`[cite:${source.chunk_id.slice(0, 8)}…]`}</span><span className="source-chevron">{expanded === source.chunk_id ? '⌃' : '⌄'}</span></button>{expanded === source.chunk_id && <div className="source-excerpt">{source.text}<div className="version-line">Document version <code>{source.document_version}</code></div></div>}</div>)}</div>}
      {message.events && message.events.length > 0 && <div className="trace-block"><div className="sources-header"><span>AGENT TRACE</span><span>{message.events.length} events</span></div>{message.events.map((item, index) => <div className="trace-event" key={`${item.event_type}-${index}`}><i /> <strong>{item.event_type.replaceAll('_', ' ')}</strong><span>{item.route} · {item.outcome}</span></div>)}</div>}
      {message.pendingApproval && message.threadId && <div className="approval-card"><div><strong>Human approval required</strong><p>{message.approvalAction ?? 'Review the requested sensitive action before continuing.'}</p></div><div className="approval-actions"><button className="reject-button" disabled={busy} onClick={() => onApproval(message.id, message.threadId!, false)}>Reject</button><button className="approve-button" disabled={busy} onClick={() => onApproval(message.id, message.threadId!, true)}>Approve</button></div></div>}
      {message.approvalStatus && <div className="approval-recorded">Decision recorded · {message.approvalStatus}. Sensitive actions are not executed.</div>}
      {(message.provider || message.model || message.inputTokens !== undefined) && <div className="answer-meta"><span>{message.provider ?? 'provider'} / {message.model ?? 'model'}</span>{message.inputTokens !== undefined && <span>{message.inputTokens + (message.outputTokens ?? 0)} tokens</span>}{message.latency != null && <span>{Math.round(message.latency)} ms</span>}{message.cost != null && <span>${message.cost.toFixed(5)}</span>}</div>}
    </div>
  </article>
}

function EvaluationPage({ evaluation, error }: { evaluation: EvaluationSummary | null; error: string }) {
  return (
    <section className="content-page evaluations-page">
      <div className="page-heading">
        <div className="eyebrow">QUALITY &amp; SAFETY</div>
        <h1>Evaluation results</h1>
        <p>Curated regression sets provide a repeatable signal as retrieval and orchestration evolve.</p>
      </div>
      {error && <div className="error-banner"><strong>Could not load evaluation summary</strong><span>{error}</span></div>}
      {evaluation && <>
        <div className="evaluation-grid">
          <MetricCard label="RECALL @ 1" value={evaluation.retrieval.recall_at_1.toFixed(3)} detail={`${evaluation.retrieval.cases} retrieval questions`} icon="↗" />
          <MetricCard label="RECALL @ 3" value={evaluation.retrieval.recall_at_3.toFixed(3)} detail="Relevant source in top 3" icon="⌕" />
          <MetricCard label="MEAN RECIPROCAL RANK" value={evaluation.retrieval.mrr.toFixed(3)} detail="Retrieval ranking quality" icon="≋" />
          <MetricCard label="AGENT ROUTING" value={evaluation.routing.accuracy.toFixed(3)} detail={`${evaluation.routing.cases} routing cases`} icon="⌘" />
        </div>
        <div className="evaluation-lower">
          <div className="data-card">
            <div className="card-heading"><div><div className="eyebrow">PROMPT SECURITY</div><h2>Direct injection checks</h2></div><span className="score-pill">{evaluation.direct_injection.f1.toFixed(3)} F1</span></div>
            <div className="security-stats">
              <div><span>Cases</span><strong>{evaluation.direct_injection.cases}</strong></div>
              <div><span>Precision</span><strong>{evaluation.direct_injection.precision.toFixed(3)}</strong></div>
              <div><span>Recall</span><strong>{evaluation.direct_injection.recall.toFixed(3)}</strong></div>
            </div>
            <p className="data-note">Narrow rule-based checks on authored examples; not a general security guarantee.</p>
          </div>
          <div className="data-card answer-quality-card">
            <div className="eyebrow">MODEL-JUDGED</div><h2>Answer quality</h2>
            <div className="not-run"><span>◷</span><div><strong>{evaluation.answer_quality.status === 'not_run' ? 'Waiting for model evaluation' : 'Evaluation available'}</strong><p>Faithfulness and answer relevance need a configured gateway.</p></div></div>
            <code className="command-line">python -m evals.run_answer_quality --limit 3</code>
          </div>
        </div>
        <div className="evaluation-footnote"><span>ⓘ</span> {evaluation.note} <span className="eval-config">{evaluation.retrieval.configuration}</span></div>
      </>}
    </section>
  )
}

function MetricCard({ label, value, detail, icon }: { label: string; value: string; detail: string; icon: string }) {
  return <div className="metric-card"><div className="metric-top"><span>{label}</span><i>{icon}</i></div><strong className="metric-value">{value}</strong><small>{detail}</small><div className="metric-sparkline"><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /></div></div>
}

export default App
