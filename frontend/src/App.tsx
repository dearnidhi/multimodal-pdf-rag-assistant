import { useEffect, useState } from 'react'
import { getStatus, sendChat } from './api'
import UploadPanel from './components/UploadPanel'
import ChatWindow from './components/ChatWindow'
import Sidebar from './components/Sidebar'
import type { ChatMessage, ChatSession, ProcessResult } from './types'
import paryaiLogo from './assets/paryai-logo.png'
import heroBg from './assets/plant-hero.avif'

type Phase = 'checking' | 'upload' | 'chat'

const SESSIONS_KEY = 'plant-doc-chat-sessions'
const ACTIVE_KEY = 'plant-doc-active-session'

function makeSessionId(): string {
  return typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function newSession(): ChatSession {
  return { id: makeSessionId(), title: 'New chat', messages: [], createdAt: Date.now() }
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY)
    const parsed = raw ? JSON.parse(raw) : null
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function App() {
  const [phase, setPhase] = useState<Phase>('checking')
  const [faq, setFaq] = useState<string[]>([])
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string>('')
  const [sending, setSending] = useState(false)
  const [jumpTarget, setJumpTarget] = useState<{ sessionId: string; msgIndex: number; nonce: number } | null>(null)

  useEffect(() => {
    getStatus()
      .then((s) => {
        if (s.ready) {
          setFaq(s.faq)
          const restored = loadSessions()
          if (restored.length > 0) {
            const savedActive = localStorage.getItem(ACTIVE_KEY)
            const activeExists = savedActive && restored.some((r) => r.id === savedActive)
            setSessions(restored)
            setActiveSessionId(activeExists ? (savedActive as string) : restored[0].id)
          } else {
            const s0 = newSession()
            setSessions([s0])
            setActiveSessionId(s0.id)
          }
          setPhase('chat')
        } else {
          setPhase('upload')
        }
      })
      .catch(() => setPhase('upload'))
  }, [])

  useEffect(() => {
    if (sessions.length === 0) return
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions))
    } catch {
      // storage full or unavailable — sessions just won't survive a refresh
    }
  }, [sessions])

  useEffect(() => {
    if (!activeSessionId) return
    try {
      localStorage.setItem(ACTIVE_KEY, activeSessionId)
    } catch {
      // ignore
    }
  }, [activeSessionId])

  const handleReady = (result: ProcessResult) => {
    setFaq(result.faq)
    const s0 = newSession()
    setSessions([s0])
    setActiveSessionId(s0.id)
    setPhase('chat')
  }

  const handleNewChat = () => {
    const s0 = newSession()
    setSessions((prev) => [s0, ...prev])
    setActiveSessionId(s0.id)
    setJumpTarget(null)
  }

  const handleSelectSession = (id: string) => {
    setActiveSessionId(id)
    setJumpTarget(null)
  }

  const handleJumpToQuestion = (sessionId: string, msgIndex: number) => {
    setActiveSessionId(sessionId)
    setJumpTarget({ sessionId, msgIndex, nonce: Date.now() })
  }

  const activeMessages = sessions.find((s) => s.id === activeSessionId)?.messages ?? []

  const handleSend = async (query: string) => {
    const priorMessages = activeMessages
    const optimistic: ChatMessage = { role: 'user', content: query }
    setSessions((prev) =>
      prev.map((s) => (s.id === activeSessionId ? { ...s, messages: [...s.messages, optimistic] } : s)),
    )
    setSending(true)
    try {
      const res = await sendChat(query, priorMessages)
      setSessions((prev) =>
        prev.map((s) =>
          s.id === activeSessionId
            ? { ...s, messages: res.history, title: s.title === 'New chat' ? query.slice(0, 48) : s.title }
            : s,
        ),
      )
    } catch (e) {
      const errMsg: ChatMessage = {
        role: 'assistant',
        content: `❌ **Error:** ${e instanceof Error ? e.message : String(e)}`,
      }
      setSessions((prev) =>
        prev.map((s) => (s.id === activeSessionId ? { ...s, messages: [...s.messages, errMsg] } : s)),
      )
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="relative flex h-screen flex-col overflow-hidden">
      {/* App-wide hero background, visible behind every screen */}
      <div
        aria-hidden
        className="absolute inset-0 -z-20 bg-slate-950 bg-cover bg-center"
        style={{ backgroundImage: `url(${heroBg})` }}
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10"
        style={{
          background:
            'radial-gradient(80% 60% at 50% 20%, rgba(2,10,14,0.5) 0%, rgba(2,10,14,0.8) 60%, rgba(2,8,10,0.94) 100%), linear-gradient(180deg, rgba(12,148,112,0.10) 0%, rgba(2,10,14,0) 30%)',
        }}
      />

      <header className="z-10 flex items-center justify-between border-b border-white/10 bg-slate-950/40 px-5 py-3 backdrop-blur-md">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-brand-400 to-brand-700 text-white shadow-md shadow-brand-600/20">
            <svg className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M9 12.75 11.25 15 15 9.75M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z"
              />
            </svg>
          </div>
          <div className="leading-tight">
            <p className="font-display text-sm font-bold tracking-tight text-white">
              Plant Document Assistant
            </p>
            <p className="text-[11px] text-slate-300">Ask anything about your uploaded manual</p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          {phase === 'chat' && (
            <>
              <button
                type="button"
                onClick={() => {
                  setSessions([])
                  setActiveSessionId('')
                  setPhase('upload')
                }}
                className="rounded-lg border border-white/20 bg-white/10 px-3 py-1.5 text-xs font-semibold text-slate-100 shadow-sm backdrop-blur-sm transition hover:border-white/30 hover:bg-white/15 active:scale-95"
              >
                New PDF
              </button>
            </>
          )}
          <img
            src={paryaiLogo}
            alt="PARYAI Solutions"
            className="h-9 w-auto rounded-md border border-white/20 bg-white object-contain px-1.5 py-1 shadow-sm"
          />
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {phase === 'chat' && (
          <Sidebar
            faq={faq}
            sessions={sessions}
            activeSessionId={activeSessionId}
            onNewChat={handleNewChat}
            onSelectSession={handleSelectSession}
            onPickSuggestion={handleSend}
            onJumpToQuestion={handleJumpToQuestion}
            disabled={sending}
          />
        )}
        <main className="min-h-0 flex-1">
          {phase === 'checking' && (
            <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-300">
              <span className="h-2 w-2 animate-ping rounded-full bg-brand-400" />
              Loading…
            </div>
          )}
          {phase === 'upload' && <UploadPanel onReady={handleReady} />}
          {phase === 'chat' && (
            <ChatWindow
              messages={activeMessages}
              sending={sending}
              onSend={handleSend}
              scrollTarget={jumpTarget && jumpTarget.sessionId === activeSessionId ? jumpTarget : null}
            />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
