import type { ChatSession } from '../types'

export default function Sidebar({
  faq,
  sessions,
  activeSessionId,
  onNewChat,
  onSelectSession,
  onPickSuggestion,
  onJumpToQuestion,
  disabled,
}: {
  faq: string[]
  sessions: ChatSession[]
  activeSessionId: string
  onNewChat: () => void
  onSelectSession: (id: string) => void
  onPickSuggestion: (question: string) => void
  onJumpToQuestion: (sessionId: string, msgIndex: number) => void
  disabled: boolean
}) {
  const questions = faq.filter((q) => q.trim().length > 0)

  // Every question ever asked, across every chat — newest chat first (matching
  // `sessions`' own order), oldest-to-newest within each chat.
  const allQuestions = sessions.flatMap((s) =>
    s.messages
      .map((m, i) => ({ msgIndex: i, text: m.content, role: m.role }))
      .filter((m) => m.role === 'user')
      .map((m) => ({ sessionId: s.id, msgIndex: m.msgIndex, text: m.text })),
  )

  return (
    <aside className="flex w-72 shrink-0 flex-col border-r border-white/10 bg-slate-950/50 backdrop-blur-md">
      <div className="p-3">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-3 py-2.5 text-sm font-medium text-white transition hover:border-brand-400/50 hover:bg-white/10 active:scale-[0.98]"
        >
          <svg className="h-4 w-4 text-brand-300" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4.5v15m7.5-7.5h-15" />
          </svg>
          New Chat
        </button>
      </div>

      <div className="thin-scroll min-h-0 flex-1 overflow-y-auto px-3 pb-3">
        {questions.length > 0 && (
          <div className="mb-4">
            <p className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Suggested
            </p>
            <div className="flex flex-col gap-1.5">
              {questions.map((q, i) => (
                <button
                  key={i}
                  type="button"
                  disabled={disabled}
                  onClick={() => onPickSuggestion(q)}
                  className="flex items-start gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-slate-300 transition hover:bg-white/10 hover:text-white disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <svg
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-brand-400"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9.879 7.519c1.171-1.025 3.071-1.025 4.242 0 1.172 1.025 1.172 2.687 0 3.712-.203.179-.43.326-.67.442-.745.361-1.45.999-1.45 1.827v.75M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z"
                    />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 17.25h.007v.008H12v-.008Z" />
                  </svg>
                  <span className="leading-snug">{q}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {sessions.length > 0 && (
          <div>
            <p className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Recent
            </p>
            <div className="flex flex-col gap-1">
              {sessions.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSelectSession(s.id)}
                  className={`truncate rounded-lg px-2.5 py-2 text-left text-xs transition ${
                    s.id === activeSessionId
                      ? 'bg-brand-400/15 text-white'
                      : 'text-slate-400 hover:bg-white/10 hover:text-slate-200'
                  }`}
                >
                  {s.title}
                </button>
              ))}
            </div>
          </div>
        )}

        {allQuestions.length > 0 && (
          <div>
            <p className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              History
            </p>
            <div className="flex flex-col gap-1">
              {allQuestions.map((q, i) => (
                <button
                  key={`${q.sessionId}-${q.msgIndex}-${i}`}
                  type="button"
                  onClick={() => onJumpToQuestion(q.sessionId, q.msgIndex)}
                  className="truncate rounded-lg px-2.5 py-2 text-left text-xs text-slate-400 transition hover:bg-white/10 hover:text-slate-200"
                  title={q.text}
                >
                  {q.text}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  )
}
