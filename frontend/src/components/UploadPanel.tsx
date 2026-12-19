import { useCallback, useEffect, useRef, useState } from 'react'
import { getProgress, uploadPdf } from '../api'
import type { ProcessResult } from '../types'

const POLL_MS = 1200

export default function UploadPanel({ onReady }: { onReady: (result: ProcessResult) => void }) {
  const [dragOver, setDragOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [percent, setPercent] = useState(0)
  const [desc, setDesc] = useState('')
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const pollRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current)
    }
  }, [])

  const pollProgress = useCallback(() => {
    pollRef.current = window.setInterval(async () => {
      try {
        const p = await getProgress()
        setPercent(p.percent)
        setDesc(p.desc)
        if (p.state === 'done' && p.result) {
          if (pollRef.current) window.clearInterval(pollRef.current)
          setBusy(false)
          onReady(p.result)
        } else if (p.state === 'error') {
          if (pollRef.current) window.clearInterval(pollRef.current)
          setBusy(false)
          setError(p.error || 'Processing failed.')
        }
      } catch (e) {
        if (pollRef.current) window.clearInterval(pollRef.current)
        setBusy(false)
        setError(e instanceof Error ? e.message : String(e))
      }
    }, POLL_MS)
  }, [onReady])

  const handleFile = useCallback(
    async (file: File) => {
      if (!file.name.toLowerCase().endsWith('.pdf')) {
        setError('Only PDF files are accepted.')
        return
      }
      setError(null)
      setBusy(true)
      setPercent(0)
      setDesc('Uploading...')
      try {
        await uploadPdf(file)
        pollProgress()
      } catch (e) {
        setBusy(false)
        setError(e instanceof Error ? e.message : String(e))
      }
    },
    [pollProgress],
  )

  return (
    <div className="relative flex h-full flex-col items-center justify-center overflow-hidden px-6">
      <div className="w-full max-w-xl animate-fade-up">
        <div className="mb-6 flex flex-col items-center text-center">
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-brand-400 to-brand-700 shadow-lg shadow-brand-900/40">
            <svg className="h-7 w-7 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.6}
                d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"
              />
            </svg>
          </div>
          <h1 className="font-display text-3xl font-bold tracking-tight text-white drop-shadow-sm">
            Plant Document Assistant
          </h1>
          <p className="mt-2 max-w-sm text-sm text-slate-300">
            Upload a plant or technical manual and get instant, source-cited answers to your
            questions — including diagrams, tables, and specs.
          </p>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            const file = e.dataTransfer.files?.[0]
            if (file) handleFile(file)
          }}
          onClick={() => !busy && fileInputRef.current?.click()}
          className={`group flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-10 text-center backdrop-blur-md transition-all duration-200 ${
            dragOver
              ? 'scale-[1.01] border-brand-400 bg-brand-400/10 shadow-lg shadow-brand-900/30'
              : 'border-white/25 bg-white/10 hover:border-brand-400/70 hover:bg-white/15'
          } ${busy ? 'pointer-events-none opacity-70' : ''}`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) handleFile(file)
              e.target.value = ''
            }}
          />
          <div
            className={`mb-3 flex h-14 w-14 items-center justify-center rounded-full transition-colors ${
              dragOver ? 'bg-brand-400/20' : 'bg-white/10 group-hover:bg-brand-400/15'
            }`}
          >
            <svg
              className={`h-7 w-7 transition-colors ${dragOver ? 'text-brand-300' : 'text-slate-300 group-hover:text-brand-300'}`}
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M12 16.5V9m0 0-3 3m3-3 3 3M6.75 19.5a4.5 4.5 0 0 1-1.41-8.775 5.25 5.25 0 0 1 10.233-2.33 3 3 0 0 1 3.758 3.848A3.752 3.752 0 0 1 18 19.5H6.75Z"
              />
            </svg>
          </div>
          <p className="text-sm font-semibold text-white">
            {busy ? 'Processing…' : 'Click to upload or drag & drop a PDF'}
          </p>
          <p className="mt-1 text-xs text-slate-400">Up to ~4 GB · very large manuals supported</p>
        </div>

        {busy && (
          <div className="mt-5 animate-fade-up rounded-xl border border-white/15 bg-white/10 p-4 backdrop-blur-md">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">{desc || 'Working…'}</span>
              <span className="font-semibold text-brand-300">{Math.round(percent * 100)}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-gradient-to-r from-brand-400 to-brand-600 transition-all duration-300"
                style={{ width: `${Math.round(percent * 100)}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <p className="mt-4 animate-fade-up rounded-xl border border-red-400/30 bg-red-500/10 px-3 py-2.5 text-center text-sm text-red-200 backdrop-blur-md">
            {error}
          </p>
        )}
      </div>
    </div>
  )
}
