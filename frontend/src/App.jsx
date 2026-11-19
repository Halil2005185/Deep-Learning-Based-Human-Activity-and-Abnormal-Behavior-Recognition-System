import { useEffect, useState } from 'react'
import { prepare } from './data.js'
import LiveDemo from './components/LiveDemo.jsx'
import Results from './components/Results.jsx'

const TABS = [
  { id: 'demo', label: 'Live demo' },
  { id: 'results', label: 'Results' },
]

export default function App() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  // The tab is kept in the URL (#demo / #results), so a page reload stays on the same tab.
  const [tab, setTabState] = useState(location.hash === '#results' ? 'results' : 'demo')
  const setTab = (t) => {
    setTabState(t)
    history.replaceState(null, '', `#${t}`)
  }

  useEffect(() => {
    fetch('data.json')
      .then((r) => {
        if (!r.ok) throw new Error(`data.json not found (HTTP ${r.status})`)
        return r.json()
      })
      .then((d) => setData(prepare(d)))
      .catch((e) => setError(e.message))
  }, [])

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Fall &amp; Activity Recognition</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Random Forest on the UniMiB SHAR smartphone accelerometer · demo models trained on
            subjects 1-24 · every window shown here is from the unseen subjects 25-30
          </p>
        </div>
        <nav className="flex rounded-lg bg-slate-200 p-1 dark:bg-slate-800">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={`rounded-md px-4 py-1.5 text-sm font-medium transition ${
                tab === t.id
                  ? 'bg-white shadow-sm dark:bg-slate-950'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 p-4 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200">
          <p className="font-semibold">Could not load the data: {error}</p>
          <p className="mt-1">
            Create it first, from the har-project folder: <code>.\bin\demo.exe export</code>
          </p>
        </div>
      )}
      {!data && !error && <p className="text-slate-500">Loading 2,336 windows…</p>}
      {data && tab === 'demo' && <LiveDemo data={data} />}
      {data && tab === 'results' && <Results data={data} />}
    </div>
  )
}
