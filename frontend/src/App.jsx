import { useEffect, useRef, useState } from 'react'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const MAX_CHARACTERS = 10_000
const iconPaths = {
  shield: <><path d="M12 3 20 6v5c0 5-3.4 8.3-8 10-4.6-1.7-8-5-8-10V6l8-3Z" /><path d="m9 12 2 2 4-4" /></>,
  sparkle: <><path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z" /><path d="m19 14 .9 2.1L22 17l-2.1.9L20 20l-.9-2.1L16 17l2.1-.9L19 14Z" /></>,
  alert: <><path d="M12 9v4m0 4h.01" /><path d="M10.3 3.9 1.9 18.1A2 2 0 0 0 3.6 21h16.8a2 2 0 0 0 1.7-2.9L13.7 3.9a2 2 0 0 0-3.4 0Z" /></>,
  copy: <><rect x="8" y="8" width="13" height="13" rx="2" /><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3" /></>,
  download: <><path d="M12 3v12m-5-5 5 5 5-5" /><path d="M5 17v4h14v-4" /></>,
  arrow: <><path d="M7 17 17 7M8 7h9v9" /></>,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
  bars: <><path d="M4 19V5m0 14h16" /><path d="M8 15v-3m4 3V8m4 7v-5" /></>,
}

function Icon({ name, className = 'h-4 w-4' }) {
  return <svg aria-hidden="true" className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{iconPaths[name]}</svg>
}
function Pill({ children, tone = 'muted' }) {
  const styles = { muted: 'border-slate-700 bg-slate-800/70 text-slate-300', green: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300', amber: 'border-amber-400/25 bg-amber-400/10 text-amber-200', red: 'border-rose-400/25 bg-rose-400/10 text-rose-200' }
  return <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold ${styles[tone]}`}>{children}</span>
}
function InfoTip({ text }) {
  return <button type="button" className="ml-1 inline-flex align-middle text-slate-500 hover:text-indigo-300 focus:text-indigo-300" title={text} aria-label={text}><Icon name="info" className="h-3.5 w-3.5" /></button>
}
function Panel({ id, eyebrow, title, action, children, className = '' }) {
  return <section id={id} className={`panel min-w-0 rounded-2xl p-5 sm:p-6 ${className}`}><div className="mb-4 flex flex-wrap items-start justify-between gap-3"><div><p className="text-[10px] font-bold uppercase tracking-[0.16em] text-indigo-300">{eyebrow}</p><h2 className="mt-1.5 text-lg font-semibold text-white">{title}</h2></div>{action}</div>{children}</section>
}
function scoreLabel(label) { return label === 'ai_generated' ? 'AI-Generated' : label === 'human_written' ? 'Human-Written' : 'Unknown' }
function formatPercent(value, digits = 1) { return Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : '—' }
function escapeRegex(value) { return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') }
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[character]) }

function HighlightedText({ text, features = [] }) {
  const candidates = features.map((item) => ({ ...item, feature: String(item.feature || '').replace(/^##/, '').trim() })).filter((item) => item.feature.length > 1 && /[A-Za-z0-9]/.test(item.feature)).sort((a, b) => b.feature.length - a.feature.length)
  if (!text || !candidates.length) return <p className="whitespace-pre-wrap break-words text-sm leading-7 text-slate-300">{text}</p>
  const byFeature = new Map(candidates.map((item) => [item.feature.toLowerCase(), item]))
  const expression = new RegExp(`\\b(?:${candidates.map((item) => escapeRegex(item.feature)).join('|')})\\b`, 'giu')
  const pieces = []
  let cursor = 0
  for (const match of text.matchAll(expression)) {
    const start = match.index ?? 0
    if (start > cursor) pieces.push(text.slice(cursor, start))
    const item = byFeature.get(match[0].toLowerCase())
    const style = item?.direction === 'ai_generated' ? 'bg-indigo-400/25 text-indigo-100 ring-1 ring-inset ring-indigo-300/30' : 'bg-emerald-400/20 text-emerald-100 ring-1 ring-inset ring-emerald-300/25'
    pieces.push(<mark key={`${start}-${match[0]}`} className={`rounded px-0.5 ${style}`} title={item?.direction === 'ai_generated' ? 'This feature pushed the model toward AI-generated.' : 'This feature pushed the model toward human-written.'}>{match[0]}</mark>)
    cursor = start + match[0].length
  }
  if (cursor < text.length) pieces.push(text.slice(cursor))
  return <p className="whitespace-pre-wrap break-words text-sm leading-7 text-slate-300">{pieces}</p>
}

function StatCard({ label, value, help }) {
  return <div className="rounded-xl border border-slate-800 bg-[#0b111d] p-4"><div className="flex items-center text-xs font-medium text-slate-400">{label}<InfoTip text={help} /></div><p className="mt-2 text-2xl font-semibold tabular-nums text-white">{value ?? '—'}</p></div>
}
const terms = [
  ['Accuracy', 'How often the model is correct across all test examples. Example: 90% means 90 of 100 test examples were classified correctly.'],
  ['Precision', 'Of the texts predicted as AI, how many were AI in the labeled test data? Higher precision means fewer false alarms.'],
  ['Recall', 'Of the AI texts in the labeled test data, how many did the model find? Higher recall means fewer AI texts were missed.'],
  ['F1-Score', 'A single score that balances precision and recall. It falls when either one is low.'],
  ['ROC-AUC', 'How well the model ranks AI examples above human examples across decision cutoffs. 0.5 is chance ranking; 1.0 is perfect ranking on that test set.'],
  ['Confidence score', 'The bar here is the model output normalized to a percentage. It is not calibrated and is not the real-world chance of authorship.'],
  ['False Positive', 'A human-written example incorrectly labeled AI. This happened 156 times for TF-IDF and 433 times for DistilBERT in this held-out test.'],
  ['False Negative', 'An AI-generated example incorrectly labeled human. This happened 10 times for TF-IDF and 0 times for DistilBERT in this held-out test.'],
  ['Explainable AI', 'Showing which learned words or tokens influenced one result. It describes model behavior; it does not prove authorship.'],
]

function ModelComparison({ comparison }) {
  const baseline = comparison?.models?.baseline
  const transformer = comparison?.models?.transformer
  if (!baseline || !transformer) return <p className="text-sm text-slate-500">Measured comparison data is unavailable.</p>
  const rows = [
    ['Accuracy', 'accuracy', 'How often the model was correct on these held-out examples.'],
    ['Precision', 'precision_ai_generated', 'Of predicted AI examples, the share labeled AI in this test.'],
    ['Recall', 'recall_ai_generated', 'Of AI examples in this test, the share detected.'],
    ['F1-Score', 'f1_ai_generated', 'Balance between AI precision and recall.'],
    ['ROC-AUC', 'roc_auc', 'Ranking separation on this test across cutoffs.'],
  ]
  return <>
    <div className="overflow-x-auto rounded-xl border border-slate-800"><table className="w-full min-w-[760px] text-left text-sm"><thead className="bg-slate-900/80 text-[11px] uppercase tracking-wide text-slate-500"><tr><th className="px-4 py-3">Test measure</th><th className="px-4 py-3">TF-IDF + Logistic Regression</th><th className="px-4 py-3">DistilBERT v2</th></tr></thead><tbody>{rows.map(([label, key, help]) => <tr key={key} className="border-t border-slate-800"><th className="px-4 py-3 font-medium text-slate-300">{label}<InfoTip text={help} /></th><td className="px-4 py-3 tabular-nums text-slate-200">{formatPercent(baseline.test_metrics?.[key], 2)}</td><td className="px-4 py-3 tabular-nums text-slate-200">{formatPercent(transformer.test_metrics?.[key], 2)}</td></tr>)}</tbody><tfoot className="border-t border-slate-800 bg-[#0b111d]"><tr><th className="px-4 py-3 font-medium text-slate-300">Training time (measured)</th><td className="px-4 py-3 text-slate-300">{Number(baseline.training_seconds).toFixed(2)} seconds</td><td className="px-4 py-3 text-slate-300">{(Number(transformer.training_seconds) / 60).toFixed(1)} minutes</td></tr><tr><th className="px-4 py-3 font-medium text-slate-300">Per-text processing time</th><td className="px-4 py-3 text-slate-500">Not measured</td><td className="px-4 py-3 text-slate-500">Not measured</td></tr></tfoot></table></div>
    <div className="mt-4 rounded-xl border border-indigo-300/15 bg-indigo-300/[0.05] p-4 text-sm leading-6 text-slate-300"><strong className="text-indigo-100">On this test only:</strong> TF-IDF has higher accuracy, precision, F1-Score, and ROC-AUC. DistilBERT has higher recall and detected every GPT-4-labeled test example, but mislabeled more human examples as AI. One held-out source does not establish broad generalization.</div>
  </>
}

function MultiGeneratorComparison({ report }) {
  const models = report?.models?.final_models_same_test_rows
  if (!models) return <p className="text-sm text-slate-500">The multi-generator experiment is still being trained or has no saved report.</p>
  const entries = [['TF-IDF + Logistic Regression', models.tfidf_logistic], ['TF-IDF + Linear SVM', models.tfidf_linear_svm], ['DistilBERT', models.distilbert]].filter(([, value]) => value?.overall)
  const fields = [['Accuracy', 'accuracy'], ['Precision', 'precision_ai_generated'], ['Recall', 'recall_ai_generated'], ['F1-Score', 'f1_ai_generated'], ['ROC-AUC', 'roc_auc'], ['False positive rate', 'false_positive_rate']]
  const bestAccuracy = [...entries].sort((left, right) => right[1].overall.accuracy - left[1].overall.accuracy)[0]
  const sourceEstimator = models.source_estimator
  return <>
    <p className="mb-3 text-xs leading-5 text-slate-400">Separate multi-generator experiment · {models.tfidf_logistic.overall.sample_count.toLocaleString()} identical held-out rows. This is distinct from the earlier GPT-4-only experiment.</p>
    <p className="mb-3 rounded-lg border border-indigo-300/15 bg-indigo-300/[0.04] p-3 text-xs leading-5 text-slate-300">On this held-out test mix, {bestAccuracy[0]} has the highest accuracy ({formatPercent(bestAccuracy[1].overall.accuracy, 2)}). This describes these test domains and generator samples only; it does not establish performance on all AI systems.</p>
    {sourceEstimator && <p className="mb-3 rounded-lg border border-slate-800 bg-[#0b111d] p-3 text-xs leading-5 text-slate-400">Separate source estimator · {sourceEstimator.sample_count.toLocaleString()} AI-only test rows · top-choice accuracy {formatPercent(sourceEstimator.accuracy, 2)} · after Unknown abstention: accuracy {formatPercent(sourceEstimator.selective_accuracy, 2)} at {formatPercent(sourceEstimator.coverage, 2)} coverage. It compares four labeled families only; its scores are uncalibrated and may say the wrong source.</p>}
    <div className="overflow-x-auto rounded-xl border border-slate-800"><table className="w-full min-w-[680px] text-left text-sm"><thead className="bg-slate-900/80 text-[11px] uppercase tracking-wide text-slate-500"><tr><th className="px-4 py-3">Test measure</th>{entries.map(([name]) => <th key={name} className="px-4 py-3">{name}</th>)}</tr></thead><tbody>{fields.map(([label, key]) => <tr key={key} className="border-t border-slate-800"><th className="px-4 py-3 font-medium text-slate-300">{label}</th>{entries.map(([name, model]) => <td key={name} className="px-4 py-3 tabular-nums text-slate-200">{formatPercent(model.overall[key], 2)}</td>)}</tr>)}</tbody></table></div>
    <details className="mt-3 rounded-xl border border-slate-800 bg-[#0b111d] p-4"><summary className="cursor-pointer text-sm font-semibold text-slate-200">Confusion matrices and per-generator results</summary><div className="mt-3 grid gap-3 md:grid-cols-2">{entries.map(([name, model]) => <div key={name} className="rounded-lg border border-slate-800 p-3"><p className="text-xs font-semibold text-slate-300">{name} · confusion matrix</p><p className="mt-1 text-xs text-slate-500">Rows = actual human, AI; columns = predicted human, AI.</p><code className="mt-2 block text-xs text-slate-200">{JSON.stringify(model.overall.confusion_matrix_rows_true_columns_predicted)}</code><div className="mt-3 space-y-1">{Object.entries(model.by_generator || {}).map(([source, metrics]) => <p key={source} className="text-xs text-slate-400">{source}: F1 {formatPercent(metrics.f1_ai_generated, 1)} · AUC {formatPercent(metrics.roc_auc, 1)} · n={metrics.sample_count}</p>)}</div></div>)}</div></details>
    <details className="mt-4 rounded-xl border border-slate-800 bg-[#0b111d] p-4"><summary className="cursor-pointer text-sm font-semibold text-slate-200">Leave-one-generator-out results</summary><p className="mt-2 text-xs leading-5 text-slate-500">Each fold removes that generator from training and validation. The test also uses held-out writing domains, so these numbers measure both generator and domain shift.</p><div className="mt-3 space-y-3">{Object.entries(report.models.leave_one_generator_out || {}).map(([source, fold]) => <div key={source} className="rounded-lg border border-slate-800 p-3"><p className="mb-2 text-xs font-semibold text-indigo-200">Left out: {source}</p><div className="grid gap-2 sm:grid-cols-3">{['tfidf_logistic', 'tfidf_linear_svm', 'distilbert'].filter((key) => fold[key]).map((key) => <p key={key} className="text-xs text-slate-400">{key.replaceAll('_', ' ')} · unseen-source F1 {formatPercent(fold[key].unseen_generator_metrics?.f1_ai_generated, 1)} · AUC {formatPercent(fold[key].unseen_generator_metrics?.roc_auc, 1)}</p>)}</div></div>)}</div></details>
  </>
}

export default function App() {
  const [text, setText] = useState('')
  const [health, setHealth] = useState('checking')
  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [multiGeneratorReport, setMultiGeneratorReport] = useState(null)
  const [finalModelReport, setFinalModelReport] = useState(null)
  const [dataset, setDataset] = useState(null)
  const [selectedModel, setSelectedModel] = useState('final_distilbert')
  const [copyMessage, setCopyMessage] = useState('')
  const analysisRequestId = useRef(0)

  useEffect(() => {
    let active = true
    fetch(`${API_BASE_URL}/health`).then((response) => { if (!response.ok) throw new Error('Health check failed'); return response.json() }).then(() => active && setHealth('online')).catch(() => active && setHealth('offline'))
    fetch(`${API_BASE_URL}/api/v1/comparison`).then((response) => response.ok ? response.json() : null).then((value) => active && setComparison(value)).catch(() => active && setComparison(null))
    fetch(`${API_BASE_URL}/api/v1/dataset`).then((response) => response.ok ? response.json() : null).then((value) => active && setDataset(value)).catch(() => active && setDataset(null))
    fetch(`${API_BASE_URL}/api/v1/multigenerator`).then((response) => response.ok ? response.json() : null).then((value) => active && setMultiGeneratorReport(value)).catch(() => active && setMultiGeneratorReport(null))
    fetch(`${API_BASE_URL}/api/v1/final-model`).then((response) => response.ok ? response.json() : null).then((value) => active && setFinalModelReport(value)).catch(() => active && setFinalModelReport(null))
    return () => { active = false }
  }, [])

  async function handleAnalyze(event) {
    event.preventDefault()
    if (!text.trim()) { setMessage('Enter some text before starting the analysis.'); return }
    const requestId = ++analysisRequestId.current
    const modelForRequest = selectedModel
    setMessage(null); setPrediction(null); setLoading(true)
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/detect`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, model: modelForRequest }) })
      const payload = await response.json().catch(() => ({}))
      if (requestId !== analysisRequestId.current) return
      if (!response.ok) setMessage(payload?.detail?.message || payload?.detail?.[0]?.msg || 'The analysis could not be completed. Check the text and try again.')
      else setPrediction(payload)
    } catch {
      if (requestId !== analysisRequestId.current) return
      setMessage('Could not reach the VeriText-X API. Check that the backend is running.')
      setHealth('offline')
    } finally { if (requestId === analysisRequestId.current) setLoading(false) }
  }

  function changeModel(model) {
    analysisRequestId.current += 1; setSelectedModel(model); setPrediction(null); setMessage(null); setLoading(false); setCopyMessage('')
  }
  function changeText(value) {
    analysisRequestId.current += 1; setText(value.slice(0, MAX_CHARACTERS)); setMessage(null); setPrediction(null); setLoading(false); setCopyMessage('')
  }
  async function copyResults() {
    if (!prediction) return
    try {
      const a = prediction.text_analysis || {}
      const features = (prediction.explanation?.features || []).map((item) => `- ${item.feature}: ${item.direction === 'ai_generated' ? 'toward AI' : 'toward human'} (${item.contribution.toFixed(4)})`)
      const sourceInfo = prediction.source_analysis
       const report = [`VeriText-X analysis`, `Prediction: ${scoreLabel(prediction.predicted_label)}`, `Model: ${prediction.model_id}`, `Raw model score: ${Number(prediction.score).toFixed(6)} (${prediction.score_type.replaceAll('_', ' ')})`, `Threshold: ${prediction.threshold ?? 'Not applicable'}`, `Score is uncalibrated and is not a probability or confidence percentage.`, `AI source: ${sourceInfo?.most_likely_source || 'Unknown'} (${sourceInfo?.message || 'not supported'})`, `Text: ${a.word_count} words, ${a.character_count} characters, ${a.sentence_count} sentences, ${a.paragraph_count} paragraphs`, `Average sentence length: ${a.average_sentence_length} words`, `Explanation: ${prediction.explanation?.summary || 'Unavailable'}`, ...features, ...(prediction.limitations || []), '', 'This experiment cannot prove authorship.', '', 'Submitted text:', text].join('\n')
      await navigator.clipboard.writeText(report); setCopyMessage('Results copied.')
    } catch { setCopyMessage('Clipboard access is unavailable in this browser.') }
  }
  function downloadReport() {
    if (!prediction) return
    const safeText = escapeHtml(text.length > 4000 ? `${text.slice(0, 4000)}\n[Excerpt truncated in report]` : text)
    const safeFeatures = (prediction.explanation?.features || []).map((item) => `<li>${escapeHtml(item.feature)} — ${escapeHtml(item.direction === 'ai_generated' ? 'toward AI' : 'toward human')} (${Number(item.contribution).toFixed(4)})</li>`).join('')
    const safeLimitations = (prediction.limitations || []).map((item) => `<li>${escapeHtml(item)}</li>`).join('')
    const page = window.open('', '_blank', 'noopener,noreferrer,width=850,height=750')
    if (!page) { setCopyMessage('Allow pop-ups to print the report as PDF.'); return }
    page.document.write(`<!doctype html><html><head><title>VeriText-X analysis</title><style>body{font:15px/1.55 Arial,sans-serif;color:#172033;max-width:800px;margin:36px auto;padding:0 24px}h1,h2{color:#111827}.warning{padding:12px;background:#fff7ed;border:1px solid #fed7aa;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f4f6;padding:14px;border-radius:8px}li{margin:5px 0}@media print{button{display:none}}</style></head><body><h1>VeriText-X individual analysis</h1><p><b>Prediction:</b> ${escapeHtml(scoreLabel(prediction.predicted_label))}</p><p><b>Model:</b> ${escapeHtml(prediction.model_id)}</p><p><b>Raw model score:</b> ${Number(prediction.score).toFixed(6)} (${escapeHtml(prediction.score_type.replaceAll('_', ' '))})</p><p><b>AI threshold:</b> ${prediction.threshold == null ? 'Not applicable' : Number(prediction.threshold).toFixed(6)}</p><p>This raw score is uncalibrated. It is not a probability or confidence percentage.</p><div class="warning"><b>Reliability warning</b><ul>${safeLimitations || '<li>This tool can misclassify text and is not proof of authorship.</li>'}</ul></div><h2>Explanation</h2><p>${escapeHtml(prediction.explanation?.summary || 'No explanation was available for this result.')}</p><ul>${safeFeatures}</ul><h2>Submitted text (excerpt where needed)</h2><pre>${safeText}</pre><button onclick="window.print()">Print or save as PDF</button></body></html>`)
    page.document.close()
    page.focus()
    page.print()
  }

  const healthLabel = { checking: 'Checking API', online: 'API connected', offline: 'API unavailable' }[health]
  const analysis = prediction?.text_analysis
  const multiDataset = dataset?.multi_generator_dataset
  const sourceCategories = dataset?.source_categories || []

  return <div className="dashboard-shell min-h-screen text-slate-200">
    <header className="border-b border-slate-800/80 bg-[#080d18]/90">
      <div className="mx-auto flex max-w-4xl items-center justify-between px-5 py-5 sm:px-8">
        <a href="#overview" className="flex items-center gap-3" aria-label="VeriText-X home">
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-indigo-500/15 text-indigo-300"><Icon name="shield" /></span>
          <span className="text-lg font-bold text-white">VeriText<span className="text-indigo-300">-X</span></span>
        </a>
        <span className="inline-flex items-center gap-2 text-xs text-slate-400" role="status" aria-live="polite">
          <span className={`h-2 w-2 rounded-full ${health === 'online' ? 'bg-emerald-400' : health === 'offline' ? 'bg-rose-400' : 'bg-amber-300'}`} />
          {healthLabel}
        </span>
      </div>
    </header>

    <main id="overview" className="mx-auto max-w-3xl space-y-8 px-5 pb-12 pt-12 sm:px-8 sm:pt-16">
      <section>
        <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">AI Text Detection</h1>
        <p className="mt-3 text-sm leading-6 text-slate-400">Paste text below to see how the selected detector classifies it.</p>
      </section>

      <form onSubmit={handleAnalyze} className="space-y-4">
        <label htmlFor="text-input" className="sr-only">Text to analyze</label>
        <textarea id="text-input" value={text} onChange={(event) => changeText(event.target.value)} maxLength={MAX_CHARACTERS} placeholder="Paste or type text here…" className="analysis-input h-64 w-full resize-y rounded-xl border p-4 text-sm leading-7 text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-indigo-400/70 focus:ring-4 focus:ring-indigo-500/10 sm:h-72" />
        <div className="flex items-center justify-between text-xs text-slate-500">
          <span>Text stays in this session and is sent to the local VeriText-X API.</span>
          <span className={text.length >= MAX_CHARACTERS ? 'font-semibold text-amber-300' : ''}>{text.length.toLocaleString()} / 10,000</span>
        </div>
        {message && <div role="alert" className="rounded-lg border border-rose-300/20 bg-rose-300/[0.07] px-4 py-3 text-sm leading-6 text-rose-200">{message}</div>}
        <div className="flex flex-col-reverse gap-3 sm:flex-row sm:justify-end">
          <button type="button" onClick={() => changeText('')} disabled={!text && !message} className="rounded-lg border border-slate-700 px-4 py-3 text-sm font-medium text-slate-300 transition hover:bg-slate-800 disabled:opacity-40">Clear</button>
          <button type="submit" disabled={loading || !text.trim()} className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-500 px-6 py-3 text-sm font-semibold text-white transition hover:bg-indigo-400 focus:outline-none focus:ring-4 focus:ring-indigo-400/20 disabled:opacity-45">
            {loading ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />Analyzing…</> : 'Analyze Text'}
          </button>
        </div>
      </form>

      {prediction && <section aria-live="polite" aria-labelledby="prediction-title" className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 sm:p-7">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] text-indigo-300">Your result</p>
        <h2 id="prediction-title" className={`mt-2 text-2xl font-semibold ${prediction.predicted_label === 'ai_generated' ? 'text-indigo-100' : 'text-emerald-100'}`}>{scoreLabel(prediction.predicted_label)}</h2>
        <p className="mt-2 text-sm text-slate-400">Model: {prediction.model_id === 'veritext-l2r-v3-final-distilbert-v1' ? 'DistilBERT · four historical generator families' : prediction.model_id}</p>

        {Number.isFinite(prediction.model_score?.value) && <div className="mt-5">
          <div className="flex items-center justify-between gap-3 text-xs"><span className="font-medium text-slate-300">Uncalibrated model score</span><span className="tabular-nums text-slate-300">{formatPercent(prediction.model_score.value)}</span></div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800" role="progressbar" aria-label="Uncalibrated model score, not probability" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(prediction.model_score.value * 100)}><div className="h-full rounded-full bg-indigo-400" style={{ width: `${Math.max(0, Math.min(100, prediction.model_score.value * 100))}%` }} /></div>
          <p className="mt-1 text-xs text-slate-500">This score is not a probability or the chance of authorship.</p>
        </div>}

        <div className="mt-6 border-t border-slate-800 pt-5">
          <h3 className="text-sm font-semibold text-white">Why this result?</h3>
          {prediction.explanation?.available && prediction.explanation.features?.length ? <>
            <p className="mt-2 text-sm leading-6 text-slate-400">These words or text pieces influenced the detector. They do not prove who wrote the text.</p>
            <ul className="mt-3 flex flex-wrap gap-2">{prediction.explanation.features.slice(0, 3).map((item, index) => <li key={`${item.feature}-${index}`} className={`rounded-md px-2.5 py-1.5 text-xs ${item.direction === 'ai_generated' ? 'bg-indigo-400/15 text-indigo-100' : 'bg-emerald-400/15 text-emerald-100'}`}>{String(item.feature).replace(/^##/, '')} · toward {item.direction === 'ai_generated' ? 'AI' : 'human'}</li>)}</ul>
          </> : <p className="mt-2 text-sm leading-6 text-slate-400">A text-level explanation is not available for this result. The prediction is still an estimate, not proof of authorship.</p>}
        </div>

        <p className="mt-5 rounded-lg border border-amber-300/20 bg-amber-300/[0.05] px-3 py-2.5 text-xs leading-5 text-amber-100/90">Reliability note: this tool can misclassify human-written text and has not been tested on every AI model or version.</p>
        <div className="mt-4">
          <button type="button" onClick={downloadReport} className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800" title="Print or save this individual analysis as PDF">Download analysis as PDF</button>
          {copyMessage && <span role="status" className="ml-3 text-xs text-emerald-300">{copyMessage}</span>}
        </div>
      </section>}

      <details className="research-details rounded-xl border border-slate-800 bg-[#0b111d]/70">
        <summary className="cursor-pointer px-4 py-4 text-sm font-semibold text-slate-200">Research &amp; Model Details</summary>
        <div className="space-y-5 border-t border-slate-800 p-4 sm:p-5">
          <section className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div><h2 className="text-sm font-semibold text-white">Choose a detector</h2><p className="mt-1 text-xs leading-5 text-slate-500">The final DistilBERT model is selected by default. Older experiments remain available here.</p></div>
            <select id="model-select" value={selectedModel} onChange={(event) => changeModel(event.target.value)} aria-label="Select detection model" className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 outline-none focus:border-indigo-400/70">
              <option value="baseline">TF-IDF baseline · GPT-4 holdout</option><option value="transformer">DistilBERT v2 · GPT-4 holdout</option><option value="multigen_logistic">TF-IDF Logistic Regression · multi-generator</option><option value="multigen_svm">TF-IDF Linear SVM · multi-generator</option><option value="multigen_transformer">DistilBERT · multi-generator</option><option value="final_distilbert">Final DistilBERT · all four known sources</option>
            </select>
          </section>

          <section className="rounded-lg border border-slate-800 p-4">
            <h3 className="text-sm font-semibold text-white">AI source estimate</h3>
            <p className="mt-2 text-xs leading-5 text-slate-400">{prediction?.source_analysis?.message || 'Source estimates are available only in selected research models. Exact generator identification is not guaranteed.'}</p>
            {prediction?.source_analysis?.estimated_scores?.length > 0 && <ul className="mt-3 space-y-1 text-xs text-slate-400">{prediction.source_analysis.estimated_scores.map((item) => <li key={item.category}>{item.category}: {formatPercent(item.score)} <span className="text-slate-600">(uncalibrated model score)</span></li>)}</ul>}
          </section>

          {prediction && <section className="rounded-lg border border-slate-800 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2"><h3 className="text-sm font-semibold text-white">Detailed explanation</h3><button type="button" onClick={copyResults} className="rounded-md border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800">Copy analysis</button></div>
            <p className="mt-2 text-xs leading-5 text-slate-400">{prediction.explanation?.summary || 'No detailed explanation was returned for this model.'}</p>
            {prediction.explanation?.available && <><div className="mt-3 rounded-lg bg-[#080d18] p-3"><HighlightedText text={text} features={prediction.explanation.features} /></div><ul className="mt-3 space-y-1 text-xs text-slate-400">{prediction.explanation.features.map((item, index) => <li key={`${item.feature}-${index}`}>{item.feature}: toward {item.direction === 'ai_generated' ? 'AI' : 'human'} ({Number(item.contribution).toFixed(4)})</li>)}</ul></>}
            <p className="mt-3 text-xs leading-5 text-slate-500">Token attribution estimates which learned text pieces influenced this result. It is approximate and is not proof of why the text was generated. DistilBERT Integrated Gradients can have a nonzero completeness difference.</p>
          </section>}
          {copyMessage && <p role="status" className="text-xs text-emerald-300">{copyMessage}</p>}

          <Panel eyebrow="Methodology" title="Transformer representations &amp; research methodology">
            <div className="space-y-3 text-xs leading-5 text-slate-400">
              <p><strong className="text-slate-200">Transformer-based representations:</strong> VeriText-X fine-tunes <code className="text-indigo-200">distilbert-base-uncased</code> (6-layer Transformer encoder, WordPiece vocabulary of 30,522 tokens, maximum 256 tokens) to capture contextual semantic and syntactic patterns. For the final production model, classification compares the raw <code className="text-indigo-200">AI logit − human logit</code> margin against the validation-selected cutoff (<code className="text-indigo-200">3.1534</code>) without inventing probability or confidence scores.</p>
              <p><strong className="text-slate-200">Baseline &amp; cross-model evaluation:</strong> DistilBERT is compared on identical held-out test splits against TF-IDF + Logistic Regression and TF-IDF + Linear SVM baselines. Cross-model generalization is measured via Leave-One-Generator-Out (LOGO) folds across GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct, alongside held-out writing domains.</p>
              <p><strong className="text-slate-200">Explainable AI (Integrated Gradients):</strong> Token-level explanations integrate gradients of the AI-minus-human logit margin from a zero-embedding reference over 32 trapezoidal steps. Attributions describe local model sensitivity and are not proof of authorship.</p>
            </div>
          </Panel>

          <Panel id="comparison" eyebrow="Research results" title="Original GPT-4 held-out comparison"><ModelComparison comparison={comparison} /></Panel>
          <Panel eyebrow="Research results" title="Cross-generator experiments"><MultiGeneratorComparison report={multiGeneratorReport} /></Panel>

          <Panel eyebrow="Research results" title="Final all-source DistilBERT evaluation" action={finalModelReport ? <Pill tone="green">Saved report</Pill> : <Pill>Report unavailable</Pill>}>
            {!finalModelReport ? <p className="text-xs text-slate-500">Saved evaluation report is unavailable.</p> : <>
              <p className="mb-3 text-xs leading-5 text-slate-400">This model was trained on four historical generator families, so it is not a leave-one-generator-out model. These are saved test metrics, not live prediction confidence.</p>
              <div className="grid gap-2 sm:grid-cols-3">{Object.entries(finalModelReport.overall_test_metrics || {}).filter(([key]) => ['accuracy', 'precision_ai_generated', 'recall_ai_generated', 'f1_ai_generated', 'roc_auc', 'human_false_positive_rate'].includes(key)).map(([key, value]) => <StatCard key={key} label={key.replaceAll('_', ' ')} value={formatPercent(value, 2)} help="Measured on the saved held-out test set." />)}</div>
              <p className="mt-3 text-xs leading-5 text-slate-500">Test size: {finalModelReport.overall_test_metrics?.sample_count?.toLocaleString()}. Validation-selected cutoff: {Number(finalModelReport.selected_validation_threshold).toFixed(4)} raw logit margin, not a probability. Trained on GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct. Unseen generators and current versions are not established; exact source identification is unsupported.</p>
            </>}
          </Panel>

          <Panel eyebrow="Research guide" title="Understand evaluation terms"><div className="grid gap-3 sm:grid-cols-2">{terms.map(([title, description]) => <article key={title} className="rounded-lg border border-slate-800 bg-[#080d18] p-3"><h3 className="flex items-center text-xs font-semibold text-slate-200">{title}<InfoTip text={description} /></h3><p className="mt-1 text-xs leading-5 text-slate-500">{description}</p></article>)}</div></Panel>

          <Panel id="dataset-info" eyebrow="Research transparency" title="Dataset & Evaluation Information">
            {!dataset ? <p className="text-xs text-slate-500">Dataset information could not be loaded from the API.</p> : <div className="space-y-4 text-xs leading-5 text-slate-400">
              <div><p className="font-semibold text-slate-200">{dataset.dataset_name}</p><a href={dataset.source_url} target="_blank" rel="noreferrer" className="text-indigo-300 underline">Dataset source</a><p>{dataset.license}</p><p>Train: {dataset.split_counts?.train?.toLocaleString()} · Validation: {dataset.split_counts?.validation?.toLocaleString()} · Test: {dataset.split_counts?.test?.toLocaleString()}</p></div>
              <p>{dataset.split_methodology} Held-out AI source: {dataset.held_out_ai_source}. {dataset.known_limitations?.join(' ')}</p>
              <p>AI source labels: {dataset.ai_source_labels?.map((item) => `${item.label} (${item.sample_count})`).join(', ') || 'Unavailable'}.</p>
              <p>Source prediction categories are limited to labeled data; presence in a dataset does not mean the application can identify a source.</p>
              {multiDataset && <div className="border-t border-slate-800 pt-3"><p className="font-semibold text-slate-200">Separate multi-generator dataset · {multiDataset.name}</p><p>{multiDataset.prepared_sample_count?.toLocaleString()} examples · {multiDataset.license} · repository snapshot {multiDataset.repository_commit}.</p><p>Train domains: {multiDataset.domain_assignment?.train?.join(', ')}. Validation domains: {multiDataset.domain_assignment?.validation?.join(', ')}. Test domains: {multiDataset.domain_assignment?.test?.join(', ')}.</p><p>Generators: {multiDataset.generator_labels?.join(', ')}. Other/current generators have not been validated.</p><p>Limitations: {multiDataset.excluded_domain_reason}</p></div>}
            </div>}
          </Panel>
        </div>
      </details>

      <footer className="border-t border-slate-800 pt-4 text-center text-xs text-slate-600">VeriText-X · Results are estimates and do not prove authorship.</footer>
    </main>
  </div>
}

