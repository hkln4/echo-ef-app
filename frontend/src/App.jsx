import { useState } from "react";

const EF_NORMAL_MIN = 55;
const EF_NORMAL_MAX = 70;

function efStatus(ef) {
  if (ef === null) return { label: "—", color: "text-slate-400" };
  if (ef >= EF_NORMAL_MIN) return { label: "Normal range", color: "text-emerald-400" };
  if (ef >= 40) return { label: "Mildly reduced", color: "text-amber-400" };
  return { label: "Reduced", color: "text-red-400" };
}

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  function handleFileChange(e) {
    setFile(e.target.files[0]);
    setResult(null);
    setError(null);
  }

  async function handleAnalyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://localhost:8000/api/analyze", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) throw new Error("Analysis failed. Please try another video.");
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const status = result ? efStatus(result.ef) : null;

  return (
    <div className="min-h-screen bg-slate-950 clinical-grid text-slate-100">
      <div className="max-w-4xl mx-auto px-6 py-12">

        {/* Header */}
        <header className="mb-10 border-b border-slate-800 pb-6">
          <div className="flex items-center gap-3 mb-2">
            <div className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse"></div>
            <span className="font-mono-tech text-xs tracking-widest text-slate-500 uppercase">
              Cardiac Function Analysis
            </span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">
            Echocardiography EF Estimator
          </h1>
          <p className="text-slate-500 text-sm mt-1">
            Automated LV segmentation, ED/ES detection, and ejection fraction estimation.
          </p>
        </header>

        {/* Upload */}
        <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-6 mb-8">
          <div className="flex flex-col sm:flex-row sm:items-center gap-4">
            <label className="flex-1">
              <input
                type="file"
                accept="video/*"
                onChange={handleFileChange}
                className="block w-full text-sm text-slate-400
                           file:mr-4 file:py-2.5 file:px-5 file:rounded-lg file:border-0
                           file:bg-slate-800 file:text-slate-200 file:font-medium file:cursor-pointer
                           hover:file:bg-slate-700 file:transition"
              />
            </label>
            <button
              onClick={handleAnalyze}
              disabled={!file || loading}
              className="font-mono-tech text-sm tracking-wide bg-emerald-500 hover:bg-emerald-400
                         disabled:bg-slate-700 disabled:text-slate-500 disabled:cursor-not-allowed
                         text-slate-950 font-semibold px-8 py-2.5 rounded-lg transition"
            >
              {loading ? "ANALYZING…" : "ANALYZE"}
            </button>
          </div>
          {file && !loading && (
            <p className="font-mono-tech text-xs text-slate-500 mt-3">
              ▸ {file.name}
            </p>
          )}
        </div>

        {/* Loading */}
        {loading && (
          <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-10 mb-8 flex flex-col items-center">
            <div className="animate-spin h-9 w-9 border-2 border-emerald-400 border-t-transparent rounded-full mb-4"></div>
            <p className="font-mono-tech text-sm text-slate-300 tracking-wide">PROCESSING</p>
            <p className="text-slate-600 text-xs mt-1">Segmentation · temporal analysis · volume estimation</p>
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="border border-red-900 bg-red-950/40 rounded-xl p-4 mb-8 font-mono-tech text-sm text-red-300">
            {error}
          </div>
        )}

        {/* Result */}
        {result && result.ef !== null && (
          <div className="grid md:grid-cols-2 gap-6">

            {/* EF gauge — the signature element */}
            <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-8 flex flex-col justify-center">
              <span className="font-mono-tech text-xs tracking-widest text-slate-500 uppercase mb-4">
                Ejection Fraction
              </span>
              <div className="flex items-baseline gap-2">
                <span className="font-mono-tech text-7xl font-bold tabular-nums">{result.ef}</span>
                <span className="font-mono-tech text-2xl text-slate-500">%</span>
              </div>
              <div className={`mt-3 font-mono-tech text-sm ${status.color}`}>
                {status.label}
              </div>
              {/* Reference scale */}
              <div className="mt-6">
                <div className="h-1.5 w-full rounded-full bg-slate-800 relative overflow-hidden">
                  <div
                    className="absolute h-full bg-emerald-500/30"
                    style={{ left: `${EF_NORMAL_MIN}%`, width: `${EF_NORMAL_MAX - EF_NORMAL_MIN}%` }}
                  ></div>
                  <div
                    className="absolute h-full w-0.5 bg-emerald-400"
                    style={{ left: `${Math.min(result.ef, 100)}%` }}
                  ></div>
                </div>
                <div className="flex justify-between font-mono-tech text-[10px] text-slate-600 mt-1.5">
                  <span>0</span>
                  <span>normal 55–70</span>
                  <span>100</span>
                </div>
              </div>
            </div>

            {/* Metadata */}
            <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-8">
              <span className="font-mono-tech text-xs tracking-widest text-slate-500 uppercase mb-4 block">
                Analysis Summary
              </span>
              <dl className="space-y-3 font-mono-tech text-sm">
                <div className="flex justify-between border-b border-slate-800 pb-2">
                  <dt className="text-slate-500">Cardiac cycles</dt>
                  <dd className="text-slate-200 tabular-nums">{result.n_cycles}</dd>
                </div>
                <div className="flex justify-between border-b border-slate-800 pb-2">
                  <dt className="text-slate-500">Frames analyzed</dt>
                  <dd className="text-slate-200 tabular-nums">{result.n_frames}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Method</dt>
                  <dd className="text-slate-200">peak + LSTM</dd>
                </div>
              </dl>
            </div>

            {/* Video — spans both columns */}
            <div className="md:col-span-2 bg-slate-900/50 border border-slate-800 rounded-xl p-6">
              <span className="font-mono-tech text-xs tracking-widest text-slate-500 uppercase mb-4 block">
                Segmentation Overlay
              </span>
              <video
                controls
                className="w-full rounded-lg bg-black"
                src={`http://localhost:8000${result.video_url}`}
              />
            </div>

            {/* Per-cycle */}
            <div className="md:col-span-2 bg-slate-900/50 border border-slate-800 rounded-xl p-6">
              <span className="font-mono-tech text-xs tracking-widest text-slate-500 uppercase mb-4 block">
                Per-Cycle Measurements
              </span>
              <div className="space-y-2">
                {result.cycles.map((c, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between bg-slate-950/50 border border-slate-800/50 rounded-lg px-4 py-3 font-mono-tech text-sm"
                  >
                    <span className="text-slate-500">
                      <span className="text-slate-600">#{i + 1}</span>
                      <span className="ml-3 text-emerald-400/70">ED {c.ed_frame}</span>
                      <span className="mx-2 text-slate-700">→</span>
                      <span className="text-red-400/70">ES {c.es_frame}</span>
                    </span>
                    <span className="text-slate-200 tabular-nums">{c.ef}%</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* No cycle */}
        {result && result.ef === null && (
          <div className="border border-amber-900 bg-amber-950/30 rounded-xl p-4 font-mono-tech text-sm text-amber-300">
            {result.message || "No valid cardiac cycle detected."}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;