import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import "./studio.css";

const API: string =
  (import.meta as any).env?.VITE_STUDIO_API ?? "http://localhost:8000";

export type Rig = "hugo" | "quori" | "toasty";
const RIG_NAMES: Rig[] = ["hugo", "quori", "toasty"];

type RobotDoc = {
  robot: string;
  mapping_status: string;
  controls: Record<string, number>;
};
export type StudioResult = {
  expression: string;
  seed: number;
  stem: string;
  image: string;
  overlay: string;
  features: Record<string, number>;
  blendshapes: Record<string, number>;
  robots: Record<string, RobotDoc>;
};
type Job = {
  status: "queued" | "running" | "done" | "error";
  stage: string;
  progress: number;
  attempt?: number;
  result?: StudioResult;
  error?: string;
};
type ServerStatus = {
  model: "idle" | "loading" | "ready" | "error";
  error?: string | null;
};

export type ApplyFn = (controls: Record<string, number>) => {
  applied: number;
  skipped: number;
  overrides: number;
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const pct = (v: number) => `${Math.min(100, Math.abs(v) * 100)}%`;

// Resolve a server-returned path against the API origin. Handles paths with
// or without a leading slash, plus absolute URLs and data URIs.
const imgUrl = (p: string) =>
  /^(https?:|data:)/.test(p) ? p : `${API}${p.startsWith("/") ? "" : "/"}${p}`;

const logImgError = (e: React.SyntheticEvent<HTMLImageElement>) =>
  console.error("Face Studio image failed to load:", e.currentTarget.src);

export function StudioPanel({
  faceId,
  ready,
  apply,
  rig,
  onRigChange,
  result,
  onResult,
  children,
}: {
  faceId: string;
  ready: boolean;
  apply: ApplyFn;
  rig: Rig;
  onRigChange: (r: Rig) => void;
  result: StudioResult | null;
  onResult: (r: StudioResult | null) => void;
  children?: ReactNode;
}) {
  const [text, setText] = useState("");
  const [seed, setSeed] = useState(0);
  const [server, setServer] = useState<ServerStatus | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [autoApply, setAutoApply] = useState(true);
  const [message, setMessage] = useState<string | null>(null);
  const applyRef = useRef(apply);
  applyRef.current = apply;
  const busy = job?.status === "queued" || job?.status === "running";

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const tick = async () => {
      try {
        const res = await fetch(`${API}/api/status`);
        if (!stop) setServer(await res.json());
      } catch {
        if (!stop) setServer(null);
      }
      if (!stop) timer = window.setTimeout(tick, 3000);
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, []);

  // Applies the controls for the currently selected rig.
  const applyResult = useCallback(
    (res: StudioResult) => {
      const doc = res.robots[rig];
      if (!doc) {
        setMessage(
          `This run has no ${rig} controls (it made: ${Object.keys(res.robots).join(", ") || "none"}).`,
        );
        return;
      }
      try {
        const r = applyRef.current(doc.controls);
        setMessage(`Applied ${r.applied} ${rig} controls to ${faceId}.`);
      } catch (e) {
        setMessage(
          e instanceof Error ? e.message : "Could not apply controls.",
        );
      }
    },
    [rig, faceId],
  );

  // Auto-apply whenever the result, rig, or loaded face changes. Waits for
  // the runtime to be ready (the provider remounts on rig switch), then one
  // frame more so the runtime's neutral-pose staging has already run.
  useEffect(() => {
    if (!result || !autoApply || !ready) return;
    const id = requestAnimationFrame(() => applyResult(result));
    return () => cancelAnimationFrame(id);
  }, [result, autoApply, ready, applyResult]);

  const run = async () => {
    const expression = text.trim();
    if (!expression || busy) return;
    setMessage(null);
    try {
      const res = await fetch(`${API}/api/jobs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expression, seed }),
      });
      if (!res.ok) throw new Error(await res.text());
      const { id } = await res.json();
      for (;;) {
        const j: Job = await (await fetch(`${API}/api/jobs/${id}`)).json();
        setJob(j);
        if (j.status === "done" && j.result) {
          onResult(j.result);
          break;
        }
        if (j.status === "error") break;
        await sleep(400);
      }
    } catch (e) {
      setJob({
        status: "error",
        stage: "",
        progress: 0,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  };

  const download = (doc: RobotDoc) => {
    const a = window.document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }),
    );
    a.download = `${result?.stem ?? "face"}.${doc.robot}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const doc = result?.robots[rig];
  const stage =
    job?.stage === "loading"
      ? "Loading SDXL (first run only)…"
      : job?.stage === "generating"
        ? `Generating face${job.attempt && job.attempt > 1 ? ` (retry ${job.attempt})` : ""}… ${Math.round(job.progress * 100)}%`
        : job?.stage === "landmarking"
          ? "Landmarking and mapping…"
          : "Queued…";
  const serverText = !server
    ? "Server offline. Start pipeline/server.py"
    : server.model === "ready"
      ? "Server ready"
      : server.model === "loading"
        ? "Server up, loading SDXL…"
        : server.model === "error"
          ? `Model error: ${server.error}`
          : "Server up (model loads on first run)";

  return (
    <aside className="sp">
      <div>
        <h1>Face Studio</h1>
        <div className="chip">{serverText}</div>
      </div>

      <div>
        <div className="tabs">
          {RIG_NAMES.map((r) => (
            <button
              key={r}
              className={r === rig ? "on" : ""}
              onClick={() => onRigChange(r)}
              title={`Show the ${r} rig`}
            >
              {r}
            </button>
          ))}
        </div>
      </div>

      <div className="row">
        <input
          type="text"
          value={text}
          placeholder="Describe an expression, e.g. smug"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run()}
        />
        <input
          type="number"
          title="Seed"
          value={seed}
          onChange={(e) => setSeed(Number(e.target.value) || 0)}
        />
        <button onClick={run} disabled={busy || !text.trim() || !server}>
          Generate
        </button>
      </div>

      {busy && (
        <div>
          <div className="chip">{stage}</div>
          <div className="bar">
            <i
              style={{
                width: pct(job?.stage === "generating" ? job.progress : 0.05),
              }}
            />
          </div>
        </div>
      )}
      {job?.status === "error" && <div className="err">{job.error}</div>}

      {result && (
        <>
          <div className="imgs">
            <figure>
              <img
                src={imgUrl(result.image)}
                alt="SDXL output"
                crossOrigin="anonymous"
                onError={logImgError}
              />
              <figcaption>SDXL (seed {result.seed})</figcaption>
            </figure>
            <figure>
              <img
                src={imgUrl(result.overlay)}
                alt="Landmarks"
                crossOrigin="anonymous"
                onError={logImgError}
              />
              <figcaption>MediaPipe landmarks</figcaption>
            </figure>
          </div>

          <div>
            <label className="chip">
              <input
                type="checkbox"
                checked={autoApply}
                onChange={(e) => setAutoApply(e.target.checked)}
              />{" "}
              Auto-apply to face
            </label>{" "}
            <button className="ghost" onClick={() => applyResult(result)}>
              Apply now
            </button>
            {message && <div className="chip">{message}</div>}
          </div>

          <div>
            <h2>Expression features</h2>
            {Object.entries(result.features).map(([k, v]) => (
              <div className="feat" key={k}>
                <span>{k}</span>
                <div className={`bar ${v < 0 ? "neg" : ""}`}>
                  <i style={{ width: pct(v) }} />
                </div>
                <span>{v.toFixed(2)}</span>
              </div>
            ))}
          </div>

          <div>
            <h2>Top blendshapes</h2>
            <table>
              <tbody>
                {Object.entries(result.blendshapes).map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{v.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div>
            <h2>Robot controls ({rig})</h2>
            <div className="tabs">
              {Object.keys(result.robots).map((r) => (
                <button
                  key={r}
                  className={r === rig ? "on" : ""}
                  onClick={() => onRigChange(r as Rig)}
                  disabled={!RIG_NAMES.includes(r as Rig)}
                >
                  {r}
                </button>
              ))}
            </div>
            {doc ? (
              <>
                <table>
                  <tbody>
                    {Object.entries(doc.controls).map(([path, v]) => (
                      <tr key={path}>
                        <td>{path.split("/").slice(2).join("/")}</td>
                        <td>{v.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <details>
                  <summary>Raw JSON ({doc.mapping_status})</summary>
                  <button className="ghost" onClick={() => download(doc)}>
                    Download
                  </button>
                  <pre>{JSON.stringify(doc, null, 2)}</pre>
                </details>
              </>
            ) : (
              <div className="chip">No {rig} mapping in this run.</div>
            )}
          </div>
        </>
      )}

      {children}
    </aside>
  );
}
