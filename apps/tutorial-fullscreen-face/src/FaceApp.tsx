import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import {
  VizijRuntimeProvider,
  VizijRuntimeFace,
  useVizijRuntime,
  type VizijAssetBundle,
} from "@vizij/runtime-react";
import { useMouseGaze } from "./hooks/useMouseGaze";
import { StudioPanel } from "./studio/StudioPanel";
import type { ApplyFn, Rig, StudioResult } from "./studio/StudioPanel";
import "./styles.css";

const hugoAssetUrl = new URL(
  "../../vizij-authoring/public/assets/Hugo_Current.glb",
  import.meta.url,
).href;

// TODO: point this at the real Quori GLB.
const quoriAssetUrl = new URL(
  "../../vizij-authoring/public/assets/REPLACE_WITH_QUORI.glb",
  import.meta.url,
).href;

const toastyAssetUrl = new URL(
  "../../vizij-authoring/public/assets/Toasty_Current.glb",
  import.meta.url,
).href;

const RIGS: Record<Rig, VizijAssetBundle> = {
  hugo: {
    namespace: "fullscreen-face",
    glb: {
      kind: "url",
      src: hugoAssetUrl,
      aggressiveImport: true,
    },
    pose: {
      stageNeutralFilter: (_id, path) => !path.includes("/color/"),
    },
  },
  quori: {
    namespace: "fullscreen-face-quori",
    glb: {
      kind: "url",
      src: quoriAssetUrl,
      aggressiveImport: true,
    },
    pose: {
      stageNeutralFilter: (_id, path) => !path.includes("/color/"),
    },
  },
  toasty: {
    namespace: "fullscreen-face-toasty",
    glb: {
      kind: "url",
      src: toastyAssetUrl,
      aggressiveImport: true,
    },
    pose: {
      stageNeutralFilter: (_id, path) => !path.includes("/color/"),
    },
  },
};

type SetInput = ReturnType<typeof useVizijRuntime>["setInput"];

// Paths below are relative to rig/<faceId>/. Any other path can be typed in.
const PROBE_SUGGESTIONS = [
  "propsrig/l_tlid/lid_updn/value",
  "propsrig/l_tlid/curveup/value",
  "propsrig/l_tlid/curvedn/value",
  "propsrig/l_blid/lid_updn/value",
  "propsrig/l_blid/curveup/value",
  "propsrig/l_blid/curvedn/value",
  "propsrig/l_lidgeo/lmouthu/value",
  "propsrig/l_lidgeo/opacity/value",
  "propsrig/l_sclera/opacity/value",
  "propsrig/l_iris/opacity/value",
  "propsrig/l_pupil/opacity/value",
  "propsrig/r_tlid/lid_updn/value",
  "propsrig/r_blid/lid_updn/value",
  "propsrig/r_lidgeo/rmouthu/value",
  "propsrig/r_lidgeo/opacity/value",
  "propsrig/lbrow/bendup/value",
  "propsrig/lbrow/benddn/value",
  "propsrig/lbrow/innerthick/value",
  "propsrig/lbrow/midthick/value",
  "propsrig/lbrow/outterthick/value",
  "propsrig/facegeo/jaw/value",
  "propsrig/facegeo/round/value",
  "propsrig/facegeo/fullscreen/value",
  "propsrig/mouth/jawud/value",
  "propsrig/mouth/lmouthu/value",
  "propsrig/mouth/lmouthd/value",
];

// Drag one control through its range to see what it actually does.
function ControlProbe({
  faceId,
  setInput,
  onReset,
}: {
  faceId: string;
  setInput: SetInput;
  onReset: () => void;
}) {
  const [suffix, setSuffix] = useState(PROBE_SUGGESTIONS[0]);
  const [value, setValue] = useState(0);
  const drive = (v: number) => {
    setValue(v);
    setInput(`rig/${faceId}/${suffix}`, { float: v });
  };
  return (
    <details>
      <summary>Control probe</summary>
      <input
        name="probe-path"
        list="probe-controls"
        value={suffix}
        onChange={(e) => setSuffix(e.target.value)}
        style={{ width: "100%" }}
      />
      <datalist id="probe-controls">
        {PROBE_SUGGESTIONS.map((s) => (
          <option key={s} value={s} />
        ))}
      </datalist>
      <input
        name="probe-value"
        type="range"
        min={-1}
        max={2}
        step={0.01}
        value={value}
        onChange={(e) => drive(Number(e.target.value))}
        style={{ width: "100%" }}
      />
      <div className="chip">
        {suffix} = {value.toFixed(2)}
      </div>
      <button className="ghost" onClick={onReset}>
        Reset to neutral
      </button>
    </details>
  );
}

// Known face ids per rig, used only if the runtime doesn't report one.
const RIG_FACE_IDS: Record<Rig, string> = {
  hugo: "hugo_latest_blender_export",
  quori: "quori_latest",
  toasty: "toasty_latest_blender_export",
};

function FaceRuntime({
  rig,
  onRigChange,
  result,
  onResult,
}: {
  rig: Rig;
  onRigChange: (r: Rig) => void;
  result: StudioResult | null;
  onResult: (r: StudioResult | null) => void;
}) {
  const runtime = useVizijRuntime();
  const {
    ready,
    loading,
    error,
    stagePoseNeutral,
    assetBundle,
    faceId: runtimeFaceId,
    setInput,
  } = runtime;
  // The runtime can report no face id for some bundles (seen with Toasty), so
  // fall back to the bundle metadata, then to the known id for the rig.
  const metaFaceId = (
    assetBundle.bundle?.metadata as Record<string, unknown> | undefined
  )?.faceId;
  const faceId: string =
    runtimeFaceId ??
    (typeof metaFaceId === "string" ? metaFaceId : undefined) ??
    RIG_FACE_IDS[rig];

  useEffect(() => {
    if (ready) {
      console.log("[face-studio]", {
        rig,
        runtimeFaceId,
        metaFaceId,
        usingFaceId: faceId,
        metadata: assetBundle.bundle?.metadata,
      });
    }
  }, [ready, rig, runtimeFaceId, metaFaceId, faceId, assetBundle]);
  const gazeRef = useMouseGaze(ready, { flipX: true });
  const [fileStatus, setFileStatus] = useState<string | null>(null);

  // Applies a { path: value } controls map to the loaded face.
  const applyControls: ApplyFn = useCallback(
    (controls) => {
      const prefix = `rig/${faceId}/`;
      const entries = Object.entries(controls);
      const matching = entries.filter(([path]) => path.startsWith(prefix));
      if (matching.length === 0) {
        const fileFace = entries[0]?.[0].split("/")[1] ?? "unknown";
        throw new Error(
          `These controls target "${fileFace}", but the loaded face is "${faceId}".`,
        );
      }
      for (const [path, value] of matching) {
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new Error(`Control "${path}" must have a finite number.`);
        }
      }
      let overrides = 0;
      for (const [path, value] of matching) {
        setInput(path, { float: value });
        const rest = path.slice(prefix.length);
        if (rest.endsWith("/value")) {
          const controlId = rest
            .slice(0, -"/value".length)
            .split("/")
            .join("_");
          if (controlId.startsWith("brow_")) {
            setInput(`rig/${faceId}/override/${controlId}/enabled`, {
              float: 1,
            });
            setInput(`rig/${faceId}/override/${controlId}/value`, {
              float: value,
            });
            overrides += 1;
          }
        }
      }
      return {
        applied: matching.length,
        skipped: entries.length - matching.length,
        overrides,
      };
    },
    [faceId, setInput],
  );

  const handleFile = useCallback(
    async (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      try {
        const doc = JSON.parse(await file.text()) as {
          controls?: Record<string, number>;
        };
        if (!doc.controls || typeof doc.controls !== "object") {
          throw new Error(
            "No controls found. Upload a generated *.<robot>.json file.",
          );
        }
        const r = applyControls(doc.controls);
        setFileStatus(`Applied ${r.applied} controls (${r.skipped} skipped).`);
      } catch (e) {
        setFileStatus(e instanceof Error ? e.message : "Could not apply file.");
      }
    },
    [applyControls],
  );

  useEffect(() => {
    if (ready) stagePoseNeutral();
  }, [ready, stagePoseNeutral]);

  // Auto-play motion graph from bundle metadata when ?autoplay is present
  const autoPlayTriggeredRef = useRef(false);
  useEffect(() => {
    if (!ready || loading || autoPlayTriggeredRef.current) return;
    if (!new URLSearchParams(window.location.search).has("autoplay")) return;
    const meta = assetBundle.bundle?.metadata as
      | Record<string, unknown>
      | undefined;
    const activeId =
      typeof meta?.activeMotionGraphId === "string"
        ? meta.activeMotionGraphId
        : Array.isArray(meta?.activeMotionGraphIds) &&
            typeof (meta.activeMotionGraphIds as unknown[])[0] === "string"
          ? ((meta.activeMotionGraphIds as unknown[])[0] as string)
          : undefined;
    if (!activeId) return;
    if (!(assetBundle.programs ?? []).find((p) => p.id === activeId)) return;
    try {
      runtime.playProgram(activeId);
      autoPlayTriggeredRef.current = true;
    } catch {
      // will retry on next render cycle
    }
  }, [ready, loading, assetBundle, runtime.playProgram]);

  const status = loading
    ? "Loading face…"
    : error
      ? error.message
      : !ready
        ? "Initialising runtime…"
        : null;

  return (
    <div className="studio">
      <StudioPanel
        faceId={faceId}
        ready={ready}
        apply={applyControls}
        rig={rig}
        onRigChange={onRigChange}
        result={result}
        onResult={onResult}
      >
        <div>
          <details>
            <summary>Apply a JSON file instead</summary>
            <input
              type="file"
              accept="application/json,.json"
              onChange={handleFile}
            />
            {fileStatus && <div className="chip">{fileStatus}</div>}
          </details>
        </div>
        <ControlProbe
          faceId={faceId}
          setInput={setInput}
          onReset={stagePoseNeutral}
        />
      </StudioPanel>
      <div className="stage">
        <div className="fullscreen">
          {status ? (
            <div className={`status ${error ? "error hud-error" : ""}`}>
              {status}
            </div>
          ) : (
            <>
              <div ref={gazeRef} className="canvas-wrapper">
                <VizijRuntimeFace
                  className="face-canvas"
                  showSafeArea={false}
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export function FaceApp() {
  // rig and result live above the provider so they survive the remount
  // that happens when the rig changes (key={rig}).
  const [rig, setRig] = useState<Rig>("hugo");
  const [result, setResult] = useState<StudioResult | null>(null);

  return (
    <VizijRuntimeProvider key={rig} assetBundle={RIGS[rig]} autostart>
      <FaceRuntime
        rig={rig}
        onRigChange={setRig}
        result={result}
        onResult={setResult}
      />
    </VizijRuntimeProvider>
  );
}
