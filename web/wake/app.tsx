import {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import {TextureLoader, type Texture} from "three";
import {fetchOK, type Recording} from "./data";
import {WakeScene} from "./scene";
import {vorticityGradient, WaveRecording} from "./lines";
import {FlightMeasurements} from "./measurements";

type Playback = {index: number; playing: boolean; rate: number; count: number; seek: number; reset: number};
type Source = {data: Recording; wings: Float32Array; flow: WaveRecording | Float32Array; membrane?: Texture; loads?: Uint16Array};

function WakeViewer({data, wings, flow, membrane, loads}: Source) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const axes = useRef<SVGSVGElement>(null);
  const lines = data.waveLines;
  const slots = lines?.sites ?? data.instantons.slots;
  const [frame, setFrame] = useState(0), [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [count, setCount] = useState(lines?.displaySites ?? data.instantons.displaySlots);
  const [releaseAxes, setReleaseAxes] = useState(true), [comAxes, setComAxes] = useState(true);
  const [rate, setRate] = useState(10);
  const [error, setError] = useState("");
  const live = useRef<Playback>({index: 0, playing, rate, count, seek: 0, reset: 0});
  const last = data.times.length - 1;
  useEffect(() => {
    let scene: WakeScene;
    try { scene = new WakeScene(canvas.current!, axes.current!, data, wings, flow, membrane, loads); }
    catch (e) { setError(String(e)); return; }
    let shown = -1, raf = 0, readyAt = 0;
    let oldSeek = -1, oldReset = 0, oldRate = live.current.rate;
    function tick(now: number) {
      const state = live.current;
      if (oldReset !== state.reset) {
        scene.reset(); oldReset = state.reset;
      }
      if (oldSeek !== state.seek || oldRate !== state.rate) {
        oldSeek = state.seek;
        oldRate = state.rate;
        readyAt = shown === state.index ? now + 1000 / state.rate : now;
      }
      if (state.playing && shown === state.index && now >= readyAt) {
        state.index = (shown + 1) % (last + 1);
      }
      let available: boolean;
      try { available = !(flow instanceof WaveRecording) || flow.ready(state.index, state.playing); }
      catch (e) { state.playing = false; setPlaying(false); setError(String(e)); return; }
      if (shown !== state.index && available) {
        shown = state.index; scene.show(shown);
        setFrame(shown); setCursor(shown);
        readyAt = Math.max(readyAt + 1000 / state.rate, now);
      }
      scene.setDensity(state.count);
      scene.draw();
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); scene.dispose(); };
  }, [data, wings, flow, membrane, loads, last]);

  function seek(index: number) {
    live.current.playing = false; setPlaying(false);
    live.current.index = Math.max(0, Math.min(last, index)); live.current.seek++;
    setCursor(live.current.index);
  }
  function toggle() {
    const state = live.current;
    if (state.playing) { state.index = frame; setCursor(frame); }
    else if (state.index >= last) state.index = 0;
    state.seek++; state.playing = !state.playing; setPlaying(state.playing);
  }
  const times = data.times;
  const elapsed = (index: number) => times[index] - times[0];
  return <main>
    <div className="intro"><h1>Fruit fly hovering</h1><p>{data.bilateral ? "Two independently moving wings in a shared air volume. The body moves and rotates freely." : "Single-wing airflow with mirrored flight loads."}</p></div>
    <div className="workbench">
      <section className="viewport" aria-label="Interactive laboratory view">
        <div className="scene" data-frame={frame} data-time={elapsed(frame).toFixed(2) + " ms"}>
          <canvas ref={canvas} aria-label="Three-dimensional fly and wake. Wake lines range from gray at zero vorticity to pure green at peak vorticity. Surface pressure is red and wing bending is blue." aria-describedby="wake-gestures" />
          <svg ref={axes} className="coordinate-axes" data-release={releaseAxes} data-com={comAxes} aria-hidden="true"/>
          <div className="scene-head"><button onClick={() => live.current.reset++}>Reset view</button></div>
          {error && <div className="message" role="status">{error} <button onClick={() => location.reload()}>Reload viewer</button></div>}
          <div className="scene-foot">
            <label title="Laboratory axes through the release point. A side-on axis spans half the view at any zoom."><input type="checkbox" checked={releaseAxes} onChange={e => setReleaseAxes(e.target.checked)}/><i className="axis-sample release"/>Release axes</label>
            <label title="Body axes through the moving center of mass. The x axis is twice as long as y and z."><input type="checkbox" checked={comAxes} onChange={e => setComAxes(e.target.checked)}/><i className="axis-sample"/>COM axes</label>
            <span className="orbit-hint" id="wake-gestures">Drag to orbit · Ctrl-drag to pan · Scroll to zoom</span>
          </div>
        </div>
        <div className="transport">
          <div className="time-row"><label htmlFor="time">Time after release</label><output>{elapsed(frame).toFixed(2)} <small>ms</small></output></div>
          <input id="time" type="range" min="0" max={last} step="1" value={cursor} aria-valuetext={elapsed(cursor).toFixed(2) + " milliseconds after release"} onChange={e => seek(+e.target.value)}/>
          <div className="ticks"><span>0 ms · Release</span><span>{Number(elapsed(last).toFixed(2))} ms</span></div>
          <div className="play-row">
            <button className="play" onClick={toggle} disabled={!!error}>{playing ? "Pause" : "Play"}</button>
            <label className="play-rate">Playback <select value={rate} onChange={e => { live.current.rate = +e.target.value; setRate(+e.target.value); }}>{[2, 5, 10].map(n => <option key={n} value={n}>{n} fps</option>)}</select></label>
          </div>
        </div>
      </section>
      <aside>
        <section className="panel wake-settings" aria-labelledby={lines ? "density-label" : "wake-settings-title"}>
          {!lines && <h2 id="wake-settings-title">Airflow instantons</h2>}
          <div className="density-control">
            <div className="gain-row"><label id="density-label" htmlFor="density">{lines ? <><span>Wake </span>line density</> : "Primary dot density"}</label><output>{Math.round(100 * count / slots)}%</output></div>
            <input id="density" type="range" min="0" max={slots} step="1" value={count} onChange={e => { live.current.count = +e.target.value; setCount(+e.target.value); }}/>
          </div>
          <div className="diagnostic-keys" aria-label="Color scales">
            {flow instanceof WaveRecording && flow.hasCurl && <div title="Square-root scale. One quarter of peak vorticity is halfway from gray to green."><i className="curl-swatch" style={{backgroundImage: vorticityGradient}}/>Vorticity magnitude <span>0–{Math.round(flow.curlMax).toLocaleString("en-US")} s⁻¹</span></div>}
            {data.surfaceLoads && <>
              <div><i className="pressure-swatch"/>Pressure load <span>0–{data.surfaceLoads.pressurePa.toFixed(1)} Pa</span></div>
              <div><i className="bend-swatch"/>Wing bending <span>0–{Math.round(data.surfaceLoads.bendUm)} µm</span></div>
            </>}
          </div>
          <p className="key">{lines
            ? <><span className="line-key" aria-hidden="true"/><span>Light travels downstream. Faint, soft lines mark slower air.</span></>
            : <><span className="dot-key" aria-hidden="true"><i/><i/><i/><i/></span><span>Dots light up downstream. Faster air leaves more dots.</span></>}</p>
        </section>
        <FlightMeasurements data={data} frame={frame}/>
        <p className="native">Native grid {data.gridShape.join(" × ")}<br/>{times.length} {last === 0 ? "frame" : "frames"}{last > 0 && <> · {(elapsed(last) / last).toFixed(3)} ms per frame</>}</p>
      </aside>
    </div>
  </main>;
}

function App() {
  const [source, setSource] = useState<Source>();
  const [error, setError] = useState("");
  useEffect(() => {
    const abort = new AbortController();
    let loadedTexture: Texture | undefined;
    (async () => {
      const data: Recording = await (await fetchOK("recording.json", abort.signal)).json();
      const [bytes, flow, membrane, loads] = await Promise.all([
        fetchOK("wings.bin", abort.signal).then(r => r.arrayBuffer()),
        data.waveLines
          ? WaveRecording.load(data.waveLines, data.times.length, abort.signal)
          : fetchOK("instantons.bin", abort.signal).then(r => r.arrayBuffer()).then(b => new Float32Array(b)),
        data.wingMembrane ? new TextureLoader().loadAsync(data.wingMembrane).then(texture => {
          if (abort.signal.aborted) { texture.dispose(); return; }
          loadedTexture = texture;
          return texture;
        }) : undefined,
        data.surfaceLoads ? fetchOK(data.surfaceLoads.url, abort.signal).then(r => r.arrayBuffer()).then(b => new Uint16Array(b)) : undefined,
      ]);
      const wings = new Float32Array(bytes);
      if (wings.length !== data.times.length * data.wingShape[0] * data.wingShape[1] * 3 * (data.bilateral ? 2 : 1))
        throw new Error("The recorded wing geometry is incomplete.");
      if (flow instanceof Float32Array && flow.length % 6 !== 0)
        throw new Error("The recorded airflow is incomplete.");
      const layout = data.surfaceLoads;
      if (layout) {
        const [rows, cols] = data.wingShape;
        const body = data.skin.reduce((n, part) => n+part.vertices.length, data.legs.length);
        if (!data.bilateral || layout.bodyValues !== body || layout.panelsPerWing !== (rows-1)*(cols-1)
            || layout.nodesPerWing !== rows*cols || layout.valuesPerFrame !== body+2*(layout.panelsPerWing+layout.nodesPerWing)
            || loads?.length !== data.times.length*layout.valuesPerFrame)
          throw new Error("The surface loads do not match the recorded anatomy.");
      }
      if (!abort.signal.aborted) setSource({data, wings, flow, membrane, loads});
    })().catch(e => { if (!abort.signal.aborted) setError(String(e)); });
    return () => { abort.abort(); loadedTexture?.dispose(); };
  }, []);
  return source ? <WakeViewer {...source}/> : <main><h1>Fruit fly hovering</h1><p role="status">{error || "Loading the recorded wake…"}</p>{error && <button onClick={() => location.reload()}>Retry</button>}</main>;
}

createRoot(document.getElementById("root")!).render(<App/>);
