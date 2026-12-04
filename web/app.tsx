import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { makeScene } from "./scene";
import type { Camera, Frame, Replay, Vec3 } from "./types";

const replay: Replay = JSON.parse(document.getElementById("replay")!.textContent!);
const axes = ["Stroke", "Deviation", "Pitch"];
const inks = ["#a85026", "#147d7a", "#785496"];
type Quantity = "Angle" | "Torque";
type Moment = keyof NonNullable<Frame["load"]>;
const units = {Angle:"°", Torque:"nN·m"};
const source = "https://doi.org/10.22002/aypcy-ck464";

function values(f: Frame, q: Quantity, moment:Moment="spring"): Vec3 {
  if (q==="Angle" || !f.load) return f.angles;
  return f.load[moment];
}

function Scene({camera, paths, neural, mesh, outline, index}: {camera: Camera; paths: boolean; neural: boolean; mesh: boolean; outline: boolean; index: number}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const paint=useRef<(i:number)=>void>(()=>{});
  const current=useRef(index);
  useLayoutEffect(()=>{current.current=index},[index]);
  useLayoutEffect(()=>{
    const node=canvas.current!;
    function resize() {
      paint.current=makeScene(node,replay,camera,paths,neural,mesh,outline);
      paint.current(current.current);
    }
    resize();
    const observer=new ResizeObserver(resize);
    observer.observe(node);
    return ()=>{observer.disconnect(); paint.current=()=>{}};
  },[camera,paths,neural,mesh,outline]);
  useLayoutEffect(()=>{paint.current(index)},[index]);
  return <canvas ref={canvas} aria-label={neural
    ? "Motor-driven fruit fly. Air pressure bends and twists each wing at its true scale."
    : "RoboFly reference. The measured left wing is mirrored on the right."} role="img"/>;
}

function Chart({frames,index,quantity}:{frames:Frame[];index:number;quantity:Quantity}) {
  const {paths,limit}=useMemo(()=>{
    let peak=0;
    const series:Moment[]=quantity==="Torque"?["spring","steering","airTorque"]:["spring"];
    for (const f of frames) for(const moment of series) for(const v of values(f,quantity,moment)) peak=Math.max(peak,Math.abs(v));
    const unit=10**Math.floor(Math.log10(peak || 1));
    const limit=quantity==="Angle" && peak<=100 ? 100 : (Math.ceil(peak/unit*2)/2*unit || 1);
    const stride=Math.max(1,Math.floor(frames.length/225));
    const paths=series.flatMap(moment=>axes.map((_,axis)=>{
      const points:string[]=[];
      for(let i=0;i<frames.length;i++){
        if(i%stride && i!==frames.length-1)continue;
        const x=30+246*i/frames.length, y=76-56*values(frames[i],quantity,moment)[axis]/limit;
        points.push((points.length?"L":"M")+x.toFixed(2)+" "+y.toFixed(2));
      }
      return points.join(" ");
    }));
    return {paths,limit};
  },[frames,quantity]);
  const x=30+246*index/frames.length;
  const tick=(s:number)=>Number(s.toPrecision(3));
  return <svg className="chart" viewBox="0 0 280 155" role="img" aria-label={quantity+" through one wingbeat"}>
    {[20,76,132].map((y,i)=><g key={y}><path d={"M30 "+y+"H276"} stroke={i===1?"#9eaba6":"#dbe0d9"} strokeDasharray={i===1?undefined:"2 4"}/><text x="24" y={y+3} textAnchor="end">{tick([limit,0,-limit][i])}</text></g>)}
    {[0,.25,.5,.75,1].map(f=><path key={f} d={"M"+(30+246*f)+" 18V134"} stroke="#e7e9e2"/>)}
    {paths.map((d,i)=><path key={i} d={d} fill="none" stroke={inks[i%3]} strokeWidth={i<3?1.9:1.4} strokeDasharray={i<3?undefined:i<6?"1 3":"5 3"} strokeLinejoin="round"/>)}
    <path d={"M"+x+" 14V135"} stroke="#263a35" strokeWidth="1" strokeDasharray="3 3"/>
    {values(frames[index],quantity).map((v,i)=><circle key={i} cx={x} cy={76-56*v/limit} r="2.8" fill={inks[i]} stroke="white"/>)}
    <text x="30" y="150">0</text><text x="153" y="150" textAnchor="middle">50</text><text x="276" y="150" textAnchor="end">100% phase</text>
  </svg>;
}

function App(){
  const [neural,setNeural]=useState(true), [camera,setCamera]=useState<Camera>("Oblique");
  const [paths,setPaths]=useState(true), [side,setSide]=useState<0|1>(0);
  const [mesh,setMesh]=useState(false), [outline,setOutline]=useState(true);
  const [quantity,setQuantity]=useState<Quantity>("Torque");
  const [phase,setPhase]=useState(.25), [duration,setDuration]=useState(4);
  const [playing,setPlaying]=useState(()=>!matchMedia("(prefers-reduced-motion: reduce)").matches);
  const fraction=useRef(phase);
  const frames=neural?(side===0?replay.neural.left:replay.neural.right):replay.frames;
  const period=neural?1000*replay.neural.duration:1000/replay.flyHz;
  const index=Math.min(frames.length-1, Math.floor(phase*frames.length));
  const q=neural?quantity:"Angle";
  const events=replay.neural.spikes[side] ?? [];
  function seek(i:number){
    setPlaying(false);fraction.current=i/frames.length;setPhase(fraction.current);
  }
  useEffect(()=>{
    if(!playing)return;
    let raf=0, previous:number|undefined;
    const animate=(now:number)=>{
      if(previous!==undefined)fraction.current=(fraction.current+(now-previous)/(duration*1000))%1;
      previous=now;setPhase(fraction.current);raf=requestAnimationFrame(animate);
    };
    const visibility=()=>{previous=undefined};
    document.addEventListener("visibilitychange",visibility);
    raf=requestAnimationFrame(animate);
    return ()=>{cancelAnimationFrame(raf);document.removeEventListener("visibilitychange",visibility)};
  },[playing,duration]);
  return <main>
    <header className="mast"><div className="brand"><svg viewBox="0 0 40 32" aria-hidden="true"><path d="M3 20 16 5l5 14L34 8M6 25l11-10 5 12 15-13" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round"/></svg>Wingbeat Lab</div>
      <a href={source} target="_blank" rel="noreferrer">RoboFly dataset <span aria-hidden="true">↗</span></a></header>
    <div className="intro"><div><h1>One wingbeat<span>.</span></h1><p>A simulated fruit fly’s motor spikes drive its left and right wings.</p></div>
      <div className="mode" role="group" aria-label="Motion source">
        <button aria-pressed={neural} onClick={()=>setNeural(true)}>Motor-driven</button>
        <button aria-pressed={!neural} onClick={()=>setNeural(false)}>RoboFly reference</button>
      </div></div>
    <div className="workspace">
      <section className="viewer" aria-label="Wing motion viewer">
        <div className="stage">
          <div className="stagebar"><div className="viewbuttons" role="group" aria-label="Camera view">
            {(["Oblique","Dorsal","Lateral"] as Camera[]).map(v=><button key={v} aria-pressed={camera===v} onClick={()=>setCamera(v)}>{v}</button>)}</div>
            <div className="overlays"><label className="paths"><input type="checkbox" checked={paths} onChange={e=>setPaths(e.target.checked)}/> Tip paths</label>
              {neural&&<><label className="paths"><input type="checkbox" checked={outline} onChange={e=>setOutline(e.target.checked)}/> Rigid outline</label>
              <label className="paths"><input type="checkbox" checked={mesh} onChange={e=>setMesh(e.target.checked)}/> Wing grid</label></>}</div></div>
          <Scene camera={camera} paths={paths} neural={neural} mesh={mesh} outline={outline} index={index}/>
          <div className="wingkey"><span><i className="leftdot"/>Left wing</span><span><i className="rightdot"/>{neural?"Right wing":"Right · mirrored"}</span></div>
        </div>
        <div className="transport">
          <button type="button" className="play" onClick={()=>setPlaying(!playing)} aria-label={playing?"Pause animation":"Play animation"}>
            <svg width="14" height="16" viewBox="0 0 14 16" aria-hidden="true">{playing?<path d="M2 2h3v12H2zm7 0h3v12H9z"/>:<path d="m3 1 10 7-10 7z"/>}</svg>{playing?"Pause":"Play"}</button>
          <label className="phase"><span>Phase <output>{Math.floor(index/frames.length*100)}%</output></span>
            <input aria-label="Wingbeat phase" type="range" min="0" max={frames.length-1} step="1" value={index} aria-valuetext={(index/frames.length*100).toFixed(1)+" percent"} onChange={e=>seek(+e.target.value)}/></label>
          <label className="speed">Playback<select aria-label="Playback duration" value={duration} onChange={e=>setDuration(+e.target.value)}>
            {[1,2,4,8].map(d=><option key={d} value={d}>{d} s / beat</option>)}</select></label>
        </div>
      </section>
      <aside className="panel">
        <div className="panelhead"><h2>{neural?"Hinge dynamics":"Wing angles"}</h2>{neural&&<div className="sides" role="group" aria-label="Inspect wing">
          {(["Left","Right"] as const).map((v,i)=><button key={v} aria-pressed={side===i} onClick={()=>setSide(i as 0|1)}>{v}</button>)}</div>}</div>
        {neural?<div className="quantities" role="group" aria-label="Plotted quantity">{(["Torque","Angle"] as Quantity[]).map(v=><button onClick={()=>setQuantity(v)} key={v} aria-pressed={q===v}>{v}</button>)}</div>
          :<p className="refnote">Left wing · b1, level 1</p>}
        <Chart frames={frames} index={index} quantity={q}/>
        {q==="Torque"&&<div className="torquekey"><span>Hinge spring</span><span>Steering</span><span>Air reaction</span></div>}
        <div className="readings">{values(frames[index],q).map((v,i)=><div key={i}><span><i style={{background:inks[i]}}/>{axes[i]}</span><output>{v.toFixed(q==="Torque"?2:1)}<small>{units[q]}</small></output></div>)}</div>
        {neural&&<div className="raster"><h3>Motor spikes</h3><svg viewBox="0 0 280 42" role="img" aria-label={events.length+" recorded motor spikes in this wing during the beat"}>
          {[true,false].map((power,i)=><g key={i}><text x="0" y={13+19*i}>{power?"Power":"Steering"}</text><path d={"M47 "+(10+19*i)+"H276"} stroke="#dfe4dc"/></g>)}
          {events.map(e=>{const x=47+229*e.phase,y=e.power?10:29;return <path key={e.source+"-"+e.phase} d={"M"+x+" "+(y-5)+"v10"} stroke={e.power?"#2e6657":"#a45f39"} strokeWidth="2"><title>{"Motor "+e.source+" · "+Math.round(e.phase*100)+"%"}</title></path>})}
          <path d={"M"+(47+229*index/frames.length)+" 1v35"} stroke="#748077" strokeDasharray="2 2"/></svg></div>}
        {neural&&<div className="flexreading"><span>Peak wing deflection</span><output>{(Math.max(...(frames[index].flex??[0]).map(Math.abs))/10).toFixed(1)} µm</output></div>}
      </aside>
    </div>
    <div className="metrics">
      <div><span>{neural?"Neural time":"Reference beat"}</span><strong>{neural?replay.neural.start.toFixed(3)+"–"+(replay.neural.start+period/1000).toFixed(3):replay.beat+" of "+replay.beats}{neural&&<small>s</small>}</strong></div>
      <div><span>{neural?(replay.neural.fullCycle?"Simulated period":"Sample duration"):"Reference period"}</span><strong>{period.toFixed(2)} <small>ms</small></strong></div>
      <div><span>{neural?"Integration step":"Recorded samples"}</span><strong>{neural?((1000*period)/frames.length).toFixed(0):frames.length.toLocaleString("en-US")} {neural&&<small>µs</small>}</strong></div>
    </div>
    <footer><p>{neural?"Power-muscle activity sustains a shared thoracic spring. Both hinges transmit its motion to stroke, deviation and pitch. Steering and air load change the resulting angles. The white outline follows a rigid wing at the same angles.":"The robot’s left-wing record supplies the motion. Its mirror provides the right-wing view. The reference shows the measured angles on a rigid wing."}</p>
      <a href="https://github.com/FlyRanch/melis-etal-robofly" target="_blank" rel="noreferrer">Source methods ↗</a></footer>
  </main>;
}

createRoot(document.getElementById("root")!).render(<App/>);
