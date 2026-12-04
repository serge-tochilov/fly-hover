import type { Camera, Frame, Geometry, Point, Replay, Vec3 } from "./types";

const amber = "#ffb865";
const aqua = "#81d7ce";
const dot = (a: Vec3, b: Vec3) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0],
];
function unit(v: Vec3): Vec3 {
  const n = Math.hypot(...v) || 1;
  return [v[0]/n, v[1]/n, v[2]/n];
}

function viewBasis(camera: Camera) {
  if (camera === "Dorsal") return { right: [0,-1,0], up: [1,0,0], eye: [0,0,1] } as const;
  if (camera === "Lateral") return { right: [1,0,0], up: [0,0,1], eye: [0,-1,0] } as const;
  const eye = unit([-.70,-.43,.92]);
  const right = unit(cross([0,0,1], eye));
  return { right, up: cross(eye, right), eye };
}

function wingPoint([x, y]: Point, frame: Frame, hinge: number, sign: number, z = 0): Vec3 {
  const a = frame.chord, b = frame.span;
  const n = cross(a,b);
  return [a[0]*x + b[0]*y + n[0]*z, sign*(hinge + a[1]*x + b[1]*y + n[1]*z), a[2]*x + b[2]*y + n[2]*z];
}

// Interpolate the same span/chord field for every vein. Positions and the
// camera scale are in mm; Go exports normal displacements in 0.1 µm.
function heightAt([x,y]: Point, heights: number[], grid: Replay["neural"]["grid"]) {
  const rows=grid.rows, nc=grid.chords, stride=nc+1, end=rows.length-1;
  const s=Math.max(0,Math.min(end,y*end/rows[end][0]));
  const j=Math.min(end-1,Math.floor(s)), t=s-j;
  const lead=(1-t)*rows[j][1]+t*rows[j+1][1], trail=(1-t)*rows[j][2]+t*rows[j+1][2];
  const u=lead>trail?Math.max(0,Math.min(nc,nc*(lead-x)/(lead-trail))):0;
  const k=Math.min(nc-1,Math.floor(u)), v=u-k, i=j*stride+k;
  return .0001*((1-t)*((1-v)*heights[i]+v*heights[i+1])+t*((1-v)*heights[i+stride]+v*heights[i+stride+1]));
}

function line(ctx: CanvasRenderingContext2D, points: readonly Point[], color: string, width: number) {
  if (!points.length) return;
  ctx.beginPath();
  points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

// Orthographic projection in body coordinates. The static body and ground are
// rasterized once per camera/size; only wing placement changes during playback.
export function makeScene(canvas: HTMLCanvasElement, replay: Replay, camera: Camera, paths: boolean, neural: boolean, mesh: boolean, outline: boolean, panelColor?: (frame: number, cell: number) => string) {
  const bounds = canvas.getBoundingClientRect();
  const w = bounds.width, h = bounds.height;
  if (w < 1 || h < 1) return () => {};
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w*dpr);
  canvas.height = Math.round(h*dpr);
  const context = canvas.getContext("2d")!;
  const geometry = replay.geometry;
  const { right, up, eye } = viewBasis(camera);
  const scale = Math.min(w/6.95, h/4.85);
  // Sight the midpoint of the swept tips, keeping the full trajectory in view.
  const streams = neural ? [replay.neural.left, replay.neural.right] : [replay.frames, replay.frames];
  const grid=replay.neural.grid, stride=grid.chords+1;
  const nodes:Point[]=grid.rows.flatMap(([y,lead,trail])=>Array.from({length:stride},(_,k):Point=>[lead+(trail-lead)*k/grid.chords,y]));
  const cells:number[][]=[];
  for(let j=0;j<grid.rows.length-1;j++) for(let k=0;k<grid.chords;k++){
    const i=j*stride+k;
    cells.push([i,i+1,i+1+stride,i+stride]);
  }
  const boundary:Point[]=grid.rows.map(([y,lead]):Point=>[lead,y]).concat(grid.rows.map(([y,,trail]):Point=>[trail,y]).reverse());
  const veins=geometry.veins.map(vein=>vein.flatMap((b,i):Point[]=>{
    if(i===0)return [b];
    const a=vein[i-1], n=Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/.08);
    return Array.from({length:n},(_,k)=>[a[0]+(b[0]-a[0])*(k+1)/n,a[1]+(b[1]-a[1])*(k+1)/n]);
  }));
  const tips = streams.map((frames,i) => frames.map(f => wingPoint(geometry.tip, f, geometry.hingeY, i===0?1:-1, f.flex?heightAt(geometry.tip,f.flex,grid):0)));
  const span = tips.flat().concat(geometry.body.flatMap(part => part.rings.flat()));
  const right3 = [...right] as Vec3, up3 = [...up] as Vec3, eye3 = [...eye] as Vec3;
  const xs = span.map(p => dot(p, right3)), ys = span.map(p => dot(p, up3));
  const cx = w/2 - scale*(Math.max(...xs)+Math.min(...xs))/2;
  const cy = h*.49 + scale*(Math.max(...ys)+Math.min(...ys))/2;
  const project = (p: Vec3): Point => [cx + scale*dot(p,right3), cy - scale*dot(p,up3)];

  function layer(draw: (ctx: CanvasRenderingContext2D) => void) {
    const image = document.createElement("canvas");
    image.width = canvas.width; image.height = canvas.height;
    const ctx = image.getContext("2d")!;
    ctx.scale(dpr, dpr);
    ctx.lineJoin = ctx.lineCap = "round";
    draw(ctx);
    return image;
  }

  const ground = layer(ctx => {
    const glow = ctx.createRadialGradient(w*.50,h*.47,0,w*.50,h*.47,w*.69);
    glow.addColorStop(0,"#243c3c"); glow.addColorStop(.58,"#182a2b"); glow.addColorStop(1,"#101e20");
    ctx.fillStyle = glow; ctx.fillRect(0,0,w,h);
    const grid = camera === "Lateral"
      ? (a: number,b: number): Vec3 => [a,1.8,b]
      : (a: number,b: number): Vec3 => [a,b,-1.55];
    for (let i=-18; i<=18; i++) {
      const p=i/2, color=i%2===0 ? "#b3d3c814" : "#b3d3c809";
      line(ctx,[project(grid(-9,p)),project(grid(9,p))],color,.8);
      line(ctx,[project(grid(p,-9)),project(grid(p,9))],color,.8);
    }
    if (paths) {
      ctx.setLineDash([2.5,4.3]);
      tips.forEach((points, i) => {
        const sampled = points.filter((_, j) => j%6===0 || j===points.length-1);
        line(ctx,sampled.map(project),i===0 ? "#ffc987a6" : "#97dcd58c",1.15);
      });
      ctx.setLineDash([]);
    }
  });

  const body = layer(ctx => paintBody(ctx, geometry, project, eye3));
  const foreground = layer(ctx => {
    // A screen-parallel scale bar keeps its meaning in all orthographic views.
    const x=w-24-scale, y=h-20;
    line(ctx,[[x,y-3],[x,y],[x+scale,y],[x+scale,y-3]],"#d0ddd0",1);
    ctx.fillStyle="#cedad3"; ctx.font="10px Inter, Arial, sans-serif";
    ctx.textAlign="center"; ctx.fillText("1 mm",x+scale/2,y-7);
    const labels = ["x","y","z"], colors=["#d8b48e","#91c8a5","#9fbad5"];
    const ox=30, oy=h-28;
    [[1,0,0],[0,1,0],[0,0,1]].forEach((d,i) => {
      const dx=dot(d as Vec3,right3), dy=-dot(d as Vec3,up3);
      if (Math.hypot(dx,dy)<.15) return;
      line(ctx,[[ox,oy],[ox+16*dx,oy+16*dy]],colors[i],1.1);
      ctx.fillStyle=colors[i]; ctx.fillText(labels[i],ox+23*dx,oy+23*dy+3);
    });
  });

  return (index: number) => {
    context.setTransform(dpr,0,0,dpr,0,0);
    context.lineJoin = context.lineCap = "round";
    context.drawImage(ground,0,0,w,h);
    const leftDepth = dot(tips[0][index],eye3), rightDepth = dot(tips[1][index],eye3);
    const wings = leftDepth < rightDepth ? [1,-1] : [-1,1];
    const drawWing = (sign: number) => {
      const f = streams[sign===1?0:1][index];
      const heights=f.flex;
      const map = (p: Point) => project(wingPoint(p,f,geometry.hingeY,sign,heights?heightAt(p,heights,grid):0));
      const world = heights?nodes.map((p,i)=>wingPoint(p,f,geometry.hingeY,sign,heights[i]*.0001)):[];
      const pts = heights?world.map(project):geometry.wing.map(map);
      const sheet = new Path2D();
      const faces=heights?cells:geometry.faces;
      for (const face of faces) {
        const points=face.map(i=>pts[i]);
        // Enforce one winding for the overlapping source panels in the reference.
        if(!heights && (points[1][0]-points[0][0])*(points[2][1]-points[0][1])<(points[1][1]-points[0][1])*(points[2][0]-points[0][0]))points.reverse();
        sheet.moveTo(...points[0]);
        for(let i=1;i<points.length;i++)sheet.lineTo(...points[i]);
        sheet.closePath();
      }
      const tip=map(geometry.tip), root=map([0,0]);
      const tint=context.createLinearGradient(...root,...tip);
      tint.addColorStop(0,sign===1 ? "#e6a15c94":"#75b7ae93");
      tint.addColorStop(1,sign===1 ? "#fcd799b6":"#c2ede2ad");
      context.fillStyle=tint; context.fill(sheet);
      if(heights){
        const light=unit([.35,-.45,1]);
        for(const [cell,face] of cells.entries()){
          const [a,b,c,d]=face;
          const normal=unit(cross(sub(world[c],world[a]),sub(world[d],world[b])));
          const illumination=Math.abs(dot(normal,light));
          context.beginPath();context.moveTo(...pts[a]);context.lineTo(...pts[b]);context.lineTo(...pts[c]);context.lineTo(...pts[d]);context.closePath();
          context.fillStyle=panelColor ? panelColor(index,cell) : "rgba(255,250,229,"+(.18*illumination**3)+")";context.fill();
          if(mesh){context.strokeStyle="#eef3dd62";context.lineWidth=.55;context.stroke()}
        }
        if(outline){
          context.setLineDash([3.5,3]);
          line(context,boundary.map(p=>project(wingPoint(p,f,geometry.hingeY,sign))),"#f8fff3b5",1);
          context.setLineDash([]);
        }
      }
      for (const vein of veins) {
        line(context,vein.map(map),sign===1 ? "#ffdb9dde" : "#bbebe0d6",Math.max(.7,scale*.012));
      }
      context.beginPath(); context.arc(...tip,2.2,0,2*Math.PI);
      context.fillStyle=sign===1 ? amber : aqua; context.fill();
    };
    for (const s of wings) if (dot(tips[s===1?0:1][index],eye3)<0) drawWing(s);
    context.drawImage(body,0,0,w,h);
    for (const s of wings) if (dot(tips[s===1?0:1][index],eye3)>=0) drawWing(s);
    context.drawImage(foreground,0,0,w,h);
  };
}

function paintBody(ctx: CanvasRenderingContext2D, g: Geometry, project: (v: Vec3)=>Point, eye: Vec3) {
  const faces: {points: Point[]; depth: number; fill: string}[] = [];
  const light=unit([.45,-.55,1]);
  for (const part of g.body) {
    const all=part.rings.flat();
    const center=all.reduce<Vec3>((s,p) => [s[0]+p[0]/all.length,s[1]+p[1]/all.length,s[2]+p[2]/all.length],[0,0,0]);
    for (let i=0; i<part.rings.length-1; i++) {
      const ring=part.rings[i], next=part.rings[i+1];
      for (let j=0; j<ring.length-1; j++) {
        const quad=[ring[j],next[j],next[j+1],ring[j+1]];
        const midpoint=quad.reduce<Vec3>((s,p)=>[s[0]+p[0]/4,s[1]+p[1]/4,s[2]+p[2]/4],[0,0,0]);
        const n=unit(cross(sub(quad[2],quad[0]),sub(quad[3],quad[1])));
        const direction=dot(n,sub(midpoint,center))<0 ? -1 : 1;
        if (direction*dot(n,eye)<-.06) continue;
        const illumination=.51+.46*Math.max(0,direction*dot(n,light));
        let base=[193,157,110];
        if (part.name==="head") base=Math.abs(midpoint[1])>.145 ? [210,105,73] : [199,168,125];
        if (part.name==="abdomen" && j%4===1) base=[116,101,78];
        const fill="rgb("+base.map(v=>Math.round(v*illumination)).join(",")+")";
        faces.push({points:quad.map(project),depth:dot(midpoint,eye),fill});
      }
    }
  }
  faces.sort((a,b)=>a.depth-b.depth);
  ctx.lineWidth=.55;
  for (const face of faces) {
    ctx.beginPath();
    face.points.forEach(([x,y],i)=>i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath(); ctx.fillStyle=ctx.strokeStyle=face.fill; ctx.fill(); ctx.stroke();
  }
}
