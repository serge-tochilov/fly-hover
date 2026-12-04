import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {CoordinateAxes} from "./axes";
import type {InstantonStyle, Recording, Vec3} from "./data";
import {WakeLines, WaveRecording} from "./lines";
import {loadMaterial, panelTexture, scalarAttribute} from "./surfaces";

const vector = (p: Vec3) => new THREE.Vector3(...p);

class InstantonDots extends THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> {
  constructor(private dots: Float32Array, private style: InstantonStyle) {
    const geometry = new THREE.BufferGeometry();
    const records = new THREE.InterleavedBuffer(dots, 6);
    geometry.setAttribute("position", new THREE.InterleavedBufferAttribute(records, 3, 0));
    geometry.setAttribute("birth", new THREE.InterleavedBufferAttribute(records, 1, 3));
    geometry.setAttribute("peak", new THREE.InterleavedBufferAttribute(records, 1, 4));
    geometry.setAttribute("slot", new THREE.InterleavedBufferAttribute(records, 1, 5));
    geometry.setDrawRange(0, 0);
    const material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: {clock: {value: 0}, fade: {value: style.fadeMs}, radius: {value: style.radiusMm}, peakOpacity: {value: style.peakOpacity ?? 0.48},
        bufferHeight: {value: 1}, minDiameter: {value: 1}, slotLimit: {value: style.displaySlots}},
      vertexShader: `
        attribute float birth, peak, slot;
        uniform float clock, fade, radius, bufferHeight, minDiameter, slotLimit;
        varying float alpha, diameterPx, spritePx;
        void main() {
          float age = clock - birth;
          alpha = slot < slotLimit && age >= 0.0 ? max(0.0, peak - age / fade) : 0.0;
          diameterPx = max(minDiameter, radius * bufferHeight * projectionMatrix[1][1]);
          spritePx = ceil(diameterPx + 1.0);
          gl_PointSize = spritePx;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        uniform float peakOpacity;
        varying float alpha, diameterPx, spritePx;
        void main() {
          float r = length((gl_PointCoord - 0.5) * spritePx);
          float coverage = clamp(0.5 * diameterPx + 0.5 - r, 0.0, 1.0);
          if (alpha <= 0.0 || coverage <= 0.0) discard;
          gl_FragColor = vec4(vec3(1.0), peakOpacity * alpha * coverage);
        }`,
    });
    super(geometry, material);
    this.frustumCulled = false;
    this.renderOrder = 2;
  }

  private after(time: number) {
    let low = 0, high = this.dots.length / 6;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (this.dots[mid * 6 + 3] <= time) low = mid + 1;
      else high = mid;
    }
    return low;
  }

  show(elapsedMs: number) {
    const clock = Math.fround(elapsedMs);
    const first = this.after(clock - this.style.fadeMs);
    this.geometry.setDrawRange(first, this.after(clock) - first);
    this.material.uniforms.clock.value = clock;
  }
}

function makeWing(rows: number, cols: number, nodes: THREE.BufferAttribute, mirrored: boolean, membrane?: THREE.Texture) {
  const faces: number[] = [], uv: number[] = [];
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const a = y * cols + x;
    if (y + 1 < rows && x + 1 < cols) faces.push(a, a + 1, a + cols + 1, a, a + cols + 1, a + cols);
    uv.push(y / (rows-1), 1 - x / (cols-1));
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", nodes); geometry.setIndex(faces);
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  const panel = panelTexture(rows-1, cols-1);
  const bend = scalarAttribute(geometry, "bend");
  const foil = new THREE.Mesh(geometry, loadMaterial(panel, membrane));
  foil.frustumCulled = false; foil.renderOrder = 3;
  if (mirrored) foil.scale.y = -1;
  return {foil, panel, bend};
}

export class WakeScene {
  private world = new THREE.Scene();
  private camera = new THREE.OrthographicCamera(-4, 4, 3, -3, 0.01, 100);
  private renderer: THREE.WebGLRenderer;
  private orbit: OrbitControls;
  private observer: ResizeObserver;
  private needsRender = true;
  private viewHeight = 6.6;
  private body = new THREE.Group();
  private abdomen = new THREE.Group();
  private thorax: {attr: THREE.BufferAttribute; rest: Float32Array; weight: number[]}[] = [];
  private legs: {mesh: THREE.Mesh; z: number; weight: number}[] = [];
  private wing: THREE.BufferAttribute;
  private rightWing?: THREE.BufferAttribute;
  private wingSurfaces: ReturnType<typeof makeWing>[];
  private skinPressure: THREE.BufferAttribute[] = [];
  private legPressure: THREE.BufferAttribute[] = [];
  private poseMatrix = new THREE.Matrix4();
  private dots?: InstantonDots;
  private lines?: WakeLines;
  private axes: CoordinateAxes;
  private viewport = new THREE.Vector2();
  private release: THREE.Vector3;
  private com = new THREE.Vector3();
  constructor(private canvas: HTMLCanvasElement, overlay: SVGSVGElement, private data: Recording, private wings: Float32Array, flow: WaveRecording | Float32Array, membrane?: THREE.Texture, private loads?: Uint16Array) {
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: false});
    if (!this.renderer.capabilities.isWebGL2) {
      this.renderer.dispose();
      throw new Error("Enable WebGL 2 to view the recorded airflow.");
    }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.world.background = new THREE.Color(0x000000);
    this.camera.up.set(0, 0, 1);
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.addEventListener("change", () => { this.needsRender = true; });
    this.orbit.minZoom = 0.3; this.orbit.maxZoom = 16;
    if (!(flow instanceof WaveRecording)) {
      const ground = new THREE.GridHelper(12, 12, 0x344c53, 0x2e454d);
      ground.rotation.x = Math.PI / 2; ground.position.z = -5.27;
      this.world.add(ground);
    }
    const joint = vector(data.abdomenJoint);
    this.abdomen.position.copy(joint); this.body.add(this.abdomen); this.world.add(this.body);
    const skinMaterial = loadMaterial();
    for (const part of data.skin) {
      const positions = new Float32Array(part.vertices.flat());
      const geom = new THREE.BufferGeometry();
      const attr = new THREE.BufferAttribute(positions, 3);
      geom.setAttribute("position", attr); geom.setIndex(part.faces.flat());
      geom.computeVertexNormals();
      this.skinPressure.push(scalarAttribute(geom, "pressure"));
      const mesh = new THREE.Mesh(geom, skinMaterial);
      if (part.group === "abdomen") {
        mesh.position.copy(joint).negate(); this.abdomen.add(mesh);
      } else {
        this.body.add(mesh);
        if (part.group === "thorax") this.thorax.push({
          attr, rest: positions.slice(), weight: part.vertices.map(p => (p[1] / data.hinge[1]) ** 2),
        });
      }
    }
    for (const leg of data.legs) {
      const [a, b] = leg.ends.map(vector);
      const dir = b.clone().sub(a);
      const geometry = new THREE.CylinderGeometry(leg.radius, leg.radius, dir.length(), 7);
      this.legPressure.push(scalarAttribute(geometry, "pressure"));
      const mesh = new THREE.Mesh(geometry, skinMaterial);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      mesh.position.copy(a).lerp(b, 0.5); this.body.add(mesh);
      this.legs.push({mesh, z: mesh.position.z, weight: (leg.socket[1] / data.hinge[1]) ** 2});
    }
    const [rows, cols] = data.wingShape;
    this.wing = new THREE.BufferAttribute(new Float32Array(3 * rows * cols), 3).setUsage(THREE.DynamicDrawUsage);
    if (data.bilateral) {
      this.rightWing = new THREE.BufferAttribute(new Float32Array(3 * rows * cols), 3).setUsage(THREE.DynamicDrawUsage);
    }
    const left = makeWing(rows, cols, this.wing, false, membrane);
    const right = makeWing(rows, cols, this.rightWing ?? this.wing, !data.bilateral, membrane);
    this.world.add(left.foil, right.foil);
    this.wingSurfaces = [left, right];
    if (flow instanceof WaveRecording) {
      this.lines = new WakeLines(flow, data.waveLines!.displaySites);
      this.world.add(this.lines);
    } else {
      this.dots = new InstantonDots(flow, data.instantons);
      this.world.add(this.dots);
    }
    this.release = vector(data.com[0]);
    this.com.copy(this.release);
    this.axes = new CoordinateAxes(overlay);
    this.reset();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
  }

  private resize() {
    const {width, height} = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.viewport.set(width, height);
    const aspect = width / height;
    const half = this.viewHeight * 0.5 * Math.max(1, 1.2 / aspect);
    this.camera.top = half; this.camera.bottom = -half;
    this.camera.left = -half * aspect; this.camera.right = half * aspect;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    if (this.lines) this.lines.material.uniforms.bufferHeight.value = this.canvas.height;
    if (this.dots) {
      this.dots.material.uniforms.bufferHeight.value = this.canvas.height;
      this.dots.material.uniforms.minDiameter.value = 0.8 * this.renderer.getPixelRatio();
    }
    this.needsRender = true;
  }

  reset() {
    const target = this.release;
    this.camera.position.copy(target).add(new THREE.Vector3(8.4, 9.6, 3.9));
    this.camera.zoom = 1;
    this.viewHeight = Math.max(7.3, this.data.regions.wing.levels[1].shape[2] * this.data.spacing * 1.15);
    this.orbit.target.copy(target); this.orbit.update(); this.resize();
  }

  setDensity(slots: number) {
    if (this.lines?.density(slots)) this.needsRender = true;
    if (this.dots && this.dots.material.uniforms.slotLimit.value !== slots) {
      this.dots.material.uniforms.slotLimit.value = slots;
      this.needsRender = true;
    }
  }

  show(index: number) {
    const d = this.data, socket = d.socket[index];
    this.body.position.set(...d.origin[index]);
    if (d.bodyRotation) {
      const r = d.bodyRotation[index];
      this.poseMatrix.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);
      this.body.quaternion.setFromRotationMatrix(this.poseMatrix);
    } else {
      this.body.rotation.y = -d.pitch[index];
    }
    this.abdomen.rotation.y = -d.abdomenPitch[index];
    for (const {attr, rest, weight} of this.thorax) {
      for (let i = 0; i < weight.length; i++) {
        const displacement = d.sockets?.[index][rest[3 * i + 1] >= 0 ? 0 : 1] ?? socket;
        attr.setZ(i, rest[3 * i + 2] + weight[i] * displacement);
      }
      attr.needsUpdate = true;
    }
    for (const {mesh, weight, z} of this.legs) {
      mesh.position.z = z + weight * (d.sockets?.[index][mesh.position.y >= 0 ? 0 : 1] ?? socket);
    }
    const n = this.wing.count * 3;
    this.wing.set(this.wings.subarray(index * n, (index + 1) * n)); this.wing.needsUpdate = true;
    if (this.rightWing) {
      const start = (d.times.length + index) * n;
      this.rightWing.set(this.wings.subarray(start, start + n)); this.rightWing.needsUpdate = true;
    }
    for (const {foil} of this.wingSurfaces) foil.geometry.computeVertexNormals();
    this.paintLoads(index);
    this.com.set(...d.com[index]);
    this.lines?.show(index);
    this.dots?.show(d.times[index] - d.times[0]);
    this.needsRender = true;
  }

  private paintLoads(frame: number) {
    const data = this.loads, layout = this.data.surfaceLoads;
    if (!data || !layout) return;
    let offset = frame*layout.valuesPerFrame;
    for (const attribute of this.skinPressure) {
      attribute.set(data.subarray(offset, offset+attribute.count)); offset += attribute.count;
      attribute.needsUpdate = true;
    }
    for (const attribute of this.legPressure) {
      attribute.array.fill(data[offset++]);
      attribute.needsUpdate = true;
    }
    for (const {panel} of this.wingSurfaces) {
      const pixels = panel.image.data;
      for (let i=0; i<layout.panelsPerWing; i++) {
        const value = data[offset++];
        pixels[2*i] = value >>> 8; pixels[2*i+1] = value & 255;
      }
      panel.needsUpdate = true;
    }
    for (const {bend} of this.wingSurfaces) {
      bend.set(data.subarray(offset, offset+bend.count)); offset += bend.count;
      bend.needsUpdate = true;
    }
  }

  draw() {
    if (!this.needsRender) return;
    this.renderer.render(this.world, this.camera);
    this.axes.draw(this.camera, this.viewport.x, this.viewport.y, this.release, this.com, this.body.quaternion);
    this.needsRender = false;
  }

  dispose() {
    this.observer.disconnect(); this.orbit.dispose(); this.axes.dispose();
    for (const {panel} of this.wingSurfaces) panel.dispose();
    this.world.traverse(object => {
      if (object instanceof THREE.Mesh || object instanceof THREE.Line || object instanceof THREE.Points) {
        object.geometry.dispose();
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        materials.forEach(material => material.dispose());
      }
    });
    this.renderer.dispose();
  }
}
