import * as THREE from "three";
import {fetchOK, type WaveStyle} from "./data";

const vorticityExponent = 0.5;
// Place the legend stops at equal changes in color using the inverse of the shader curve.
const curlStops = Array.from({length: 17}, (_, i) => {
  const green = i / 16;
  const position = 100 * green ** (1 / vorticityExponent);
  return `color-mix(in srgb, #999, #0f0 ${100 * green}%) ${position}%`;
});
export const vorticityGradient = `linear-gradient(90deg in srgb, ${curlStops.join(", ")})`;

async function readWaveRange(start: number, end: number, signal: AbortSignal) {
  if (start === end) return new ArrayBuffer(0);
  const response = await fetch("waves.bin", {headers: {Range: `bytes=${start}-${end - 1}`}, signal});
  if (response.status !== 206 || !response.headers.get("Content-Range")?.startsWith(`bytes ${start}-${end-1}/`))
    throw new Error("Could not load the requested part of the wake recording.");
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength !== end - start) throw new Error("The wake recording ended early.");
  return bytes;
}

async function fetchPage(page: number, signal: AbortSignal) {
  const response = await fetchOK(`waves/${page}.bin.gz`, signal);
  const bytes = await response.arrayBuffer();
  // Static hosts may serve gzip as a file or decode it as HTTP Content-Encoding.
  const magic = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
  if (magic[0] !== 0x1f || magic[1] !== 0x8b) return bytes;
  const decoded = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(decoded).arrayBuffer();
}

// Fixed lab-space anchors in mm, followed by sparse, frame-major line records.
export class WaveRecording {
  readonly sites: number;
  readonly anchors: Float32Array;
  readonly siteBytes: number;
  readonly stride: number;
  readonly hasCurl: boolean;
  private readonly offsets: Uint32Array;
  private readonly dataStart: number;
  private readonly pages = new Map<number, ArrayBuffer>();
  private readonly pending = new Set<number>();
  private readonly errors = new Map<number, unknown>();
  private page = 0;

  static async load(style: WaveStyle, frames: number, signal: AbortSignal) {
    const chunk = style.chunkFrames ?? 0;
    const bytes = style.pageFiles ? await (await fetchOK("waves/header.bin", signal)).arrayBuffer() : chunk
      ? await readWaveRange(0, 12 + 12*style.sites + 4*(frames + 1), signal)
      : await (await fetchOK("waves.bin", signal)).arrayBuffer();
    const recording = new WaveRecording(bytes, frames, chunk, signal, style.curlMax ?? 0, Boolean(style.pageFiles));
    if (recording.sites !== style.sites) throw new Error("The site count differs from the wake recording.");
    if (chunk) await recording.fillPage(0);
    return recording;
  }

  private constructor(private bytes: ArrayBuffer, private frames: number, private chunk: number, private signal: AbortSignal, readonly curlMax: number, private pageFiles: boolean) {
    const header = new DataView(bytes);
    const magic = bytes.byteLength >= 12 ? header.getUint32(0, false) : 0;
    this.hasCurl = magic === 0x57415633;
    if ((magic !== 0x57415631 && magic !== 0x57415632 && !this.hasCurl) || header.getUint32(4, true) !== frames)
      throw new Error("The airflow lines do not match this recording.");
    this.siteBytes = magic === 0x57415631 ? 2 : 4;
    this.stride = this.siteBytes + 16 + (this.hasCurl ? 4 : 0);
    this.sites = header.getUint32(8, true);
    this.dataStart = 12 + 12*this.sites + 4*(frames + 1);
    if (bytes.byteLength < this.dataStart) throw new Error("The wake index is incomplete.");
    this.anchors = new Float32Array(bytes, 12, 3 * this.sites);
    this.offsets = new Uint32Array(bytes, 12 + this.anchors.byteLength, frames + 1);
    const expected = this.dataStart + (chunk ? 0 : this.stride * this.offsets[frames]);
    if (bytes.byteLength !== expected) throw new Error("The recorded airflow lines are incomplete.");
  }

  private async fillPage(page: number) {
    const first = page * this.chunk;
    const end = Math.min(first + this.chunk, this.frames);
    const startByte = this.dataStart + this.stride * this.offsets[first];
    const endByte = this.dataStart + this.stride * this.offsets[end];
    const bytes = this.pageFiles ? await fetchPage(page, this.signal) : await readWaveRange(startByte, endByte, this.signal);
    if (bytes.byteLength !== endByte - startByte) throw new Error(`Incomplete wake data for frame ${first}.`);
    if (this.nearby(page)) this.pages.set(page, bytes);
  }

  private nearby(page: number) {
    const distance = Math.abs(page - this.page);
    return distance <= 1 || distance === Math.ceil(this.frames / this.chunk) - 1;
  }

  private requestPage(page: number) {
    if (this.pending.size >= 2 || this.pending.has(page) || this.pages.has(page) || this.errors.has(page)) return;
    this.pending.add(page);
    this.fillPage(page).catch(error => {
      if (!this.signal.aborted && this.nearby(page)) this.errors.set(page, error);
    }).finally(() => this.pending.delete(page));
  }

  ready(frame: number, playing: boolean) {
    if (!this.chunk) return true;
    const page = Math.floor(frame / this.chunk);
    if (page !== this.page) {
      this.page = page;
      for (const key of this.pages.keys()) if (!this.nearby(key)) this.pages.delete(key);
      for (const key of this.errors.keys()) if (!this.nearby(key)) this.errors.delete(key);
    }
    if (this.errors.has(page)) throw this.errors.get(page);
    this.requestPage(page);
    if (playing) this.requestPage((page + 1) % Math.ceil(this.frames / this.chunk));
    return this.pages.has(page);
  }

  frameRecords(frame: number) {
    const first = this.offsets[frame], length = this.stride * (this.offsets[frame+1] - first);
    if (!this.chunk) return new DataView(this.bytes, this.dataStart + first*this.stride, length);
    const page = Math.floor(frame / this.chunk);
    return new DataView(this.pages.get(page)!, (first - this.offsets[page*this.chunk])*this.stride, length);
  }
}

export class WakeLines extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial> {
  private instances: THREE.InstancedInterleavedBuffer;
  private records?: DataView;
  private count: number;

  constructor(private recording: WaveRecording, initialCount: number) {
    const geometry = new THREE.InstancedBufferGeometry();
    const vertices: number[] = [], triangles: number[] = [];
    for (let i = 0; i <= 8; i++) {
      vertices.push(i / 8, -1, 0, i / 8, 1, 0);
      if (i < 8) triangles.push(2*i, 2*i+1, 2*i+2, 2*i+1, 2*i+3, 2*i+2);
    }
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
    geometry.setIndex(triangles);
    const instances = new THREE.InstancedInterleavedBuffer(new Float32Array(recording.sites * 13), 13, 1)
      .setUsage(THREE.DynamicDrawUsage);
    for (const [i, name] of ["anchor", "middle", "tip"].entries())
      geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(instances, 3, 3*i));
    geometry.setAttribute("style", new THREE.InterleavedBufferAttribute(instances, 4, 9));
    geometry.instanceCount = 0;
    const material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true,
      uniforms: {bufferHeight: {value: 1}, curlMax: {value: recording.curlMax || 1}},
      vertexShader: `
        attribute vec3 anchor, middle, tip;
        attribute vec4 style;
        uniform float bufferHeight, curlMax;
        varying vec2 uvLine;
        varying vec3 appearance;
        varying vec3 lineColor;
        void main() {
          float t = position.x;
          // The two stored offsets follow the measured field for half and one stroke.
          vec3 p = anchor + (2.0*(1.0-t)*middle + t*tip)*t;
          vec2 tangent = (mat3(modelViewMatrix) * mix(middle, tip-middle, t)).xy;
          vec2 side = vec2(-tangent.y, tangent.x) / max(length(tangent), 1e-7);
          vec4 eye = modelViewMatrix * vec4(p, 1.0);
          float px = 2.0 / (bufferHeight * projectionMatrix[1][1]);
          float sigma = mix(0.010, 0.0025, style.x);
          float blurred = sqrt(sigma*sigma + px*px/12.0);
          eye.xy += side * (3.0*blurred * position.y);
          gl_Position = projectionMatrix * eye;
          uvLine = position.xy;
          appearance = vec3(style.x, style.y * sigma/blurred, style.z);
          // Magnitude of the measured spatial curl in inverse seconds at the anchor.
          float r = clamp(style.w / curlMax, 0., 1.);
          float greenMix = pow(r, ${vorticityExponent});
          lineColor = mix(vec3(0.6), vec3(0., 1., 0.), greenMix);
          if (style.w < 0.) lineColor = vec3(0.56, 0.63, 0.68);
        }`,
      fragmentShader: `
        varying vec2 uvLine;
        varying vec3 appearance;
        varying vec3 lineColor;
        void main() {
          float t = uvLine.x;
          float cycles = 1.05 + 0.55 * appearance.x;
          float wave = 0.5 + 0.5*cos(6.2831853*(t*cycles - appearance.z));
          float taper = smoothstep(0.0, 0.13, t) * (1.0-smoothstep(0.70, 1.0, t));
          float alpha = appearance.y * taper * exp(-4.5*uvLine.y*uvLine.y) * (0.20 + 0.80*wave*wave);
          gl_FragColor = vec4(lineColor, alpha);
        }`,
    });
    super(geometry, material);
    this.instances = instances; this.count = initialCount;
    this.renderOrder = 2; this.frustumCulled = false;
  }

  density(sites: number) {
    if (this.count === sites) return false;
    this.count = sites;
    if (this.records) this.updateLines(this.records);
    return true;
  }

  show(frame: number) {
    this.records = this.recording.frameRecords(frame);
    this.updateLines(this.records);
  }

  private updateLines(records: DataView) {
    const {anchors, siteBytes, stride, hasCurl} = this.recording;
    const dst = this.instances.array as Float32Array;
    let n = 0;
    for (let p = 0; p < records.byteLength; p += stride) {
      const site = siteBytes === 4 ? records.getUint32(p, true) : records.getUint16(p, true);
      if (site >= this.count) break; // Site IDs are in their original random sampling order.
      const j = n++ * 13, body = p + siteBytes;
      for (let k = 0; k < 3; k++) dst[j+k] = anchors[3*site+k];
      for (let k = 0; k < 6; k++) dst[j+3+k] = 0.0001 * records.getInt16(body+2*k, true);
      dst[j+9] = records.getUint8(body+12) / 255;
      dst[j+10] = records.getUint8(body+13) / 255;
      dst[j+11] = records.getUint16(body+14, true) / 65535;
      const curl = hasCurl ? records.getFloat32(body+16, true) : 0;
      dst[j+12] = Number.isFinite(curl) ? curl : -1;
    }
    this.geometry.instanceCount = n;
    this.instances.clearUpdateRanges();
    if (n) {
      this.instances.addUpdateRange(0, 13*n);
      this.instances.needsUpdate = true;
    }
  }
}
