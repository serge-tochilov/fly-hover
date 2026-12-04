export type Vec3 = [number, number, number];
export type Region = "wing" | "full";
export type Measurement = "roll" | "pitch" | "yaw" | "x" | "y" | "z" | "drift" | "speed";
export type Level = {shape: Vec3; chunk: number};
export type Box = {first: Vec3; levels: Record<number, Level>};
export type InstantonStyle = {slots: number; displaySlots: number; radiusMm: number; peakOpacity?: number; fadeMs: number};
export type WaveStyle = {sites: number; displaySites: number; chunkFrames?: number; curlMax?: number; pageFiles?: boolean};
export type SurfaceLoads = {url: string; pressurePa: number; bendUm: number; valuesPerFrame: number;
  bodyValues: number; panelsPerWing: number; nodesPerWing: number};
export type Skin = {group: string; vertices: Vec3[]; faces: Vec3[]; color: string};
export interface Recording {
  bilateral?: boolean;
  bodyRotation?: number[][] | null;
  sagittalPitch?: number[] | null;
  forwardComMm?: number;
  sockets?: [number, number][] | null;
  gridShape: Vec3;
  spacing: number;
  instantons: InstantonStyle;
  waveLines?: WaveStyle;
  times: number[];
  measurements?: Record<Measurement, number[]>;
  regions: Record<Region, Box>;
  origin: Vec3[];
  com: Vec3[];
  pitch: number[];
  abdomenPitch: number[];
  socket: number[];
  hinge: Vec3;
  abdomenJoint: Vec3;
  legs: {ends: [Vec3, Vec3]; radius: number; socket: Vec3}[];
  skin: Skin[];
  abdomenAngle?: number | null;
  wingMembrane?: string;
  surfaceLoads?: SurfaceLoads;
  wingShape: [number, number];
}

export async function fetchOK(path: string, signal?: AbortSignal) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw new Error(`Could not load ${path} (HTTP ${response.status}).`);
  return response;
}
