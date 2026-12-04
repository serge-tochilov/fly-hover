export type Vec3 = [number, number, number];
export type Point = [number, number];
export type Camera = "Oblique" | "Dorsal" | "Lateral";

export interface Frame {
  angles: Vec3;
  chord: Vec3;
  span: Vec3;
  load?: {spring: Vec3; steering: Vec3; airTorque: Vec3};
  flex?: number[]; // signed nodal displacement in tenths of a micrometre
}

export interface Geometry {
  wing: Point[];
  faces: [number, number, number][];
  veins: Point[][];
  body: { name: string; rings: Vec3[][] }[];
  hingeY: number;
  tip: Point;
}

export interface Replay {
  file: string;
  beat: number;
  beats: number;
  flyHz: number;
  frames: Frame[];
  geometry: Geometry;
  neural: { start: number; duration: number; fullCycle: boolean; grid: {rows: Vec3[]; chords: number}; airDensity: number; left: Frame[]; right: Frame[]; spikes: ({phase:number;source:number;power:boolean}[] | null)[] };
}
