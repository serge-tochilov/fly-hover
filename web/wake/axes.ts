import {OrthographicCamera, Quaternion, Vector2, Vector3} from "three";

const svgNS = "http://www.w3.org/2000/svg";
const directions = [new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1)];
const bodyHalfLengths = [1.6, 0.8, 0.8]; // millimetres from the center of mass

function makeFrame(svg: SVGSVGElement, name: string) {
  const frame = document.createElementNS(svgNS, "g");
  frame.setAttribute("class", name);
  svg.append(frame);
  return ["x", "y", "z"].map(letter => {
    const group = document.createElementNS(svgNS, "g");
    const line = document.createElementNS(svgNS, "line");
    const label = document.createElementNS(svgNS, "text");
    label.textContent = letter;
    group.append(line, label);
    frame.append(group);
    return {group, line, label};
  });
}

// Clip a screen-space segment p + t*d to the viewport.
function visibleSpan(p: Vector2, d: Vector2, width: number, height: number, extent: number, inset = 0) {
  let first = -extent, last = extent;
  for (const [origin, delta, size] of [[p.x, d.x, width], [p.y, d.y, height]]) {
    if (Math.abs(delta) < 1e-10) {
      if (origin < inset || origin > size - inset) return;
    } else {
      const a = (inset - origin) / delta, b = (size - inset - origin) / delta;
      first = Math.max(first, Math.min(a, b));
      last = Math.min(last, Math.max(a, b));
    }
  }
  if (first <= last) return [first, last] as const;
}

export class CoordinateAxes {
  private release: ReturnType<typeof makeFrame>;
  private body: ReturnType<typeof makeFrame>;
  private projected = new Vector3();
  private origin = new Vector2();
  private direction = new Vector2();

  constructor(private svg: SVGSVGElement) {
    this.release = makeFrame(svg, "release-frame");
    this.body = makeFrame(svg, "body-frame");
  }

  draw(camera: OrthographicCamera, width: number, height: number, release: Vector3, com: Vector3, attitude: Quaternion) {
    this.drawFrame(this.release, camera, width, height, release);
    this.drawFrame(this.body, camera, width, height, com, attitude);
  }

  private drawFrame(frame: ReturnType<typeof makeFrame>, camera: OrthographicCamera, width: number, height: number, center: Vector3, attitude?: Quaternion) {
    const q = this.projected.copy(center).project(camera);
    const p = this.origin.set((1 + q.x) * width / 2, (1 - q.y) * height / 2);
    // One world-space scale for all three release axes preserves foreshortening during orbit.
    const mmPerPixel = (camera.top - camera.bottom) / (camera.zoom * height);
    const releaseHalfLength = 0.25 * Math.min(width, height) * mmPerPixel;
    for (const [i, {group, line, label}] of frame.entries()) {
      q.copy(directions[i]);
      if (attitude) q.applyQuaternion(attitude);
      q.add(center).project(camera);
      const d = this.direction.set((1 + q.x) * width / 2 - p.x, (1 - q.y) * height / 2 - p.y);
      const pixelsPerMM = d.length();
      const extent = (attitude ? bodyHalfLengths[i] : releaseHalfLength) * pixelsPerMM;
      if (!attitude && 2 * extent < 1) {
        group.style.display = "none";
        continue;
      }
      if (pixelsPerMM < 1e-7) {
        d.set(0, -1);
      } else {
        d.divideScalar(pixelsPerMM);
      }
      const span = visibleSpan(p, d, width, height, extent);
      group.style.display = span ? "" : "none";
      if (!span) continue;
      const [start, end] = span;
      line.setAttribute("x1", String(p.x + start * d.x));
      line.setAttribute("y1", String(p.y + start * d.y));
      line.setAttribute("x2", String(p.x + end * d.x));
      line.setAttribute("y2", String(p.y + end * d.y));

      // Keep the positive-end label readable when an endpoint passes the viewport edge.
      const inner = visibleSpan(p, d, width, height, Infinity, 16);
      const at = inner ? Math.max(inner[0], Math.min(inner[1], end + 8)) : end;
      const offset = attitude ? 5 : -5;
      label.setAttribute("x", String(Math.max(7, Math.min(width - 7, p.x + at * d.x - offset * d.y))));
      label.setAttribute("y", String(Math.max(8, Math.min(height - 8, p.y + at * d.y + offset * d.x))));
    }
  }

  dispose() { this.svg.replaceChildren(); }
}
