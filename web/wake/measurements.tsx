import {useMemo} from "react";
import type {Measurement, Recording} from "./data";

const channels: {key: Measurement; label: string; unit: string; digits: number}[] = [
  {key: "roll", label: "Roll", unit: "°", digits: 1},
  {key: "pitch", label: "Pitch", unit: "°", digits: 1},
  {key: "yaw", label: "Yaw", unit: "°", digits: 1},
  {key: "x", label: "X displacement", unit: "mm", digits: 3},
  {key: "y", label: "Y displacement", unit: "mm", digits: 3},
  {key: "z", label: "Z displacement", unit: "mm", digits: 3},
  {key: "drift", label: "COM drift", unit: "mm", digits: 3},
  {key: "speed", label: "Speed", unit: "mm/s", digits: 1},
];
const width = 240, height = 32, inset = 2;

// Earlier replay servers expose the recorded positions and orientations over HTTP.
function measurementsFromPoses(data: Recording): Record<Measurement, number[]> {
  const series: Record<Measurement, number[]> = {roll: [], pitch: [], yaw: [], x: [], y: [], z: [], drift: [], speed: []};
  const release = data.com[0], degrees = 180 / Math.PI;
  data.com.forEach(([x, y, z], i) => {
    const r = data.bodyRotation?.[i];
    series.roll.push(r ? degrees * Math.atan2(r[7], r[8]) : 0);
    series.pitch.push(degrees * (r ? Math.asin(Math.max(-1, Math.min(1, r[6]))) : data.pitch[i]));
    series.yaw.push(r ? degrees * Math.atan2(r[3], r[0]) : 0);
    const dx = x - release[0], dy = y - release[1], dz = z - release[2];
    series.x.push(dx); series.y.push(dy); series.z.push(dz); series.drift.push(Math.hypot(dx, dy, dz));
    const before = Math.max(0, i - 1), after = Math.min(data.times.length - 1, i + 1);
    const dt = (data.times[after] - data.times[before]) / 1000;
    if (dt > 0) {
      const a = data.com[before], b = data.com[after];
      series.speed.push(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / dt);
    }
  });
  return series;
}

function format(value: number, digits: number) {
  if (Math.abs(value) < 0.5 * 10 ** -digits) value = 0;
  return value.toFixed(digits).replace("-", "−");
}

export function FlightMeasurements({data, frame}: {data: Recording; frame: number}) {
  const {duration, xs, plots} = useMemo(() => {
    const start = data.times[0], duration = data.times[data.times.length - 1] - start;
    const xs = data.times.map(t => inset + (t - start) / (duration || 1) * (width - 2 * inset));
    const series = data.measurements ?? measurementsFromPoses(data);
    const plots = channels.filter(channel => series[channel.key].length === xs.length).map(channel => {
      const values = series[channel.key];
      let low = Math.min(...values), high = Math.max(...values);
      if (high === low) {
        const pad = Math.max(10 ** -channel.digits, Math.abs(low) * 0.05);
        low -= pad; high += pad;
      }
      const y = (v: number) => inset + (high - v) / (high - low) * (height - 2 * inset);
      const path = values.map((v, i) => (i ? "L" : "M") + xs[i].toFixed(2) + "," + y(v).toFixed(2)).join(" ");
      const label = channel.key === "speed" && !data.measurements ? "Speed (from positions)" : channel.label;
      return {...channel, label, values, low, high, y, path};
    });
    return {duration, xs, plots};
  }, [data]);
  const x = xs[frame];
  return <section className="panel measurements" aria-label="Flight measurements">
    <h2>Flight measurements</h2>
    {plots.map(({key, label, unit, digits, values, low, high, y, path}, i) =>
      <figure key={key} className={"measurement " + (i < 3 ? "angle" : i < 6 ? "displacement" : "magnitude")} data-channel={key}>
        <figcaption><span>{label}</span><output>{format(values[frame], digits)}<small>{unit}</small></output></figcaption>
        <div className="plot">
          <svg role="img" aria-label={label + " over time, in " + unit} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
            <defs><path id={"curve-" + key} d={path}/><clipPath id={"past-" + key}><rect width={x} height={height}/></clipPath></defs>
            {low <= 0 && high >= 0 && <path className="zero" d={`M0,${y(0)}H${width}`}/>}
            <use href={"#curve-" + key} className="trace future"/>
            <use href={"#curve-" + key} className="trace" clipPath={"url(#past-" + key + ")"}/>
            <path className="playhead" d={`M${x},0V${height}`}/>
            <circle cx={x} cy={y(values[frame])} r="1.9"/>
          </svg>
          <div className="bounds"><span>{format(high, Math.min(digits, 2))}</span><span>{format(low, Math.min(digits, 2))}</span></div>
        </div>
      </figure>)}
    <div className="chart-time"><span>0</span><span>Time after release (ms)</span><span>{Number(duration.toFixed(2))}</span></div>
  </section>;
}
