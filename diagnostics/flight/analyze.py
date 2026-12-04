"""Package free flights and test whole-animal linear and angular impulse balance."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

HERE = Path(__file__).resolve().parent


def read_run(folder, *, allow_partial=False):
    if folder.suffix == ".npz" and folder.is_file():
        with np.load(folder) as archive:
            meta = json.loads(str(archive["metadata_json"]))
            data = {k:archive[k] for k in archive if k!="metadata_json"}
    else:
        meta = json.loads((folder / "meta.json").read_text())
        rows = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    meta.setdefault("thrust_line", "anatomical")
    meta.setdefault("body_drag", meta["medium"]=="air")
    assert np.all(np.diff(data["t"]) > 0) and data["t"][-1] <= meta["ms"]/1000 + 1e-9
    if not allow_partial:
        assert abs(data["t"][-1] - meta["ms"] / 1000) < 1e-9
    assert all(np.isfinite(x).all() for x in data.values())
    return meta, data


def rising_zero_crossings(t, x):
    indices = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return t[indices] - x[indices] * np.diff(t)[indices] / np.diff(x)[indices]


def derive(m, d):
    t, q, com, P = (d[k] for k in ("t", "q", "com", "P"))
    mass = m["mass_kg"]
    weight = mass * 9.80665
    theta = q[:, 2]
    si, co = np.sin(theta), np.cos(theta)
    zbody = np.column_stack((-si, 0*si, co))
    fw = d["wing_air_N"][:, (0, 2)]
    fb = d["body_air_generalized"][:, :2] / .001
    F = 2*fw + fb
    expected = cumulative_trapezoid(F + [0, -weight], t, axis=0, initial=0)
    P2 = P[:, (0, 2)]
    impulse_err = np.linalg.norm(P2 - P2[0] - expected, axis=1)
    origin = q[:, :2]*.001
    cxz = com[:, (0, 2)]
    hinge = np.array(m["hinge"])
    hz = hinge[2]+.001*q[:, 3]
    arm = np.column_stack((co*hinge[0]-si*hz, si*hinge[0]+co*hz))
    def noseup(x, v):
        return x[:, 0]*v[:, 1]-x[:, 1]*v[:, 0]
    raw_wing_torque = -2*d["wing_air_moment_Nm"][:, 1]+2*noseup(origin+arm-cxz, fw)
    routing = d.get("thrust_routing_pitch_Nm", np.zeros_like(t))
    wing_torque = raw_wing_torque + routing
    if m.get("thrust_line") == "com":
        np.testing.assert_allclose(wing_torque, 0, atol=1e-20, rtol=0)
    body_torque = d["body_air_generalized"][:, 2]-noseup(cxz-origin, fb)
    torque = wing_torque+body_torque
    L = d["L"]-noseup(cxz, P2)
    ang_err = abs((L-L[0])-cumulative_trapezoid(torque, t, initial=0))
    ballistic = cxz[0]+t[:, None]*P2[0]/mass+.5*t[:, None]**2*[0, -9.80665]
    if m["medium"] == "vacuum":
        np.testing.assert_allclose(cxz, ballistic, atol=5e-8, rtol=0)
    hforce = 2*np.einsum("ij,ij->i", d["hinge_force_N"], zbody)
    ram = d["body_pressure_generalized"][:, 3]/.001
    # The trace includes the release state. Its wing
    # acceleration is first known from the following structural interval.
    rms = lambda x: float(np.sqrt(trapezoid(x[1:]**2, t[1:])/(t[-1]-t[1])))
    avg = lambda x: np.asarray(trapezoid(x, t, axis=0)/(t[-1]-t[0])).tolist()
    crossings = rising_zero_crossings(t, d["thorax"])
    stroke_crossings = rising_zero_crossings(t, d["wing_angles"][:, 0])
    stroke_periods = np.diff(stroke_crossings)
    primitive = cumulative_trapezoid(F[:, 1]/weight, t, initial=0)
    beats = [{"period_ms": (b-a)*1000, "vertical_force_over_weight":
              (np.interp(b,t,primitive)-np.interp(a,t,primitive))/(b-a)}
             for a,b in zip(crossings[:-1], crossings[1:])]
    out = dict(duration_ms=1000*t[-1], mass_mg=mass*1e6, weight_uN=weight*1e6,
               initial_pitch_deg=float(np.rad2deg(theta[0])), final_pitch_deg=float(np.rad2deg(theta[-1])),
               pitch_change_deg=float(np.rad2deg(theta[-1]-theta[0])),
               com_displacement_xz_mm=((cxz[-1]-cxz[0])*1000).tolist(),
               final_com_velocity_xz_m_s=(P2[-1]/mass).tolist(),
               ballistic_end_displacement_xz_mm=((ballistic[-1]-cxz[0])*1000).tolist(),
               max_distance_from_ballistic_um=float(np.max(np.linalg.norm(cxz-ballistic,axis=1))*1e6),
               mean_airforce_xz_uN=avg(F*1e6), mean_wing_pair_xz_uN=avg(2*fw*1e6),
               mean_body_including_legs_xz_uN=avg(fb*1e6),mean_vertical_airforce_over_weight=avg(F[:,1]/weight),
               mean_wing_pitch_moment_about_com_nNm=avg(wing_torque*1e9),
               peak_abs_wing_pitch_moment_about_com_nNm=float(np.max(abs(wing_torque))*1e9),
               mean_unshifted_wing_pitch_moment_about_com_nNm=avg(raw_wing_torque*1e9),
               thrust_routing_work_nJ=float(trapezoid(routing*d["v"][:,2],t)*1e9),
               mean_body_pitch_moment_about_com_nNm=avg(body_torque*1e9),
               socket_range_um=(np.array([q[:,3].min(),q[:,3].max()])*1000).tolist(),
               socket_peak_to_peak_um=float(np.ptp(q[:,3])*1000),
               abdomen_range_deg=np.rad2deg([q[:,4].min(),q[:,4].max()]).tolist(),
               hinge_dorsal_pair_rms_uN=rms(hforce*1e6),trunk_ram_shear_generalized_rms_uN=rms(ram*1e6),
               impulse_max_residual_over_weight_time=float(impulse_err.max()/(weight*t[-1])),
               angular_impulse_max_residual_Nms=float(ang_err.max()),
               angular_impulse_abs_integral_Nms=float(trapezoid(abs(torque),t)),
               complete_thoracic_beats=beats, forward_stroke_crossings_ms=(1000*stroke_crossings).tolist(),
               stroke_periods_ms=(1000*stroke_periods).tolist(),
               stroke_frequency_Hz=float(1/np.mean(stroke_periods)) if len(stroke_periods) else None)
    return out, (F, hforce, ram, ballistic)


def check_matched_release(runs):
    if "through-com" not in runs or "anatomical" not in runs:
        return
    left, right = (runs[name] for name in ("through-com", "anatomical"))
    for key in ("mass_kg", "pitch", "res", "box", "ms", "K_N_per_m", "warm", "steps", "dt_max_s"):
        if left[0][key] != right[0][key]:
            raise ValueError(f"Release controls differ in {key}")
    for key in ("q", "v", "com", "P", "wing_frame", "wing_angles", "wing_height_m"):
        np.testing.assert_allclose(left[1][key][0], right[1][key][0], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(left[1]["wing_air_N"][0], right[1]["wing_air_N"][0],
                               rtol=2e-5, atol=1e-12)


def charts(dest, runs):
    fig, axes = plt.subplots(2,2,figsize=(10,6.3),constrained_layout=True)
    styles = {"through-com": ("Through COM · 24 cells/span","#12696c","-"),
              "through-com-32": ("Through COM · 32 cells/span","#629d99","--"),
              "anatomical": ("Original hinge loading · 24 cells/span","#ae6041","-"),
              "vacuum": ("Vacuum · same motor","#77717c",":")}
    for name,(label,color,style) in styles.items():
        if name not in runs:
            continue
        m,d=runs[name]
        t = d["t"]*1000; q=d["q"]; X=d["com"]; F,h,ram,B=derive(m,d)[1]
        line=dict(color=color,linestyle=style,linewidth=1.5)
        axes[0,0].plot(t,(X[:,2]-X[0,2])*1000,label=label,**line)
        axes[0,1].plot(t,np.rad2deg(q[:,2]-q[0,2]),**line)
        axes[1,0].plot(t,q[:,3]*1000,**line)
        axes[1,1].plot(t,F[:,1]/(m["mass_kg"]*9.80665),**line)
    axes[1,1].axhline(1,color="#484848",linestyle="--",linewidth=.8)
    for ax,title in zip(axes.flat,["Center-of-mass height change (mm)","Nose-up pitch change (degrees)",
                                    "Thoracic socket deflection (µm)","Vertical air force / weight"]):
        ax.set_title(title,loc="left",fontsize=11)
        ax.grid(alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    axes[0,0].legend(fontsize=8,frameon=False)
    for ax in axes[1]: ax.set_xlabel("Time after release (ms)")
    fig.savefig(dest,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("runs",nargs="+",help="label=run-directory")
    args=parser.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    runs={name:read_run(Path(location)) for name,location in (pair.split("=",1) for pair in args.runs)}
    check_matched_release(runs)
    report={}
    for name,(meta,data) in runs.items():
        report[name]=dict(model=meta,measurements=derive(meta,data)[0])
        np.savez_compressed(args.destination/(name+".npz"),**data,
                            metadata_json=np.array(json.dumps(meta)))
    (args.destination/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    charts(args.destination/"free-flight.png",runs)
