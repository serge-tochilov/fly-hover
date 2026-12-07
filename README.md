# Fly Hover

**[Open the interactive flight](https://serge-tochilov.github.io/fly-hover/)** · [Download the offline replay](https://github.com/serge-tochilov/fly-hover/releases/tag/v0.1.0)

A fruit fly beats two flexible wings in a shared volume of air. Recorded motor-neuron spikes drive the wing hinges. Once released, the body is free to translate and rotate under gravity and aerodynamic loads. The viewer lets you orbit the fly, see the wake develop through successive strokes, and compare a change in wing shape with the body’s response.

[![The same wake viewed from two angles, 16 ms after release](results/wake-two-views.png)](https://serge-tochilov.github.io/fly-hover/)

## Reading the flight

Drag to orbit, Ctrl-drag to pan, and scroll to zoom. Playback starts at 10 fps. Select 2 or 5 fps to follow a stroke more slowly, or pause and scrub to compare individual frames. Highlights travel with the local airflow. Green marks stronger vorticity, red marks aerodynamic pressure load, and blue marks wing bending. The release axes stay in the laboratory frame while the body axes move with the fly. The eight plots share the recording clock.

The recording spans **60 ms in 421 frames** at intervals of **0.143 ms**. Across 11 complete free wingbeats, mean upward aerodynamic force supported **98.7% of body weight**. The fly stayed upright, rose 0.10 mm, and drifted 0.99 mm to the right. The simulation also reveals a limitation of the geometry. Near stroke reversal the inner wing intersects the body or legs in 234 recorded poses. The replay preserves the original wing outline. [Flight measurements](results/summary.json) · [Wing clearance](results/wing-clearance.json)

## Run locally

The replay runs in a WebGL 2 browser. The 473 MiB release includes the built viewer and all display data. From a fresh checkout, download the recording, build the current viewer, and start a local static server. The simulation ran before recording, so replay works on a machine without CUDA.

```sh
git clone https://github.com/serge-tochilov/fly-hover.git
cd fly-hover
bash scripts/fetch-replay.sh
npm ci
npm run build
python3 -m http.server 8081 --bind 127.0.0.1 --directory build/replay
```

Open [localhost:8081](http://127.0.0.1:8081/). After editing the TypeScript viewer, run `npm run build` and refresh. The wake downloads in blocks of 8 frames as you play or seek. The [release checksum](data/replay.sha256) covers the full portable replay.

## How it works

| Component | Implementation |
| --- | --- |
| Wing mechanics | Go integrates a shared thoracic oscillator, separate wing hinges, and elastic wing deformation driven by recorded motor spikes. [Thorax](thorax.go) · [Bilateral structural solver](diagnostics/flow3d/bilateral_test.go.in) |
| Flight and air | Julia and CUDA couple both moving wings to one incompressible flow grid. The solver integrates body motion from wing and body loads. The recorded grid has 128 × 112 × 224 cells. [Coupled solver](diagnostics/flight/bilateral_flight.jl) · [Body mechanics](diagnostics/flight/bilateral_mechanics.jl) |
| Reconstruction | Python converts the simulated fields to fixed laboratory sampling sites, estimates curl, and maps pressure and deflection to the recorded surfaces. [Wake](diagnostics/flight/wake_lines.py) · [Vorticity](diagnostics/flight/wake_vorticity.py) · [Surface loads](diagnostics/flight/surface_fields.py) |
| Visualization | React, TypeScript, and Three.js synchronize the body, wings, airflow, and traces. [Viewer source](web/wake/) |

The repository includes the calibrated structural inputs, the compressed higher-rate trajectory, and the code for the coupled simulation. Instructions for running the mechanics and generating new fields are in [Reproducing the flight](SIMULATION.md). Anatomical meshes derive from FlyBody. Wing geometry and kinematic calibration use FlyRanch and RoboFly. Melis, Siwanowicz, and Dickinson released the kinematic data under CC0. [CaltechDATA record](https://doi.org/10.22002/aypcy-ck464) · [Sources and licenses](NOTICE.txt)

## To do

- [ ] Refine the segment shapes, joint positions, and in-flight posture of all 6 legs using anatomical references.
- [ ] Resolve wing–body overlap at stroke reversal while preserving the wing outline. Verify clearance between each wing and the thorax, abdomen, and legs throughout the wingbeat. [Current clearance measurements](results/wing-clearance.json)
- [ ] Add right-side lighting to the flight viewer.
