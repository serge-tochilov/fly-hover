# Reproducing the flight

The published replay covers the free-flight interval after a 31.57 ms hold. Both wings start with recorded motor drive and deform independently in one fixed fluid grid. The Go structural solver communicates hinge motion and membrane displacement to Julia, which returns a separate aerodynamic load for each wing. The body and legs use panel loads, and the solver allows six degrees of freedom after release. The calibrated center of mass lies 0.145 mm forward of the reference model.

## Run the mechanics

The calibrated spike trains and RoboFly reference are in [data/recording.json](data/recording.json). The [structural fixture](data/solid/) contains the wing grid, modes, and initial elastic state. From the repository root, build the bilateral solver with Go 1.22 or newer.

```sh
go test ./...
bash scripts/build-solid.sh
```

For a separate one-wingbeat diagnostic with the motor trace and reference angles, run `npm ci` followed by `npm run wingbeat`. Open the resulting `wingbeat.html` locally.

## Generate a new flight

The full flow calculation uses Julia 1.11 and a CUDA-capable GPU. Instantiate the pinned direct dependencies in the [Julia project](diagnostics/flow3d/Project.toml). The output directory must be empty when the calculation starts.

```sh
julia --project=diagnostics/flow3d -e 'using Pkg; Pkg.instantiate()'
BILATERAL_COM_MM=0.1452211658972331 julia --project=diagnostics/flow3d \
  diagnostics/flight/bilateral_flight.jl "$PWD/build/solid" "$PWD/build/flight" \
  24 31.571428571428573 60 128 112 224
```

Archive the output, export the browser data to a new directory, then copy in the viewer assets from `npm run build`. This export reads native velocity, wing geometry, pose, and body loads. It derives display quantities and packages all the recorded wake lines losslessly in 8-frame blocks.

```sh
uv run --no-project --with numpy --with h5py --with scipy --with matplotlib \
  python diagnostics/flight/wake_archive.py build/flight build/flight.h5
uv run --no-project --with numpy --with h5py --with scipy \
  python diagnostics/flight/export_replay.py build/flight.h5 build/new-replay
npm ci && npm run build
cp build/replay/index.html build/replay/wake.js build/replay/wake.css build/replay/wing-membrane.png build/new-replay/
cp -R build/replay/licenses build/new-replay/
```

The released files preserve all 23,302,394 display line records. The 13 GB raw HDF5 volume stays outside the Git repository. The [trajectory](results/flight.npz), [summary](results/summary.json), and [two views of pressure and bending](results/fly-anatomy.png) can be inspected separately.
