# QUASAR's client stages on a Jetson AGX Orin, five scenes

This branch holds what is needed to repeat, for five scenes, the client-side measurement that was made on a Jetson
AGX Orin for Robot Lab on 2026-12-12: CPU decode of a server frame's quad streams (zstd), GPU rebuild of the layer
meshes, and the draw. It has no history and is not meant to be merged.

## Contents

| Path | What it is |
|---|---|
| `JETSON_PROMPT.md` | Instructions for the session that runs this on the Jetson |
| `run_jetson_five_scenes.sh` | `preflight`, `run`, `summary`; settings and limits in its header |
| `summarize_five_scenes.py` | Statistics and checks; standard library only |
| `fetch_data.sh` | Downloads and checks the inputs of the scenes named |
| `schedules/<scene>.csv` | Client frames 600-663: display pose and the pose of the server frame shown |
| `manifests/<scene>.sha256` | Checksums of the 1,619 input files of each scene |
| `src/bench/` | `decbench.cpp`, `hiddenbench.cpp`: the two decode benchmarks, as built on 2026-12-12 |
| `src/replay/` | The replay program's sources and its change against QUASAR commit 1bca4f65 |

Inputs are in five separate branches, `jetson_data_<scene>`, each with `<scene>/quasar_frames` (server frames
626-691 of QUASAR's default configuration at 1920x1080, as exported by its simulator: quad and depth-offset
streams of the five layers, colour atlas, camera) and `<scene>/sel` (299 payloads of the visible layer).
A data branch that does not exist has not been uploaded yet; `fetch_data.sh` then reports that the download
failed, and `SCENES="..."` limits a run to the scenes that are there.

## What is measured

| Stage | Program | Statistic |
|---|---|---|
| Decode, visible layer | `decbench <scene>/sel out.csv` | mean of `parallel_ms`, second of two passes |
| Decode, hidden and wide-FoV layers | `hiddenbench <scene>/quasar_frames out.csv` | mean of `quad_dec_parallel_ms`, second pass |
| Mesh rebuild | `jetson_replay --data <scene>/quasar_frames --schedule schedules/<scene>.csv --out <dir> --first 626 --last 691 --draw-reps 10 --image-frame 651` | mean of `mesh_gpu_ms` over the 66 server frames (GPU timestamps around the receiver's two mesh passes, each frame rebuilt once as in streaming) |
| Draw | same run | median of the 10 draws of a client frame, then the mean over the 64 client frames |

Streams are decoded on a 4-thread pool, as QUASAR's receiver does. The replay program is QUASAR's receiver and
its draw, unchanged, behind a headless EGL context; the only addition is a loader that rebuilds each frame once.

Reference values:

| | Decode visible | Decode hidden + wide | Rebuild | Draw | Triangles drawn |
|---|---|---|---|---|---|
| Jetson AGX Orin, MAXN, Robot Lab, 2026-12-12 | 7.55 | 11.72 | 133.9 | 3.96 | 434,366 |
| Desktop (RTX 4090), Robot Lab | 5.06 | 6.71 | 70.3 | 0.53 | 434,366 |
| Desktop, Sponza | 4.86 | 7.14 | 89.9 | 0.53 | 677,065 |
| Desktop, Sun Temple | 4.80 | 6.61 | 54.5 | 0.46 | 295,479 |
| Desktop, Viking Village | 4.78 | 7.26 | 104.7 | 0.56 | 862,277 |
| Desktop, San Miguel | 4.82 | 9.08 | 229.1 | 1.07 | 2,644,308 |

The number of triangles drawn does not depend on the machine, so it is used as a check that the same frames were
rebuilt and drawn from the same poses.

## Checks the script makes

- Inputs equal to the manifest, programs found, machine not in use by other work (1-minute load at most 1.5, GPU
  load at most 15%); otherwise nothing is run.
- Robot Lab first; if a stage differs by more than 15% from the 2026-12-12 values, the other scenes are not run.
- Per run: 66 server frames with 14 reference frames, remote pose difference at most 1e-4, drawn triangles within
  0.1% of the table above.
- Every step records its program checksum, command line, start and end time, exit code and the machine load.

## If a program is missing

- `decbench`, `hiddenbench`: rebuild from `src/bench` exactly as before, with zstd 1.5.6 and `BS_thread_pool.hpp`
  from QUASAR's `third_party`:
  `gcc -O3 -c zstd/lib/{common,compress,decompress}/*.c` then
  `g++ -O3 -std=c++17 -Iinc -Izstd/lib src/<name>.cpp obj/*.o -lpthread -o <name>`.
- `jetson_replay`: it needs the source tree of QUASAR commit 1bca4f65 that was left on the Jetson
  (`quasar_1bca4f65`). With the tree present:
  `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQUASAR_BUILD_UNIT_TESTS=OFF -DCMAKE_CXX_FLAGS="-I/usr/local/cuda/include"`
  and `cmake --build build --target jetson_replay -j10`. Without the tree it cannot be rebuilt from this branch;
  stop and report.

## Results

`results/summary.md` (the table), `results.csv`, `results_runs.csv`, `checks.csv`, `preflight.txt`,
`machine_state_before.txt`, `machine_state_after.txt`, and per scene the CSV files, logs and `command.txt` of
every step.
