# Prompt for the session on the Jetson

Paste everything below the line into a new session on the Jetson AGX Orin.

---

You are on a Jetson AGX Orin. I need client-side timings of the QUASAR streaming baseline for a paper table, and I
need you to find the earlier work on this machine first, understand its state, and only then run anything.

## What this is about

A paper table gives QUASAR's time per server frame on the client, by stage, for three devices: CPU decode (zstd),
GPU mesh rebuild, and draw. The Jetson column was measured on this machine on 2026-12-12, but for one scene only
(Robot Lab: decode 19.3 ms, rebuild 134 ms, draw 4.0 ms). The desktop column is a mean of five scenes. I need the
same three numbers on this Jetson for the other four scenes (Sponza, Sun Temple, Viking Village, San Miguel), with
the same programs and the same method, so the Jetson column can also be a five-scene mean.

Nothing new has to be written or designed. The three programs exist and were built here on 2026-12-12; the run
script, the per-scene inputs and the checks are in a package you will download.

## Rules for this machine

- Other work of mine may be running here. Do not stop, restart or slow down any process you did not start. Look
  first (`ps`, `tegrastats` for a few seconds, `/proc/loadavg`) and tell me what you see before you run timings.
- Do not use `sudo`, do not change the power mode, fan, clocks or governors, do not reboot, do not install or
  upgrade packages. If one of these seems necessary, stop and ask me.
- Create one new folder for this work and write only inside it. Read anything you need elsewhere; change nothing
  elsewhere, including the folder of the 2026-12-12 study.
- Do not print whole logs or CSV files. Save long output to a file and show at most the 30 relevant lines.
- Timings are only valid on an otherwise idle machine. Run one thing at a time, and do not build or download while
  a timing run is going.

## Step 1: find the earlier work and see what state it is in (read only)

The 2026-12-12 study should be in `~/quasar_jetson_bench_20261212`. If it is not there, search the home directory
for `jetson_replay`, `decbench` and `hiddenbench` and tell me what you find. I expect:

- `decbench` and `hiddenbench`: two small CPU benchmarks (zstd 1.5.6, built with `-O3`), with `data/visible`,
  `data/hidden` and `out/` beside them.
- `quasar_1bca4f65/`: QUASAR's source at commit 1bca4f65 plus a small additive change, built with CMake; the
  program is `quasar_1bca4f65/build/apps/jetson_replay/jetson_replay` (its sha256 on that day began `da85f416`).
  It runs headless (EGL device, no display needed).
- `replay_data/quasar_frames` (Robot Lab, server frames 626-691) and possibly the same kind of export for Sponza
  and Sun Temple, and `runs/` with the earlier results.

Report to me, briefly: where the three programs are and their sha256; which scenes' exported frames are already on
this machine; the L4T release, the power mode (`nvpmodel -q`; it was MAXN on 2026-12-12) and whether anything else
is using the CPU or GPU; free disk space (the downloads need up to 1.7 GB, twice that while unpacking).

## Step 2: get the package

```
mkdir -p ~/quasar_jetson_five_scenes_20261227 && cd ~/quasar_jetson_five_scenes_20261227
git clone --depth 1 --single-branch --branch jetson_five_scenes https://github.com/seconrg/QUASAR.git package
cd package && cat README.md
```

The repository is public; no login is needed to clone. Read `README.md` and the header of
`run_jetson_five_scenes.sh` before going on. Record the commit of the package (`git rev-parse HEAD`).

## Step 3: get the inputs

Each scene needs `data/<scene>/quasar_frames` (66 exported server frames) and `data/<scene>/sel` (299 payloads of
the visible layer). `manifests/<scene>.sha256` lists every file.

- If a scene's files are already on this machine (Robot Lab should be: `replay_data/quasar_frames` and
  `data/visible` of the old study), link them instead of downloading:
  `mkdir -p data/robot_lab && ln -s <old>/replay_data/quasar_frames data/robot_lab/quasar_frames && ln -s <old>/data/visible data/robot_lab/sel`
  and run `./fetch_data.sh robot_lab`, which then only checks them. If the check fails, remove the links and let
  the script download that scene.
- Download the rest: `./fetch_data.sh sponza sun_temple viking_village san_miguel` (146 to 785 MB per scene).
- If a download fails because the branch `jetson_data_<scene>` does not exist, that scene's inputs have not been
  uploaded yet. Do not look for them elsewhere. Look on this machine for an older copy of that scene's exported
  frames (the 2026-12-12 study replayed Sponza and Sun Temple), link it as above and let the script check it; a
  scene whose `sel` payloads are missing cannot be run. Tell me which scenes are ready and which are not, and go
  on with the ready ones: `SCENES="robot_lab <ready scenes>" ./run_jetson_five_scenes.sh run`. Robot Lab stays
  first in the list. The other scenes can be added later with the same command; finished steps are skipped.

## Step 4: look before running

`./run_jetson_five_scenes.sh preflight` changes nothing. It must find the three programs, report `checksums ok`
for all five scenes, and show the machine state. Stop and tell me when:

- a program is missing (see "If a program is missing" in `README.md`; do not improvise a different build);
- the power mode is not MAXN (the earlier numbers were taken in MAXN; I will decide whether to change it);
- other work is using the machine (the script refuses to run then; do not override this without asking me).

## Step 5: run

```
./run_jetson_five_scenes.sh run 2>&1 | tee run_all.log | tail -40
```

It runs Robot Lab first (three runs), compares it with the 2026-12-12 values and stops there if a stage is more
than 15% off; in that case show me `results/gate_robot_lab.txt` and `results/machine_state_before.txt` and do not
set `SKIP_GATE`. Otherwise it continues with the other four scenes and writes `results/summary.md`. Expect about
half an hour in total. Finished steps are skipped when the script is started again, so an interrupted run can
simply be resumed.

San Miguel is the largest scene (2.6 million triangles). If its replay is killed or fails, do not retry in a
loop: keep the log, report the last 30 lines and the free memory, and finish the other scenes.

## Step 6: check and report

- `results/summary.md` must say that all runs pass the checks (66 server frames of which 14 are reference frames,
  remote pose difference at most 1e-4, drawn triangles equal to the desktop's replay of the same frames).
- Open `results/<scene>/replay_r1/client_frame_651.png` of each scene and confirm it shows that scene, not a
  black or broken image.
- Pack the small result files: `tar czf results_jetson_five_scenes.tar.gz --exclude='*.png' results` and tell me
  its path and size. Do not push anything to the repository unless I ask.

Then report, in under 250 words: where the old study was and what state the machine was in; the package commit
and the three program checksums; the content of `results/summary.md` verbatim (I will paste it into another
session that fills in the paper, so keep the table exactly as written); anything that failed or looked unusual,
with at most 30 lines of the relevant log.
