# On-device profiling: cost, thermal, energy

`video_eval/` answers *how accurate* a config is. This answers *what it costs* on real
silicon, and how to join the two into a plot that justifies the stride policy.

## The measurement model

Accuracy and energy cannot come from the same run. Accuracy needs identical, ground-truthed
input; energy needs an unplugged phone pointed at an uncontrolled scene. So they are two
axes joined on a config key:

| Axis | Source | Produces | Deterministic |
|---|---|---|---|
| Accuracy | `video_eval/eval_davis.py` on DAVIS | J&F, Lost | yes, ground truth |
| Cost | device sweep + Power Profiler | ms, mW, thermal, realized stride | no, but cost is near scene-independent |

Join on **realized encode Hz**, not nominal stride. `EncodeClock.realizedStride` already
reports it, and `StrideSpec`'s own comment says to group by Hz — an adaptive run averaging
2.7x has to land on the same axis as the fixed points it falls between.

The one coupling: **adaptive's realized stride is scene-dependent**. It is a measured output
on the device side and a required input on the DAVIS side. That is `EXPERIMENTS.md`'s open
item 3 — simulating adaptive stride in `eval_davis.py`, driven by the realized-stride
distribution measured here.

## A. Signposts (done)

`Signposts.swift`. Two categories:

- **`runs`** → `.pointsOfInterest`. One interval per recorded run, message `<run_id> <config_id>`,
  plus a `thermal` event on every thermal transition. This is the track Instruments lets you
  range-select, so a run becomes a selection and every power lane scopes to that config.
  Opened in `TelemetryLog.start`, closed on every path out of `TelemetryLog.stop`.
- **`frames`** → `os_signpost` instrument. `encode`, `decode`, `motion` intervals per frame.
  `encode` is emitted only when the encoder actually runs, so the **interval count is the
  encode count** and the stride is readable straight off the timeline.

No metadata on the `frames` category on purpose — building an interpolated message at frame
rate would cost more than the thing being measured.

## B. Power capture protocol

Power Profiler needs iOS 26+. Three things silently zero or corrupt the data:

1. **Charging reports system power as `0`.** Cable *or* MagSafe. Must be on battery.
2. **Xcode keeps the silicon awake while paired**, distorting idle power.
3. **Per-subsystem lanes are relative "power impact", not absolute energy**, and are not
   comparable across device models. Only the system lane converts to absolute: it reports
   fraction of total battery energy per hour, so `mW = fraction_per_hour x battery_Wh x 1000`.
   Keep **display brightness fixed** across all runs or display power swamps the signal.

### Preferred: untethered

Best for a full sweep — no charger, no pairing, up to 10 h in one trace.

1. Settings → Privacy & Security → Developer Mode, on.
2. Settings → Developer → Performance Trace → on; set mode to **Power Profiler**; enable the
   switch next to `iPhone-SAM-ViT`. (Without the per-app switch you get system power only,
   and no per-process CPU/GPU lanes.)
. Control Center → `+` → Add a Control → **Performance Trace**.
4. Unplug. Fix display brightness. Tap the control to start, run the whole sweep, tap to stop.
5. Settings → Developer → Performance Trace → Share the trace. AirDrop the `.aar` to the Mac,
   double-click to expand to `.atrc`, open in Instruments.

### Tethered: wireless only

For quick iteration. Xcode → Product → Profile → **Blank** template → Add Instrument →
**Power Profiler**, plus **os_signpost** and **Points of Interest**. Target the app process
specifically, not All Processes. Device must be paired **wirelessly** and unplugged.

### Scripted

No custom template needed: `Power Profiler` is a standard template and `--instrument` composes
extra instruments onto it. All of these names are exact (`xcrun xctrace list instruments`).

```sh
xcrun xctrace list devices          # phone must be connected/paired, not "Offline"

xcrun xctrace record \
    --device <udid> \
    --template 'Power Profiler' \
    --instrument 'os_signpost' \
    --instrument 'Points of Interest' \
    --instrument 'Core ML' \
    --instrument 'Neural Engine' \
    --instrument 'Thermal State' \
    --time-limit 12m \
    --output profiling/traces/sweep.trace \
    --attach 'iPhone-SAM-ViT'
```

`--attach` rather than `--launch`: the app has to be foregrounded with a prompt drawn before
a run means anything, so attach to it once it's already going. If you do use `--launch`, it
must come **last** — everything after `--` is parsed as the command.

Export: list the schemas present, then pull the two tables you need.

```sh
xcrun xctrace export --input profiling/traces/sweep.trace --toc   # lists available schemas
xcrun xctrace export --input profiling/traces/sweep.trace \
    --xpath '/trace-toc/run[@number="1"]/data/table[@schema="os-signpost"]' > signposts.xml
```

Schema names for the power tables vary by Instruments version — read them off the `--toc`
output rather than guessing. Cut the power series by the `run` signpost intervals from
`os-signpost` to get one mean-power number per `config_id`.

### Run protocol (this is what makes the numbers valid)

Thermal state is the dominant confound. Without this discipline, thermal drift aliases
directly onto stride and every conclusion is wrong.

- Fixed run length (suggest 120 s) and a fixed scene for all configs in a block.
- **Gate each run on `thermal == .nominal`.** `DeviceMonitor` already samples it; wait, don't
  just record it.
- Cooldown between runs until nominal returns (screen off, app backgrounded).
- **Counterbalance order.** At minimum run the matrix forward, then reversed, and compare the
  two replicates. If forward and reverse disagree, you measured thermal, not stride.
- Separately, one deliberate **10-minute sustained run per stride** with no cooldown. That is
  the thermal-timeline plot, and it is the strongest argument in the whole study.

## C. Deterministic frame source (plan)

The accuracy half. Today `FrameRow.iou` is SAM's *predicted* IoU (the decoder confidence
head — see `StridePolicy.swift`), not ground truth, and every camera run sees a different
scene. So device runs currently cannot produce an accuracy number at all.

### C1. Extract a `FrameSource` protocol

`CameraSource`'s surface is already the right shape: `start()`, `stop()`, `setFrameRate(_:)`,
`onFrame`, `onDrop`. Lift it to a protocol, conform `CameraSource` unchanged, add
`VideoFileSource`. `FrameWorker.attach(to:)` takes the protocol instead of the concrete type.
`RunModel` holds a `FrameSource`; `CameraPreview` only renders when it is a `CameraSource`.

### C2. `VideoFileSource`

Replays a bundled DAVIS sequence as if it were the camera.

- Frames come from the bundled **JPEGs**, not a re-encoded `.mov`. DAVIS is JPEG and
  `eval_davis.py` reads those exact files; transcoding to H.264 would introduce an accuracy
  delta that is a codec artifact, not a tracking result.
- Emit at `cameraHz` on a `DispatchSourceTimer`, so `EncodeClock`'s deadline logic sees the
  same timing it sees from the camera.
- **Must replicate backpressure.** `CameraSource` relies on `alwaysDiscardsLateVideoFrames`;
  file replay with no equivalent would record zero drops and make every stride look cheaper
  than it is. Keep a non-blocking `isBusy` flag: if the timer fires while the worker is still
  in `process`, increment `onDrop` and skip that frame.
- Emit 720x1280 BGRA to match the camera exactly, so preprocessing cost is unchanged.

### C3. Ground truth

- `GroundTruth`: frame index → DAVIS mask bitmap, plus the first-frame box to auto-prompt
  with (removes the hand-drawn box as a variable).
- Split `FrameRow.iou` into **`iou_pred`** (today's value, the signal the controller consumes)
  and **`iou_gt`** (mask vs DAVIS annotation). Both columns, always — their divergence is
  itself a finding, since the controller is steering on `iou_pred` and the policy is judged
  on `iou_gt`.
- Computing `iou_gt` at 720p on the frame queue costs real time. Either hop it off the
  critical path, or measure it and subtract — same discipline as `motionMS`.

### C4. Payoff beyond accuracy

`video_eval/README.md` warns that `Tracker` in `eval_davis.py` is a hand-maintained port of
`FrameWorker.swift` and silently stops describing the app if they drift. There is currently
no test for that. Running one DAVIS sequence through both should agree within ~1 J&F — the
first automated check that the port is honest.

### Scope limit

`.device` and `.fused` read the live gyro, which is meaningless during file replay. Either
restrict those sources to camera runs, or record one clip with a synchronised IMU trace and
replay both. Do not quietly let them run against a stationary phone.

## Generating each kind of data

| Data | How | Lands in |
|---|---|---|
| J&F vs fixed stride | `eval_davis.py --strides 1,2,4` | `video_eval/results/<tag>/summary.md` |
| J&F vs adaptive stride | adaptive controller ported into `eval_davis.py`, fed the realized-stride distribution from the device sweep | same |
| Latency p50/p90/p99 per stage | device sweep, Record on | `Documents/telemetry/runs.csv` |
| Realized vs target Hz | same run | `runs.csv`: `realized_hz`, `realized_stride` |
| Thermal drift, contention | 10-min sustained runs | `runs.csv`: `drift_pct`, `contention_ratio`, `thermal_*` |
| Mean power per config | Power Profiler trace cut by `run` signposts | `profiling/traces/*.trace` → CSV |
| Detector cost | sweep over `motion_source`, incl. `.none` control | `runs.csv`: `motion_ms`; `motion` signposts |
| Ground-truth IoU on device | C | `runs.csv`: `iou_gt` |
| Marginal mW per encode/s | regression on the joined table | analysis notebook |

The energy model is the piece that makes everything else cheap. Fit over the sweep:

```
P ≈ P_idle + a·encodeHz + b·decodeHz + c·motionCost
```

`a` is the marginal power cost of one encode per second. That single coefficient is what the
policy decision actually turns on, and it turns every remaining plot into a derivation rather
than another experiment.

## Plots

1. **Pareto frontier.** x = mW, y = J&F. Fixed strides form a curve; adaptive points should
   land above it. If they don't, the policy isn't justified — and that is worth knowing early.
2. **Marginal return.** ΔJ&F per ΔmW between adjacent strides. Locates the knee: where extra
   encodes stop paying for themselves.
3. **Thermal timeline.** Thermal state + encoder p50 + realized stride vs time, 10 min per
   config. The expected result is that stride 1's 58.9 J&F is *not sustainably achievable* —
   it throttles into a worse realized stride than adaptive would have chosen deliberately.
4. **Adaptive trace.** One scene: realized stride over time against the motion signal and
   `iou_pred`. Shows the controller spending encodes where the motion is.
5. **Detector cost/benefit.** Each motion source's own power and `motionMS` against the stride
   savings it unlocks, with `.none` as the control. Vision registration is the one at real
   risk of not paying for itself.

Plots 1 and 3 together are the actual argument: adaptive wins not by beating stride 1 on
accuracy, but because stride 1's accuracy is a number the phone cannot hold.
