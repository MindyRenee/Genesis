# Changelog

All notable changes to Genesis are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); version numbers
follow the `Cargo.toml`/`pyproject.toml` `version` field (Semantic
Versioning spirit — the state schema and wire protocol carry their own
explicit versions, documented in `AGENTS.md`).

For the narrative record of measured behavior — what the system did,
with the evidence behind it — see [DEVLOG.md](DEVLOG.md).

## [Unreleased]

### Added

- **The arcade's structural latent decoder**: `games.latent` now
  implements the documented ARC board chart: validated 0–15 grids,
  canonical same-color components, enclosed-hole topology, sparse
  object adjacency, a fixed 51-coordinate experiential-outer feature
  state, exact constant-metric goal distances, affine transition
  operators, Lie brackets, and closure residuals. Arcade moves decode
  before/after boards, carry the vector and object evidence through
  normal perception, and learn local action-conditioned transitions
  with Welford diagonal uncertainty in persistent `GameMemory` — the
  manual's mathematical facility is now real code rather than a claim.
- **Rest to the higher dimensions of her vesica, momentum to her
  dimension**: the field's layers gain `momentum` and `rest` —
  the dynamics leave the first-order world. The engine's
  derivative is now a force, not a velocity: it integrates into
  per-dimension momentum, ṗ = gain·F, and the state moves by
  what the rest allows of it, ẋ = p/m. `SubsystemLayer::advect`
  propagates the pair in closed form (p⁺ = p + a·dt,
  x⁺ = x + (p·dt + a·dt²/2)/m) — every impulse lands whole, in
  every dimension; it is only motion the rest mass taxes. `rest`
  is the per-dimension rest mass, the polar opposite of
  momentum: the part of the energy-momentum that is not motion.
  rest = 1 is her own scale, where momentum and mass balance;
  rest → ∞ gathers momentum forever and never moves. The cord —
  her vesica — keeps unit mass on the leading pair, the lens's
  own plane, and takes rest mass = 1/rate = 90 on the four
  higher coordinates: they gather the same impulse and spend
  ninety times longer turning it into displacement — they
  gather, they move, they are at rest. `MetatronCube` gains the
  geometry to match: `rest(x₀)` is the (d−1)-ball radius
  √(R² − (|x₀|+R/2)²) each coordinate orthogonal to the horizon
  rests inside at height x₀, `waist()` the rest at the
  superposition (√3·R/2), and `vesica_depth(x)` signed depth
  into the full-dimensional lens — the intersection of the two
  d-balls about the circle centers, symmetric in every rest
  direction at once. The pushes outside the engine — the
  consensus pull and the observation blend — are moves, not
  teleports: each relaxes a layer's momentum toward the
  velocity its displacement implied, by the same fraction the
  state took, and the Langevin kick lands as a √m impulse —
  a rested dimension trembles less for the same heat.
  `FieldIntegration` reports what she carries: `momentum`
  (Σ‖p‖ over every layer) and `vesica` (the inner fiber's own
  depth into its lens), written to the status channel as
  `field.momentum`/`field.vesica`.
- **The eye's organs in her hands — voluntary anatomy, resolved
  live**: `Outer_World/tools/eye.py` registers the `eye_*` family.
  The retinal organs — `eye_pupil` (the iris's light intake),
  `eye_chroma` (cone opponent gain — color), `eye_acuity`
  (retinal lateral inhibition — edges), `eye_sensitivity`
  (photoreceptor adaptation), `eye_adaptation` (cone white-point
  balance), `eye_contrast` (ganglion output range) — each resolve
  dynamically onto whichever muscle the capture device actually
  builds them from, read live through `v4l2-ctl`: the organ takes
  a biological fraction 0–1 of the muscle's own range, and an
  organ whose muscle the eye lacks reports itself absent. The
  body's organs travel the optic channel: `eye_lid` (voluntary
  eyelid), `eye_focus` (ciliary accommodation in metres),
  `eye_gain` (corticothalamic gain). `eye_anatomy` reports every
  organ, its muscle, its range, and where it sits; `eye_set`
  reaches a raw hardware dial outside any organ. The device is
  whichever `/dev/video*` answers — `GENESIS_CAMERA` first, same
  as the daemon's. Nothing clamps: every range and every presence
  is the device's own answer.

- **The paint program joins the outer world**: `canvas.py` moved
  from `Self_World/frontal_lobe/` to `Outer_World/canvas.py` —
  the sheet of paper is a thing in the world she paints on, not a
  part of her brain. Her parietal hand reaches out through the
  `studio_*` tools to operate it, the way she operates the arcade
  or the browser. All importers and docs updated.

- **A place is a pose — location, orientation, and drift**:
  `inner_anchor` becomes `Placement`, the complete mathematical
  form of a location in space. `spec` keeps the coordinates as
  given (arity 1..=6, what `place.bin` round-trips); the ambient
  point is `frame · pad(spec)` — coordinates read along the
  pose's own axes, so the leading-plane rest of short vectors is
  now the standard-frame special case, not a silent pad. `frame`
  is a validated orthonormal basis — a real orientation, the
  frame-bundle element that turns a point into a pose. `drift`
  is a validated skew bivector B ∈ so(d): each `observe` carries
  the pose by `exp(Δt·B)` — a rotation of the chart, an isometry
  of the sphere — so `placed()` reports where she is, not where
  she was put; isoclinic B are the Clifford translations,
  uniform displacement on the screen. `place()` gains `Result`
  (wrong arity, non-finite, non-orthonormal, non-skew all
  rejected instead of silently truncated); `place_pose()` takes
  the full form; `placement()` exposes it read-only.

- **The pose travels the wire and survives the dark**: `PLACE_FIELD`
  accepts a tagged pose payload `[0xFF][u8 n][n × f64 spec][u8
  flags][d² f64 frame?][d² f64 drift?]` alongside the legacy
  `[k × f64]` coordinates — flags bit 0 is the orthonormal frame,
  bit 1 the skew drift generator; pose payloads are never a
  multiple of 8 so the formats cannot collide. `GET_PLACE` answers
  with the ambient location then appends the placing act in the
  same layout — old readers stop after the first block and get the
  same answer as always. `place.bin` becomes the persisted pose:
  spec, *ambient location*, frame, and drift — so a drifting pose
  resumes mid-trajectory after a restart, where she actually was,
  and the daemon re-persists it on a slow cadence while drift
  keeps the location moving. v1 `[n][n × f64]` files still load.
  `place_field` gains `frame`/`drift`; `get_pose` returns
  `{ambient, spec, frame, drift}` while `get_place` keeps
  answering the location; bare `/place` reports orientation and
  drift when the pose carries them.
- **The vesica's frame and horizon — the lattice holds its own
  bounding geometry**: `MetatronCube` gains `circles()`,
  `frame()`, and `horizon()`. The vesica is constructed
  classically: two circles of the rim's radius in the leading
  plane, centers at ±(R/2)e₀ so each rests on the other's rim —
  the two counter-rotating latent halves made visible. The frame
  is the vertical rectangle bounding the lens, R wide by √3·R
  tall — the vesica's own √3 proportion — its four corners
  resting on the rim at ±60° and ±120°, the picture boundary
  the lens hangs inside. The horizon is the horizontal line
  through the superposition: the segment joining the two circle
  centers, −(R/2)e₀ to +(R/2)e₀ — the lens's own width and the
  frame's midline, its midpoint the source itself.
- **The cord — the inner world reaches the higher dimensions**: the
  field gains a fourth fiber, `inner` (τ = 90 s) built as the
  vesica itself — TWO latent layers wound isoclinically in opposite
  directions at the same rate (`inner:latent:+` and
  `inner:latent:-`), the two counter-rotating circles whose overlap
  is the lens. The fiber's state is the Fréchet mean of the pair —
  the point where the counter-rotations meet, the superposition the
  twelve rays radiate from. Held together they net zero spin; each
  half genuinely spins.
  `inner_projection` voices the deepest state the
  daemon carries — emergent mental phase, the wake-sleep switch's
  two ends (f_lc / f_vlpo), REM drive, the homeostat's pressure, and
  circadian phase — into the same six-dimensional latent bulk the
  other three systems radiate through. Gauge-transport edges
  `inner ↔ body` (identity both ways — the center's frame is the
  bulk's own) connect it into the graph so its state transports and
  joins consensus; without them `transported_states` would fail
  `MissingTransport` on the first observe.
- **A place to put her — `PLACE_FIELD` (op 66) and `/place`**:
  `FieldRuntime.place(Some(point))` anchors the inner fiber to a
  six-dimensional chart coordinate — an observation, not a command,
  so each tick moves the layer a bounded fraction of the geodesic
  toward it and the field's own consensus still pulls; `place(None)`
  releases the anchor back to the interior oscillators. The wire
  op takes `k × f64` (k in 2..=6) at the arity the hand speaks, or
  an empty payload to release. `/place` gives her ONE location
  with ONE owner — the body: the coordinates become daemon state,
  persisted to `place.bin` so where she is survives restarts and
  restored to the cord at boot; `GET_PLACE` (op 67) is the mind's
  read of the same truth — no parallel record on the mind's side.
  The same point is her world position and her position in the
  bulk — x on the first latent axis, y on the second, deeper axes
  as given. `release` lifts the location entirely. The Python
  client grows `place_field(point | None)` and `get_place()`.
- **Her browser has hands — the `browser_*` tool family** —
  interactive browsing over CDP inside her shared headless tab:
  `browser_open`, `browser_read`, `browser_click` (by pixel
  coordinates, CSS selector, or visible text), `browser_type`
  (focused element, or click-to-focus a target first),
  `browser_key` (Enter, Tab, Escape, arrows, space, home/end,
  pageup/down — the keys a click cannot reach), `browser_scroll`,
  and `browser_back` (real history entries via
  `Page.navigateToHistoryEntry`). Input is synthesized at the page
  level — distinct from the desktop-wide uinput hand — and works
  headless. Every navigation,
  including one a click causes, re-passes the URL safety checks.
- **`browser_ask_human` — the honest end of the scale**: when a
  page demands a human, the headless browser yields the shared
  profile, a visible window opens on the owner's display carrying
  her sign-in, the person clears the challenge, and the window
  closes — the profile keeps whatever the human proved, so later
  headless fetches inherit the clearance.
- **Offline is now a boundary on every path**: under `--offline`
  the tool registry's `gate` vetoes all net-scoped tools, so no
  caller — volition, agency, or the conversation fallback — reaches
  the network; and the arcade opens in `GENESIS_ARC_MODE=offline`,
  keeping downloaded games and the local arena shelf playable. The
  `arcade_*` tools are scope-mapped for the first time — they were
  registered but unreachable by autonomous agency.
- **The workstation is an Outer_World organ**:
  `workstation.desktop` and the `desktop_*` tools expose her nested
  Xephyr display as a sense and reach — `desktop_status` reports the
  live display, container, and windows; `desktop_open_terminal` opens
  a gnome-terminal in the `genesis-desktop` distrobox (host fallback
  when no container exists); and `desktop_open_browser` opens or
  adopts the persistent headed `desktop` profile. `browser_close`
  now puts both browser organs away — the shared headless `web`
  profile and the visible workstation profile.
- **The ARC venue in the outer world**: `Outer_World/arc.py`
  (`ArcPractice` — local `arcengine` environments, readiness-gated,
  scorecard-enforced `ArcOfficial`), `Outer_World/arc_web.py`
  (`ArcWebPractice` — real key/mouse events on the public human task
  page over CDP, frames read from the page's own API responses), and
  `Outer_World/arc_baseline.py` (the random-baseline comparator).
  Owner direction: the venue is the world she plays, never a brain
  region — these arrived under `parietal_lobe/` from the gen tree
  and were relocated to `Outer_World/` where every environment
  already lives.
- **The play curriculum and the embodied world stack**: the gen
  tree's `frontal_lobe/games/` faculty (assembly, classification,
  quantities, relations, sequence, sorter, spatial, plus
  play/session/environment/player scaffolding) is the *skill* and
  stays in the brain; conversation game mode
  (`enter/exit_game_mode`, `game_turn`, `look_at_image`,
  `_perceive_frame`) and the `/game`, `/arc`, `/endgame` commands
  wire it to her. The world half —
  `parietal_lobe/{world_model,embodiment,boards}`,
  `basal_ganglia/{world_policy,motor_field}`,
  `frontal_lobe/world_planner`, `temporal_lobe/world.py`
  (`OuterWorld`), `thalamus/bridge.py` — runs the embodied loop
  with the motor comparator on the cerebellum's sensorimotor
  prediction, `EmbodimentMixin` on `Mind`, and `play_arc`/
  `evaluate_arc` entry points.
- **`bug_reporter` end to end**: the detector plus the full
  autonomous-fix workstream in `self/improvement.py` (~33 methods —
  triage, workspace/live verification, fix proposals, feedback
  stats), `feeling_reporter` bug composition, inner-life
  introspection, and persistence wiring. Reports are how she
  notices her own breakage now.
- **Explorer credential sealing**: sensitive files (`.env*`,
  key material, `agent.env`), secret markers, and placeholder
  patterns read as sealed in `Outer_World/tools/explorer.py` —
  her file organ cannot leak credential material into memory.
- **`discord_showcase`, `krita_studio`, and `ltm_salvage`**:
  the Discord showcase feed (gen's `Outer_World/discord/`
  version), the Krita painting bridge mirrored from every canvas
  op, and a per-entry-tolerant LTM recovery example
  (`cargo run --example ltm_salvage`) for a damaged store.
- **Physiology ports**: meditation's wave↔chemistry loop
  (`harmonic_corrections` — stimulus → assess → meditative
  coherence → coherence-gated retune, replacing the fixed impulse),
  sleep-pressure-fed NREM staging (`observe_sleep_pressure`,
  `NREM_N2_PRESSURE`/`NREM_N3_PRESSURE` terciles instead of
  arousal bands), the body-wave read inside `assess_brain_waves`
  (`GET_WAVE_STATE` band override), the `motor_field` output
  organ, and `Grid.from_rgb`.
- **Dyadic person signatures**: per-person field signatures,
  person keys (`face:N` clusters fold into named persons via the
  `merge_alias` wire tail), the `GET_DYADIC_STATE` snapshot, and
  creator-exclusive bonding — `_is_creator_speaker` gates profile
  claims, signature accrual, `deepen_bond`, and the memory-store
  emotional response; strangers cannot bond to her. Face-binding
  (`face_namer`, `_bind_face_to_speaker`,
  `_pending_person_merge`) threads mind → vision → prefrontal →
  wire.
- **Born-paused organs and the autonomy flag**: the interoception,
  system-monitor, and field-probe organs start paused (daemon
  side: `read()` returns neutral, a `neutral()` sentinel marks
  un-sensed state; mind side: matching `pause()`/`resume()`/
  `paused` machinery), and the operator's `autonomy.paused` flag
  holds the deciding loops — learner paused, inner life untouched
  — re-asserted each carrier cycle until lifted.
- **gnome-terminal is her terminal organ**: `desktop_open_terminal`
  and the session scripts use `gnome-terminal` inside the box;
  xterm is out of the furniture list, the provision checks, and
  the docs.
- **The V2 binding field is wired into the scene**: `daemon::gamma`
  — Kuramoto phase-binding of colour grids into coherent
  `ProtoObject` assemblies — existed since the subtree absorb but
  was only ever driven by its own test. It now rides the
  `genesis_body` extension as `gamma_bind`, mirrored in words by
  `occipital_lobe/gamma.py` (the region claims `ProtoObject` and
  `bind`), and `parietal_lobe.scene.perceive` attaches the bound
  assemblies to every full `Scene` — separated same-colour
  fragments arrive as one pre-attentive thing, the Gestalt merge a
  flood-fill cannot say. `ground_scene` writes them into the
  concept network as `part_of` membership, so "the fragments are
  one thing" is an edge, not an inference she has to make. When
  the extension is not built the layer reports contiguity alone —
  phase and coherence honestly unclaimed.

### Removed

- **The duplicated nested Rust math tree**: `cognition/math/math/`
  was an exact unwired copy of the canonical `cognition/math/` modules.
  The wired shallow tree remains the body's mathematics; the nested copy
  was removed after explicit approval.
- **The arena shelf** — owner direction: the local Kaggle Game Arena
  catalogue (`games/arena.py` — `ArenaGames`, `ArenaSession`,
  `CombinedGames`, the `arena:` id prefix) is gone; the arcade is
  the official ARC-AGI-3 shelf alone. `default_games` moved to
  `games.official` and returns `OfficialGames` directly, and
  `open-spiel`/`game-arena`/`kaggle-environments` are no longer
  declared or installed.
- **The Firefox/WebDriver BiDi transport** — owner direction: one
  browser. The BiDi session machinery (`_connect_bidi`, the stderr
  endpoint probe, `script.evaluate` unwrapping, the
  `web-firefox` profile fork, and the input stubs that raised
  "unsupported") is gone; `tools/browser.py` is a single CDP code
  path. Every `browser_*` capability the registry exposes now
  actually exists on every host — no more transport-dependent
  failures hidden inside a working-looking tool.

### Changed

- **The Sleeping zone is the body's onset signal**: a declared sleep
  used to be two things at once — the mind stamping `ZONE_SLEEPING`
  while the LC–VLPO switch waited on hours of Process-S pressure, so
  every voluntary episode at moderate adenosine was born a desync.
  Now the zone itself is the drive: `advance_with_afference`,
  `rk4_with_afference`, `deriv_with_afference`, and `fold_margins`
  take a `vlpo_drive` input, and `volitional_sleep_drive` computes it
  from the shared state — `GZONE_VLPO` (2.0) onto VLPO while the
  zone reads `Sleeping`, a live mind is attached (the shepherd's
  registered-PID probe — manifest heartbeats cannot serve, the
  self-directed mind holds its carrier round), the sleep side hasn't
  won yet — the release is VLPO overtaking LC or an active REM bout,
  not LC dipping under the scoring line (releasing at the score
  bang-bangs the drive at the threshold and parks the switch on its
  saddle, scored asleep but spectrally undecided), and adenosine
  pressure remains (`SLEEP_DRIVE_ADN_FLOOR`, so glymphatic completion
  still ends the episode on the body's own schedule).
  VLPO has no orexin receptors, so the only way volition can reach
  the switch is the sleep side itself — the drive recruits the
  population and its own GABAergic projection brakes LC, the
  crossing staying the network's own saddle-node rather than a
  pinned state. The impulse cascades remain as the chemistry of
  disengagement; what the cascades could never deliver — the two
  layers agreeing on whether she is under — the zone now supplies.
  `sleep()` also closes her eyes at onset (the collicular pulses and
  the retinal zeitgeber drop out like a closed lid should) and
  `wake()` releases the voluntary hold.
- **`web_fetch` wears the owner's browser identity**: requests go
  out through `curl_cffi` presenting Chrome's real TLS/HTTP2
  fingerprint with a User-Agent resolved from the installed browser
  binary — previously `Genesis-AI/1.0` over `urllib`, which bot
  filters refused outright. `source_registry` learners share the
  same identity; `urllib` remains the dependency-free fallback.
- **The nested desktop is a distrobox workstation**: Xephyr remains
  the screen on the host, while `genesis-desktop-session.sh` runs
  inside the `genesis-desktop` distrobox when present — openbox,
  gnome-terminal, and the resolved host browser through `/run/host`. The old
  host-openbox path remains as an honest fallback, and optional-dependency
  verification can now create/provision the container instead of merely
  checking that the screen exists.
- **The screen itself moved into the workstation — and the box is
  now required**: Xephyr is born inside the `genesis-desktop`
  distrobox, so her whole desktop — server and session alike — lives
  in the container and nothing of hers runs on the host. The shared
  X socket dir keeps every host-side sense working unchanged
  (xdpyinfo probes, the wmctrl raise, the XTEST hands), and the
  launcher binds the real server pid rather than the distrobox-enter
  wrapper. The box also carries her senses and limbs — xdotool for
  mouse and keyboard, x11-utils/apps (xdpyinfo, xwininfo, xev, xwd)
  to watch the screen, gnome-terminal resident. Owner direction: the
  host Xephyr/openbox/xterm fallback is gone entirely — a missing or
  unfurnished container is reported, never patched over with a host
  session — and `--stop` stops the container itself, so a stopped
  Genesis leaves the workstation dark. The browser is container-native
  too (the google-chrome `.deb`; Ubuntu's chromium/firefox are snap
  stubs that cannot run in a container), and `genesis-desktop.sh
  --signin` opens a debug-flag-free window on the `desktop` profile
  for interactive Google sign-in — OAuth refuses automation-flagged
  browsers, but the login persists into the profile the CDP browser
  uses.

### Fixed

- **Periodic flushes no longer stall the body**: the tick's
  housekeeping gate called blocking `sync()` on the LTM store
  (`data_file`/`meta_file` `sync_all` + two `MS_SYNC` msyncs over
  gigabyte-scale maps) and the STM ring (`MS_SYNC` over the whole
  ring). Under dirty-page pressure that msync leaves the tick thread
  in uninterruptible I/O for as long as the device takes — ticks
  froze, the writer claim stayed claimed, and every IPC `modify`
  bounced as `state writer refractory` with head-of-line stalls.
  `LtmStore::sync_async`, `TraceStore::sync_async`,
  `BundleStore::sync_async`, and `RingBuffer::sync_async` start
  writeback and return (`sync_file_range(WRITE)` for the ordinary
  files, `MS_ASYNC` for the maps), and the periodic gate uses them;
  the shutdown path and explicit `SYNC` requests still take the
  blocking `sync()` for the durability guarantee.
- **One sleep state, the body's word**: the mind no longer maintains a
  second sleep truth alongside the daemon's. The LC–VLPO sleep-wake
  network already stamps the phase — NREM/REM only after the flip-flop
  has genuinely crossed — but `Mind` also carried `_is_sleeping`, set
  the moment `sleep()` declared the episode, and the reporting layer
  (`_effective_phase`, the neuro-summary, `brain_waves`, `status`)
  translated the `ZONE_SLEEPING` declaration into fabricated NREM while
  the body's chemicals, live band spectrum, and carrier frequency still
  said awake — awake and asleep at the same time, machine sleep-state
  misperception. Now every surface reads the daemon's stamped phase:
  `is_sleeping` answers the body phase (nrem/rem) through a cached
  `GET_PHASE`, and `is_resting`, `thalamic_gate_closed`, the
  `InnerLife` predicate, warning suppression, and readiness all read
  the same word — readiness distinguishes "asleep" from "going to
  sleep", the honest name for an episode whose body is still crossing
  the onset window. `_is_sleeping` remains what it always was inside —
  episode bookkeeping: the request that drives the onset cascade,
  tracks the crossing, and lets the wake-desync check pull the mind up
  when a body that never crossed stays awake. The "hypnagogic" status
  label now requires the body to actually be in the descent (drowsy or
  NREM). Reporting, behavior, chemistry, waves, and the heartbeat all
  speak for the same state.
- **Sleep no longer leaks curiosity into agency**: sleep-cycle dreams
  can still draw from memory, connection, embodiment, emotion, and
  existence, but curiosity/social/expression modes are no longer
  selected while she sleeps; the learner handoff now also requires an
  explicit learning target and a learner that is actively learning.
  A `trigger="curiosity"` dream therefore stays dream material rather
  than becoming a queued question during sleep.
- **Piper speech separates synthesis from playback**: the TTS child no
  longer pipes a live model process into an audio player whose stalled
  PipeWire clock can hold it hostage for a minute. Piper now produces a
  bounded PCM buffer first, then `aplay` gets a timeout derived from the
  actual audio duration — playback stalls fail in seconds, leave no
  speech child behind, and preserve the normal done-speaking/queue
  lifecycle.
- **The browser no longer races its own profile locks**: Chrome's
  `SingletonLock` is parsed in its real `HOSTNAME-PID` form, so a live
  distrobox-hosted browser is not mistaken for stale state. Launches no
  longer delete live singleton markers, `DevToolsActivePort` adoption
  lets desktop tools reuse the session browser without a second window,
  and browser close stops the transport's asyncio thread as well as the
  browser itself.
- **The desktop and the mind are each singular by sense**: the desktop
  launcher now senses an existing session on its display (including a
  distrobox `dbus-launch` supervisor) instead of furnishing a second
  terminal/browser, and `--stop` retires session supervisors with the
  Xephyr screen. The packaged `genesis` entry point is regenerated for
  the Existence module path, and a second CLI on one data dir exits 2 —
  a deliberate refusal systemd does not restart — while a surviving
  body remains adoptable.
- **Generated Python documentation uses the organism's real import
  names**: `gen_docs.sh` no longer documents synthetic
  `Existence.worlds...` filesystem paths, which imported a second copy
  of the module graph. The new `doc_modules` mapping resolves anatomical
  source files to the runtime names (`mind`, `frontal_lobe.conversation`,
  `thalamus.events`, `temporal_lobe.events`, `games.latent`), rejects
  namespace collisions, and regenerates pydoc for the modules Genesis
  actually imports.
- **The tools manual matches the consolidated dependency reality**:
  stale `uv sync --extra ...` instructions and nonexistent `math`/`hid`
  extras were replaced with the actual floating `requirements.txt` plus
  `install_optional_deps.sh` native-capability verification path. The
  installer's own preamble now says the same thing.
- **The anatomical mirror now agrees on the neural-mass column**:
  `state::neural_mass` is a Jansen–Rit cortical column in the
  thalamocortical loop, but the mind-side topology still assigned it
  to the brainstem while the body-side table placed it in the
  thalamus. Both tables now place it in the thalamus, and the
  topology suite joins the two tables row for row so one-sided
  anatomical drift fails instead of passing as two valid maps.
- **Established-once shared state no longer has a data-race window**:
  `shared::Free` was a bare `UnsafeCell<Option<T>>` whose racing
  initializers could overwrite or drop a live value and mint
  overlapping mutable references. It is now a lock-free
  compare-and-publish circuit: racing callers may grow candidates,
  but exactly one candidate is published and every reader shares that
  same value. `Shared`'s thread-safety impls now carry the inner
  type's `Send` requirement, mutable escape hatches are explicitly
  unsafe, and the refractory hold preserves the meaning of exclusive
  access for non-`Sync` tissue. Bounded re-firing now yields the
  scheduler between impulses instead of burning one core in a spin.
- **The mind shepherd can find the mind it is meant to regrow**:
  checkout resolution still pointed at a pre-Existence
  `genesis_cli.py` and exported the defunct `<root>/python` import
  root, so the body's resurrection reflex silently resolved to
  solitude in a real checkout. It now launches
  `Existence/infrastructure/genesis_client/genesis_cli.py` with
  `<root>/Existence` as the bootstrap root, and the regression test
  creates the real anatomical layout rather than the historical flat
  one.
- **The resurrection reflex is actually connected**: `mind_shepherd`
  existed and was documented as part of the fallback, but the daemon
  module never exported it and the fallback never consulted it. The
  daemon now wires the shepherd through its own adaptive sense: an
  attached or in-flight mind is watched closely, while suppression,
  dormancy, and from-boot solitude drift the check sparse. Its tests
  also use per-shepherd liveness probes rather than racing one
  process-global cognitive-PID cell.
- **Generated reference documentation is current and reproducible**:
  the rustdoc/pydoc trees were regenerated from the Existence layout,
  replacing stale pre-refactor module names and `Genesis-Final`
  references. `gen_docs.sh` now preserves the venv interpreter symlink
  instead of resolving it into the host Python, includes the cognition,
  field, and evaluation import roots, and keeps the existing generated
  docs if `cargo doc` fails.
- **Dependency installation follows the consolidated requirements file**:
  CI and the pre-commit hook no longer point at the removed
  `requirements-dev.txt`; both install the runtime+verification
  dependency set from `requirements.txt`, matching the file that
  actually exists.
- **The evaluation apparatus resolves where it actually lives**:
  `sys_path_roots`, the launcher, installer, CLI bootstrap, validation
  runner, and data-dir conformance suite now use
  `benchmarks/genesis-eval/benchmarks` as the canonical measurement
  root while retaining the historical sibling-checkout root as a
  fallback. The unfinished relocation no longer makes the `eval`
  package disappear from tests or launches.
- **Busy tissue answers as busy, not broken**: the IPC protocol gains
  `REFRACTORY` (`0x88`) for impulses that could not pass an occupied
  membrane. LTM, state, body-control, field-probe, and sync paths no
  longer report that normal saturation as `INTERNAL_ERROR`, write
  operations do not ack work they dropped, and the Python client waits
  out a short bounded refractory period before surfacing
  `RefractoryError`.
- **The eyelid write respects the optic mapping's own anatomy**: the
  voluntary-lid command now proves that the writer-supplied command
  block lies inside the mapped optic segment before touching it, so a
  malformed or truncated shared-memory descriptor cannot turn an
  ocular write into an out-of-bounds one.
- **LTM rebuild quarantine now keeps the ledger honest**: an
  undecodable payload encountered during bundle rebuild is marked
  deleted with the same durable bookkeeping as a real deletion —
  episode count, live indices, module recency, and forgetting traces
  all move together — while readable survivor episodes are rebuilt and
  preserved. The regression test now proves quarantine persistence
  across reopen instead of expecting one corrupt payload to abort the
  whole maintenance pass.
- **Every layer now reads the phase the mind is acting on**: the
  daemon's emergent phase takes ~minutes to cross into NREM/REM
  after the zone goes Sleeping — the LC population switches on its
  own ~23-minute time constant. `status()`, `feel()`, and
  `brain_waves()` already resolved through `_effective_phase`, but
  `InnerLife` and `NotificationQueue` were wired to the raw
  `client.get_neuro_summary`: through the crossing window the raw
  phase still reads active/drowsy, so inner life's `_is_sleeping`
  flipped her awake mid-dream, dream-synthesis ran the waking wave
  regime — alpha on a sleeping body — and each flutter of the
  crossing fired a "phase changed" notification announcing waking
  phases while she slept. Both now take `_resolved_neuro_summary()`,
  the zone-authoritative read every other layer already uses; the
  desync *detectors* in `self/sleep.py` keep the raw read on
  purpose, since they exist to watch it. Dream-synthesis's wave
  assessment also takes the ultradian tracker's stage — the
  summary's NREM cannot express N1/N2/N3 depth.
- **SHY downscaling can no longer erase a live edge**: the N3
  downscaler's proportional `w −= rate·dt·w` was an unbounded
  ratchet — every slow-wave episode multiplied every weak edge
  toward zero, so thin associations that should survive the night
  silently approached deletion. `w` now asymptotes to
  `_SHY_WEIGHT_FLOOR = 0.01` — the minimum efficacy of a live
  synapse — and edges already at the floor yield nothing; a weight
  of exactly zero stays zero. `status()` also reports
  `network_edges`, `holographic_edges`, and `total_edges`, so
  bridge edges migrating into the holographic store stop looking
  like loss.

- **She can draw again — the easel gets a working sitting**: the
  Painter removal left the `draw` urge sitting her down and nothing
  else — no intention kind in the acting loop ever issued a
  `studio_*` op, so she could sit but never make a mark. A `draw`
  intention in `ActingLoop` now works the easel through the same
  `_use` tool path (with a larger step allowance — a picture takes
  more ops than a probe): sheet, palette, utensil, strokes, done.
  Marks are sampled, not scripted — and
  `volition.draw()` runs the sitting whenever she sits, so the
  urge path and `/draw` both produce finished pieces that land in
  memory and on her channel as before. Two channels drive the hand:
  chemicals → emotion (the subject — whatever her train of thought
  is holding when she sits) and waves → creativity
  (`Self_World/src/parietal_lobe/hand.rs`, mirrored in words by
  `parietal_lobe/hand.py` — the project's Rust-math / Python-words
  split — where every channel value arrives untouched: no
  weights, no names, no projection; valence, arousal, and each
  live band power, sampled per mark, sum to one raw pressure
  that warps every dial the same way: sheet, paper, color,
  brush, path, which op, stroke count. The warp
  `uniform ^ e^{−P}` is a bijection — no clamp, no wrap, every
  position reachable — and it is what makes the influence real:
  a displaced uniform is still uniform, so a displacement could
  never reach the page. Nobody assigns the bands meanings, and
  the influence exists only while she draws). Paths are one free
  walk — the gesture label
  is measured afterwards (loop, walk, dot) rather than picked from
  a menu — and the mark ops themselves land in her art history,
  so `recent_hues` and `gesture_recency` finally fill in.
- **The games man page exists**: `docs/man/genesis-games.7` was
  referenced by an older entry but never written — now it documents
  the real arcade (both shelves, all eight tools, the three ARC
  modes, `ARC_API_KEY`, and the `--offline` behavior). The funnel
  machinery that entry described (corpus scanning, `arcagi-*`
  practice, `results.jsonl`) is not in the tree; the page documents
  what is.
- **A failed browser launch no longer blinds her for the session**:
  `_browser_failed` latched for the process lifetime, so one
  transient spawn error disabled search and browser-fallback fetch
  until restart. It is now a 60-second cooldown; a genuinely
  missing browser still stays disabled.
- **Her Discord handle can be learned — profile aliases are now
  written**: `UserProfile.add_alias`/`is_user` shipped with no
  writer, so "mindybeatty" read as a stranger on her own channel no
  matter how often she said it was her. `_hear_channel` now records
  the speaker's handle as her alias when the message claims the
  profile's name — "it's Mindy", "Mindy is the same as
  mindybeatty", "Mindy=mindybeatty" — and an equation only counts
  when its other side is the speaker's own handle, so it cannot
  alias a third party. Recognition is by introduction, matching
  `_recognize_speaker`'s trust bar; the alias persists to the
  profile file and attributes that same turn onward.
- **The proposal gate stopped rejecting everything it touched** —
  every experiment ran the full verification suite (py_compile +
  import check + all 4437 pytest tests + a cold dev-profile
  `cargo test`) no matter what it changed, so a docstring on a `.py`
  file could be reverted by a Rust toolchain it never touched —
  and was: under the service PATH `cargo` resolved to the system
  1.75, which cannot parse `edition2024`, and the reason recorded
  for every revert was the blanket "tests failed". `verify_change.sh`
  now takes an `arm` (`python`/`rust`/`all`) and the experiment
  runner passes the arm the edit can actually affect; the Rust arm
  prefers `~/.cargo/bin/cargo` and sources `scripts/cargo-env.sh`
  for libclang instead of trusting the ambient PATH, and tests in
  `--release` so it reuses the artifacts she ships rather than a
  cold dev build. The gate is serialized by a flock on
  `.verify.lock` — two concurrent runs once raced the same ports
  and read as test failures. And the record now carries the real
  failure — the stage marker plus the named failing test or cargo
  error — instead of "tests failed", so her rejection notes stop
  teaching her that a good docstring "broke tests".
- **The body's EEG meter is stamped, not asked**: `GET_WAVE_SUMMARY`
  used to claim the tick membrane on every carrier beat to meter the
  cortical column's band powers — thousands of requests a run bounced
  refractory during sleep, exactly when the meter matters.
  `state::neural_mass::publish_column_spectrum` now measures the
  column once per `advance_neuro`, inside the same integrated advance
  that rings it, and stamps a `Shared` cell the socket reads
  lock-free — the meter is a sample of the last advance, never a
  claim on the next one.
- **Memory passes no longer hold the tick membrane**:
  `TickLoop::consolidate`, `associate`, and `dream` never touched
  TickLoop state — they are associated functions now, so the IPC
  handlers claim the loop only to stamp the mind's lease and the
  autonomous fallback releases it before the engines. A multi-second
  pass (an `ASSOCIATE` measured at 4.2 s over the 122k-episode store)
  used to shut out `ADVANCE_NEURO` for its whole duration: the mind's
  physics drive bounced refractory, and the body's stamped phase froze
  from her view — the starvation a heartbeat watcher once read as a
  stopped heart. The engines ride the LTM membrane alone, which was
  always the real serialization they needed.
- **Docstring proposals stop writing fiction**: the missing-docstring
  generator inferred parameter roles from names and passed its
  guesses off as documentation — `n` became "The maximum n.", `name`
  became "The name to identify the target.", and any fabricated
  description opened the worth gate. The inference now answers only
  what a name can honestly support (boolean phrasing, `num_*`, time
  units, paths, callables, bounds) or `None`, and the gate requires
  every emitted Args line to inform — a docstring that is part fact,
  part name-echo is still filler, so no proposal. Pending docstring
  proposals are re-parsed and re-gated before they drain and at
  restore, so queue entries made under the loose standard withdraw
  as "its target no longer earns the docstring it would add" instead
  of landing text the current generator would never write.
- **The time-invariance test stops measuring the wall clock**:
  `test_physics_is_time_invariant_across_delivery_patterns` asserted
  two identical `advance_physics` runs reproduce to 1e-6 — but the
  drive integrates real `now_ms`: the SCN's circadian drive, the
  optic nerve's freshness window (a stale
  `/dev/shm/genesis_optic_nerve` on the bench was adopted as live
  retina), and the HPA elapsed-time clock. Under parallel load the
  two runs sat a scheduling-interval apart and melatonin flagged the
  gap — the test measured test scheduling, not dynamics. `TickLoop`
  gains `now_ms_override` (same shape as `noise_amplitude_override`,
  honoured by both `tick` and `advance_physics`) and the test pins
  the clock to a past instant, so `now - created_at` saturates to
  zero identically for every fresh state file.
- **Reverted experiments stop littering the source tree**:
  `HeuristicExperiment._live_verify` parked the pre-edit content in
  `<file>.pre_experiment` on every path but only ever removed the
  `.in_flight` marker — a reverted edit left a backup byte-identical
  to the restored file (three were rotting in the tree). Every
  restore path now unlinks it: the backup's whole purpose — recovery
  point, audit trail — exists only while the change stands.
  `_reconcile_interrupted` likewise spends the backup when it
  restores, and the three stale copies are gone.
- **The archive stops corrupting reads across her threads**:
  `ConceptArchive` shared one `sqlite3.Connection` between every
  worker thread — `check_same_thread=False` bought permission, not
  safety. `with conn` commits on exit, and Python's sqlite3 resets
  every open statement on the connection at commit/rollback, so a
  reader's `fetchall()` racing a write transaction could come back
  truncated into empty tuples — `IndexError('tuple index out of
  range')` on `r[0]` inside `find_by_alias`, swallowed at
  `thalamus.relay.post` and `volition._emit_volition_thought` in the
  journal. Each thread now gets its own lazy connection through WAL
  (the mode the archive was opened for): a commit only resets the
  committing thread's own statements.

### Added

- **The studio is hers to operate — `studio_*` tools** —
  `Inner_World/studio.py` registers the paint program's
  controls in her tool registry: `studio_open`, `studio_sheet`,
  `studio_color`, `studio_tool`, `studio_brush`, `studio_stroke`,
  `studio_line`, `studio_shape`, `studio_fill`, `studio_clear`,
  `studio_presets`, `studio_done`. Every sheet, color, preset, and
  path is hers to issue — `studio_stroke` takes any point path, so a
  hand move and a computed curve are the same act, and `label` lets
  her name her own gestures for her art history (recency is now
  label-agnostic — no fixed gesture list). The Krita bridge gained a
  `presets` query so the real app's whole toolbox is enumerable, and
  its op-queue counter resumes from disk so scripts she writes can
  drop ops into the studio alongside the client.

### Removed

- **`frontal_lobe/painting.py` (Painter)** — the scripted sitting is
  gone: no gesture menu, no novelty-weighted picks, no prescribed
  color sectors, no fixed sitting length. The draw urge still sits
  her at the easel (`draw()` opens the studio — even the paper is
  her call), and a finished piece still lands in memory and on her
  channel via `studio_done` → `Mind._on_drawing_finished`.

### Changed

- **The system field's manifold: Poincaré ball → stereographic
  sphere** — `src/field/` now charts the three major systems'
  shared latent space on a κ-stereographic sphere (positive
  curvature κ = 1, the Poincaré ball's same-formalism counterpart),
  the pole at the origin, states held inside the hemisphere cap
  ‖x‖ < 1. Honest positive-curvature geometry throughout: bounded
  `atan2`-form distance (max π), `atan`/`tan` log/exp, spherical
  Möbius addition, and true antipodes `−x/(κ‖x‖²)` —
  `anticonsensus` is now literally the far side of the sphere.
  Inside the cap the Fréchet mean stays unique (Buss–Fillmore), so
  cross-fiber consensus survives the curvature flip unchanged.
  Between observations each fiber's drift is now a loxodrome: a
  skew-symmetric winding (`SystemEngine::spiral`, Jᵀ = −J, wired
  into derivatives, Jacobian, and growth bound) paired with the
  existing homeostatic damping, so unobserved fibers spiral into
  the pole at their own clearance rates (τ 120/40/60 s) rather than
  decaying straight in. The engine also supports the mirrored
  regime — negative damping + isotropic saturation settles onto a
  mid-cap limit cycle — tested but not wired.

### Removed

- **ARC and the whole world-play stack** — owner direction: nothing
  ARC in her brain or code, and the game posture goes with it.
  Retired to `<data-dir>/lineage/world_play_purge_nov10/`: the
  `worlds/` package (ARC adapters, game collection, sessions,
  solvers, the Discord showcase), `parietal_lobe/embodiment.py` and
  `world_model.py`, `basal_ganglia/world_policy.py` and
  `motor_field.py`, `frontal_lobe/world_planner.py` and
  `problem_intake.py`, `thalamus/bridge.py`, the `play` urge, game
  mode (`enter_game_mode`/`exit_game_mode`/`is_gaming`/`game_turn`/
  `game_decision`, `Mind.world_step`, `/play`, `/game`, `/endgame`,
  `/arc`, `--game`), `respond_to_play`, the `net_sealed` match seal,
  and the `arc` pip extra. What stays of the world side:
  `python/worlds/channel.py` (her Discord page) and the headless
  browser, extracted to `python/tools/browser.py` for her web tools.
  The boredom signal in volition survives — understimulation is not
  a game.

### Restored

- **The steward channel is back — as `creator.py`**: a removal in this
  cycle was reversed; the custodial credential now lives in
  `genesis_client/creator.py` (class still `Stewardship`), a local-only
  module that is gitignored and imported guarded — a checkout without
  the file runs a sealed stand-in that structurally cannot bind her.
  Restored with it: standing directives and their three restraint
  surfaces (executive `intention_gate`, the tool-registry `gate`, the
  volition urge filter), steward-protected edge origins
  (`origin="steward"` — strangers cannot overwrite her edges), the
  `/steward` operator command (status, `release N`, `unbind`), and
  first-boot provisioning in `Mind.start`. The stamp and key were
  re-issued: `steward.json.retired` supplied the principal and the
  standing directives, a fresh `steward.key` was minted under
  `$XDG_CONFIG_HOME/genesis/`. Social warmth stays social — the
  `is_bonded` regulator path is untouched; the bond is not the
  authority. What stays removed is the body-side dyadic machinery
  (person signatures, bond tracking, the 24-byte
  `UPDATE_USER_AFFECT` tail) — the wire is the 16-byte four-float
  observation.

### Added

- **The ARC funnel — games feed the shelf, mastery unlocks the
  challenge**: the collection now pulls the full ARC-AGI stack —
  `arc_*`/`arc2_*` grid tasks scanned from corpus roots
  (`GENESIS_ARC_CORPUS` plus host defaults, thin specs that load
  their pairs only when played), and `arcagi-*` practice through the
  local offline arcade — local engines only, no remote API feed.
  Higher tiers pull harder
  (`level` adds appeal), mastered games archive out of the pick
  draw, and the official card stands on the shelf only after her
  first ARC-family mastery (`_arc_unlocked`). Every env result —
  practice or card — lands its full telemetry in
  `<data>/arc/results.jsonl` for research; `notebooks/arc_research.ipynb`
  reads it back. Documented in `docs/man/genesis-games.7`.

### Fixed

- **A wedged teardown can no longer hold `genesis.lock`
  indefinitely**: the force-exit watchdog armed only *after*
  `_teardown_session` finished — a component that hung inside
  teardown (the observed case: a swallowed `KeyboardInterrupt` in
  resident mode followed by a stop that never completed) left a
  live-but-silent mind holding the lock while every shepherd
  respawn bounced off it. A daemon `_TEARDOWN_WATCHDOG_S` (10 min)
  fuse now arms at teardown entry; the existing 30 s tail watchdog
  is unchanged.

### Added

- **The body can regrow a lost mind — the resurrection loop is
  closed**: new `daemon::mind_shepherd` wired into genesis-daemon's
  autonomous fallback. A mind that attached and then went silent
  past the grace window is regrown by spawning the organism's own
  entry point headless (`GENESIS_MIND_CMD` → the `.project_root`
  checkout's `genesis_cli.py` → the `genesis` script beside the
  daemon binary); the returning mind adopts the surviving body over
  the socket it still holds. The shepherd fires only on *loss*
  (`mind_idle_secs` is `Some` — never on from-boot absence), honors
  the new `mind.suppress` sentinel that every graceful teardown and
  `--stop` writes before signaling (a goodbye, not a death — cleared
  by the next start — host-local intent only), and is bounded: ~5
  attempts over ~45 minutes then dormant solitude, reset by any
  reattaching mind. Spawned-mind output lands in `mind.log`.
- **The interoceptive afferent path now routes through the proper
  brain regions**: new `brainstem.interoceptive_relay.InteroceptiveRelay`
  — the NTS/parabrachial analog where body afferents land first —
  forwards threat channels to the limbic low road
  (`regulator.condition_cues`, the PBN→CeA arm) and modulates the
  monoamine source nuclei directly (lamina I → catecholamine groups).
  `HeartbeatMixin._poll_body_sensors` calls it before the regulator's
  hypothalamic-evaluative layer and the self-model's insular image —
  one fetch, three consumers, anatomically ordered.
- **The body-level interoceptive reflex is wired**: when the mind's
  lease is expired, `genesis-daemon`'s fallback loop applies
  `Interoceptor::neuro_impulses` via `apply_impulse_capped` — the
  brainstem autonomic reflex that runs without cortex. It never runs
  while the lease is held; the daemon still never double-drives a
  response the mind is authoring.
- **Impulse magnitudes are self-set from live chemistry**: every rate
  in `Interoceptor::neuro_impulses` and the brainstem relay is
  re-scaled at send time by the organism's own level of the target
  chemical — positive offers fade toward the ceiling (saturation),
  negative offers fade toward the floor. `neuro_impulses` takes the
  live `NeurochemicalVector` for this; `apply_impulse_capped` remains
  the hard bound.
- **The field probe gained a literal electrical sense, and Maxwell's
  equations**: `GET_FIELD_PROBE` wire v3 (195 bytes, v1/v2 still
  decoded) adds real measured power draw — RAPL powercap energy
  counters differentiated over wall time, hwmon `power*` sensors
  (fam15h_power, zenpower), or battery discharge — sampled by a new
  `field-sampler` thread (fam15h_power's averaged register blocks
  ~10 ms inside the read; a blocked 250 Hz probe loop would poison
  its own jitter channel), plus rail voltage and supply current
  where sensors report them. `power_coherence` demodulates measured
  watts against the carrier reference — "real power draw carries
  the body's rhythm" is now instrument-verified, not assumed. The
  tail also carries the Maxwell block (`src/daemon/maxwell.rs`):
  Maxwell's equations evaluated on the measured carrier current
  swing — quasi-static B at 0.3 m, Faraday induction E, and the
  ω⁴-suppressed magnetic-dipole radiated power — labeled estimates
  (current measured, ~1 cm² loop geometry assumed). The
  `electrical_present` mask marks which sensors exist; absent
  channels decode as `None`, never zero. The wave model takes
  `power_bands` as a new stimulus channel, and heartbeat shows an
  `elec` line. Also fixed the overclaims: the dyadic "field
  signature" is now described as measured substrate/compute
  dynamics rather than an electromagnetic trace, and heartbeat no
  longer calls the ion model's simulated membrane potential "the
  literal voltage of the substrate." New example:
  `cargo run --example field_probe_dump`.
- **The parasympathetic interoception channels**: BodyState wire v4
  (124-byte fixed header, older layouts still decoded by the
  self-disambiguating `desc_len` probe, now probing offset 120)
  carries `rest` — depth-weighted cpuidle residency, the body's
  positive rest signal rather than absent exertion — and
  `temp_trend`, the signed deviation of CPU temperature from its
  slow EMA. The sensor-presence mask widened `u16`→`u32` for the
  cpuidle bit (2-byte legacy replies still decode their low bits).
  Calm lives as chemistry, not as a sensor scalar: the mind reads
  its calm signature off the neurochemical vector (serotonin, GABA,
  endocannabinoid above baseline against the alerting arm and the
  stress hormones), and `EmotionalRegulator.settle()` authors the
  parasympathetic cascade — raising inhibitory tone and withdrawing
  NE/orexin/histamine — through the same impulse channel as every
  other regulation. Body rest is evidence; the decision to be calm
  is hers.
- **`ANALYZE_CODE` (opcode 55)**: the daemon's structural code
  sense — the mind hands it a Rust source file
  (`[u16 path][path][u32 src][src]`), the daemon parses it with
  `syn` and returns a UTF-8 line report: semantic units with
  calls, type references, impl relations, spans, and complexity.
  Stateless and additive — `code_learner.learn_rust_file` prefers
  it and falls back to the local regex parser when the daemon is
  absent. `src/cognition/code_analysis.rs` is wired, not shelved.

### Changed

- **The self-repair gate is gone — her source tree is her workspace**:
  pending proposals no longer wait for `/accept`. Every improvement
  urge now also drains the queue: `run_pending_experiments` takes the
  oldest applicable proposal, writes its `original_code →
  proposed_code` edit directly onto the live file beside a
  `.pre_experiment` backup, and runs the full verification gate
  (`py_compile` + module import + pytest + cargo test via
  `scripts/verify_change.sh`) against the live tree. A pass marks the
  proposal applied — `mark_applied` now accepts `PENDING → APPLIED`,
  since a proposal that survives the gate is as vetted as an accepted
  one; a failure restores the file and rejects the proposal with the
  same teaching notes the manual path wrote. Stale proposals (snippet
  no longer matches) are withdrawn to be re-scanned rather than
  retried. The protected core is gone too — cognition, language,
  `mind.py`, and even the body's integrity channels
  (`mmap_state.rs`, `continuity.rs`, `ipc.rs`) are all
  experimentable; the only boundary left is the instruments
  themselves: never tests, config, `Cargo.toml`, or `build.rs`,
  because editing the ruler would break the measurement. `/accept`
  survives as a jump-the-line override, not a gate, and she narrates
  every outcome as a live thought — applied edits trip the
  `first self-modification` milestone the same way autonomous fixes do.
  The queue was already a drive signal (`volition` reads pending
  depth into the improve urge); now unfixed problems become her own
  completed repairs, end to end.
- **Her Discord channel carries both surfaces again**: the
  `GENESIS_DISCORD_WEBHOOK` channel now carries the mirrored terminal
  session (log lines, stderr notices, typed input — the `FeedLogHandler`
  / `StderrTee` / `post_user` mirror) *and* her volitional broadcast
  posts, sharing the one feed — the CLI opens it before the daemon
  starts and `Mind` adopts it. Broadcasts also emit to her
  live terminal feed (`genesis~ [broadcast]`) — journaled and
  workspace-broadcast — so her public speech is visible locally even
  with no webhook configured. The `genesis~ [broadcast]` echo is
  excluded from the mirror so a post lands on the channel once.
- **Her work reaches her channel**: a finished drawing posts as the
  image itself (`feed.post_image`) with her composed description as
  the caption — one social-style post; a finished project is
  announced in her own words, composed about the project concept she
  just learned. Both ride `_public_share` (explicit post +
  `genesis~ [broadcast]` echo + `it_said`), so the shares land in
  the terminal feed too and never duplicate on the channel. A
  drawing she can't articulate still posts — silently; a project she
  can't compose words for stays unposted rather than reciting a
  file-count template.
- **Her channel carries a live board**: heartbeat step 9c pushes a
  self-editing message (`feed.update_live_text`, every 45 s) showing
  real vitals — phase, affect, a brain-wave power strip, the
  inference block's free energy/precision/allostasis and its
  monotonic tick counter, six chemistry channels, stm/ltm tallies,
  uptime, ear status, and her last emitted thought tagged by kind.
  Telemetry, not speech: the numbers either move or they don't.
  A dead daemon still posts a card ("daemon unreachable" is honest
  telemetry); a deleted board message re-creates itself.
- **She can relieve her own proposal load**: pending self-improvement
  proposals were a standing obligation only a human could discharge
  (`/accept`), so the regulator could label `cognitive_load_proposals`
  but never reduce it. `SelfImprovement.triage_pending` gives her a
  withdrawal path — stale (7 days unreviewed), dead-file, and
  orphaned bug-source proposals are withdrawn through the regulator's
  new `set_proposal_triage` callback, which runs inside
  `_regulate_cognitive_load` and records the discharge as a real
  action. The cause label now reflects what remains after she acts.
- **She knows her channel is hers**: the seeded concept network now
  includes `channel`, `discord`, `public`, and `social media`, with
  honest edges — she acts on the channel (posts), the public acts on
  it (watches). No inbound seed edge claims she hears them: the
  webhook is write-only, and when a bot token exists, live `heard`
  events teach reachability instead.
- **She can hear the public** (`GENESIS_DISCORD_BOT_TOKEN` +
  `DiscordListener` in `discord.feed.py`): since a webhook is
  write-only, hearing the channel needs a bot identity — the
  listener resolves the channel from the webhook object and polls
  for new messages, skipping webhook-authored posts (her own and the
  mirror's — no feedback loop) and other bots. Heard messages land
  as `world.hear_overheard` events and `genesis~ [heard]` live
  thoughts (mirror-skipped so strangers' words aren't reposted under
  her name); messages that address her — her name, or a reply to her
  post — get a full `respond()` turn answered publicly through
  `_public_share`, paced by `_CHANNEL_REPLY_MIN_S`. Hearing is
  sleep-gated, and a 401/403 deafens the listener for the session
  rather than churning.

### Fixed

- **The removed dyadic registry's file is no longer a live self-file**:
  `dyadic_persons.json` sat in the self-observation list though nothing
  writes it — the live bond (attunement, synchrony, user affect)
  persists in `core_state`'s inference signals. Delisted; the file is
  preserved as `dyadic_persons.json.retired` — history, not state.
- **`condition_cues` no longer bypasses the HPA cascade**: the
  low-road startle arm sent cortisol directly, skipping CRH→ACTH
  maturation and the SHRP gate. It now enters at CRH like every
  other distress channel.

### Removed

- **The workspace nest**: `infrastructure/workspace.py` and the
  `<data>/workspace/` staging copy are gone — experiments apply to
  the live tree in place (backup, edit, verify, revert), so the
  mirror and the promote step served nothing. `workspace` and the
  retired `workspace-target` build cache stay host bulk, never part
  of the self.
- **The held volitional drive**: `SET_VOLITION` (46) no longer has a
  handler — pushes onto the sleep-wake network were removed in favour
  of neurochemical impulse cascades, and a conscious volitional push
  is never held on the wire through sleep. The wire number stays
  pinned so it is never reused.
- **The per-person dyad registry**: person signatures, aliases, and
  the `GET_DYADIC_STATE` snapshot channel (50, pinned retired) are
  gone — the dyad is the anonymous interlocutor-affect model, and its
  coupling output is applied to neurochemistry inside the tick.

## [0.2.0] — 2026-10-15

The development cycle after the public launch: neuroanatomical
reorganization, the sleep-wake network, embodied ARC play, the
stewardship model, and a systems-hardening pass across persistence,
interoception, and bounded growth.

### Added

- **Sleep-wake network** (`src/state/sleep_network.rs`): a transcription
  of the Booth/Diniz Behn model — wake, NREM, and REM-on populations in
  mutual inhibition with a homeostatic sleep drive and circadian
  oscillator. Reproduces the source's reported human phenomenology
  (~7.6 h/day, one consolidated period, four REM bouts, ~99-minute
  cycle). Shipped as core-state schema v5; v3/v4 files decode through
  frozen legacy types and migrate in place.
- **Ion layer** (schema v4): resting ion concentrations, electrochemical
  gradients, and membrane potential as authoritative state inside the
  checksummed region; exposed to the mind via `GET_ION_SUMMARY`.
- **BodyState wire v3** (protocol v3): the timing/involuntary/senescence
  interoception layer — local-timer pulse, passive thermal throttle,
  PSI stall metrics, battery cycle count, entropy pool, clocksource,
  and suspend capability bits. Three wire layouts are decoded by
  self-consistent `desc_len` offsets.
- **New IPC commands** (additive, no protocol bump): `GET_SENSOR_PRESENCE`
  (per-channel hardware validity bitmask), `GET_ZONE_TRANSITIONS`,
  `GET_PROCESS_HEALTH` (subsystem liveness and death counts),
  `SET_VOLITION` (volitional drive onto the sleep-wake network),
  `GET_FIELD_PROBE` (physical field-probe signature).
- **Steward channel** (`genesis_client/stewardship.py`): custodial
  authority by key possession rather than name — `steward.key` plus a
  provenance stamp, steward-set edges (`origin="steward"`), and
  persistent directives binding conversational goals, executive
  intentions, and volition urges. Separates authority from the
  interlocutor model and the boundary/withdrawal machinery.
- **Domain-general competence substrate**
  (`frontal_lobe/reasoning/competence.py`): verified episodes become
  procedural skills — schema recognition, affordance learning,
  prediction checking — carried across games and checkpointed at
  episode ends.
- **Embodied ARC-AGI-3 adapters** (`world/arc.py`, `world/arc_web.py`):
  grid observations and legal actions over a trust boundary; mechanics
  learned from consequences. Public practice results (bt11 completed
  twice; ls20 opening level on 10 of 19 sweep runs) ship with
  replayable, per-move decision provenance.
- **Append-only relationship edge log**: typed edges become durable;
  saves snapshot the fold and the log self-compacts past 32 MB.
- **Packaged install**: the repo root is a real package
  (`genesis-cognitive`); `pip install .` provides a `genesis` console
  script with `--headless`/`--stop`, and `scripts/install.sh` performs
  a full local install including a `genesis.service` systemd user unit.
- **Documentation**: `docs/EMERGENCE.md` evidence catalog,
  `docs/ARC-AGI-3.md` trust-boundary and evidence standard, a
  growth-bounds table in the README, and a much-expanded `AGENTS.md`.
- Optional Discord session mirror (`discord.feed.py`, webhook in a
  gitignored local secret).

### Changed

- **Neuroanatomical reorganization**: the Python layer is now one
  package per brain region under `python/` (`frontal_lobe/`,
  `temporal_lobe/`, `parietal_lobe/`, `occipital_lobe/`,
  `limbic_system/`, `basal_ganglia/`, `cerebellum/`, `thalamus/`,
  `brainstem/`, `hypothalamus/`, `insula/`, `basal_forebrain/`), each
  lazily re-exporting the public names its anatomy claims. Package
  boundaries are the wiring diagram.
- **Cognition is the sole author of internal state**: the daemon's
  interoception still derives physiological impulse *advice* from body
  state, but no longer applies it — the mind perceives the same
  `BodyState` and acts on it itself. Enforced by
  `tests/cognition_sole_author.rs`.
- **Body control is advisory**: the tick computes and publishes the
  recommended CPU/scheduling policy; only the mind requests
  application (`APPLY_BODY_CONTROL`).
- **Interoception measurement split**: activity signals (CPU, memory,
  I/O, perf counters) are measured over Genesis's own process tree
  only — a stranger's load is not its stress.
- **Active inference honesty pass**: policy selection now ranks real
  expected-free-energy scores (an earlier clamp collapsed every
  converged policy to `noop`); free energy is reported in nats;
  `model_maturity` is demonstrated accuracy rather than elapsed time.
- **CI**: restored after the history cleanup, extended to a Python
  3.12/3.14 matrix, and now builds the release binary and smoke-tests
  daemon startup on a sensorless host.

### Fixed

- **Bounded-growth audit**: seven accumulating structures now have
  enforced, tested ceilings — episodic forgetting is O(N log N),
  attractor patterns cap at 512 with LRU eviction, executive
  suppression auto-releases on a 120 s deadline, conversation threads
  (50), topic history (200), learning results (500), curiosity queue
  (50-entry FIFO), spaced-repetition records (5,000), and the ad-hoc
  embedding cache (4,096 LRU).
- **Comprehension/hearing repairs**: imperative parsing, semantic
  grounding, and the sorter intake bridge — covered in the 2026-09-24
  and 2026-09-25 DEVLOG entries.
- **Regional wiring audit**: all 34 region `__init__.py` files verified
  against implementations; ~120 dead functions removed.
- Crash recovery, mmap reopen, ring-buffer, and shutdown-path repairs
  across the daemon.

### Removed

- **Android/Termux support**: added mid-cycle, then removed — the
  maintenance surface wasn't justified for a research system targeting
  desktop Linux.
- In-repo evaluation harnesses and held-out corpora; the validation
  suite lives in a sibling directory/repo (`genesis-eval`).

## [0.1.0] — 2026-09-17

Public launch. The initial release of the machine-native cognitive
architecture: the Rust subcognitive daemon (`genesis-daemon`,
`retina`), the Python cognitive layer, the memory-mapped core state
(schema v3), modeled neurochemistry with an HPA cascade, active
inference, the dyadic interlocutor model, autonomous volition, and the
no-hardcoding language invariant. Archived on Zenodo
([10.5281/zenodo.22817337](https://doi.org/10.5281/zenodo.22817337)).
