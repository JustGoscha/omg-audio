# Open items

What is still open after the Oct 31 2026 session (engine v6.2, portals
on; see ENGINE_V6.md; measured in docs/runs/2026-10-31/; started from
the Oct 29 session's list, engine v5.5, ENGINE_V5_5.md). Each item says what
is wrong or missing, how it was measured, and what would fix it. Develop
against CLAUDE.md; measure before and after with impulses
(`demo/web/wasm/examples/assess.rs`, `probe.rs`), test on the live engine
(`demo/web/wasm/tests/town_system.rs`).

## Known issues (measured, not fixed)

### A still room's reverb steps ~1 dB when its kernel takes over (Dec 18)
Standing still in a room (`crates/omg-audio/tests/fx_geometry_change.rs`,
an 8 × 6 m brick room, claps every 0.5 s), the reverb measured 40–450 ms
after each clap steps ~1.3 dB down ~3 s in: the parametric late field
(the FDN) plays the traced response first, the convolution kernel built
from it later, and the two don't agree to the dB. The kernel itself is a
snapshot rebuilt only when the response moved more than ~0.6 dB
(`KERNEL_CHANGE`), so a settled room's level sits anywhere within ±1 dB
of the traced one, depending on when its snapshot was taken. The test
compares against the kernel-steady level for that reason. What would fix
it: the FDN's level calibrated against the kernel's synthesis (the same
band filters, the same onset), and a kernel that keeps following small
changes (rebuilt as they accumulate, crossfaded).

### In Godot, the first clap after a room switches is off (Dec 18)
A Godot host (8 × 6 × 3.5 m plaster room ↔ 4 × 4 × 2.6 m curtains and
carpet, swapped in one frame, a clap every 0.5 s, the reverb measured
40–450 ms after each clap; the ear's adaptation on or off alike): the
clap 0.25 s after a dead room turns live rings 2.2 dB over the live
room's level, in every run (5 of 5); the clap 0.25 s after a live room
turns dead rings 5–12 dB over the dead room's, varying run to run, as it
did before the geometry change became a world change. From the next clap
(0.75 s) both are within 0.5 dB. Headless (`fx_geometry_change`, the
threaded engine on the GPU) the same switch's first clap is within 1 dB:
something in the host — its quality governor, the mixer's budget, when
the dead room's first kernel is built — is not in the headless test yet.

### A one-second freeze while walls move on the GPU (Dec 18)
In a window (the presentation's `--perf` tour: walls rebuilt every frame
for ~4 s a scene), one frame of 1009–1014 ms in a run, during a
transition: 3 of 3 runs before cb37633, 1 of 3 after (its message says
the freeze was fixed by giving a GPU job its own mesh — it wasn't, or
not only), 0 of 2 with the walk on the CPU. The game's scripts take 3 ms
of that frame and physics none: the second goes to drawing it, i.e. the
frame waits on the GPU. Always ~1.01 s, never longer — a timeout's
length (macOS stops a command buffer that holds the GPU from the screen
for long?), not a walk's. No wgpu error is logged. Not caught yet.

### Godot smoke test: the club through its closed door varies (Dec 18)
`demo/godot/test.gd` step 4 (the club's music from inside, then outside
its closed inner door, 0.7 s after moving): outside is 0.002–0.03 of
full scale in most runs, but has a long tail — 0.076 in 1 of 6 runs on
the engine of Dec 17, 0.084 and 0.177 in 2 of 12 on Dec 18's (the 0.177
over the test's 0.7 × inside: a failed run). Inside is steady (0.22–0.36).
Not caught; possibly what "A loud room's field through its walls
converges slowly" describes. (The step-2 one-shot that was silent 3 runs
in 14 on Dec 18's first build is right 12 of 12 since the level's edge
set is made in a third of the time.)

### A whisper at the ear: no louder inside 30 cm (Nov 13)
The Godot hall has someone seated behind the back row, whispering (35 dB
at 1 m; `level.gd _whisperer`, `sounds.gd` "whisper") while the presenter
talks (65 dB at 1 m). Headless (`examples/whisper_near`: the web town's
hall, v6.6, the ears coming up to the mouth from 5 m, mid band): the
presenter's field is 59.7 dB SPL anywhere near her; the whisper's direct
sound follows 1/d to 45.5 dB at 0.3 m and stays there — a free field's
49.0 / 55.0 / 61.0 dB at 0.2 / 0.1 / 0.05 m — so it sits 13.8 dB under
the voice however close the ears come, where a real one comes level with
it at ~6 cm. `MIN_DIST` (0.3 m: "a source on a wall is not infinite")
holds every path's 1/d, the direct sound's too (`Tracer::prepare`,
`exact_taps`). And the ears are one point with far-field HRIRs: a source
10 cm from one ear is a head further from the other — neither that level
difference nor the head's shadow up close is there. `omg_dsp::near` plays
V's whisper at one ear past all of it (no room, after the ear stage): a
second model beside the simulation. What would fix it: the direct path's
1/d down to the head itself, each ear's own distance and the head's shadow
for a source inside ~1 m (a rigid sphere: Duda & Martens 1998), then V's
whisper an ordinary source and `near.rs` gone. The player's own sources
come up with it (the lips, 11 cm from the ears: +8.7 dB) — their levels
set again by ear. In the presenter's pauses the whisper is heard across
the hall (its field 32 dB SPL 5 m off: the room rings 4.8 s with its
curtains up, and the ear opens in the quiet) — a live empty room does
carry a whisper; not a fault of its own.

### What the tour still flags (Oct 31 morning)
The tour with portals on (`docs/runs/2026-10-31/portals-on/`): the club's
bursts are gone — nothing unexplained rises more than 23 dB (46.8 the
night before). What it still flags, by cause:
- **A car appearing out of nothing, 900 m out — solved (365a18c).** At
  the tour's road stop the bass stepped −52 → −32 dB as its car started
  900 m off (a 95 dB motor arrives ~30 dB SPL there). Cars now start where
  their motor is under the threshold of hearing (2.3–6.3 km) in both
  demos; the tour's set out at its start (`docs/runs/2026-10-31/
  cars-far/`: the stop −51 … −60 dB, the cars come in from 231 s).
- **The walk's own heavy tail, smaller** — a few +15…+21 dB moments of
  0.3–1 s in the field south of the town and on the bunker path. Replayed
  (`tour_replay PORTALS=1 PATHS=1`, seed 2, 122.65 s at (23.3, −14.0)):
  the club's bass −47 → −21 dB in one tick, the taps +30 dB — and the
  same with light tracing off: a ray of the ears' that reached one of the
  club's doors and took its record. Those are the paths light tracing
  doesn't take: a first touch that is a mirror (the paving), an edge bend
  or a wall passed through, then the long way to the door (bends weigh
  the bass up to 3× each). The cure would be a second way to those paths
  weighed against the walk's: the sources' bounces connected to the
  ears' mirror image in the ground, or through an edge to the ears.
  Path guiding tried (`Config::guide`, off by default): a third of the
  ears' rays drawn where the last ticks' energy came from (an equal-area
  grid of 128 directions), every ray weighed by its direction's odds under
  both draws — unbiased in the test room (`portals::guiding_leaves_the_
  walk_unbiased`: within 0.02 dB), and the replayed means rise toward
  what the unguided walk misses (the field south of the town −35 / −33 /
  −39 → −26 / −29 / −32 dB, the bunker path −35 / −35 / −41 → −30 / −29
  / −28) — but the jumps don't fall: on the bunker path the largest
  +24 / +20 / +20 → +37 / +28 / +34 dB, the guide catching a door's way
  after a find and losing it as the ears move — though the largest of
  those is the tour stepping out of the blockhouse, a real rise that
  stays. Counted as bursts (up 10 dB, back within 6 dB inside a second):
  the bunker path 1 (unguided, three seeds) → 8 (guided) → 5 (the guide
  smoothed: each tick by its directions' shares, half a cell's weight
  shared with its neighbours, half the guide spread evenly — kept); the
  field south 7 → 2 → 7. The smoothed guide's means agree across seeds
  (the bunker path −30.3 / −30.1 / −30.1 dB, unguided −35 / −35 / −41) —
  the estimate converging — but the bursts don't fall: still off.
  Standing (300 ticks, four seeds, `examples/portal_ab GUIDE=1`) it is
  what the far field needs — the club's bass in the field south of the
  town −19 … −40 dB unguided, −31 … −32 guided; on the road 15 → 6 dB
  apart — but walking, five stretches of the tour over five seeds, its
  bursts (up 10 dB, back inside a second) 15 → 41: the south field
  1 → 15, the bunker path 5 → 13, the road 8 → 8, the lane 0 → 2, the
  cathedral 1 → 3 (the means' spread 10.1 → 4.4, 4.8 → 3.5, 13.6 →
  1.8, 3.5 → 4.0, 0.8 → 5.0 dB). A guide learnt where the ears were
  points elsewhere as they move, and the uniform rays left weigh more.
  Guiding only while the ears stand (half a second still; walking, the
  unguided walk, the bursts 30 vs 31 over ten seeds and five stretches)
  was tried and reverted: standing in the cathedral the guide found a
  rare way into the club through its portal and the still spell's
  running mean held it — the club's bass −58 → −8 dB, then −10…−17 dB
  for eight seconds (one seed of ten). A guide finds the heavy rare paths
  sooner; while a running mean holds a sample for seconds, sooner is
  louder for longer. The guide wants the estimate it feeds to forget as
  fast as it learns — or the far field from the sources' side.
  The ground's mirror tried too: light tracing connecting each bounce to
  the ears' image under the level ground they stand on, the walk leaving
  it a first touch that mirrors off that ground and a diffuse touch next
  (consistent: the test rooms agree) — the same bursts at the same moments
  (the south field 7 over three seeds, the bunker path 2): the path at
  122.65 s bends round low edges right after the paving, not a diffuse
  touch. Reverted. What would take those: the bends' own second way —
  a source's bounce connected to the ears through an edge.
- **Portals through walls that let sound through read a little low:**
  over 20 seeds −0.073 ± 0.014 dB (bass and mid), −0.122 ± 0.014 (high)
  against the walk (`portals::portals_and_the_walk_agree_where_walls_
  let_sound_through`) — real (5 se), small (1.7 %, 2.8 % of the energy);
  without transmission none. Both sides price a wall alike (keep, draw,
  `World::through`); not found.
- **The portals' pool is one sample, frozen.** Far from the club its
  level is light tracing's: standing 600 ticks on the road, four seeds read
  −38, −40, −32, −50 dB (the walk alone −77, −47, −63, −71). Growing a
  full pool by a trickle (an eighth of a tick's rays a tick, to 256 ticks)
  did not move those numbers (−38, −42, −32, −50) — reverted; why not is
  open (the bounces that reach the road may be too rare in any pool).

### Tests that guard the legacy engine
About half the test files drive the legacy engine (WorldSim, AutoPaths,
the PT tracer — only `demo/app` uses it; TESTS.md lists which). They
stayed green while the live engine lost the bell's path over the
cathedral. Port each claim that matters to the live engine (town_system
did so for the bells, and for the shadow boundaries), then retire the
legacy engine and its tests (`omg-scene` world/sim/early/late/dome,
`omg-core` pt/pt_mesh/paths/tracer) — "consolidate duplicated code".
`world::tests::shadow_boundaries_are_continuous` failed on the legacy
engine; ported (`town_system::shadow_boundaries_are_continuous`), the
live engine failed it too — a 31 dB spike of a two-edge path at one
spot — and fixed (ENGINE_V6.md, "Edge paths that leaked"); the legacy
copy retired.
The legacy late tracer (`omg_core::tracer`) can't pass a layer that
reflects nothing: it steps a transmitted ray 2·WALL_EPS on and meets the
box again from inside, so every ray that touches the club's absorber
panels (Oct 31) died and `club_boom` read exactly 0 in the Old House. The
panels stay out of WorldSim's legacy late field (`world.rs`); the live
engine takes the ray out the far side (`World::through`, CPU and GPU).
Measured on the live engine with impulses (`assess still SRC=club
SPOT=inside MODE=v6.2`, portals on as the demos run it): the club's tail
1.65 / 1.47 / 0.79 s → 0.52 / 0.44 / 0.31 s (T20, low / mid / high), the
late energy −15 dB — Sabine's estimate for 97 m² of 10 cm wool on top of
the room's own absorption gives 0.47–0.65 s (v5, measured first by
mistake: 1.31 / 1.05 / 0.82 → 0.66 / 0.61 / 0.48 s). The crowd of 15 on
its dance floor: 0.51 / 0.42 / 0.30 s, the late −0.5…−1.5 dB.

### A door shut on v6.2: the next click 20 dB too loud
`town_system::a_door_shut_between_sounds_is_shut_for_the_next_one_v62`
(ignored): the club clicks, its inner door shuts, it clicks 50 ms later —
−18.7 dB against −39.0 once settled (the open door −2.5), the ears 1 m
before the door. v6 (no portals): −44.9 against −42.7. The club's field
past its door is mostly its portal's (records gathered at the opening,
light tracing): the walk's kept paths are priced by the leaf every tick,
what the portal brought isn't, and the restarted estimate is a few
ticks young. Price the portal's part by the leaf too (its records are
per opening).

### Door leaves restart only the sources they concern (Oct 31)
Any panel moving restarted every source's averages (and, globally
signed, every enclosed source's portal records): opening the Great
Hall's door, the cathedral's flute behind its shut portal rose +5…+16 dB
over its level, the dome's singer +6…+14, the living room's piano +9…+18
(3 seeds, the ears at the hall's door, `assess`-style headless). Now
(v6.2) a leaf moving restarts the sources at least `RESTART_SHARE` (10 %)
of whose estimate came through its opening, and a source's records answer
to the panels in its rays' reach only: the flute −0.2…+3.5 dB, the singer
+0.1…+5.3; the piano still +9…+18 — its sound does come through that
door (living room → corridor → hall → out), restarted rightly, its young
estimate's heavy tail as above.

### The GPU walk and portals (Oct 31) — done
The kernel walks the early family's part of portals as v3.rs does (the
paths on through an opening a record covers left to it, deposits where a
ray first crosses one, diffuse bounces connected to the openings, light
tracing's first-diffuse paths); its deposits come back past the bins and
the CPU lays them over the records with the late family's
(`gpu.rs::the_gpu_walk_takes_portals_as_the_cpu_does`: GPU against CPU
within 1 dB from three places; the old GPU path 2.9 dB short). Town,
portals on, walking the square: the tick 4.2 / 4.8 / 5.7 ms on the GPU
against 5.8 / 7.8 / 9.2 on the CPU (levels 0 / 3 / 6). Left: the web's
WebGPU driver (`gpu.js`) carries the deposits too but is untested in a
browser; the kernel still lacks v6.2's aperture tags, the wall split at a
sounding room and the clearance (its early family priced as v6.1's).

### GPU mode: what is still the CPU's (Oct 31, v6.5 → v6.6)
v6.5 walked the late rays on the GPU (8× the CPU's: 128 at level 0 instead
of 16; `gpu.rs::the_gpu_walks_the_late_rays_v65`: the room's late field and
RT60 the CPU's to 0.1 dB). In the game its walks held the GPU 37–74 ms at
once: the frames froze. Measured (M1 Max, the town, GPU timestamps): one
GPU thread waits on memory 0.15–0.5 ms a bounce (raycast ~0.09 ms, a shadow
ray's transmission ~0.17, the edge search ~0.3 for 60 m segments, each
alone in a small kernel); a late ray takes ~150 bounces in a row. 128 late
rays 24 ms, 8192 87 ms (latency-bound: width is nearly free, depth is not);
sliced across 16 dispatches still 10–20 ms each. The CPU's 10 cores walk
128 in 0.5 ms, 1024 in 2.8. A threadgroup-memory traversal stack was 25×
slower. So v6.6 walks the late rays on the CPU, 8× the ladder's
(`sim::LATE_FACTOR_V66`), in every mode; the GPU the early rays (wide and
shallow: 1024 or 4096 rays 5 ms, 65536 34 ms). Late rays on a GPU would
take a wavefront walk (Laine, Karras & Aila 2013: the shadow rays of every
bounce as one wide dispatch) and a wide BVH — not worth it while the CPU
has the cores. Still the CPU's on a landed walk, the rest of its spike: the
portal records' rays (`trace_source`, ~1 ms while they fill), the mirror
chains' finding and solving (1–3 ms), the fold (0.3–0.6 ms).

The early walk's passes (Nov 7): a bounce's connections to sources, each
a segment across the world through the BVH, one after another in the
ray's thread, were most of a pass (level 10's 2-segment passes 5–20 ms).
They are queued now and priced by a `connect` pass, one thread each
(`v3_walk.wgsl queue_conn`; Laine, Karras & Aila 2013, wavefront path
tracing) — the same sums to the bit
(`v3_parity.rs::v3_queued_connections_sum_as_priced_in_place`). The town
walk, queue off → on, same minute: longest dispatch level 5 12.6–13.3 →
10.4–10.6 ms, level 10 22.9–23.4 → 16.4–16.7; the GPU's time a walk 25.5
→ 17.5–19.9, 50–65 → 35–38 ms; level 0 (one connection a bounce) the
same. Next: the edge search — a third of a level-10 walk (37 → 25 ms
without diffraction, its longest dispatch 19 → 13): every escaping
segment steps 120 m through the hash grid in 2 m steps; an exact cell
walk (Amanatides & Woo 1987), on the CPU's side too (the probe pins the
two segment by segment). One segment a pass instead of two: passes 2–6
ms, but 30 % more GPU time a walk (a pass's fixed cost, the GPU clocking
down between paced passes) and walks landing less often.

### Exact paths stepping in motion (Oct 31, v6.4)
Done in v6.4 (`diffraction.rs::passing_a_corner_the_bend_is_there_at_once_v64`):
corners looked ahead (Schissler, Mückl & Calamia 2021 §5.2.2: the edge
nearest each source's straight line kept, 1 m ahead while it is clear),
and a thick end's two edges bent round as one corner (`twins`,
`price_thick`): past a 25 cm wall's end 36 → 4.4 dB a tick, its shadow
51 → 9.8 dB deep (a thin end's 9.7). Left:
- **Door leaves don't diffract.** A leaf is an object box, its free edge
  in no edge set: as it swings past the straight line the direct sound
  steps by the leaf's whole damping in a tick (the club's south door,
  capture 18-49-57: −99.5 ↔ −77.5 dB, the ears still). Make each leaf's
  free edge an edge that moves with it.
- **Two doorways in a row** (the vestibule) need a two-edge string; level
  0 searches none (`LADDER` edge2 = 0), the single bend's leg flips
  between the second doorway and its wall (capture 18-49-57 at (17.4,
  31): −88 → −28 → −74 dB within half a second).
- **The shadow boundary's own step**, 4–5 dB a tick at a corner: the bend
  at grazing is −6 dB, the direct on the lit side full. Normalize the
  bend to the direct at the boundary (Tsingos et al. 2001, as the 2021
  paper does).

### Auto quality held at the bottom by the mirror chains (Oct 31)
In Godot `auto` stays at 0–2/10 in the club and the cathedral, the frame
rate fine (the tick runs on its own thread). The governor climbs when
the next level's tick — the fixed part plus `LEVEL_STEP`× the rest —
stays under 60 % of its step over the 16 ms target (~14 ms); the exactly
solved mirror chains cost 4.3–6.5 ms a tick on every level (headless,
Oct 31: the square 10.7 ms of which chains 4.3 → 4/10; the club 15.2 /
6.5 → 2/10; the cathedral 14.3 / 5.3, portals 1.8 → 0/10). Cheaper chain
solves (fewer re-solved a tick, the solved ones reused while neither end
moves) or chains that scale with the level would let it climb.

### People shadow their voices' bass and mids too much
The narrator, the flautist and the singer are geometry (Oct 31: a body
to the shoulders and a head), their voices at their mouths. Measured on
v6.2, the voice 1.5 m away re in front: beside −1 / −2 / −3 dB (a talker:
0 / −2 / −5), behind −7 / −10.5 / −13 dB with the room (a talker: −1 /
−5 / −14). Edge diffraction prices a body's edges as a wall's (a
knife-edge, its paths round each side summed as energies); round an
object much smaller than the wavelength (46 cm at 125 Hz: 2.7 m) the
field barely shadows. The paths round a small object's sides arrive
nearly together at long wavelengths and add with their phases.

### The club's door swinging shut: clicks and a burst (v6.2)
`town_system::a_door_swinging_shut_takes_the_level_down_without_bursts_v6`
(ignored since Oct 31): the club plays a 500 Hz tone, the inner door
eases shut (openness × e^(−7 t)), the ears 1 m before it. It ran on plain
v6; on the demos' engine (v6.2, portals) it fails before and after the
club moved east into its 6 m entrance and got its panels — three seeds,
the swing's worst treble under the tone and how far the level climbed
back while the door closed:

| layout | worst clicks (dB) | median | climbed back (dB) |
|---|---|---|---|
| old (b427c4a) | −27.6 / −32.8 / −46.2 | −32.8 | 3.4 / 9.1 / 5.3 |
| new, no panels | −36.3 / −36.1 / −40.4 | −36.3 | 20.1 / 14.4 / 7.7 |
| new, panels | −38.7 / −36.5 / −27.6 | −36.5 | 9.4 / 47.4 / 5.3 |

(the test asks ≤ −38 each, ≤ −45 median, < 20 climbing.) Plain v6 in the
new layout: −37.9 / −46.7 / −41.2, the level 1.5–3 s on +5.1 dB over the
shut one (< 4 asked). The 47 dB climb is the door bursts' heavy tail
(the walk's rare paths into an opening, above). Fix it on v6.2 and
un-ignore the test there.

### v3 mode is slow and noisy — v6 answers both
Exponential averages (EMA 0.35 / 0.1): the club door took seconds to
land (+19…+37 dB 50 ms after the shut), identical clicks standing still
spread up to 10 dB sd from the square. v6 (ENGINE_V6.md, the demos'
default) restarts the averages at a world change and makes a still spell
one running mean: within ±4.5 dB 50 ms after the shut; the square's
club 3–4 dB sd. v3 stays as the comparison.

### A loud room's field through its walls converges slowly
(v6 standing still averages it as one running mean — 3–4 dB sd click to
click at rung 3 instead of 9–10 — but each tick's estimate is still
this heavy-tailed: the cure below is what makes it cheap and quick.)
The club heard from the square: its tail (past 0.25 s) lands within
±2 dB of a many-ray reference only after ~20 s standing still, single
ticks bring samples ~1000× the typical (the bass +10 dB, diluting over
15 s), and the late level of the same click differs by up to 8 dB
between seeds after 30 s (`docs/runs/2026-10-29/nee/`,
`examples/dense_track.rs`, `assess crowd`). A listener's ray reaches the
club's inside rarely: its one split goes to the first partition it meets
(usually another building), so it enters through the 2 % transmission
draw carrying 50× — into a room ~60 dB louder than outside. Raising the
draw's floor makes it worse (the reflected rays' 1/(1−p) compounds over
a late ray's ~100 partition bounces). Also near-source bounces (1/r² up
to `MIN_DIST`) are rare and strong. Fix: paths from the sources too —
a first bounce from each source stored on its room's surfaces and
connected through walls from the listener's vertices, weighted against
the walk's own paths by multiple importance sampling (bidirectional) —
or split at partitions by a learnt value of what lies beyond (path
guiding). Large. v6.2 splits at a door's leaf (once a ray): the club from
the square, its late part click to click 1.33 / 0.99 / 2.69 → 0.56 /
0.42 / 0.56 dB (`assess still`, three seeds), over 30 s the mid band's
range 2.4–3.6 → 1.3–1.5 dB, the first click within 1 dB of the last. A
room heard through its walls alone: v6.2 also walks on through a wall a
sounding source is enclosed behind, a quarter of the time — its seeds
within 0.9 dB (4.4 before), the one-second sd 1.3–1.9 → 0.3–0.7 dB. The
bidirectional estimate stays the cure for what remains (rooms reached
only over several walls).
Oct 31, a first step (`Config::portals`, off by default; `v3/portal.rs`):
an enclosed source's rays record what leaves each opening (an aperture:
a door's hole, a pane), by direction and delay; the listener's walk, at
its first crossing of an opening, takes what comes through from there
from the record — every path counted once (the record's: past the first
crossing, reflected and rough; the walk's: the rest). Unbiased where it
can be checked (`tests/portals.rs`: a room with an opening across it,
within 0.15 dB of the walk where the walk is exact) — and it shows the
walk reading mirror paths low by its sphere (k): in the town the club
through its doors reads 3–4 dB louder with portals, the walk's level
rising toward it as k shrinks (`examples/portal_ab K=`). Standing in the
field, the seeds' spread falls from 14–21 to 4.5–6 dB. But walking, the
bursts stay: a listener's ray still has to find the door from 27 m away
round a corner (an edge bend weighing the bass up to 3×), and when it
does it now brings the club's whole field at once (`examples/tour_replay
PORTALS=1`, the bunker path: −53 → −12 dB). Then (same night): the
walk's diffuse bounces connect to the openings (next-event to an
aperture picked by what it would bring, weighed against the walk's own
crossings by the balance heuristic), an opening is a source's portal only
where its rays cross it four times a tick or more (a record of a few
rare crossings — the club's at the blockhouse door — was a heavy tail of
its own), and the walk's deposits are gathered per opening and cell and
laid under the records once a tick. Raw per-tick estimates of the club
(`examples/portal_ab RAW=1`, rung 4): at the entrance (18, 31) the median
−14 → −7 dB, its mean −8.8 → −6.2, six-dB jumps 366 → 78 in 790 ticks; on
the bunker path (25.6, 3.9) the mean the same (−41.0 / −41.7) but the
median −78 → −60 — the tail shorter by half, not gone: a late ray that
finds the club's door from 26 m round the buildings (four mirror
bounces, three bends, a split through a wall) still brings its whole
field in one tick. Walking there (`tour_replay`) the bursts stay, from a
higher (truer) level. Bends sampled in the shares the path carries
(the bass's 3× compounding over bends: 12–14× on the bunker's stair) cut
those weights to 4–6× but weighed a band carried less up to 20×: the
door swing's treble clicked (−24 dB under its tone) — reverted. Still
off by default; what remains is guiding the walk toward openings past
edges and mirrors, or the field from the sources' side all the way to
the ears. Cost: 4 ms a tick for the club's four speakers (rays from
each, Russian roulette, on the walk's threads) and ~2 ms gathering.
Oct 31, late night. Two of the bunker path's worst bursts were not the
estimator's: their first bend was an "edge" lying on the ground — a
paving slab's border, a wall's foot — that `exposed` took for an outside
corner, the probes going down finding nothing under the level's
one-sided ground sheet (now: a probe in the earth is blocked; the Godot
level's edges on the ground 229 → 25, the town's 441 → 54). The tour
again (`docs/runs/2026-10-31/earth/`): the club's bursts in the
cathedral, the lane, on the bunker path and in the field gone; replayed,
the lane's 50 ms jumps of 6 dB+ halve and the typical tick sits 4–8 dB
nearer the mean. Left: one at 114.4 s, a young estimate as the walk sets
off. Portals got light tracing — the source's rays, past one of its
openings, connect their diffuse bounces straight to the ears (the walk
leaves paths whose first touch is diffuse to it) — and keep a still
source's bounces instead of tracing again once its records hold 32
ticks: 3.2 → 0.35 ms a tick. Standing 300 ticks (`examples/portal_ab`,
three seeds), the walk alone is unconverged far off — at (26, 7) the
club's bass −54 / −33 / −51 dB, rising toward the portals' −26 / −26 /
−29 as its sphere shrinks — portals agree across seeds. An opening is a
source's portal only once its records hold 8 ticks (a record started
over holds one tick's few rays: a heavy tail of its own) and never on
the tick the world changed under them. A door's swing over 31 seeds:
the treble's worst click −39.3 dB with portals, −39.6 with every opening
masked off (the same random stream), −41.4 without (another) — portals
add nothing there. On by default in both demos since (`Config::portals`
on v6.2; Godot `engine_portals`, the recorder's `--no-portals`). Left:
a moving listener's young estimate (the walk's part), and the portals'
first 32 ticks after a change trace afresh at full cost (records that
would start over are traced only once the source and the world stand a
tick: a door or a curtain moving no longer retraces every enclosed
source each tick for nothing). The pool's bounces are drawn by what each
carries, evenly along their running sum: a bounce whose ray came through
a wall by the draw (× 50) brought all of a tick's light-traced bass now
and then — in the canyon, 100 m from the club, the per-tick spread's
coefficient of variation 3.5 → 1.2, the largest tick 45 → 11× the mean.
And not as many as a tick's rays leave — a dozen a ray past an opening:
1.37 ms a tick in Godot's rooms, eleven enclosed sources, most of them
connections thrown away at an opening — but eight a traced ray: 0.46 ms,
the canyon's spread 0.80, its largest tick 9× the mean. After a change
every enclosed source starts over: in Godot eleven at once, each tracing
on a thread of its own, 4–8 ms a tick for half a second — the governor
shed to its lowest rungs for ten seconds. Now two sources a tick at
most (the least filled, then the nearest), their rays split over the
walk's threads, a tick's trace kept as the few hundred slots it touched
and the records as sums: ~2 ms a tick for a few seconds after a door or
a curtain, the walk keeping those sources' paths meanwhile. Left: in
Godot a source's 64 rays cost ~4 ms on a thread (40 segments a ray, the
game's threads competing) — refills are what portals cost now.
The same shows right after a door shuts: the field through the shut
door restarts as a young estimate. Across four seeds the click 50 ms to
0.8 s after the shut lands on average 2.3 dB (early part, per band) and
1.5 dB (tail) from settled, one band in five more than 3 dB off (from
−9 to +6 dB); the default seed's run reads 2–8 dB low for the first
0.2 s and +4 dB in the mids at 0.8 s (`assess door`; `SEED=n`).
One-pole bands and the stand-ins' coherent sum (+6 dB, fixed) had hidden
it. More rays right after the change did not move the average (six times
the late rays for eight ticks: 2.1 / 1.8 dB) — the heavy tail is the
estimator's, not the sample count's.

### Walking out of a room, its sound lingered (v6) — solved Oct 30
Back up from the bunker the radio played 10–15 dB over the street's
level for ten seconds (the GPU walk; the CPU walk 12 dB on arrival, 3
dB ten seconds on): a still spell's running mean began from the moving
average of the way here, and the GPU's late walks were taken for
estimates of here. Now a walk carries where it was launched, a fold
weighs the ticks it stands for, and a still spell counts the way here as
`STILL_PRIOR` estimates (ENGINE_V6.md, "Walking out of a room, its sound
goes"). Left: the trade itself — fewer and a young estimate of a field
reached through openings jumps from place to place, more and the way
lingers; the cure for both is that field without the heavy tail ("A
loud room's field through its walls", above).

### Moving sources on the GPU walk
The GPU walk connects to where a source emitted its direct sound; its
echoes reach that point too (exact only on the CPU, which solves each
connection's own emission time). Pass the track to the kernel.

### The mixer's tap budget drops paths with their energy
Over its budget a quiet source keeps its strongest paths only; the rest
go silent. Measured in the clicking town (`assess crowd`, `TAPS=96` on
the top rung): no level change for the club — the loss that was there
came from the convolution hand-over (fixed). Not yet measured for many
loud sources at once (rung 0: 48 paths for everything).

### A tap's band shape at a wall's whole span
Paths play their band gains through two second-order shelves at the
band edges: within 1.7 dB of each band centre for steps up to 20 dB
between neighbouring bands, but a wall's whole span (bass 28 dB over the
mids, treble 20 under) only within 2–4.3 dB — the shelves haven't
finished turning by the next centre, and no gains of two second-order
shelves fit all three (the solve diverges). The kernel's Linkwitz–Riley
split gets 1.2 dB at nine sections a sample. Steeper shelves would hit
the centres but step between them: against a curve through the three
centres, straight in dB over log frequency (between the bands a wall's
response is smooth — the mass law slopes), symmetric Butterworth shelves
of order 2 (as now) / 4 are off by rms 0.6 / 2.0 dB (max 1.3 / 4.4) for a
wall (0, −14, −34 dB) and 1.5 / 2.6 dB (max 4.4 / 5.3) for the whole
span — order 4 fits only the centres (0.2 dB). Kept: second order (Oct
29; the magnitudes computed in closed form). A fit for the extreme span
would move the corners too.

### Tick cost
Measured flying through the cathedral with all 19 town sources traced
(`tick_move`, M1 Max), per rung of the quality ladder (`sim::LADDER`),
the walk on one thread: 4.0 · 6.1 · 8.9 · 12.4 · 17.9 (low) · 24.8 ·
31.7 (medium) · 46.0 · 57.9 (high) · 92.3 · 130 (ultra) ms; on four
(`Config::walk_threads`, the default here): 2.0 · – · 3.8 · 5.8 · 7.5 ·
9.8 · 12.2 · 17.7 · 21.1 · – · 44.0 ms. Quality auto targets 16 ms a
tick (`LevelGovernor`). In the Godot demo (more detailed geometry: the
furnished cathedral's late rays walk ~100 segments each) it holds rung
4 flying into the cathedral, 10–16 ms a tick. A 2020 mid-range desktop
core is ~1.5× slower than an M1 Max's; wasm workers walk on one thread
(the web page's auto settles lower, or the walk goes to the GPU).

What a tick spends now, by part: the walk (early and late rays, half
of it next-event connections pricing their line to the source through
the BVH: `segment_hits` collects every crossing, sorted), then the edge
searches (rationed by importance), then chains. A cheaper transmission
query (front-to-back, stopping once nothing audible gets through) is
the next lever; the late family's rays could take Russian roulette past
what the reverb is fitted from, but measured no cheaper in either world
(Oct 29: the rays end at 3 s or escape before they fade 35 dB).

Oct 31: the tour of the Godot town (`tools/record_tour.sh`) ran on rungs
0–2 — 128–256 rays — at ~11 ms a tick, 6–7 ms of it the mirror chains,
which cost the same on every rung; the governor took the whole tick for
scaling and never climbed. It now prices the next rung as the fixed part
(`governor::fixed_ms`: direct paths, chains) plus 1.45× the rest, and
the chains cost about half (a moving source's track searched from the
last knot found; trains hashed without building them; the solves on the
walk's threads): Godot, the tour to the club and out, chains 6.4 → 3.7
ms, rungs 2–4. Most of what remains is churn: a moving listener re-tries
every chain rejected for want of a path (held only while both ends
stand), 500–1000 solves a tick of which a few hundred stay; and the
demo's feet and hands, walking with the ears, name a mirror off nearly
every face near them (`examples/tour_replay COST=1 BODY=1`: +1.5 ms).

### A car receding on the west road: bursts at ~120 m — solved Oct 29
Not the car, not the engine's paths: the ambience bed. The Godot demo
decodes its bed ~13 s after load — 8.7 s into the car scenario, every
run — and the tone runs mute it (−200 dB) before it arrives. The bed's
fader ticked only while a bed played: it still stood at 1 and glided
down from there, so the bed burst in at full level and faded over
~100 ms (above 3 kHz, both ears alike). The rain's fader the same. A
fader whose channel is silent now takes its value at once
(`fx_mixer::a_bed_muted_before_it_arrives_stays_muted`). The car's away
phase above 3 kHz: worst −28.0 → −46.2 dB, windows over −40 dB 8 → 0
(approach −39.3 → −49.9 dB). Headless `assess` loads no bed: why the
replay in the demo's own level never burst.

### A door shut: the young estimate sits low, then steps up (early taps: high where an eased door rests)
After the Godot demo's club door closes (`record.gd --scenario=door
--tone`), the tone sits ~20 dB under where it settles for ~0.5 s, then
steps up within 30 ms as a rare strong path through the door arrives —
the heavy tail of "a loud room's field through its walls" above, heard.
Looked into (Oct 29): among the loudest samples were leaks — bounces in
a corner (on the floor or a door's edge, a fraction of a millimetre
from the wall beside them) whose connection to a speaker started inside
the transmission query's blind margin and passed the wall unpriced:
fixed (`World::transmission_free`), but the level converges as slowly
without them. What remains is physical sampling: few rays get into the
club (the 2 % draw), and bounces 0.3–0.5 m under a speaker (on its
cabinet) bring 1/r². Splitting v6's rays at their first partition (as
v4 does) did not help: from the square the split mostly goes into some
other building, the club's late spread 5.1/4.2/3.5 → 6.7/6.1/7.3 dB.
Headless, `assess door` (instant shut, PACE=0): the click 50 ms after
the shut, its late treble against settled: +13.9 dB with the default
seed, −12.9 … +0.3 dB with seeds 1–4 — the same heavy tail (the treble
has the fewest paths through a heavy door), not a bug of its own.
v6.2 (the split at the door's leaf): the click 0.1 s after the shut,
early −5.3 dB and late −2.6 dB in the treble from settled (v6.1 +8.0 /
+11.4 dB, `assess door`); on the GPU walk (Godot's default) its early
rays pass a leaf half the time: +12.4 / +13.5 / +13.4 → −0.3 / −1.2 /
−0.2 dB, and the shut door no longer reads nearly open in the treble
(−16 → −45 dB under open).
Where an eased door comes to rest (Oct 30, `assess doorswing EAR=0`,
three seeds, the field's own energies per tick against the door shut
all along): from 0.25 s on the reverb is within ±1.8 dB, but the early
taps read high — v6.2 −0.8 … +4.7 dB, v6.1 −0.2 … +6.5 dB, in two
seeds still +3 … +4 dB 3 s on. Not the heavy tail's low reading: the
field plays the strongest 24 of ~2000 early bins, and the strongest
bins of a younger, noisier average carry more (a selection's bias). It
shrinks as the average ages; the whole early field played removes it —
the sum over all bins is unbiased at any age (v6.2 plays it since: "The
dense early field", below). (The tone through the shut door, 6 s on,
2–4 dB over the door shut all along in all three seeds: the tone's
level is its taps' phasor sum, and wanders by as much standing still;
the field's energies there agree within 0.2 dB in two seeds.)

### The car's closest pass: a one-sample step — solved Oct 29
The Godot car scenario showed a single-sample step as the car passed
4 m away (v3 and v6, −38 … −45 dB above 3 kHz). The car's places were
stamped with each 120 Hz send while its physics moved it at 60 Hz: its
track stood still a frame and jumped at twice the speed the next, and
at the closest pass the delay moves fastest. A place sent again now
keeps the time it was first sent there: the pass −53 / −54 dB.

### A closing door is heard where it is — v6.2, Oct 29
Reported while playing (Oct 29, night): with v6.1 a door shutting
muffles what comes through it later than with v6. Measured: not the
reverb's length — the averages trail a moving door (α 0.35 a tick: ~0.15
s), and v6.1's louder reverb made the trailing audible. v6.2
(ENGINE_V6.md, "v6.2") prices the averaged paths through a door with
its leaf where it is now, every tick and frame: against the door
standing at each openness, rms 5.85 → 4.08 dB (the town's club, three
seeds), 4.4 → 2.9 dB (an isolated doorway, four places); in Godot 22 dB
down 0.7 s after the shut command where v6.1 still held at −12 dB.
Left over: a door seen at a slant through a centimetre-wide gap (a
heavy tail: through a narrow gap a few paths carry all); the GPU walk
(Godot's default) records no door paths and doesn't split at leaves —
while a door moves the CPU walks the tick instead (on the GPU, against
the door standing: 12.0 → 3.6 dB rms), which costs a CPU tick (~23 ms
in the town) for that second; a standing door there is steady now (the
GPU's early rays pass a leaf half the time); the restart where a door
comes to rest (young estimate, below). Next: door events in the kernel
(a moving door priced without the CPU tick).

### The dense early field — played since Oct 30 (v6.2)
Inside 80 ms the field played the strongest 24 of ~1000–2500 early bins
and dropped the rest (v3's split, kept by v6): the taps carried 26 % of
the early energy inside the club, 38 % for a clap in the hall, 82–88 %
outdoors, and against v5 (the traced response convolved) the club's
first 80 ms played 6.4 / 4.7 / 4.1 dB under. Adding what was dropped to
the late network's level didn't place it early (it spread over the
decay: early +0.6 … +1.4 dB, late over by up to 4.8 dB). Now a short
network of its own plays it from the first arrival on, as late on
average as the trace says (ENGINE_V6.md, "The dense early field"):
inside the club −3.4 / −1.3 / −1.1 dB early, the whole response −2.6 /
−0.7 / −0.6 dB from v5; in motion as before. Left: its envelope is an
exponential from the first arrival — a field gathered late in the
window spills past 80 ms (inside the club the treble 1.3 dB over v5's
late part); a second network, or an envelope built from the bins' own
course, would follow its shape. Inside the club the low band still reads
3.4 dB under v5's (which a shoebox finds 1.3 dB over its image sources
early), and the network costs the mixer 7–18 %. Also seen:
a clap in the cathedral's late part 3.7 / 2.9 / 1.0 dB over v5's in the
first 3 s. A shoebox against its image sources (ENGINE_V6.md) finds v5
1.4 dB over in the early part and both v5 and v6.2 within 1 dB of each
other late: v5 isn't the yardstick; the cathedral itself is untested.

### Mirror paths near a surface read low (every engine) — an option now (`Config::clearance`)
Oct 31 morning: the branch's fix ported onto the CPU walk as
`Config::clearance` (off by default; Godot: Settings › engine modules ›
clearance, `OmgWorld.engine_clearance`, the recorder's `--clearance`;
the GPU walk still without). Against the image sources (`examples/
shoebox_ref`, test `a_corner_source_plays_its_image_sources_with_
clearance`): the shoebox's late part −1.8 / −1.1 / −0.9 → +0.5 / +0.2 /
−0.2 dB, a corner source's early −1.3 / −1.3 / −0.9 → +0.5 / +0.2 /
+0.2 and late −5.5 / −5.0 / −4.7 → +0.5 / +0.1 / −0.6. The cost, paired
over 31 seeds of a door's swing (portals on): the treble's worst window
1.8 dB higher (se 0.65; worse in 24 of 31), −39.1 → −37.2 dB on average.
To be judged by ear — switch it on in the demo and close a door.
Against a shoebox's image sources (`examples/shoebox_ref`, ENGINE_V6.md
"Against the image sources") the late part reads low, more the larger
the walls' mirror share (scattering 1: 0 dB; 0: −1.8 … −0.6 dB) and the
nearer the source's surfaces (α 0.1: −1.0 dB mid-room, −4.5 dB 0.5 m off
the floor); in time it grows with the path (`PROFILE=1`: −1.1 dB at
100–200 ms, −6.4 at 300 ms, −12 by 0.7 s). Found (Oct 30): a sphere hit
counts a ray whose closest approach lies on the disk through the source
across the ray, weighted as if it could lie anywhere on it; where the
disk reaches past a surface no ray's can. The source over a floor alone
reads exactly that (h/r 0.12 / 0.25 / 0.49: −2.1 / −1.4 / −0.7 dB).
Not the exact solver's claim on mirror chains (off: the same numbers).
A correction by the whole sphere's reachable share overshot in a room
(+0.7 … +2.3 dB); by each hit's own disk it holds: the branch
`sphere-clearance` (d97f849) divides each hit's weight by its disk's
free share (the clearance along ±x, ±y, ±z as a box; the sphere stops
growing where less than half is reachable, no weight more than
doubled), on the CPU and the GPU walk alike — the shoebox late +0.4 /
+0.5 dB, the corner source +0.4 / +0.2 / +0.1, the floor +0.3. Not on
main: in motion a door swinging shut jitters more (climbing back 17 /
28 / 34 dB against 14 / 19 / 20, a treble window over −40 dB in two
seeds of three). Six seeds, `assess doorswing EAR=0` (v6.2, the club
door): climbing back 18.1 dB on average on main, 22.3 with the branch
(23.7 uncapped); windows over −40 dB 4 / 6 / 11 in all. v6.1: 11.8 →
14.7 dB, windows 10 → 6. Not the tick's sampling noise: a higher
quality rung moves neither (main 18.1 / 17.8 dB at rungs 8 / 10, the
branch 22.3 / 25.2 / 19.2 at 8 / 9 / 10) — a few rare heavy events per
swing, the club's speakers reached through the doorway by rarer, heavier
hits. To judge by ear. Considered, not built: counting the straight
continuation of a segment that ends at a surface near the source (and
the backward one of a segment leaving it) as passes through the
sphere's cut-away part — samples at the ordinary weight instead of
rarer ones weighted up. It, and the branch's share, assume what lies
behind the surface is dead space; behind a thin wall it is the next
room, whose own rays already pass there (through the wall): both would
count it twice. Knowing which cut-away parts are solid is the missing
piece — or an estimator for mirror paths that needn't find the
source's sphere (bidirectional) takes the bias and the jitter at once.
Rebased on main after the edge gate (branch `clearance-rebase`, Oct 30
morning): the shoebox within 0.5 dB everywhere — late +0.5 / +0.4 / +0.2
(main −1.8 / −0.9 / −0.6), the corner source late +0.3 / +0.3 / 0.0
(main −4.4 / −3.4 / −3.1), early +0.2 … −0.1 on both. The door swing
the same trade as before: six seeds (`EAR=0`), climbing back 18.1 dB on
average on main, 22.1 on the branch (33.2 and 26.9 in two seeds),
windows over −40 dB 3 against 11. Still to judge by ear.

### A reflection whose last leg passes an edge was dropped — solved Oct 30
A wall's early echo on the square read ~1.8 dB under the image sources;
the sphere-clearance branch moved it 0.3 dB, so not that bias. A mirror
wall alone (`examples/wall_echo`) read 0 dB at k 0.02, −1.5 at 0.06 (the
default), −2.4 at 0.12 — and −0.1 at every k with diffraction off. Every
segment passing within `EDGE_REACH` of an edge bends at its closest
approach, and a sphere hit on a bent last leg was gated by what the
straight line from the last bounce to the source doesn't carry: zero
wherever the source is in view. Right for the direct sound and for a
chain the solver owns, whose straight wave is counted exactly elsewhere;
any other path's bent rays are all there is of it near an edge. Now a
ray keeps whether its chain was all mirrors, bends aside, and the gate
applies only where that chain is the solver's (CPU walk and GPU kernel).
`fx_simulation::a_walls_echo_passing_its_edge_keeps_its_energy`: the echo
with the bends −1.5 → +0.45 dB (without +0.06). The shoebox's first 80
ms −0.6 / −0.8 / −1.3 → +0.2 / +0.1 / −0.1 dB; a corner source −1.4 …
−1.8 → −0.4 … −0.6; the late part unchanged. Left: without ground the
echo now reads +1.3 dB at k 0.02 — a ray bends only where its closest
approach lies inside the segment, not at its launch from the wall, so
deflected rays flow into the directions that don't bend.

### The GPU walk fell silent through pillars — solved Oct 30
Flying through the cathedral on the GPU walk (Godot's default), the
Godot level's nave pillars on the line: each crossing dropped the
averages and the walk in flight, and with the GPU's walk 3–6 ticks late
on that level none landed until the listener stopped — the reverb gone
for 1.6 s, then back at once (a treble burst, −34 dB under the tone).
The CPU walks the ticks just after a crossing now (ENGINE_V6.md, "The
GPU walk through a crossing"). Left: those ticks cost a CPU walk (the
flight's tick max 29–33 ms on the Godot level); a crossing that leaves
the room the same (a pillar) still drops everything — a test of which
side a surface separates would keep the averages there.

### A facade's echo found by chance — first order solved Oct 29, third order and the twins Oct 30
A car passing the field (`assess cartone`) played the town's facade
echoes at some rungs and runs and not others. The reference
(`examples/echo_ref`: every triangle a mirror, the mirror point inside
it, both legs clear) says they are there: the west facade (x = 0)
mirrors the car for ~1.8 s, 10–13 dB under it, ~0.45 s late, and two
eastern faces (x = 14.5, 22) earlier, ~7 dB under. Unnamed, an echo is
not heard at all (the walk leaves the solver's paths to it). Three
causes: a chain rejected for want of a path was held out for 2 s however
the ends moved (named as the car came up, it was held through the
echo's life); the finders' rays come across a facade 100 m off rarely
(~0.1 % of their sphere); and a moving source's chain was solved from
where the source is now at every step of its light cone (the echo went
8 m before the facade's end). Now a rejection holds only while neither
end moves, first-order chains are named from the world's flat faces
every tick, and only the emission point is solved — the echo in 281 of
281 frames at every rung, at the image source's delay and level
(`fx_simulation::a_facades_echo_of_a_passing_car_plays_at_every_rung`;
before, 18 at rung 0). Each first-order chain's twins off the ground
are named with it (the ground first or last: the echo's own ground
reflection, as the direct sound has its): in the test the facade, then
the ground on the car's side, 0.03 ms later at the grass's mirror share
— 281 of 281 frames, 0 before. Second order between two large faces (a
street's facades, an inside corner) is named from pairs of faces now (Oct
30: ENGINE_V6.md, "Echoes between two faces"; an inside corner 100 m off
a passing car 226 of 226 frames, 0 before), with its ground twins (third
order: 226 of 226, 0 before). Third order (Oct 30): the finders name it
at once — the town's two late wall-only echoes over −30 dB against
`examples/echo_ref3` at 25 places, a street's flutter off a passing car
in every frame; no sweep of its own. Missing were the twins off the
ground: of every chain the finders name, and of every chain at all where
the ground is the level's own faces (both demos pass no ground plane).
Named now, off the face under the listener and the source; and v6's
exact frames play a merged tap whole (ENGINE_V6.md, "Third order, and
every chain's twin off the ground"). Open: a twin off sloped ground, or
off a floor under neither end (both on balconies over a street).

### Doppler in the hosts: one instant per frame — solved Oct 29
Measured in the browser (headless Chrome, `tools/web_doppler.mjs`) and
in Godot (`record.gd` carfar, walk) with a 500 Hz tone: a car passing
30 m off warbled 6.8 Hz rms in the web and 9.0 in Godot, the ears
walking at 6 m/s 4.8 and 0.7 — headless 0.26 and 0.03. Frames carried
the listener's stamp, not the instant their paths were traced at (in
Godot a still listener kept the stamp of its first send); the page
posted at 20 Hz stamped when posted; Godot sent the ears every 120 Hz
frame while they move on 60 Hz physics steps; and the mixer's update
windows tore at unequal steps. Now a frame is the world at the clock it
was traced at, the hosts stamp with when their state was current (the
page every rendered frame, Godot the last physics step) and each window
begins where the previous one ends: web 0.58 / 0.04 Hz, Godot 0.27 /
0.04 (`docs/runs/2026-10-29/doppler/`, `fx_doppler_host::doppler_stays_
steady_under_the_threaded_engines_timing`). In some Godot runs the car
beats with the west facade's echo (1.2–1.8 Hz): the chain finder found
it — the item above.

### Interpolation on moving paths
Paths read with a cubic (Hermite): a 10 kHz tone on a sliding delay
swings 0.96 dB at a walk, 0.47 dB at 30 m/s (was 2.2 dB with lines). A
windowed-sinc read would flatten it further at ~4× the cost.

### The club too quiet far away (5–13 dB in the bass)
Measured before this session against a building-acoustics estimate
(`cargo run --release -p omg-web --example club_levels`); the splits at
every partition change what reaches through walls — re-measure.

### v5 reuses only diffuse-first late paths
Only late rays whose first bounce scattered diffusely are reconnected
(~10 % on concrete, ~35 % on stone). Reconnect at the first diffuse
vertex behind a specular prefix, or reuse the early family.

### Chain order is capped at 24 reflections
`MAX_COHERENT_REFL = 24`: a 4 m flutter is exact for ~280 ms, then only
the scattered estimate carries it. Cost cap; lift with a cheaper solver.

## Not done yet (from the research, ranked)

1. **Shared late reverb (common slopes)** — the late field's decay rates
   are the space's, shared by all sources (MoD-ART; Götz et al. common-
   slope model): fit K decay modes per band jointly from all sources' late
   responses, render K shared reverberators, each source sending its
   amplitudes; per-source kernels keep only the early residual. Tail cost
   stops growing with source count; lifts the web's 8 convolved sources ×
   2.5 s cap; less tail noise. Large. A/B the modal approximation against
   full per-source kernels.
2. **GPU late rays** — the GPU walk is latency-bound (~0.7 ms per bounce
   per thread), so late rays (hundreds of bounces) run on the CPU. Remedies:
   wavefront NEE (shadow rays as their own dispatch), many more rays per
   dispatch, path reuse to make per-tick work shallow. The web's sim tick
   is ~32–40 ms of its 50 ms budget. Medium.
3. **Low-frequency wave solver** — below the Schroeder frequency
   (~150–250 Hz in rooms) geometric acoustics is wrong: room modes, bass
   diffraction, bass through doors. FDTD on the GPU (or 2D on the CPU,
   Planeverb) around the listener as the renderer below a crossover set by
   the grid. Large (v5 core).
4. **Outdoor propagation** — ground reflection with a complex impedance
   (Delany–Bazley/Miki: the 200–600 Hz ground dip, phase); refraction from
   wind/temperature gradients (curved rays: upwind shadow zones, night
   inversions carrying sound kilometres); turbulence fluctuations. A
   timeline ≥ 30 s for km-scale sounds. Medium–large.
5. **Per-band scattering** — `Material::scattering` is one scalar; real
   surfaces are nearly specular for bass, rough for treble (ISO 17497-1).
   Touches the walk (per-band weights on the diffuse/specular draw), the
   chain solver, GPU material/panel layouts (walk layout bump), Godot
   material parsing; needs sourced per-band values. Medium.
6. **Octave bands** — 3 bands → 8 (63 Hz–8 kHz, one f32x8): material data
   is published in octave bands; the high band (2.1–16 kHz) hides most of
   air absorption's and the HRTF's range. Medium–large refactor.
7. **Diffraction** — BTM/VDaT/BEDRF instead of the UTD-like knife edge at
   low frequencies; keep occlusion paths solved while the source is still
   visible (no gap at corners). Medium.
8. **Convolution cost** — partition-level kernel updates (only stages whose
   part changed); a shared inverse FFT across sources (needs one block
   clock for all convolvers); frequency-domain crossfades. Small–medium.
9. **Ear model** — the adaptation's time constants and its ½ share are
   literature ranges and a display choice; an ISO 532-3 loudness model
   would measure what arrives. Medium.
10. **HRTF** — interpolated minimum-phase + ITD for point paths (no
    nearest-neighbour switching), near-field correction below ~1 m
    (weapons, hands, whispers), Bilateral Ambisonics if the bus stays at
    order 2. Medium.

## Smaller items

- **A listener grazing a surface counts as passing through it.** Ears
  exactly at a lintel's height (the tour floated them at 2.0 m under
  2.0 m doorways) cross the wall's edge: `Tracer::crossed` drops every
  average, and the restart plays as a dip as deep as a fresh estimate's
  (the club's bass ~10 dB for half a second at its door). A person's ears
  never ride a lintel; the tour now walks at 1.6 m. A crossing could be
  counted only past a millimetre into the solid.
- **A source switched on starts its early field low.** Hands switched
  on at a clap read 7 dB under hands traced all along, ~1 s to settle
  (`examples/body_onset`): the running mean of a few heavy-tailed ticks
  (the same as a door's shut, above). A new sound's first reflections —
  a shot from a new place, a car spawned — are thin until the
  bidirectional estimate.

- **Body**: the full-sphere head-and-torso HRIRs (SADIE II KEMAR) already
  carry the torso's shadow; legs add a ~11° cone straight down. Only a
  crouching listener's knees remain (design in the session's notes:
  a box under the listener, knife-edge priced, only where the posture
  differs from the HRIR's).
- **Ear window floor**: the audible window sits under the adapted level
  or the 0.4 s masker; judged per band now, but masking itself spreads
  upward in frequency (a flute doesn't mask a club's bass) — not modelled.
- **Material values not yet sourced**: drywall, carpet, wood panel,
  metal, grass transmission; the church's stained glass is visual only
  (the walls are solid stone to the engine).
- **Club loop**: mids lifted ~10 dB, still ~24 dB under the bass (a dance
  mix sits ~15 dB under); a fuller source recording would do better than
  more EQ.
- **Web kernels**: capped at 2.5 s, 8 sources convolved (the rest play
  the parametric reverb); see the shared late reverb above.
