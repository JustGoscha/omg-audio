//! The level's geometry changed while it plays (`Simulation::set_geometry`
//! during play: walls moved, a room rebuilt) is heard as the world it now
//! is — at once, as a door's change is — and walls moving on over seconds
//! keep their room's sound all the way.
//!
//! A source claps every 0.5 s, 3 m from the listener; each clap's reverb
//! is measured against its own direct sound (energy 40–450 ms after it
//! over the direct's, dB), the way a host plays it: every tick applied to
//! one mixer, 50 ms of output rendered per tick.
//!
//! - a live room (8 x 6 x 3.5 m, brick, wood floor) replaced by a dead one
//!   (4 x 4 x 2.6 m, curtains, carpet, acoustic tiles) and back: the first
//!   clap after each switch (5 ticks later) rings as the new room does
//!   when settled;
//! - the walls moving every tick for 3 s (the room shrinking from 8 to
//!   5 m, rebuilt each tick as a host animating them does): each clap on
//!   the way rings as a still room of that size, not dry.
//!
//! Then the same through the threaded engine as a game runs it, in real
//! time (the sim thread ticking on its own, the reverb's kernels built on
//! worker threads, 10 ms audio callbacks), on the CPU and (feature `gpu`)
//! the GPU walk: a switch, and walls rebuilt every 33 ms (a game's every
//! second frame) for 2 s.

use omg_audio::threaded::{Engine, EngineConfig};
use omg_audio::{clip, Compute, Config, Geometry, Hrir, Material, Mixer, Play, Simulation, SourceDesc};
use std::time::{Duration, Instant};

const SR: f32 = 48_000.0;
const TICK_S: f32 = 0.05;
const LIS: [f32; 3] = [0.0, 1.5, 1.6];
const SRC: [f32; 3] = [0.0, -1.5, 1.6];

struct Room {
    w: f32,
    d: f32,
    h: f32,
    wall: Material,
    floor: Material,
    roof: Material,
}

fn live(w: f32) -> Room {
    Room { w, d: 6.0, h: 3.5, wall: Material::BRICK, floor: Material::WOOD, roof: Material::BRICK }
}

fn dead() -> Room {
    Room { w: 4.0, d: 4.0, h: 2.6, wall: Material::CURTAIN, floor: Material::CARPET, roof: Material::ACOUSTIC_TILE }
}

/// The room as a host passes it: six boxes (z up) on open ground.
fn geometry(r: &Room) -> Geometry {
    let mut g = Geometry::new();
    let (wa, fl, ro) = (g.material(r.wall), g.material(r.floor), g.material(r.roof));
    let grass = g.material(Material::GRASS);
    g.ground_plane(0.0, grass);
    let t = 0.25;
    let (x0, x1, y0, y1, h) = (-r.w / 2.0, r.w / 2.0, -r.d / 2.0, r.d / 2.0, r.h);
    g.add_box([x0 - t, y0 - t, -t], [x1 + t, y1 + t, 0.02], fl);
    g.add_box([x0 - t, y0 - t, h], [x1 + t, y1 + t, h + t], ro);
    g.add_box([x0 - t, y0 - t, 0.0], [x0, y1 + t, h], wa);
    g.add_box([x1, y0 - t, 0.0], [x1 + t, y1 + t, h], wa);
    g.add_box([x0, y0 - t, 0.0], [x1, y0, h], wa);
    g.add_box([x0, y1, 0.0], [x1, y1 + t, h], wa);
    g
}

/// A hand clap: a 3 ms decaying noise burst.
fn clap() -> Vec<f32> {
    (0..144u32)
        .map(|i| {
            let n = ((i.wrapping_mul(2654435761) >> 8) as f32 / 8388608.0) - 1.0;
            n * (-(i as f32) / 40.0).exp()
        })
        .collect()
}

fn db(x: f32) -> f32 {
    10.0 * x.max(1e-30).log10()
}

/// A host playing the simulation: one mixer, every tick applied, 50 ms of
/// output rendered per tick (power per sample, both ears).
struct Host {
    sim: Simulation,
    m: Mixer,
    id: omg_audio::SourceId,
    out: Vec<f32>,
    claps: Vec<(usize, usize)>, // (tick, output sample it was played at)
    tick: usize,
    clap: omg_audio::Clip,
}

impl Host {
    fn new(r: &Room) -> Self {
        let mut cfg = Config::default();
        cfg.tick_s = TICK_S;
        let mut sim = Simulation::new(cfg);
        sim.set_geometry(geometry(r));
        let id = sim.add_source(SourceDesc::at(SRC));
        sim.set_listener(LIS, 0.0, 0.0, 0.0);
        Host { sim, m: Mixer::new(SR, Hrir::none()), id, out: Vec::new(), claps: Vec::new(), tick: 0, clap: clip(&clap()) }
    }

    /// One tick: the frame applied (kernels taken in as they finish: in a
    /// test the builds are waited for, a host's land a tick or so later),
    /// a clap played if asked, 50 ms rendered.
    fn step(&mut self, clap: bool) {
        self.sim.flush_kernels();
        let f = self.sim.tick();
        self.m.apply(&f);
        if clap {
            self.m.play(self.id, &self.clap, Play::ONCE);
            self.claps.push((self.tick, self.out.len()));
        }
        let n = (TICK_S * SR) as usize;
        let (mut l, mut r) = (vec![0.0; n], vec![0.0; n]);
        for (cl, cr) in l.chunks_mut(240).zip(r.chunks_mut(240)) {
            self.m.render(cl, cr);
        }
        self.out.extend(l.iter().zip(&r).map(|(a, b)| 0.5 * (a * a + b * b)));
        self.tick += 1;
    }

    /// Each clap's reverb against its direct sound, dB: (tick, rev).
    fn revs(&self) -> Vec<(usize, f32)> {
        let ms = (SR / 1000.0) as usize;
        let sum = |a: usize, b: usize| self.out[a.min(self.out.len())..b.min(self.out.len())].iter().sum::<f32>();
        self.claps
            .iter()
            .filter(|(_, at)| at + 460 * ms <= self.out.len())
            .map(|&(tick, at)| {
                let win = &self.out[at..at + 40 * ms];
                let pk = win.iter().cloned().fold(0.0f32, f32::max);
                let on = at + win.iter().position(|&v| v > pk * 0.05).unwrap_or(0);
                let direct = sum(on.saturating_sub(ms / 2), on + 3 * ms);
                let rev = sum(on + 40 * ms, on + 450 * ms);
                (tick, db(rev) - db(direct))
            })
            .collect()
    }
}

/// A still room's clap, settled: its reverb against its direct sound,
/// once its convolution kernel plays (~3 s in; the parametric reverb
/// before it rings ~1 dB more here, and a kernel is a snapshot of the
/// traced response, taken again when that moves by ~0.6 dB — a settled
/// room's level is good to about a dB).
fn settled(r: &Room) -> f32 {
    let mut h = Host::new(r);
    for t in 0..130 {
        h.step(t >= 90 && t % 10 == 0);
    }
    let v: Vec<f32> = h.revs().iter().map(|x| x.1).collect();
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
fn a_room_replaced_rings_as_the_new_room_at_once() {
    let (live_rev, dead_rev) = (settled(&live(8.0)), settled(&dead()));
    eprintln!("settled: live {live_rev:.1} dB, dead {dead_rev:.1} dB");
    assert!(live_rev - dead_rev > 15.0, "the two rooms are far apart");
    let mut h = Host::new(&live(8.0));
    for t in 0..170 {
        if t == 65 {
            h.sim.set_geometry(geometry(&dead()));
        }
        if t == 115 {
            h.sim.set_geometry(geometry(&live(8.0)));
        }
        h.step(t >= 20 && t % 10 == 0);
    }
    let revs = h.revs();
    for &(t, r) in &revs {
        let room = if (65..115).contains(&t) { "dead" } else { "live" };
        eprintln!("tick {t:3} ({room}): rev {r:6.1} dB");
    }
    let at = |tick: usize| revs.iter().find(|x| x.0 == tick).expect("clap").1;
    // the first clap after each switch, 5 ticks (0.25 s) later
    assert!((at(70) - dead_rev).abs() < 3.0, "live → dead: {:.1} dB, settled {dead_rev:.1}", at(70));
    assert!((at(120) - live_rev).abs() < 3.0, "dead → live: {:.1} dB, settled {live_rev:.1}", at(120));
}

#[test]
fn walls_moving_keep_their_rooms_sound() {
    // the room shrinks from 8 to 5 m wide over 60 ticks, rebuilt every
    // tick; a clap every 10 ticks on the way
    let w_at = |t: usize| if t < 30 { 8.0 } else if t < 90 { 8.0 - 3.0 * (t - 30) as f32 / 60.0 } else { 5.0 };
    let mut h = Host::new(&live(8.0));
    for t in 0..130 {
        if (30..=90).contains(&t) {
            h.sim.set_geometry(geometry(&live(w_at(t))));
        }
        h.step(t >= 20 && t % 10 == 0);
    }
    let mut worst = 0.0f32;
    for (t, r) in h.revs() {
        let still = settled(&live(w_at(t)));
        eprintln!("tick {t:3} width {:.2} m: rev {r:6.1} dB, the still room {still:6.1} dB", w_at(t));
        if (40..=120).contains(&t) {
            worst = worst.max((r - still).abs());
        }
    }
    assert!(worst < 3.0, "moving walls: a clap {worst:.1} dB off the still room of its size");
}

/// Each clap's reverb against its direct sound in power-per-sample output
/// `out`, claps played at `claps` (sample index): (sample, rev dB).
fn revs_of(out: &[f32], claps: &[usize]) -> Vec<(usize, f32)> {
    let ms = (SR / 1000.0) as usize;
    let sum = |a: usize, b: usize| out[a.min(out.len())..b.min(out.len())].iter().sum::<f32>();
    claps
        .iter()
        .filter(|&&at| at + 520 * ms <= out.len())
        .map(|&at| {
            // the onset within 80 ms (a callback's block and the frame's
            // hand-off between the request and the sound)
            let win = &out[at..at + 80 * ms];
            let pk = win.iter().cloned().fold(0.0f32, f32::max);
            let on = at + win.iter().position(|&v| v > pk * 0.05).unwrap_or(0);
            (at, db(sum(on + 40 * ms, on + 450 * ms)) - db(sum(on.saturating_sub(ms / 2), on + 3 * ms)))
        })
        .collect()
}

/// The threaded engine in real time: claps every 0.5 s from 1 s; `morph`
/// false: the dead room from 4.25 s, the live one again from 7.25 s;
/// true: the walls rebuilt every 33 ms from 4.25 to 6.25 s (8 → 5 m).
/// Returns (time s, rev dB, width m or 0 for the dead room) per clap, and
/// the longest the sim went without a new frame (ms) while it changed.
fn threaded_run(compute: Compute, morph: bool) -> (Vec<(f32, f32, f32)>, f32) {
    let mut cfg = EngineConfig::default();
    cfg.sim.compute = compute;
    let (mut engine, mut out) = Engine::new(SR, cfg);
    engine.set_geometry(geometry(&live(8.0)));
    let src = engine.add_source(SourceDesc::at(SRC));
    engine.set_listener(LIS, 0.0, 0.0, 0.0);
    let c = clip(&clap());
    let end = if morph { 9.0 } else { 10.0 };
    let (mut l, mut r) = (vec![0.0f32; 480], vec![0.0f32; 480]);
    let mut pw: Vec<f32> = Vec::new();
    let mut claps: Vec<(usize, f32)> = Vec::new();
    let mut next_clap = 1.0f32;
    let mut next_wall = 4.25f32;
    let mut switched = 0;
    let mut room_w = 8.0f32;
    let (mut last_version, mut last_new, mut stall) = (0u64, 0.0f32, 0.0f32);
    let t0 = Instant::now();
    loop {
        let t = pw.len() as f32 / SR;
        if t >= end {
            break;
        }
        if morph {
            if t >= next_wall && t <= 6.25 + 1e-3 {
                room_w = 8.0 - 3.0 * ((t - 4.25) / 2.0).clamp(0.0, 1.0);
                engine.set_geometry(geometry(&live(room_w)));
                next_wall += 0.033;
            }
        } else if switched < 2 && t >= [4.25, 7.25][switched] {
            room_w = if switched == 0 { 0.0 } else { 8.0 };
            engine.set_geometry(geometry(&if switched == 0 { dead() } else { live(8.0) }));
            switched += 1;
        }
        if t >= next_clap {
            engine.play(src, &c, Play::ONCE);
            claps.push((pw.len(), room_w));
            next_clap += 0.5;
        }
        out.render(&mut l, &mut r);
        pw.extend(l.iter().zip(&r).map(|(a, b)| 0.5 * (a * a + b * b)));
        if let Some(v) = out.frame().map(|f| f.version) {
            if v != last_version {
                if (4.25..6.6).contains(&t) {
                    stall = stall.max(t - last_new);
                }
                last_version = v;
                last_new = t;
            }
        }
        // a real callback's pace
        let due = Duration::from_secs_f32(pw.len() as f32 / SR);
        if let Some(wait) = due.checked_sub(t0.elapsed()) {
            std::thread::sleep(wait);
        }
    }
    drop(engine);
    let at: Vec<usize> = claps.iter().map(|c| c.0).collect();
    let revs = revs_of(&pw, &at);
    let rows = revs.iter().map(|&(s, rev)| (s as f32 / SR, rev, claps.iter().find(|c| c.0 == s).unwrap().1)).collect();
    (rows, stall * 1000.0)
}

fn threaded_switch(compute: Compute) {
    let (rows, stall) = threaded_run(compute, false);
    let mean = |lo: f32, hi: f32| {
        let v: Vec<f32> = rows.iter().filter(|r| r.0 > lo && r.0 < hi).map(|r| r.1).collect();
        v.iter().sum::<f32>() / v.len().max(1) as f32
    };
    let (live_rev, dead_rev) = (mean(2.9, 4.25), mean(5.9, 7.25));
    for &(t, rev, w) in &rows {
        eprintln!("{compute:?} {t:5.2} s ({}): rev {rev:6.1} dB", if w == 0.0 { "dead" } else { "live" });
    }
    eprintln!("{compute:?}: settled live {live_rev:.1} dB, dead {dead_rev:.1} dB; longest without a frame while changing {stall:.0} ms");
    let first = |after: f32| rows.iter().find(|r| r.0 > after).expect("a clap after").1;
    assert!((first(4.25) - dead_rev).abs() < 3.0, "{compute:?} live → dead: first clap {:.1} dB, settled {dead_rev:.1}", first(4.25));
    assert!((first(7.25) - live_rev).abs() < 3.0, "{compute:?} dead → live: first clap {:.1} dB, settled {live_rev:.1}", first(7.25));
}

fn threaded_morph(compute: Compute) {
    let (rows, stall) = threaded_run(compute, true);
    let mut worst = 0.0f32;
    for &(t, rev, w) in &rows {
        let still = settled(&live(w));
        eprintln!("{compute:?} {t:5.2} s width {w:.2} m: rev {rev:6.1} dB, the still room {still:6.1} dB");
        if t > 2.0 {
            worst = worst.max((rev - still).abs());
        }
    }
    eprintln!("{compute:?}: longest without a frame while the walls moved {stall:.0} ms");
    assert!(worst < 3.0, "{compute:?} moving walls: a clap {worst:.1} dB off the still room of its size");
    assert!(stall < 150.0, "{compute:?} moving walls: {stall:.0} ms without a new frame");
}

#[test]
fn threaded_cpu_a_room_replaced_rings_as_the_new_room() {
    threaded_switch(Compute::Cpu);
}

#[test]
fn threaded_cpu_walls_moving_keep_their_rooms_sound() {
    threaded_morph(Compute::Cpu);
}

#[cfg(feature = "gpu")]
#[test]
fn threaded_gpu_a_room_replaced_rings_as_the_new_room() {
    threaded_switch(Compute::Gpu);
}

#[cfg(feature = "gpu")]
#[test]
fn threaded_gpu_walls_moving_keep_their_rooms_sound() {
    threaded_morph(Compute::Gpu);
}
