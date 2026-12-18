//! `Compute::Gpu` (feature `gpu`): the v3 walk on the GPU through the
//! core `V3Walker` seam. The same claims as the CPU tests, on the GPU's
//! budget (8× the rays) with its one-tick-late results. Self-skips
//! without an adapter (the simulation falls back to the CPU then).
#![cfg(feature = "gpu")]

use omg_audio::{Compute, Config, Geometry, Material, ParamBlock, Simulation, SourceDesc};

fn energy(pb: &ParamBlock) -> [f32; 3] {
    core::array::from_fn(|b| {
        pb.taps.iter().map(|t| t.gains[b] * t.gains[b]).sum::<f32>()
            + pb.reverb.level[b] * pb.reverb.level[b]
            + pb.remote.map_or(0.0, |r| r.send[b] * r.send[b])
    })
}

fn shoebox() -> Geometry {
    let mut g = Geometry::new();
    let m = g.material(Material::new([0.1; 3], 0.3, [0.0; 3]));
    let (lx, ly, lz, t) = (8.0, 6.0, 3.0, 0.2);
    g.add_box([-t, -t, -t], [lx + t, ly + t, 0.0], m);
    g.add_box([-t, -t, lz], [lx + t, ly + t, lz + t], m);
    g.add_box([-t, -t, 0.0], [0.0, ly + t, lz], m);
    g.add_box([lx, -t, 0.0], [lx + t, ly + t, lz], m);
    g.add_box([0.0, -t, 0.0], [lx, 0.0, lz], m);
    g.add_box([0.0, ly, 0.0], [lx, ly + t, lz], m);
    g
}

#[test]
fn gpu_walk_matches_the_cpu_walk() {
    let run = |compute: Compute| {
        let mut sim = Simulation::new(Config { compute, ..Config::default() });
        sim.set_geometry(shoebox());
        let src = sim.add_source(SourceDesc::at([2.0, 2.0, 1.5]));
        sim.set_listener([5.5, 4.0, 1.6], 0.0, 0.0, 0.0);
        let mut f = sim.tick();
        for _ in 0..40 {
            f = sim.tick();
        }
        (sim.gpu_active(), f.block(src).unwrap().clone())
    };
    let (gpu_on, gpu) = run(Compute::GpuSync);
    if !gpu_on {
        eprintln!("SKIP: no wgpu adapter (the simulation ran on the CPU)");
        return;
    }
    let (_, cpu) = run(Compute::Cpu);
    let (eg, ec) = (energy(&gpu), energy(&cpu));
    eprintln!("gpu rt60 {:?} energy {eg:?}\ncpu rt60 {:?} energy {ec:?}", gpu.reverb.rt60, cpu.reverb.rt60);
    assert!((gpu.reverb.rt60[1] / cpu.reverb.rt60[1] - 1.0).abs() < 0.2, "rt60 gpu vs cpu");
    assert!((eg[1] / ec[1] - 1.0).abs() < 0.3, "energy gpu vs cpu");
    let d = |pb: &ParamBlock| pb.taps.iter().find(|t| t.key == omg_core::v3::KEY_DIRECT).map(|t| t.gains);
    assert_eq!(d(&gpu), d(&cpu), "the direct path is exact on both");
}

#[test]
fn async_gpu_walks_arrive_a_tick_late() {
    // the real-time mode: a tick never waits for the GPU; paced like a
    // host's 20 Hz loop, the walks land and the late field builds up. The
    // first tick, before any walk landed, the CPU walks (a level is heard
    // with its reflections at once, `Tracer::geometry_changed`)
    let mut sim = Simulation::new(Config { compute: Compute::Gpu, ..Config::default() });
    sim.set_geometry(shoebox());
    if !sim.gpu_active() {
        eprintln!("SKIP: no wgpu adapter");
        return;
    }
    let src = sim.add_source(SourceDesc::at([2.0, 2.0, 1.5]));
    sim.set_listener([5.5, 4.0, 1.6], 0.0, 0.0, 0.0);
    let first = sim.tick();
    let first_taps = first.block(src).unwrap().taps.len();
    let mut f = first;
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        f = sim.tick();
    }
    let pb = f.block(src).unwrap();
    // the traced response's own decay (v4); the block's rt60 is its
    // parametric stand-in, set by the response's centre time (~0.7 s here
    // on the CPU too)
    let rt = sim.dense_response(src).map(|d| d.rt60()[1]).unwrap_or(0.0);
    eprintln!("async gpu: first tick {first_taps} taps, later {} taps, traced rt60 {rt:.2} s (stand-in {:?})", pb.taps.len(), pb.reverb.rt60);
    assert!(first_taps > 1, "reflections from the first tick, not the direct sound alone");
    assert!(pb.taps.len() > 1, "reflections once the GPU's walks land");
    assert!(rt > 0.7, "a traced tail, not the fallback: {rt:.2} s");
}

/// A closed 6×5×3 room (20 cm walls) with a 1 × 2.1 m doorway in its +x
/// wall (`fx_simulation`'s), its leaf covering `1 − open` from y = 2, the
/// doorway the leaf's aperture (v6.2); the room's source heard by `ears`.
fn doorway_scene(mode: &str, compute: Compute, ears: [f32; 3], open: f32) -> (Simulation, omg_audio::SourceId, omg_audio::ObjectId) {
    doorway_scene_with(Config { compute, v6: true, v61: true, v62: mode == "v6.2", kernel_thread: false, ..Config::default() }, ears, open)
}

fn doorway_scene_with(cfg: Config, ears: [f32; 3], open: f32) -> (Simulation, omg_audio::SourceId, omg_audio::ObjectId) {
    let mut g = Geometry::new();
    let w = g.material(Material::CONCRETE);
    let t = 0.2;
    g.add_box([-t, -t, -t], [6.0 + t, 5.0 + t, 0.0], w);
    g.add_box([-t, -t, 3.0], [6.0 + t, 5.0 + t, 3.0 + t], w);
    g.add_box([-t, -t, 0.0], [0.0, 5.0 + t, 3.0], w);
    g.add_box([-t, -t, 0.0], [6.0 + t, 0.0, 3.0], w);
    g.add_box([-t, 5.0, 0.0], [6.0 + t, 5.0 + t, 3.0], w);
    g.add_box([6.0, 0.0, 0.0], [6.0 + t, 2.0, 3.0], w);
    g.add_box([6.0, 3.0, 0.0], [6.0 + t, 5.0, 3.0], w);
    g.add_box([6.0, 2.0, 2.1], [6.0 + t, 3.0, 3.0], w);
    let ground = g.material(Material::GRASS);
    g.ground_plane(-t, ground);
    let mut sim = Simulation::new(cfg);
    sim.set_geometry(g);
    let src = sim.add_source(SourceDesc::at([2.0, 1.5, 1.5]));
    sim.set_listener(ears, 0.0, 0.0, 0.0);
    let door = sim.add_object([6.08, 2.0, 0.0], [6.12, 3.0, 2.1], Material::DOOR);
    sim.set_object_aperture(door, [6.08, 2.0, 0.0], [6.12, 3.0, 2.1]);
    set_leaf(&mut sim, door, open);
    (sim, src, door)
}

fn set_leaf(sim: &mut Simulation, door: omg_audio::ObjectId, open: f32) {
    sim.set_object(door, [6.08, 2.0, 0.0], [6.12, 2.0 + (1.0 - open).max(1e-3), 2.1]);
    sim.set_object_enabled(door, open < 0.999);
}

/// The door swinging shut (openness e^(−7 t)) on the live GPU walk, paced
/// as a host's 20 Hz ticks with exact frames at 120 Hz between, against
/// the door standing at each openness (the CPU's v6.2, averaged: the
/// truth the walks estimate). rms difference, dB.
fn gpu_swing(mode: &str, ears: [f32; 3]) -> Option<f32> {
    let db = |e: [f32; 3]| 10.0 * e[1].max(1e-20).log10();
    let opens = [1.0f32, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015, 0.008, 0.004, 0.002, 0.001, 0.0];
    let truth: Vec<f32> = opens
        .iter()
        .map(|&o| {
            let (mut sim, src, _) = doorway_scene("v6.2", Compute::Cpu, ears, o);
            for _ in 0..30 {
                sim.tick();
            }
            let mut acc = 0.0f32;
            for _ in 0..80 {
                acc += energy(sim.tick().block(src).unwrap())[1] / 80.0;
            }
            10.0 * acc.max(1e-20).log10()
        })
        .collect();
    let standing = |o: f32| -> f32 {
        let i = opens.iter().position(|&x| x <= o).unwrap_or(opens.len() - 1).max(1);
        let (a, b) = (opens[i - 1], opens[i]);
        let f = if b > 0.0 { (o.ln() - a.ln()) / (b.ln() - a.ln()) } else { (a - o) / a };
        truth[i - 1] + f.clamp(0.0, 1.0) * (truth[i] - truth[i - 1])
    };
    // each tick's GPU walk landed before the next (`GpuSync`): the same
    // walks every run — a live walk lands when the GPU is done, and under
    // load (the suite's other tests compiling) it read a few dB worse once
    let (mut sim, src, door) = doorway_scene(mode, Compute::GpuSync, ears, 1.0);
    if !sim.gpu_active() {
        return None;
    }
    let frame = 1.0 / 120.0;
    let mut t = 0.0f64;
    let step = |sim: &mut Simulation, k: usize, t: f64| {
        sim.set_time(t);
        if k % 6 == 0 {
            Some(sim.tick())
        } else {
            sim.tick_exact()
        }
    };
    for k in 0..240 {
        step(&mut sim, k, t);
        t += frame;
    }
    let (mut sq, mut n, mut level) = (0.0f32, 0, 0.0f32);
    for k in 0..150 {
        let mut open = (-7.0 * k as f32 * frame as f32).exp();
        if open < 0.001 {
            open = 0.0;
        }
        set_leaf(&mut sim, door, open);
        if let Some(f) = step(&mut sim, k, t) {
            level = db(energy(f.block(src).unwrap()));
        }
        let d = level - standing(open);
        sq += d * d;
        n += 1;
        t += frame;
    }
    Some((sq / n as f32).sqrt())
}

#[test]
fn a_door_swinging_shut_is_heard_where_it_is_on_the_gpu() {
    // v6.2 on the GPU walk: the kernel records no door paths, so while a
    // door moves the tick walks on the CPU (`Tracer::doors_moved`)
    let ears = [[7.5, 2.8, 1.6], [8.0, 6.0, 1.6]];
    let (mut e61, mut e62) = (0.0f32, 0.0f32);
    for e in ears {
        let (Some(r61), Some(r62)) = (gpu_swing("v6.1", e), gpu_swing("v6.2", e)) else {
            eprintln!("SKIP: no wgpu adapter");
            return;
        };
        eprintln!("ears {e:?}: on the GPU walk, the swing against the door standing: v6.1 rms {r61:.1} dB, v6.2 {r62:.1} dB");
        e61 += r61 / ears.len() as f32;
        e62 += r62 / ears.len() as f32;
    }
    eprintln!("mean rms: v6.1 {e61:.1} dB, v6.2 {e62:.1} dB");
    assert!(e62 < 0.5 * e61, "v6.2 follows the door far closer than v6.1 on the GPU: {e62:.1} vs {e61:.1} dB");
    assert!(e62 < 5.0, "v6.2 within 5 dB rms of the door standing: {e62:.1} dB");
}

/// Portals on the GPU: the kernel walks the early family's part of them
/// as the CPU walk does (the paths on through an opening a record covers
/// left to it, deposits where the walk crosses one, its diffuse bounces
/// connected to the openings), the CPU lays them over the records. Before,
/// the kernel knew no openings: an enclosed source heard from outside was
/// the walk's rare finds of its door — near silence — and every CPU tick
/// of a world change brought the whole field back at once, +20…+100 dB in
/// Godot (Oct 31's captures). The room's source heard from outside its
/// doorway and from across the room, on the GPU, against the CPU's.
#[test]
fn the_gpu_walk_takes_portals_as_the_cpu_does() {
    let level = |compute: Compute, ears: [f32; 3]| -> Option<f32> {
        let cfg = Config { compute, v6: true, v61: true, v62: true, v63: true, portals: true, kernel_thread: false, ..Config::default() };
        let (mut sim, src, _) = doorway_scene_with(cfg, ears, 1.0);
        if compute != Compute::Cpu && !sim.gpu_active() {
            return None;
        }
        for _ in 0..60 {
            sim.tick();
        }
        let mut e = 0.0f32;
        for _ in 0..80 {
            let f = sim.tick();
            e += f.block(src).map_or(0.0, |pb| energy(pb)[1]);
        }
        Some(10.0 * (e / 80.0).max(1e-30).log10())
    };
    for ears in [[10.0, 0.5, 1.6], [12.0, 6.0, 1.6], [8.0, -3.0, 1.6]] {
        let Some(on_gpu) = level(Compute::GpuSync, ears) else {
            eprintln!("no GPU adapter — skipped");
            return;
        };
        let on_cpu = level(Compute::Cpu, ears).unwrap();
        eprintln!("the room heard from {ears:?}, portals on: GPU {on_gpu:.2} dB, CPU {on_cpu:.2} dB");
        assert!((on_gpu - on_cpu).abs() < 1.5, "from {ears:?}: GPU {on_gpu:.2} dB, CPU {on_cpu:.2} dB");
    }
}

/// v6.5: the GPU walks the late rays too (8× the CPU's; the live walk
/// whole in its first dispatch). A closed room's reverb, its level and
/// time, on the GPU (synchronous and live, as Godot runs it) against the
/// CPU's — and the doorway's room heard from outside, portals on.
#[test]
fn the_gpu_walks_the_late_rays_v65() {
    let v65 = |compute: Compute| Config { compute, v4: false, v5: false, v6: true, v61: true, v62: true, v63: true, v64: true, v65: true, kernel_thread: false, ..Config::default() };
    let room = |compute: Compute| -> Option<([f32; 3], f32)> {
        let mut sim = Simulation::new(v65(compute));
        sim.set_geometry(shoebox());
        let src = sim.add_source(SourceDesc::at([2.0, 2.0, 1.5]));
        sim.set_listener([5.5, 4.0, 1.6], 0.0, 0.0, 0.0);
        if compute != Compute::Cpu && !sim.gpu_active() {
            return None;
        }
        let live = compute == Compute::Gpu;
        let (mut late, mut rt, mut n) = ([0.0f32; 3], 0.0f32, 0);
        for k in 0..160 {
            if live {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let f = sim.tick();
            if k >= 80 {
                let pb = f.block(src).unwrap();
                for b in 0..3 {
                    late[b] += pb.reverb.level[b] * pb.reverb.level[b] + pb.remote.map_or(0.0, |r| r.send[b] * r.send[b]);
                }
                rt += pb.reverb.rt60[1];
                n += 1;
            }
        }
        Some((late.map(|x| 10.0 * (x / n as f32).max(1e-30).log10()), rt / n as f32))
    };
    let Some((gl, grt)) = room(Compute::GpuSync) else {
        eprintln!("no GPU adapter — skipped");
        return;
    };
    let (cl, crt) = room(Compute::Cpu).unwrap();
    let (ll, lrt) = room(Compute::Gpu).unwrap();
    eprintln!("the room's late field: GPU {gl:.1?} dB rt60 {grt:.2} s, live GPU {ll:.1?} dB {lrt:.2} s, CPU {cl:.1?} dB {crt:.2} s");
    for b in 0..3 {
        assert!((gl[b] - cl[b]).abs() < 1.5, "band {b}: the GPU's late field {:.1} dB, the CPU's {:.1}", gl[b], cl[b]);
        assert!((ll[b] - cl[b]).abs() < 2.0, "band {b}: the live GPU's late field {:.1} dB, the CPU's {:.1}", ll[b], cl[b]);
    }
    assert!((grt / crt - 1.0).abs() < 0.15 && (lrt / crt - 1.0).abs() < 0.2, "rt60: GPU {grt:.2}, live {lrt:.2}, CPU {crt:.2} s");
    // the doorway's room from outside, portals on
    let outside = |compute: Compute, ears: [f32; 3]| -> f32 {
        let (mut sim, src, _) = doorway_scene_with(Config { portals: true, ..v65(compute) }, ears, 1.0);
        for _ in 0..60 {
            sim.tick();
        }
        let mut e = 0.0f32;
        for _ in 0..80 {
            e += sim.tick().block(src).map_or(0.0, |pb| energy(pb)[1]);
        }
        10.0 * (e / 80.0).max(1e-30).log10()
    };
    for ears in [[10.0, 0.5, 1.6], [12.0, 6.0, 1.6], [8.0, -3.0, 1.6]] {
        let (g, c) = (outside(Compute::GpuSync, ears), outside(Compute::Cpu, ears));
        eprintln!("the room from {ears:?}, portals on: GPU {g:.2} dB, CPU {c:.2} dB");
        assert!((g - c).abs() < 1.5, "from {ears:?}: GPU {g:.2} dB, CPU {c:.2} dB");
    }
}
