//! A whisper in the Great Hall against the presenter's voice, the ears
//! coming up to the whisperer's mouth: what of each arrives (dB SPL, mid
//! band) — the whisper's direct sound, its whole field, the voice's whole
//! field — from 5 m down to 5 cm. Where the whisper stands over the
//! voice is where it is heard; a free field's direct sound (its level at
//! 1 m less 20·lg d) beside it shows what the engine holds back up close.
//! The demos' engine (v6.6, portals); WHISPER=, VOICE= their levels at
//! 1 m (35, 65), LEVEL= the quality rung (6).
//!
//!     cargo run --release -p omg-web --example whisper_near
use omg_audio::{Compute, Config, Quality, Simulation, SourceDesc};
use omg_web::town::Town;

fn main() {
    let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (whisper_db, voice_db) = (env("WHISPER", 35.0), env("VOICE", 65.0));
    let cfg = Config {
        quality: Quality::Level(env("LEVEL", 6.0) as usize),
        compute: Compute::Cpu,
        v4: false,
        v5: false,
        v6: true,
        v61: true,
        v62: true,
        v63: true,
        v64: true,
        v65: true,
        v66: true,
        portals: true,
        kernel_thread: false,
        ..Config::default()
    };
    let mut sim = Simulation::new(cfg);
    let mut town = Town::new(&mut sim);
    for i in 0..town.defs.len() {
        town.set_muted(&mut sim, i, true);
    }
    // the presenter's mouth (walkthrough NARRATOR) and the whisperer's
    // (the Godot level's WHISPER_MOUTH), unit sources
    let mouth = [2.17f32, 22.0, 1.15];
    let voice = sim.add_source(SourceDesc::at([10.25, 20.5, 1.56]));
    let whisper = sim.add_source(SourceDesc::at(mouth));
    let db = |e: f32| 10.0 * e.max(1e-30).log10();
    println!("whisper {whisper_db} dB, voice {voice_db} dB at 1 m; dB SPL at the ears, mid band");
    println!("   d (m)   whisper: direct   whole   free-field direct | voice: whole | whisper − voice");
    for d in [5.0f32, 3.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05] {
        // from the side, at the mouth's height: free floor all the way
        sim.set_listener([mouth[0], mouth[1] - d, mouth[2]], 0.0, 0.0, 0.0);
        let mut f = sim.tick();
        for _ in 0..80 {
            f = sim.tick();
        }
        let of = |id| -> (f32, f32) {
            let Some(pb) = f.block(id) else { return (0.0, 0.0) };
            let direct: f32 = pb.taps.iter().filter(|t| t.key == 1).map(|t| t.gains[1] * t.gains[1]).sum();
            let taps: f32 = pb.taps.iter().map(|t| t.gains[1] * t.gains[1]).sum();
            let rest = pb.reverb.level[1] * pb.reverb.level[1]
                + pb.early.level[1] * pb.early.level[1]
                + pb.remote.as_ref().map_or(0.0, |r| r.send[1] * r.send[1]);
            (direct, taps + rest)
        };
        let ((wd, wt), (_, vt)) = (of(whisper), of(voice));
        let (w_direct, w_all, v_all) = (whisper_db + db(wd), whisper_db + db(wt), voice_db + db(vt));
        println!(
            "  {d:5.2}         {w_direct:6.1}   {w_all:6.1}        {:6.1}        |    {v_all:6.1}    |   {:+6.1}",
            whisper_db - 20.0 * d.log10(),
            w_all - v_all
        );
    }
}
