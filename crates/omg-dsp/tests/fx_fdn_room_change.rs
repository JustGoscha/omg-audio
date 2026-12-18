//! Effect: the room changed (walls rebuilt, a level reshaped while it
//! plays) and the late field plays the new room's at once — a clap just
//! after the change rings with the energy the new room gives it, as a
//! clap in that room long settled does — and the change doesn't crack.
//!
//! The parametric late field (the FDN, renderer.rs) stands in for the
//! traced response while a source's kernel is withdrawn or not built yet:
//! a room replaced in one tick is that case. Its input is calibrated for
//! the decay it will ring at; a decay that glided from the old room's to
//! the new one's over 0.1 s calibrated a clap entering meanwhile for the
//! short decay and rang it for the long one — the live room's first clap
//! after a dead one 7–16 dB too loud in the presentation's room switch
//! (Godot, Dec 18; here +4.8 dB 110 ms after, −5.0 dB the other way).
//!
//! Isolation: bus-only `Renderer::new`, no taps, ParamBlocks alone: a dead
//! room (RT60 0.1 s) whose network still rings with a clap, the live room
//! (RT60 2.2 s, same level) 30 ms later, a clap some ms after that. Its
//! reverb (the run without it subtracted: the renderer is linear in its
//! input at one parameter history) against the same clap in the live
//! room settled; and the other way round.

mod common;
use common::*;
use omg_core::params::{ParamBlock, ReverbParams};
use omg_dsp::ambi::NCH;
use omg_dsp::Renderer;

const LEVEL: f32 = 0.1;

fn room(version: u64, rt60: f32) -> ParamBlock {
    ParamBlock { reverb: ReverbParams { rt60: [rt60; 3], level: [LEVEL; 3] }, version, ..Default::default() }
}

fn clap() -> Vec<f32> {
    noise(3, 144, 0.5).iter().enumerate().map(|(i, v)| v * (-(i as f32) / 40.0).exp()).collect()
}

fn ms(t: f32) -> usize {
    (t * 1e-3 * SR) as usize
}

/// The W channel for `n` samples: `blocks` set at their sample, `claps`
/// played from theirs.
fn render(n: usize, blocks: &[(usize, ParamBlock)], claps: &[usize]) -> Vec<f32> {
    let c = clap();
    let mut r = Renderer::new(SR);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        for (at, b) in blocks {
            if *at == k {
                r.set_params(b);
            }
        }
        let x = claps.iter().filter(|&&at| k >= at && k - at < c.len()).map(|&at| c[k - at]).sum();
        let mut bus = [0.0f32; NCH];
        r.process(x, &mut bus);
        out.push(bus[0]);
    }
    out
}

/// A clap `after` ms after the room's decay changed `from` → `to`: its
/// reverb's energy against a clap's in the `to` room settled, dB.
fn clap_after_change(from: f32, to: f32, after: f32) -> f64 {
    let n = ms(3000.0);
    let at = ms(200.0);
    let settled = render(n, &[(0, room(1, to))], &[at]);
    let e_settled = energy(&settled[at..]);
    let (first, change) = (ms(20.0), ms(50.0));
    let second = change + ms(after);
    let blocks = [(0, room(1, from)), (change, room(2, to))];
    let with = render(n, &blocks, &[first, second]);
    let without = render(n, &blocks, &[first]);
    let its: Vec<f32> = with.iter().zip(&without).map(|(a, b)| a - b).collect();
    db_pow(energy(&its[second..second + (n - at)]) / e_settled)
}

#[test]
fn a_clap_just_after_the_room_changed_rings_as_the_new_room() {
    for (from, to) in [(0.1, 2.2), (2.2, 0.1)] {
        for after in [5.0, 10.0, 40.0, 110.0] {
            let off = clap_after_change(from, to, after);
            eprintln!("RT60 {from} → {to} s: a clap {after} ms after rings {off:+.2} dB against the room settled");
            assert!(off.abs() < 1.0, "RT60 {from} → {to} s: a clap {after} ms after the change rang {off:+.1} dB off the new room's");
        }
    }
}

/// A tone through the late field while the traced decay changes every
/// 50 ms (`jitter` of it, alternating) or jumps once (0.1 s → 2.2 s at
/// 1 s): the worst 10 ms window's second-difference energy over its own
/// energy (a crack lights it up; a tone barely does).
fn crack(jitter: f32, jump: bool) -> f64 {
    let n = ms(2000.0);
    let x = sine(220.0, n, 0.3);
    let mut r = Renderer::new(SR);
    let mut out = Vec::with_capacity(n);
    for (k, &s) in x.iter().enumerate() {
        if k % ms(50.0) == 0 {
            let v = (k / ms(50.0)) as u64 + 1;
            let rt = if jump {
                if k < ms(1000.0) {
                    0.1
                } else {
                    2.2
                }
            } else {
                2.2 * (1.0 + if v % 2 == 0 { jitter } else { -jitter })
            };
            r.set_params(&room(v, rt));
        }
        let mut bus = [0.0f32; NCH];
        r.process(s, &mut bus);
        out.push(bus[0]);
    }
    out[ms(500.0)..].chunks(480).map(|w| d2_energy(w) / energy(w).max(1e-30)).fold(0.0, f64::max)
}

#[test]
fn a_decay_set_at_once_does_not_crack() {
    let still = crack(0.0, false);
    let ticking = crack(0.02, false);
    let jump = crack(0.0, true);
    eprintln!("worst window d2/energy: still {still:.3e}, a tick's jitter ±2 % {ticking:.3e}, dead → live at once {jump:.3e}");
    // in one sample (no ramp) the jump is ~1e4× the still tone's: a step
    // as large as the signal; the ramp leaves a −35 dB edge
    assert!(ticking < 1.1 * still, "the decay's tick-to-tick steps crack: {ticking:.3e} against {still:.3e}");
    assert!(jump < 6.0 * still, "a room changing at once cracks: {jump:.3e} against {still:.3e}");
}
