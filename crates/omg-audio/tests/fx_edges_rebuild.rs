//! The edge set rebuilt after the geometry changed (walls moved while it
//! plays: `EdgeSet::rebuild`, which probes again only the edges near what
//! changed) is the set a fresh build makes, edge for edge — and what the
//! GPU is given of it (`flat`) word for word.

use omg_audio::{Config, Geometry, Material, Simulation};
use omg_core::mesh::Mesh;
use omg_core::v3::EdgeSet;

/// A room (walls as boxes, `shift` moving them) with furniture, buildings
/// round it, on the ground; `variant` moves, removes and adds a piece.
fn level(shift: f32, variant: bool) -> Mesh {
    let mut g = Geometry::new();
    let brick = g.material(Material::BRICK);
    let wood = g.material(Material::WOOD);
    let ground = g.material(Material::GRASS);
    g.ground_plane(0.0, ground);
    let (w, d, h, t) = (6.0 + shift, 5.0, 3.0, 0.25);
    g.add_box([-w / 2.0 - t, -d / 2.0 - t, 0.0], [-w / 2.0, d / 2.0 + t, h], brick);
    g.add_box([w / 2.0, -d / 2.0 - t, 0.0], [w / 2.0 + t, d / 2.0 + t, h], brick);
    g.add_box([-w / 2.0, -d / 2.0 - t, 0.0], [w / 2.0, -d / 2.0, h], brick);
    g.add_box([-w / 2.0, d / 2.0, 0.0], [w / 2.0, d / 2.0 + t, h], brick);
    g.add_box([-w / 2.0 - t, -d / 2.0 - t, h], [w / 2.0 + t, d / 2.0 + t, h + t], brick);
    // furniture
    g.add_box([-1.0, -0.5, 0.0], [1.0, 0.5, 0.75], wood);
    g.add_box([1.8 + if variant { 0.4 } else { 0.0 }, 1.0, 0.0], [2.4 + if variant { 0.4 } else { 0.0 }, 2.0, 1.8], wood);
    if variant {
        g.add_box([-2.5, 1.2, 0.0], [-1.9, 2.2, 1.0], wood);
    } else {
        g.add_box([-2.5, -2.0, 0.0], [-1.5, -1.4, 0.5], wood);
    }
    // the buildings round it
    for k in 0..6 {
        let x = -20.0 + k as f32 * 8.0;
        g.add_box([x, 12.0, 0.0], [x + 5.0, 18.0, 9.0 + k as f32], brick);
        g.add_box([x, -18.0, 0.0], [x + 5.0, -12.0, 6.0 + k as f32], brick);
    }
    let mut sim = Simulation::new(Config::default());
    sim.set_geometry(g);
    sim.mesh().clone()
}

fn edges(es: &EdgeSet) -> Vec<[u32; 6]> {
    es.edges.iter().map(|(a, b)| [a.x.to_bits(), a.y.to_bits(), a.z.to_bits(), b.x.to_bits(), b.y.to_bits(), b.z.to_bits()]).collect()
}

#[test]
fn an_edge_set_rebuilt_after_walls_moved_is_the_one_built_fresh() {
    let a = level(0.0, false);
    let ea = EdgeSet::build(&a);
    assert!(ea.edges.len() > 50, "the level has edges to compare: {}", ea.edges.len());
    for (shift, variant) in [(0.0, false), (0.3, false), (0.0, true), (0.7, true)] {
        let b = level(shift, variant);
        let fresh = EdgeSet::build(&b);
        let rebuilt = EdgeSet::rebuild(&b, &ea);
        assert_eq!(edges(&rebuilt), edges(&fresh), "walls moved {shift} m, furniture changed {variant}: the rebuilt set differs");
        assert_eq!(rebuilt.flat(), fresh.flat(), "walls moved {shift} m, furniture changed {variant}: the GPU's copy differs");
        // and on from the rebuilt one (a change after a change)
        let again = EdgeSet::rebuild(&a, &rebuilt);
        assert_eq!(edges(&again), edges(&ea), "back from walls moved {shift} m: differs");
    }
}
