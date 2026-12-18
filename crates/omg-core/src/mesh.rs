//! Arbitrary triangle geometry for the acoustic simulation: an indexed
//! mesh with per-triangle materials, a BVH for ray queries, and
//! diffraction-edge extraction with an explicit importance budget.
//!
//! Design rules (see repo README):
//!  - The same tracer runs over `Mesh` and the analytic `Shoebox` via
//!    `AcousticGeometry` — equivalence is unit-tested on a box.
//!  - Everything that scales with scene complexity (edges, per-segment
//!    wall crossings) is budgeted: callers pass a cap and the least
//!    perceptually important entries are dropped first.

use crate::material::Material;
use crate::scene::{AcousticGeometry, GeomHit};
use crate::vec3::Vec3;

const LEAF_SIZE: usize = 4;
const LEAF_BIT: u32 = 1 << 31;

#[derive(Clone)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
    /// Per-triangle index into `materials`.
    pub tri_material: Vec<u16>,
    pub materials: Vec<Material>,
    /// Per-material wall-thickness override (m) for transmission; 0 =
    /// infer it from the geometry (paired entry/exit faces). See
    /// `set_material_thickness`.
    thickness: Vec<f32>,
    /// Per-triangle authored-surface id (chain-key identity, C6a).
    tri_surface: Vec<u16>,
    /// Per-triangle tessellation limit (m) for BVH packing — the far
    /// field can be COARSE: node-bound tightness only matters where
    /// rays actually travel, and a street 800 m out never sees one.
    tri_max_edge: Vec<f32>,
    nodes: Vec<BvhNode>,
    /// The binary tree collapsed four children to a node: what `raycast`
    /// walks (the GPU and the segment queries walk `nodes`).
    nodes4: Vec<Node4>,
    tris4: Vec<Tri4>,
    /// Intersection primitives in BVH-leaf order. Oversized triangles are
    /// tessellated into patches here (coplanar, same original id) — one
    /// scene-spanning wall triangle would otherwise inflate every node's
    /// bounds and defeat traversal culling. `tri` refers back to the
    /// ORIGINAL triangle for materials/normals/edges.
    packed: Vec<PackedTri>,
}

/// BVH primitives larger than this get split (longest edge, meters):
/// by default none. A wall or a floor is a flat box already; split into
/// 4 m patches (as it was) the Godot level's 11,888 triangles packed as
/// 98,722 and a cast took 458 ns instead of 380 (`examples/ray_bench`).
const MAX_PRIM_EDGE: f32 = f32::MAX;

#[derive(Clone, Copy)]
struct PackedTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    tri: u32,
    material: u16,
}

#[derive(Clone)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    /// Leaf: LEAF_BIT | start (into `order`), `b` = count.
    /// Internal: `a` = left child, `b` = right child.
    a: u32,
    b: u32,
}

/// Four children's boxes side by side, per axis: one visit tests all four
/// (a loop the compiler runs four wide) at half the binary tree's depth.
#[derive(Clone, Copy)]
struct Node4 {
    lo: [[f32; 4]; 3],
    hi: [[f32; 4]; 3],
    /// Per child: a `Node4` index; a leaf, LEAF_BIT | its `Tri4` index;
    /// EMPTY4: no child.
    child: [u32; 4],
}

/// A leaf's triangles (at most LEAF_SIZE = 4) side by side, per axis: the
/// four Möller–Trumbore tests at once. A slot without a triangle has no
/// edges (det 0: never met).
#[derive(Clone, Copy)]
struct Tri4 {
    a: [[f32; 4]; 3],
    e1: [[f32; 4]; 3],
    e2: [[f32; 4]; 3],
    tri: [u32; 4],
}

const EMPTY4: u32 = u32::MAX;

/// One crossing of a segment through the mesh (for transmission queries).
#[derive(Clone, Copy)]
pub struct SegHit {
    /// Position along the segment, 0..1.
    pub t: f32,
    pub tri: u32,
    pub material: u16,
}

/// The thickness a material is priced at unless the host says otherwise:
/// a layer that reflects nothing (a drape, a porous absorber) at its own
/// transmission, one pass (`Material::reflects_nothing`); a wall by the
/// geometry (0: inferred).
fn own_thickness(m: &Material) -> f32 {
    if m.reflects_nothing() { crate::material::REF_THICKNESS_M } else { 0.0 }
}

/// Incremental mesh assembly with vertex dedup (quantized to 0.1 mm).
#[derive(Default)]
pub struct MeshBuilder {
    positions: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    tri_material: Vec<u16>,
    materials: Vec<Material>,
    /// Per-material thickness overrides (0 = infer).
    thickness: Vec<f32>,
    tri_surface: Vec<u16>,
    tri_max_edge: Vec<f32>,
    /// Tessellation limit applied to subsequently pushed tris (see
    /// `coarse`). 0 = the default MAX_PRIM_EDGE.
    cur_max_edge: f32,
    /// 1 + the last id begin_surface returned (0 = "no surface yet";
    /// tris pushed before the first begin_surface land on id 0).
    next_surface: u16,
    lookup: std::collections::HashMap<(i64, i64, i64), u32>,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn material(&mut self, m: Material) -> u16 {
        self.materials.push(m);
        self.thickness.push(own_thickness(&m));
        (self.materials.len() - 1) as u16
    }

    /// Wall thickness (m) the transmission of `material` is priced at,
    /// whatever the geometry says; 0 = infer it from the geometry (the
    /// default: paired entry/exit faces of a solid wall, a nominal 0.1 m
    /// for a single face). See `Mesh::set_material_thickness`.
    pub fn set_thickness(&mut self, material: u16, thickness_m: f32) {
        if let Some(t) = self.thickness.get_mut(material as usize) {
            *t = thickness_m.max(0.0);
        }
    }

    /// Open a new SURFACE: one authored plane (a wall with its aperture
    /// holes, a slab, a roof pitch, a furniture face group). Every tri
    /// pushed until the next call carries this id — path-space chain
    /// keys hash surface ids, so identity must survive tessellation and
    /// door holes (C6a). Returns the id.
    pub fn begin_surface(&mut self) -> u16 {
        self.next_surface += 1;
        self.next_surface - 1
    }

    pub fn vertex(&mut self, p: Vec3) -> u32 {
        let q = |v: f32| (v * 1e4).round() as i64;
        *self.lookup.entry((q(p.x), q(p.y), q(p.z))).or_insert_with(|| {
            self.positions.push(p);
            (self.positions.len() - 1) as u32
        })
    }

    pub fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, material: u16) {
        let (ia, ib, ic) = (self.vertex(a), self.vertex(b), self.vertex(c));
        self.indices.push([ia, ib, ic]);
        self.tri_material.push(material);
        self.tri_surface.push(self.next_surface.saturating_sub(1));
        self.tri_max_edge.push(if self.cur_max_edge > 0.0 {
            self.cur_max_edge
        } else {
            MAX_PRIM_EDGE
        });
    }

    /// Tessellation limit for everything pushed until the next call
    /// (0 restores the default). The far field wants COARSE packing:
    /// BVH node tightness only pays where rays travel, and 99% of the
    /// world's primitives were 4 m patches of street no ray ever sees.
    pub fn coarse(&mut self, max_edge: f32) {
        self.cur_max_edge = max_edge;
    }

    /// Quad a-b-c-d (planar, in winding order) as two triangles.
    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, material: u16) {
        self.tri(a, b, c, material);
        self.tri(a, c, d, material);
    }

    /// Axis-aligned box [min, max], all faces one material, normals
    /// wound outward (the tracer orients normals per-ray anyway).
    pub fn abox(&mut self, min: Vec3, max: Vec3, material: u16) {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let (a, b) = (min, max);
        self.quad(v(a.x, a.y, a.z), v(a.x, b.y, a.z), v(a.x, b.y, b.z), v(a.x, a.y, b.z), material);
        self.quad(v(b.x, a.y, a.z), v(b.x, a.y, b.z), v(b.x, b.y, b.z), v(b.x, b.y, a.z), material);
        self.quad(v(a.x, a.y, a.z), v(a.x, a.y, b.z), v(b.x, a.y, b.z), v(b.x, a.y, a.z), material);
        self.quad(v(a.x, b.y, a.z), v(b.x, b.y, a.z), v(b.x, b.y, b.z), v(a.x, b.y, b.z), material);
        self.quad(v(a.x, a.y, a.z), v(b.x, a.y, a.z), v(b.x, b.y, a.z), v(a.x, b.y, a.z), material);
        self.quad(v(a.x, a.y, b.z), v(a.x, b.y, b.z), v(b.x, b.y, b.z), v(b.x, a.y, b.z), material);
    }

    pub fn build(self) -> Mesh {
        let mut mesh = Mesh::with_surfaces_edges(
            self.positions,
            self.indices,
            self.tri_material,
            self.materials,
            self.tri_surface,
            self.tri_max_edge,
        );
        for (i, t) in self.thickness.iter().enumerate() {
            mesh.set_material_thickness(i as u16, *t);
        }
        mesh
    }
}

impl Mesh {
    pub fn new(
        positions: Vec<Vec3>,
        indices: Vec<[u32; 3]>,
        tri_material: Vec<u16>,
        materials: Vec<Material>,
    ) -> Self {
        let n = indices.len();
        Self::with_surfaces(positions, indices, tri_material, materials, vec![0; n])
    }

    /// `Mesh::new` with per-triangle surface ids (see
    /// `MeshBuilder::begin_surface`).
    pub fn with_surfaces(
        positions: Vec<Vec3>,
        indices: Vec<[u32; 3]>,
        tri_material: Vec<u16>,
        materials: Vec<Material>,
        tri_surface: Vec<u16>,
    ) -> Self {
        let n = indices.len();
        Self::with_surfaces_edges(
            positions,
            indices,
            tri_material,
            materials,
            tri_surface,
            vec![MAX_PRIM_EDGE; n],
        )
    }

    pub fn with_surfaces_edges(
        positions: Vec<Vec3>,
        indices: Vec<[u32; 3]>,
        tri_material: Vec<u16>,
        materials: Vec<Material>,
        tri_surface: Vec<u16>,
        tri_max_edge: Vec<f32>,
    ) -> Self {
        assert_eq!(indices.len(), tri_material.len());
        assert_eq!(indices.len(), tri_surface.len());
        assert_eq!(indices.len(), tri_max_edge.len());
        let thickness = materials.iter().map(own_thickness).collect();
        let mut mesh = Self {
            positions,
            indices,
            tri_material,
            materials,
            thickness,
            tri_surface,
            tri_max_edge,
            nodes: Vec::new(),
            nodes4: Vec::new(),
            tris4: Vec::new(),
            packed: Vec::new(),
        };
        mesh.build_bvh();
        mesh.build_bvh4();
        mesh
    }

    /// Price every crossing of `material` as a wall `thickness_m` thick
    /// (mass law, `Material::transmission_at`) instead of inferring the
    /// thickness from the geometry; 0 restores the inference. For levels
    /// whose walls are single planes (no back face to pair with), and for
    /// thin elements (glass: `REF_THICKNESS_M` = the material's own
    /// transmission, as given).
    pub fn set_material_thickness(&mut self, material: u16, thickness_m: f32) {
        let i = material as usize;
        if i < self.materials.len() {
            self.thickness.resize(self.materials.len(), 0.0);
            self.thickness[i] = thickness_m.max(0.0);
        }
    }

    /// The thickness override of `material`, if it has one.
    pub fn material_thickness(&self, material: u16) -> Option<f32> {
        self.thickness.get(material as usize).copied().filter(|&t| t > 0.0)
    }

    /// Stable surface id of a triangle (chain-key identity).
    pub fn tri_surface(&self, tri: u32) -> u16 {
        self.tri_surface[tri as usize]
    }

    pub fn tri_count(&self) -> usize {
        self.indices.len()
    }

    fn tri_verts(&self, tri: u32) -> (Vec3, Vec3, Vec3) {
        let [a, b, c] = self.indices[tri as usize];
        (
            self.positions[a as usize],
            self.positions[b as usize],
            self.positions[c as usize],
        )
    }

    fn build_bvh(&mut self) {
        self.nodes.clear();
        // Primitive list: original triangles, oversized ones tessellated.
        let mut prims: Vec<PackedTri> = Vec::with_capacity(self.indices.len());
        let mut work: Vec<(Vec3, Vec3, Vec3, u32)> = (0..self.indices.len() as u32)
            .map(|t| {
                let (a, b, c) = self.tri_verts(t);
                (a, b, c, t)
            })
            .collect();
        while let Some((a, b, c, t)) = work.pop() {
            let (lab, lbc, lca) =
                ((b - a).length(), (c - b).length(), (a - c).length());
            let longest = lab.max(lbc).max(lca);
            if longest > self.tri_max_edge[t as usize] {
                // split the longest edge at its midpoint
                if lab >= lbc && lab >= lca {
                    let m = (a + b) * 0.5;
                    work.push((a, m, c, t));
                    work.push((m, b, c, t));
                } else if lbc >= lca {
                    let m = (b + c) * 0.5;
                    work.push((a, b, m, t));
                    work.push((a, m, c, t));
                } else {
                    let m = (c + a) * 0.5;
                    work.push((a, b, m, t));
                    work.push((m, b, c, t));
                }
                continue;
            }
            prims.push(PackedTri {
                a,
                e1: b - a,
                e2: c - a,
                tri: t,
                material: self.tri_material[t as usize],
            });
        }
        if prims.is_empty() {
            self.packed = prims;
            return;
        }
        let n = prims.len();
        self.build_node(&mut prims, 0, n);
        self.packed = prims;
    }

    /// `nodes4` from `nodes`: each node takes its binary children, and
    /// while it has room the inner one with the largest surface opens
    /// into its two.
    fn build_bvh4(&mut self) {
        self.nodes4.clear();
        self.tris4.clear();
        if !self.nodes.is_empty() {
            self.collapse4(0);
        }
    }

    fn collapse4(&mut self, bin: u32) -> u32 {
        let leaf = |n: &BvhNode| n.a & LEAF_BIT != 0;
        let area = |n: &BvhNode| {
            let e = n.bmax - n.bmin;
            e.x * e.y + e.y * e.z + e.z * e.x
        };
        let mut kids: Vec<u32> = if leaf(&self.nodes[bin as usize]) {
            vec![bin]
        } else {
            vec![self.nodes[bin as usize].a, self.nodes[bin as usize].b]
        };
        while kids.len() < 4 {
            let open = kids
                .iter()
                .enumerate()
                .filter(|(_, &k)| !leaf(&self.nodes[k as usize]))
                .max_by(|(_, &x), (_, &y)| area(&self.nodes[x as usize]).total_cmp(&area(&self.nodes[y as usize])))
                .map(|(i, _)| i);
            let Some(i) = open else { break };
            let k = kids.remove(i);
            let n = &self.nodes[k as usize];
            kids.insert(i, n.b);
            kids.insert(i, n.a);
        }
        let idx = self.nodes4.len() as u32;
        self.nodes4.push(Node4 { lo: [[f32::MAX; 4]; 3], hi: [[f32::MIN; 4]; 3], child: [EMPTY4; 4] });
        for (slot, &k) in kids.iter().enumerate() {
            let (bmin, bmax, a, b) = {
                let n = &self.nodes[k as usize];
                (n.bmin, n.bmax, n.a, n.b)
            };
            let child = if a & LEAF_BIT != 0 {
                let start = (a & !LEAF_BIT) as usize;
                let mut t4 = Tri4 { a: [[0.0; 4]; 3], e1: [[0.0; 4]; 3], e2: [[0.0; 4]; 3], tri: [u32::MAX; 4] };
                for (j, pt) in self.packed[start..start + b as usize].iter().enumerate() {
                    for (axis, (pa, p1, p2)) in [(pt.a.x, pt.e1.x, pt.e2.x), (pt.a.y, pt.e1.y, pt.e2.y), (pt.a.z, pt.e1.z, pt.e2.z)].into_iter().enumerate() {
                        t4.a[axis][j] = pa;
                        t4.e1[axis][j] = p1;
                        t4.e2[axis][j] = p2;
                    }
                    t4.tri[j] = pt.tri;
                }
                self.tris4.push(t4);
                LEAF_BIT | (self.tris4.len() - 1) as u32
            } else {
                self.collapse4(k)
            };
            let n4 = &mut self.nodes4[idx as usize];
            for (axis, (lo, hi)) in [(bmin.x, bmax.x), (bmin.y, bmax.y), (bmin.z, bmax.z)].into_iter().enumerate() {
                n4.lo[axis][slot] = lo;
                n4.hi[axis][slot] = hi;
            }
            n4.child[slot] = child;
        }
        idx
    }

    /// Binned SAH split (16 bins on the widest centroid axis); falls back
    /// to a median split when SAH finds no paying cut. Tree quality is what
    /// keeps traversal cheap — see mesh_bench.
    fn build_node(&mut self, prims: &mut [PackedTri], start: usize, end: usize) -> u32 {
        const NBIN: usize = 16;
        let pbounds = |p: &PackedTri| {
            let (a, b, c) = (p.a, p.a + p.e1, p.a + p.e2);
            (a.min(b).min(c), a.max(b).max(c))
        };
        let pcentroid = |p: &PackedTri| p.a + (p.e1 + p.e2) * (1.0 / 3.0);
        let area = |lo: Vec3, hi: Vec3| {
            let e = (hi - lo).max(Vec3::new(0.0, 0.0, 0.0));
            2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
        };

        let mut bmin = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut bmax = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
        let mut cmin = bmin;
        let mut cmax = bmax;
        for t in &prims[start..end] {
            let (lo, hi) = pbounds(t);
            bmin = bmin.min(lo);
            bmax = bmax.max(hi);
            let c = pcentroid(t);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode { bmin, bmax, a: 0, b: 0 });

        let count = end - start;
        if count <= LEAF_SIZE {
            self.nodes[idx as usize].a = LEAF_BIT | start as u32;
            self.nodes[idx as usize].b = count as u32;
            return idx;
        }

        let cext = cmax - cmin;
        let axis = if cext.x >= cext.y && cext.x >= cext.z {
            0
        } else if cext.y >= cext.z {
            1
        } else {
            2
        };
        let cwidth = cext.get(axis);
        let mid = if cwidth < 1e-6 {
            start + count / 2 // all centroids coincide: arbitrary split
        } else {
            // bin by centroid, evaluate SAH cost at each of the 15 cuts
            let bin_of = |p: &PackedTri| {
                ((pcentroid(p).get(axis) - cmin.get(axis)) / cwidth * NBIN as f32)
                    .min(NBIN as f32 - 1.0) as usize
            };
            let mut bn = [(Vec3::new(f32::MAX, f32::MAX, f32::MAX), Vec3::new(f32::MIN, f32::MIN, f32::MIN), 0u32); NBIN];
            for t in &prims[start..end] {
                let k = bin_of(t);
                let (lo, hi) = pbounds(t);
                bn[k].0 = bn[k].0.min(lo);
                bn[k].1 = bn[k].1.max(hi);
                bn[k].2 += 1;
            }
            // sweep: prefix/suffix areas
            let mut right_cost = [0.0f32; NBIN];
            let mut acc_min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
            let mut acc_max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
            let mut acc_n = 0u32;
            for k in (1..NBIN).rev() {
                acc_min = acc_min.min(bn[k].0);
                acc_max = acc_max.max(bn[k].1);
                acc_n += bn[k].2;
                right_cost[k - 1] = if acc_n > 0 { area(acc_min, acc_max) * acc_n as f32 } else { 0.0 };
            }
            let mut best_cut = usize::MAX;
            let mut best_cost = f32::MAX;
            acc_min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
            acc_max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
            acc_n = 0;
            for k in 0..NBIN - 1 {
                acc_min = acc_min.min(bn[k].0);
                acc_max = acc_max.max(bn[k].1);
                acc_n += bn[k].2;
                if acc_n == 0 || acc_n == count as u32 {
                    continue;
                }
                let cost = area(acc_min, acc_max) * acc_n as f32 + right_cost[k];
                if cost < best_cost {
                    best_cost = cost;
                    best_cut = k;
                }
            }
            if best_cut == usize::MAX {
                start + count / 2
            } else {
                // stable two-pointer partition by bin
                let slice = &mut prims[start..end];
                let mut i = 0usize;
                let mut j = slice.len();
                while i < j {
                    if bin_of(&slice[i]) <= best_cut {
                        i += 1;
                    } else {
                        j -= 1;
                        slice.swap(i, j);
                    }
                }
                start + i
            }
        };
        let mid = mid.clamp(start + 1, end - 1);

        let left = self.build_node(prims, start, mid);
        let right = self.build_node(prims, mid, end);
        self.nodes[idx as usize].a = left;
        self.nodes[idx as usize].b = right;
        idx
    }

    /// Slab test returning the entry distance (0 if starting inside).
    #[inline(always)]
    fn ray_aabb(bmin: Vec3, bmax: Vec3, o: Vec3, inv_d: Vec3, tmax: f32) -> Option<f32> {
        // slabs without branches: entry and exit per axis (a NaN, 0·∞ on a
        // face the ray runs in, is no bound: f32::max/min skip it), the
        // test once at the end — t0 only rises and t1 only falls
        #[inline(always)]
        fn slab(lo: f32, hi: f32, o: f32, inv: f32) -> (f32, f32) {
            let (a, b) = ((lo - o) * inv, (hi - o) * inv);
            if a > b {
                (b, a)
            } else {
                (a, b)
            }
        }
        let (ax, bx) = slab(bmin.x, bmax.x, o.x, inv_d.x);
        let (ay, by) = slab(bmin.y, bmax.y, o.y, inv_d.y);
        let (az, bz) = slab(bmin.z, bmax.z, o.z, inv_d.z);
        let t0 = 0.0f32.max(ax).max(ay).max(az);
        let t1 = tmax.min(bx).min(by).min(bz);
        (t0 <= t1).then_some(t0)
    }

    /// Möller–Trumbore, both faces. Returns t. (Brute-force reference for
    /// the BVH equivalence test.)
    #[cfg(test)]
    fn ray_tri(&self, tri: u32, o: Vec3, d: Vec3) -> Option<f32> {
        let (a, b, c) = self.tri_verts(tri);
        Self::ray_tri_packed(a, b - a, c - a, o, d)
    }

    #[inline(always)]
    fn ray_tri_packed(a: Vec3, e1: Vec3, e2: Vec3, o: Vec3, d: Vec3) -> Option<f32> {
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-9 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - a;
        let u = s.dot(p) * inv;
        if !(-1e-6..=1.0 + 1e-6).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            return None;
        }
        let t = e2.dot(q) * inv;
        (t > 1e-5).then_some(t)
    }

    /// `ray_tri_packed` on a leaf's four triangles at once (the same
    /// arithmetic per lane); f32::MAX where a lane is not met.
    #[inline(always)]
    fn ray_tri4(l: &Tri4, o: [f32; 3], d: [f32; 3]) -> [f32; 4] {
        let mut out = [f32::MAX; 4];
        for k in 0..4 {
            let (e1, e2) = ([l.e1[0][k], l.e1[1][k], l.e1[2][k]], [l.e2[0][k], l.e2[1][k], l.e2[2][k]]);
            let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
            let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
            let inv = 1.0 / det;
            let sv = [o[0] - l.a[0][k], o[1] - l.a[1][k], o[2] - l.a[2][k]];
            let u = (sv[0] * p[0] + sv[1] * p[1] + sv[2] * p[2]) * inv;
            let q = [sv[1] * e1[2] - sv[2] * e1[1], sv[2] * e1[0] - sv[0] * e1[2], sv[0] * e1[1] - sv[1] * e1[0]];
            let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
            let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
            let ok = (det.abs() >= 1e-9) & (u >= -1e-6) & (u <= 1.0 + 1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t > 1e-5);
            out[k] = if ok { t } else { f32::MAX };
        }
        out
    }

    pub fn tri_normal(&self, tri: u32) -> Vec3 {
        let (a, b, c) = self.tri_verts(tri);
        (b - a).cross(c - a).normalize()
    }

    /// GPU flatten (C6d): the BVH exactly as traversal sees it — nodes in
    /// storage order (leaf when `a & GPU_LEAF_BIT`; prims start at
    /// `a & !GPU_LEAF_BIT`, count `b`; internal: `a`/`b` are child
    /// indices), then packed prims as (vertex a, edges e1/e2, material
    /// index). A GPU kernel walking this layout replays `raycast`.
    pub const GPU_LEAF_BIT: u32 = LEAF_BIT;

    pub fn visit_bvh(
        &self,
        node: &mut dyn FnMut(Vec3, Vec3, u32, u32),
        prim: &mut dyn FnMut(Vec3, Vec3, Vec3, u16, u16),
    ) {
        for n in &self.nodes {
            node(n.bmin, n.bmax, n.a, n.b);
        }
        for p in &self.packed {
            prim(p.a, p.e1, p.e2, p.material, self.tri_surface[p.tri as usize]);
        }
    }

    /// Nearest hit along a normalized ray. Also see `AcousticGeometry`.
    pub fn raycast(&self, o: Vec3, d: Vec3) -> Option<(f32, u32)> {
        self.raycast_within(o, d, f32::MAX)
    }

    /// Nearest hit along a normalized ray closer than `t_max` — what
    /// `raycast` returns when its hit is that close, None otherwise; the
    /// tree beyond `t_max` is never entered (a probe asking only what lies
    /// within half a metre walks a few nodes, not the level's).
    pub fn raycast_within(&self, o: Vec3, d: Vec3, t_max: f32) -> Option<(f32, u32)> {
        if self.nodes4.is_empty() {
            return None;
        }
        let inv = [1.0 / d.x, 1.0 / d.y, 1.0 / d.z];
        let oo = [o.x, o.y, o.z];
        let (mut best, mut best_tri) = (t_max, u32::MAX);
        // Ordered traversal: (child, entry distance), nearer children
        // popped first so `best` shrinks early and culls the far ones.
        let mut stack = [(0u32, 0.0f32); 256];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (r, t_enter) = stack[sp];
            if t_enter >= best {
                continue;
            }
            if r & LEAF_BIT != 0 {
                let l = &self.tris4[(r & !LEAF_BIT) as usize];
                let t = Self::ray_tri4(l, oo, [d.x, d.y, d.z]);
                for k in 0..4 {
                    // the nearest; of two at once the lower id, however
                    // the tree is laid out
                    if t[k] < best || (t[k] == best && t[k] < f32::MAX && l.tri[k] < best_tri) {
                        best = t[k];
                        best_tri = l.tri[k];
                    }
                }
                continue;
            }
            let n = &self.nodes4[r as usize];
            // the four slabs at once, as `ray_aabb` (a NaN, 0·∞ on a face
            // the ray runs in, is no bound)
            let mut t0 = [0.0f32; 4];
            let mut t1 = [best; 4];
            for axis in 0..3 {
                for k in 0..4 {
                    let a = (n.lo[axis][k] - oo[axis]) * inv[axis];
                    let b = (n.hi[axis][k] - oo[axis]) * inv[axis];
                    let (near, far) = if a > b { (b, a) } else { (a, b) };
                    t0[k] = t0[k].max(near);
                    t1[k] = t1[k].min(far);
                }
            }
            // the children met, far to near onto the stack
            let mut met = [(0.0f32, 0u32); 4];
            let mut m = 0;
            for k in 0..4 {
                if n.child[k] != EMPTY4 && t0[k] <= t1[k] {
                    let mut j = m;
                    while j > 0 && met[j - 1].0 < t0[k] {
                        met[j] = met[j - 1];
                        j -= 1;
                    }
                    met[j] = (t0[k], n.child[k]);
                    m += 1;
                }
            }
            for &(t, c) in &met[..m] {
                stack[sp] = (c, t);
                sp += 1;
            }
        }
        (best_tri != u32::MAX && best < t_max).then_some((best, best_tri))
    }

    /// Every crossing of segment a→b strictly between its endpoints,
    /// sorted by t — the transmission query (each hit is a surface the
    /// sound must pass through). `out` is reused by callers.
    pub fn segment_hits(&self, a: Vec3, b: Vec3, out: &mut Vec<SegHit>) {
        self.segment_hits_after(a, b, 1e-4, out);
    }

    /// `segment_hits` counting crossings from `t_lo` (a share of the
    /// segment) on: endpoints on a surface (a bend point, a mirror) need
    /// the default margin; a start in free space (`World::transmission_free`)
    /// none worth the name.
    pub fn segment_hits_after(&self, a: Vec3, b: Vec3, t_lo: f32, out: &mut Vec<SegHit>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let d = b - a;
        let len = d.length();
        if len < 1e-6 {
            return;
        }
        let dn = d * (1.0 / len);
        let inv_d = Vec3::new(1.0 / dn.x, 1.0 / dn.y, 1.0 / dn.z);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if Self::ray_aabb(node.bmin, node.bmax, a, inv_d, len).is_none() {
                continue;
            }
            if node.a & LEAF_BIT != 0 {
                let start = (node.a & !LEAF_BIT) as usize;
                for pt in &self.packed[start..start + node.b as usize] {
                    if let Some(t) = Self::ray_tri_packed(pt.a, pt.e1, pt.e2, a, dn) {
                        let tt = t / len;
                        if tt > t_lo && tt < 1.0 - 1e-4 {
                            out.push(SegHit { t: tt, tri: pt.tri, material: pt.material });
                        }
                    }
                }
            } else {
                stack[sp] = node.a;
                stack[sp + 1] = node.b;
                sp += 2;
            }
        }
        out.sort_by(|x, y| x.t.total_cmp(&y.t));
        // Same-t dedup: a crossing on the shared edge/diagonal of coplanar
        // triangles is ONE physical surface, not two. Within a cluster the
        // LOWEST surface id wins — adjacent rooms author a shared wall
        // twice with different materials, and the two triangles' float t
        // order flips with sub-ulp ray noise (and between CPU and GPU),
        // so "smallest t" would make the paid material nondeterministic.
        let tol = 1e-4 / len.max(1.0);
        let mut w = 0usize;
        for i in 0..out.len() {
            if w > 0 && (out[i].t - out[w - 1].t).abs() < tol {
                if self.tri_surface(out[i].tri) < self.tri_surface(out[w - 1].tri) {
                    // keep the cluster's anchor t, take the winner's identity
                    out[w - 1].tri = out[i].tri;
                    out[w - 1].material = out[i].material;
                }
            } else {
                out[w] = out[i];
                w += 1;
            }
        }
        out.truncate(w);
    }
}

impl AcousticGeometry for Mesh {
    fn raycast_hit(&self, p: Vec3, d: Vec3) -> Option<GeomHit> {
        let (t, tri) = self.raycast(p, d)?;
        let mut normal = self.tri_normal(tri);
        if normal.dot(d) > 0.0 {
            normal = normal * -1.0; // orient against the ray
        }
        Some(GeomHit {
            t,
            normal,
            material: self.materials[self.tri_material[tri as usize] as usize],
        })
    }
}

// ------------------------------------------------- diffraction edges

/// A candidate diffraction edge (sharp crease or boundary), with an
/// importance score for budgeted selection.
#[derive(Clone, Copy)]
pub struct DiffractionEdge {
    pub a: Vec3,
    pub b: Vec3,
    /// Static perceptual importance: edge length × how sharp the crease
    /// is (a 90° building corner ranks above a 20° facade kink). Runtime
    /// ranking multiplies in source/listener proximity.
    pub importance: f32,
}

/// Extract diffraction edges: every mesh edge whose two faces meet at a
/// dihedral angle ≥ `min_dihedral_deg`, plus boundary edges (single
/// face). Vertex positions are matched exactly (MeshBuilder dedups).
pub fn extract_edges(mesh: &Mesh, min_dihedral_deg: f32) -> Vec<DiffractionEdge> {
    use std::collections::HashMap;
    let mut by_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (ti, idx) in mesh.indices.iter().enumerate() {
        for k in 0..3 {
            let (i, j) = (idx[k], idx[(k + 1) % 3]);
            let key = (i.min(j), i.max(j));
            by_edge.entry(key).or_default().push(ti as u32);
        }
    }
    let mut edges = Vec::new();
    for ((i, j), tris) in by_edge {
        let a = mesh.positions[i as usize];
        let b = mesh.positions[j as usize];
        let len = (b - a).length();
        if len < 1e-4 {
            continue;
        }
        let sharpness = match tris.as_slice() {
            [_] => 1.0, // boundary edge: maximally exposed
            [t0, t1] => {
                let n0 = mesh.tri_normal(*t0);
                let n1 = mesh.tri_normal(*t1);
                let angle = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
                if angle < min_dihedral_deg {
                    continue; // near-coplanar: not a diffracting crease
                }
                angle / 180.0
            }
            _ => continue, // non-manifold junction: skip
        };
        edges.push(DiffractionEdge { a, b, importance: len * sharpness });
    }
    edges
}

/// The perceptual budget: keep the `max` most important edges. This is
/// what keeps arbitrary geometry real-time on any tier — dense meshes
/// degrade by dropping short/shallow creases first, never by breaking.
pub fn budget_edges(mut edges: Vec<DiffractionEdge>, max: usize) -> Vec<DiffractionEdge> {
    edges.sort_by(|x, y| y.importance.total_cmp(&x.importance));
    edges.truncate(max);
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn box_mesh(size: Vec3) -> Mesh {
        let mut mb = MeshBuilder::new();
        let m = mb.material(Material::CONCRETE);
        mb.abox(Vec3::new(0.0, 0.0, 0.0), size, m);
        mb.build()
    }

    #[test]
    fn bvh_raycast_matches_brute_force() {
        // random triangle soup
        let mut rng = Rng::new(7);
        let mut mb = MeshBuilder::new();
        let m = mb.material(Material::CONCRETE);
        for _ in 0..200 {
            let base = Vec3::new(
                rng.next_f32() * 20.0,
                rng.next_f32() * 20.0,
                rng.next_f32() * 20.0,
            );
            mb.tri(
                base,
                base + rng.unit_sphere() * 2.0,
                base + rng.unit_sphere() * 2.0,
                m,
            );
        }
        let mesh = mb.build();
        for _ in 0..500 {
            let o = Vec3::new(
                rng.next_f32() * 20.0,
                rng.next_f32() * 20.0,
                rng.next_f32() * 20.0,
            );
            let d = rng.unit_sphere();
            let bvh = mesh.raycast(o, d);
            let brute = (0..mesh.tri_count() as u32)
                .filter_map(|t| mesh.ray_tri(t, o, d).map(|tt| (tt, t)))
                .min_by(|x, y| x.0.total_cmp(&y.0));
            match (bvh, brute) {
                (Some((tb, _)), Some((tr, _))) => {
                    assert!((tb - tr).abs() < 1e-4, "bvh {tb} vs brute {tr}")
                }
                (None, None) => {}
                other => panic!("bvh/brute disagree: {other:?}"),
            }
        }
    }

    #[test]
    fn box_mesh_traces_like_shoebox() {
        use crate::scene::Shoebox;
        use crate::tracer::{estimate_reverb, trace, Echogram};
        let size = Vec3::new(8.0, 6.0, 3.0);
        let walls = [Material::CONCRETE; 6];
        let sbox = Shoebox::new(size, walls);
        let mesh = box_mesh(size);
        let src = Vec3::new(2.0, 3.0, 1.5);
        let lis = Vec3::new(6.0, 2.0, 1.6);

        let mut rng = Rng::new(42);
        let mut e_box = Echogram::new();
        trace(&sbox, src, lis, 8192, [1.0; 3], &mut rng, &mut e_box);
        let mut rng = Rng::new(42);
        let mut e_mesh = Echogram::new();
        trace(&mesh, src, lis, 8192, [1.0; 3], &mut rng, &mut e_mesh);

        let rb = estimate_reverb(&e_box);
        let rm = estimate_reverb(&e_mesh);
        for b in 0..3 {
            let ratio = rm.rt60[b] / rb.rt60[b];
            assert!(
                (0.8..1.25).contains(&ratio),
                "band {b}: mesh rt60 {} vs shoebox {}",
                rm.rt60[b],
                rb.rt60[b]
            );
            let lr = rm.level[b] / rb.level[b].max(1e-9);
            assert!((0.7..1.4).contains(&lr), "band {b}: level ratio {lr}");
        }
    }

    #[test]
    fn segment_hits_counts_wall_crossings() {
        let mesh = box_mesh(Vec3::new(4.0, 4.0, 3.0));
        let mut hits = Vec::new();
        // through the whole box: enter + exit
        mesh.segment_hits(Vec3::new(-2.0, 2.0, 1.5), Vec3::new(6.0, 2.0, 1.5), &mut hits);
        assert_eq!(hits.len(), 2, "expected enter+exit");
        assert!(hits[0].t < hits[1].t);
        // endpoint inside: only the entry wall
        mesh.segment_hits(Vec3::new(-2.0, 2.0, 1.5), Vec3::new(2.0, 2.0, 1.5), &mut hits);
        assert_eq!(hits.len(), 1);
        // fully inside: nothing
        mesh.segment_hits(Vec3::new(1.0, 2.0, 1.5), Vec3::new(3.0, 2.0, 1.5), &mut hits);
        assert_eq!(hits.len(), 0);
    }

    #[test]
    fn box_has_twelve_sharp_edges_and_budget_ranks() {
        let mesh = box_mesh(Vec3::new(8.0, 6.0, 3.0));
        let edges = extract_edges(&mesh, 40.0);
        assert_eq!(edges.len(), 12, "a box has 12 creases");
        let top = budget_edges(edges, 4);
        assert_eq!(top.len(), 4);
        // the 4 most important edges of an 8×6×3 box are the 8 m ones
        for e in &top {
            assert!((e.b - e.a).length() > 5.9, "budget kept a short edge");
        }
    }
}
