//! Engine v3 on the GPU (ENGINE_V3.md V3.3, kernel K5): the listener
//! walk of both ray families — diffraction bends included — as
//! `shaders/v3_walk.wgsl`, one thread per ray, contributions binned on
//! the device exactly as v3.rs `deposit` bins them (64-bit fixed-point
//! accumulators, resolved to f32 by a second pass). The CPU keeps the
//! direct and edge paths, the EMA and the field construction
//! (`omg_core::v3::Tracer::trace_walked`); this host turns a flat
//! `WalkJob` into a `Walked`.
//!
//! Two ways to run it: `walk` (synchronous: dispatch, wait, read back —
//! tests, offline) and `submit` + `poll` (one job in flight; its result
//! is collected on a later tick without ever blocking — what the app's
//! walker does, the same one-tick-late contract as the web driver).

use crate::layout::{flatten_mesh, GpuBvhNode};
use omg_core::mesh::Mesh;
use omg_core::v3::fold::{
    decode_debug, output_words, portal_words, slice_word, Walk, WalkJob, Walked, DEBUG_WORDS, DEP_WORDS, MAX_APERTURES,
    MAX_EDGES, MAX_PANELS, MAX_POCKETS, MAX_SCENE_WORDS, MAX_SOURCES,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// Words per probe record (v3_walk.wgsl PROBE_WORDS).
const PROBE_WORDS: usize = 20;

/// One probe answer: (transmission, raycast t (≥ 3e38 = miss), normal,
/// in_earth(a), crosses_earth(a, b), nearest edge (t, distance)).
pub type ProbeResult = ([f32; 3], f32, [f32; 3], bool, bool, Option<(f32, f32)>);

struct InFlight {
    ids: Vec<u32>,
    epoch: u32,
    listener: omg_core::vec3::Vec3,
    out_words: usize,
    passes: u32,
    out_bytes: u64,
    dbg_bytes: u64,
    /// Portals: the job's masks, and the deposits it may leave.
    masks: Vec<u64>,
    cap: usize,
    /// map_async callbacks still outstanding (0 = all mapped).
    pending: Arc<AtomicU32>,
    t0: Instant,
}

/// Timestamp queries around the walk's compute pass.
struct Timing {
    set: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f32,
}

pub struct GpuV3Tracer {
    timing: Option<Timing>,
    /// The last walk's own GPU time (its dispatches' sum, from GPU
    /// timestamps; 0 without them), and its longest single dispatch.
    pub gpu_ms: f32,
    pub gpu_max_ms: f32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    walk_pipe: wgpu::ComputePipeline,
    resolve_pipe: wgpu::ComputePipeline,
    connect_pipe: wgpu::ComputePipeline,
    probe_pipe: wgpu::ComputePipeline,
    nodes: wgpu::Buffer,
    prims: wgpu::Buffer,
    mats: wgpu::Buffer,
    /// The mesh's diffraction edges and their search grid
    /// (`EdgeSet::flat`, binding 8), and how many edges: a job's filled
    /// mask must cover exactly these.
    edges: wgpu::Buffer,
    pub n_edges: u32,
    job: wgpu::Buffer,
    scene: wgpu::Buffer,
    /// The fixed-point bins, then (portals) the deposits at openings —
    /// grown to a job's cap; `acc_bytes` its size.
    acc: wgpu::Buffer,
    acc_bytes: u64,
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    /// The deposits read back (grown as needed).
    pread: wgpu::Buffer,
    pread_bytes: u64,
    dbg: wgpu::Buffer,
    dbg_read: wgpu::Buffer,
    dbg_words: usize,
    walk_bind: wgpu::BindGroup,
    resolve_bind: wgpu::BindGroup,
    connect_bind: wgpu::BindGroup,
    flight: Option<InFlight>,
    /// Wall-clock of the last walk: dispatch to readback (sync), or
    /// submit to the poll that found it done (async — an upper bound).
    pub last_ms: f32,
    /// A live walk (`WalkJob::live`): several short dispatches, each
    /// lasting its rays' few segments. Else every ray is walked whole in
    /// one dispatch, as the CPU does.
    pub sliced: bool,
    /// The walk queues its connections to sources for the `connect` pass
    /// (`WalkJob::whole`/`live`; the default) — false: each priced where it
    /// is made (the same sums: tests compare the two).
    pub defer: bool,
    /// The share of GPU time a walk may take (0: none asked — the passes
    /// go out at once). Set on a thread of its own: `submit` then waits
    /// between passes (see `yield_after_pass`).
    pub pace: f32,
    /// What a pass's wait holds besides the walk's own GPU time (seconds):
    /// the driver's round trip and the dispatch's setup — idle GPU time,
    /// not the walk's share. With GPU timestamps, the lowest seen of a
    /// walk's waits less its GPU time per pass; without, an empty
    /// submission's round trip, probed every `LATENCY_PROBE` walks.
    latency: Option<f32>,
    walks: u32,
    /// The walk's pass waits so far (seconds).
    waited: f32,
}

/// Most dispatches one sliced walk takes.
const MAX_PASSES: u32 = 16;
/// Walks between two probes of the driver's round trip.
const LATENCY_PROBE: u32 = 16;

struct MeshBufs {
    nodes: wgpu::Buffer,
    prims: wgpu::Buffer,
    mats: wgpu::Buffer,
    edges: wgpu::Buffer,
    n_edges: u32,
}

impl GpuV3Tracer {
    /// None when no usable adapter exists — callers keep the CPU walk.
    /// An empty mesh (free field) is fine: one never-hit dummy node.
    pub fn new(mesh: &Mesh) -> Option<Self> {
        pollster::block_on(Self::new_async(mesh))
    }

    async fn new_async(mesh: &Mesh) -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .ok()?;
        // GPU timestamps where the adapter has them: the walk's own time
        let stamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("omg-gpu-v3"),
                required_features: if stamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
                ..Default::default()
            })
            .await
            .ok()?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v3_walk"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/v3_walk.wgsl").into()),
        });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (walk_pipe, resolve_pipe, probe_pipe, connect_pipe) = (pipe("walk"), pipe("resolve"), pipe("probe"), pipe("connect"));

        let es = omg_core::v3::EdgeSet::build(mesh);
        let MeshBufs { nodes, prims, mats, edges, n_edges } = Self::mesh_bufs(&device, mesh, &es.flat(), es.edges.len() as u32);
        use wgpu::BufferUsages as U;
        let buf = |label: &str, bytes: usize, usage: U| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let job = buf("v3-job", core::mem::size_of::<crate::layout::GpuV3Job>(), U::UNIFORM | U::COPY_DST);
        let scene = buf("v3-scene", MAX_SCENE_WORDS * 4, U::STORAGE | U::COPY_DST);
        let out_bytes = output_words(MAX_SOURCES) * 4;
        // the bins, and the deposits' count (portals: the deposits after,
        // the buffer grown to a job's cap)
        let acc = buf("v3-acc", out_bytes * 2 + 16, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let out = buf("v3-out", out_bytes, U::STORAGE | U::COPY_SRC);
        let read = buf("v3-read", out_bytes + 16, U::MAP_READ | U::COPY_DST);
        let pread = buf("v3-portal-read", 16, U::MAP_READ | U::COPY_DST);
        let dbg_words = DEBUG_WORDS;
        let dbg = buf("v3-dbg", dbg_words * 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let dbg_read = buf("v3-dbg-read", dbg_words * 4, U::MAP_READ | U::COPY_DST);
        let walk_bind = Self::bind(
            &device,
            &walk_pipe,
            &[(0, &job), (1, &nodes), (2, &prims), (3, &mats), (4, &scene), (5, &acc), (7, &dbg), (8, &edges)],
        );
        let resolve_bind = Self::bind(&device, &resolve_pipe, &[(0, &job), (4, &scene), (5, &acc), (6, &out)]);
        let connect_bind = Self::bind(
            &device,
            &connect_pipe,
            &[(0, &job), (1, &nodes), (2, &prims), (3, &mats), (4, &scene), (5, &acc), (7, &dbg)],
        );
        let timing = stamps.then(|| Timing {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("v3-time"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * MAX_PASSES,
            }),
            resolved: buf("v3-time", 16 * MAX_PASSES as usize, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buf("v3-time-read", 16 * MAX_PASSES as usize, U::MAP_READ | U::COPY_DST),
            period_ns: queue.get_timestamp_period(),
        });
        Some(Self {
            timing,
            gpu_ms: 0.0,
            gpu_max_ms: 0.0,
            device,
            queue,
            walk_pipe,
            connect_pipe,
            resolve_pipe,
            probe_pipe,
            nodes,
            prims,
            mats,
            edges,
            n_edges,
            job,
            scene,
            acc,
            acc_bytes: (out_bytes * 2 + 16) as u64,
            out,
            read,
            pread,
            pread_bytes: 16,
            dbg,
            dbg_read,
            dbg_words,
            walk_bind,
            resolve_bind,
            connect_bind,
            flight: None,
            last_ms: 0.0,
            sliced: false,
            defer: true,
            pace: 0.0,
            latency: None,
            walks: 0,
            waited: 0.0,
        })
    }

    /// The mesh as the walk reads it: its BVH, triangles, materials and
    /// diffraction edges in storage buffers.
    fn mesh_bufs(device: &wgpu::Device, mesh: &Mesh, edges_flat: &[u32], n_edges: u32) -> MeshBufs {
        let (mut nodes, mut prims, mut mats) = flatten_mesh(mesh);
        if nodes.is_empty() {
            // free field: a leaf with no prims whose box nothing enters
            nodes.push(GpuBvhNode { bmin: [1e30; 3], a: 0x8000_0000, bmax: [-1e30; 3], b: 0 });
        }
        if prims.is_empty() {
            prims.push(bytemuck::Zeroable::zeroed());
        }
        if mats.is_empty() {
            mats.push(bytemuck::Zeroable::zeroed());
        }
        let static_buf = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        MeshBufs {
            edges: static_buf("v3-edges", bytemuck::cast_slice(edges_flat)),
            nodes: static_buf("v3-nodes", bytemuck::cast_slice(&nodes)),
            prims: static_buf("v3-prims", bytemuck::cast_slice(&prims)),
            mats: static_buf("v3-mats", bytemuck::cast_slice(&mats)),
            n_edges,
        }
    }

    /// Walk a new mesh (the level's geometry changed while it plays): its
    /// buffers made on this device and bound, the device, queue and
    /// compiled pipelines kept — making those again is what a new tracer
    /// costs (~0.1–0.4 s: a game moving walls stalled its simulation on
    /// it). A walk in flight, over the old mesh, is finished and dropped.
    /// `edges_flat`: the tracer's edge set of `mesh`, flattened
    /// (`EdgeSet::flat`), and its edge count.
    pub fn set_mesh(&mut self, mesh: &Mesh, edges_flat: &[u32], n_edges: u32) {
        if self.flight.is_some() {
            self.poll(true);
        }
        let MeshBufs { nodes, prims, mats, edges, n_edges } = Self::mesh_bufs(&self.device, mesh, edges_flat, n_edges);
        (self.nodes, self.prims, self.mats, self.edges, self.n_edges) = (nodes, prims, mats, edges, n_edges);
        self.rebind();
    }

    fn bind(device: &wgpu::Device, pipe: &wgpu::ComputePipeline, bufs: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("v3"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    fn fits(job: &WalkJob, n_edges: u32) -> bool {
        (job.n_edges() == 0 || job.n_edges() == n_edges as usize)
            && job.n_sources() <= MAX_SOURCES
            && job.n_panels() <= MAX_PANELS
            && job.n_pockets() <= MAX_POCKETS
            && job.n_edges() <= MAX_EDGES
            && job.scene().len() <= MAX_SCENE_WORDS
            && job.n_apertures() <= MAX_APERTURES
            && job.n_rays() > 0
    }

    /// Bind the walk's and the resolve's buffers as they are now.
    fn rebind(&mut self) {
        self.walk_bind = Self::bind(
            &self.device,
            &self.walk_pipe,
            &[
                (0, &self.job),
                (1, &self.nodes),
                (2, &self.prims),
                (3, &self.mats),
                (4, &self.scene),
                (5, &self.acc),
                (7, &self.dbg),
                (8, &self.edges),
            ],
        );
        self.resolve_bind = Self::bind(&self.device, &self.resolve_pipe, &[(0, &self.job), (4, &self.scene), (5, &self.acc), (6, &self.out)]);
        self.connect_bind = Self::bind(
            &self.device,
            &self.connect_pipe,
            &[(0, &self.job), (1, &self.nodes), (2, &self.prims), (3, &self.mats), (4, &self.scene), (5, &self.acc), (7, &self.dbg)],
        );
    }

    /// Queue one walk (job upload, clear, walk, resolve, copy, map) —
    /// `sliced`: as the live plan's dispatches (`WalkJob::live`), separate
    /// submissions (the GPU can run other work between them). False when
    /// the job exceeds the buffers or one is still in flight.
    pub fn submit(&mut self, job: &WalkJob) -> bool {
        if self.flight.is_some() || !Self::fits(job, self.n_edges) {
            return false;
        }
        let ns = job.n_sources();
        let debug = job.debug();
        let live = self.sliced.then(|| job.live(MAX_PASSES));
        // a whole walk: the debug records, then the connections' queue
        let plan = live.clone().unwrap_or_else(|| job.whole());
        let need = plan.state_words;
        if need > self.dbg_words {
            let words = need.next_power_of_two();
            use wgpu::BufferUsages as U;
            let mk = |label: &str, usage| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: (words * 4) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.dbg = mk("v3-dbg", U::STORAGE | U::COPY_SRC | U::COPY_DST);
            self.dbg_read = mk("v3-dbg-read", U::MAP_READ | U::COPY_DST);
            self.dbg_words = words;
            self.rebind();
        }
        // portals: the bins, the deposits' count and the deposits
        let cap = job.portal_cap();
        let acc_need = ((2 * output_words(ns) + portal_words(cap)) * 4) as u64;
        if acc_need > self.acc_bytes {
            let bytes = acc_need.next_power_of_two();
            self.acc = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("v3-acc"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.acc_bytes = bytes;
            self.rebind();
        }
        let (mut header, passes) = (plan.header.clone(), plan.passes);
        if !self.defer {
            header[41] = 0;
        }
        let conn_cap = header[41];
        let out_words = output_words(ns);
        if !job.scene().is_empty() {
            self.queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(job.scene()));
        }
        let out_bytes = (out_words * 4) as u64;
        let dbg_bytes = if debug { (job.n_early() as usize * DEBUG_WORDS * 4) as u64 } else { 0 };
        self.waited = 0.0;
        if self.pace > 0.0 && self.timing.is_none() && self.walks % LATENCY_PROBE == 0 {
            self.probe_latency();
        }
        self.walks = self.walks.wrapping_add(1);
        for pass in 0..passes {
            if live.is_some() {
                header[36] = slice_word(pass);
            }
            self.queue.write_buffer(&self.job, 0, bytemuck::cast_slice(&header));
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v3") });
            if pass == 0 {
                enc.clear_buffer(&self.acc, 0, Some(out_bytes * 2 + if cap > 0 { 16 } else { 0 }));
                if dbg_bytes > 0 {
                    enc.clear_buffer(&self.dbg, 0, Some(dbg_bytes));
                }
            }
            // the connections' counter (after the portal deposits')
            enc.clear_buffer(&self.acc, out_bytes * 2 + 4, Some(4));
            let last = pass + 1 == passes;
            {
                let timestamp_writes = self.timing.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.set,
                    beginning_of_pass_write_index: Some(2 * pass),
                    end_of_pass_write_index: Some(2 * pass + 1),
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("v3"), timestamp_writes });
                cp.set_pipeline(&self.walk_pipe);
                cp.set_bind_group(0, &self.walk_bind, &[]);
                cp.dispatch_workgroups(job.n_rays().div_ceil(64), 1, 1);
                if conn_cap > 0 {
                    cp.set_pipeline(&self.connect_pipe);
                    cp.set_bind_group(0, &self.connect_bind, &[]);
                    cp.dispatch_workgroups(conn_cap.div_ceil(64), 1, 1);
                }
                if last {
                    cp.set_pipeline(&self.resolve_pipe);
                    cp.set_bind_group(0, &self.resolve_bind, &[]);
                    cp.dispatch_workgroups((out_words as u32).div_ceil(64), 1, 1);
                }
            }
            if last {
                enc.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, out_bytes);
                if cap > 0 {
                    // the deposits' count, after the bins (the deposits
                    // themselves once it is known: `poll`)
                    enc.copy_buffer_to_buffer(&self.acc, out_bytes * 2, &self.read, out_bytes, 16);
                }
                if dbg_bytes > 0 {
                    enc.copy_buffer_to_buffer(&self.dbg, 0, &self.dbg_read, 0, dbg_bytes);
                }
                if let Some(t) = &self.timing {
                    enc.resolve_query_set(&t.set, 0..2 * passes, &t.resolved, 0);
                    enc.copy_buffer_to_buffer(&t.resolved, 0, &t.read, 0, 16 * passes as u64);
                }
            }
            self.queue.submit([enc.finish()]);
            if self.pace > 0.0 {
                self.yield_after_pass();
            }
        }
        let maps = 1 + (dbg_bytes > 0) as u32 + self.timing.is_some() as u32;
        let pending = Arc::new(AtomicU32::new(maps));
        if let Some(t) = &self.timing {
            let p = pending.clone();
            t.read.slice(..16 * passes as u64).map_async(wgpu::MapMode::Read, move |r| {
                let _ = r; // aborted only when the tracer goes away mid-walk
                p.fetch_sub(1, Ordering::AcqRel);
            });
        }
        let p = pending.clone();
        let read_bytes = out_bytes + if cap > 0 { 16 } else { 0 };
        self.read.slice(..read_bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = r; // aborted only when the tracer goes away mid-walk
            p.fetch_sub(1, Ordering::AcqRel);
        });
        if dbg_bytes > 0 {
            let p = pending.clone();
            self.dbg_read.slice(..dbg_bytes).map_async(wgpu::MapMode::Read, move |r| {
                let _ = r; // aborted only when the tracer goes away mid-walk
                p.fetch_sub(1, Ordering::AcqRel);
            });
        }
        self.flight = Some(InFlight {
            ids: job.ids.clone(),
            epoch: job.epoch,
            listener: job.listener,
            out_words,
            passes,
            out_bytes,
            dbg_bytes,
            masks: job.masks.clone(),
            cap,
            pending,
            t0: Instant::now(),
        });
        true
    }

    /// The last walk's (GPU time summed over its dispatches, its longest
    /// dispatch): GPU timestamps where they exist, else wall-clock.
    pub fn time_stats(&self) -> (f32, f32) {
        if self.timing.is_some() {
            (self.gpu_ms, self.gpu_max_ms)
        } else {
            (self.last_ms, self.last_ms)
        }
    }

    /// Paced (`pace` > 0, on a thread of its own): wait for the pass just
    /// submitted, then leave the GPU alone long enough that this walk's
    /// share of the time stays at `pace` — measured submit to done, less
    /// the driver's round trip (idle GPU time, not the walk's), so time
    /// spent queued behind the game's frames counts: the walk yields more
    /// when the GPU is busy drawing.
    fn yield_after_pass(&mut self) {
        let t = Instant::now();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let waited = t.elapsed().as_secs_f32();
        self.waited += waited;
        let busy = (waited - self.latency.unwrap_or(0.0)).max(0.0);
        std::thread::sleep(std::time::Duration::from_secs_f32(busy * (1.0 / self.pace.clamp(0.01, 1.0) - 1.0)));
    }

    /// Time an empty submission's round trip (no GPU timestamps).
    fn probe_latency(&mut self) {
        let enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v3-probe") });
        self.queue.submit([enc.finish()]);
        let t = Instant::now();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.floor_latency(t.elapsed().as_secs_f32());
    }

    /// The lowest latency seen, drifting up if the driver slows for good.
    fn floor_latency(&mut self, l: f32) {
        self.latency = Some(match self.latency {
            Some(f) if l >= f => f + 0.1 * (l - f),
            _ => l.max(0.0),
        });
    }

    /// The in-flight walk's result, if it finished — never blocks (unless
    /// `wait`).
    pub fn poll(&mut self, wait: bool) -> Option<Walked> {
        self.flight.as_ref()?;
        let poll = if wait { wgpu::PollType::wait_indefinitely() } else { wgpu::PollType::Poll };
        let _ = self.device.poll(poll);
        let f = self.flight.as_ref().unwrap();
        if f.pending.load(Ordering::Acquire) != 0 {
            return None;
        }
        let f = self.flight.take().unwrap();
        let read_bytes = f.out_bytes + if f.cap > 0 { 16 } else { 0 };
        let mut data: Vec<f32> = {
            let view = self.read.slice(..read_bytes).get_mapped_range().expect("mapped v3 out");
            bytemuck::cast_slice(&view).to_vec()
        };
        self.read.unmap();
        debug_assert_eq!(data.len(), f.out_words + if f.cap > 0 { 4 } else { 0 });
        if f.cap > 0 {
            // the deposits at openings: as many as the walk left (never
            // more than its cap: one a segment and one crossing a ray)
            let n = (data[f.out_words].to_bits() as usize).min(f.cap);
            debug_assert!(data[f.out_words].to_bits() as usize <= f.cap, "portal deposits past the cap");
            data[f.out_words] = f32::from_bits(n as u32);
            if n > 0 {
                let bytes = (n * DEP_WORDS * 4) as u64;
                if bytes > self.pread_bytes {
                    self.pread_bytes = bytes.next_power_of_two();
                    self.pread = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("v3-portal-read"),
                        size: self.pread_bytes,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                }
                let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v3-portals") });
                enc.copy_buffer_to_buffer(&self.acc, f.out_bytes * 2 + 16, &self.pread, 0, bytes);
                self.queue.submit([enc.finish()]);
                self.pread.slice(..bytes).map_async(wgpu::MapMode::Read, |r| {
                    let _ = r;
                });
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                {
                    let view = self.pread.slice(..bytes).get_mapped_range().expect("mapped v3 portals");
                    data.extend_from_slice(bytemuck::cast_slice(&view));
                }
                self.pread.unmap();
            }
        }
        let debug = if f.dbg_bytes > 0 {
            let list = {
                let view = self.dbg_read.slice(..f.dbg_bytes).get_mapped_range().expect("mapped v3 dbg");
                decode_debug(bytemuck::cast_slice(&view), &f.ids)
            };
            self.dbg_read.unmap();
            list
        } else {
            Vec::new()
        };
        self.last_ms = f.t0.elapsed().as_secs_f32() * 1e3;
        if let Some(t) = &self.timing {
            let (sum, max) = {
                let view = t.read.slice(..16 * f.passes as u64).get_mapped_range().expect("mapped v3 time");
                let v: &[u64] = bytemuck::cast_slice(&view);
                v.chunks_exact(2).map(|p| p[1].saturating_sub(p[0]) as f32 * t.period_ns * 1e-6).fold((0.0, 0.0f32), |(s, m), d| (s + d, m.max(d)))
            };
            t.read.unmap();
            self.gpu_ms = sum;
            self.gpu_max_ms = max;
            if self.pace > 0.0 {
                self.floor_latency((self.waited - sum * 1e-3) / f.passes as f32);
            }
        }
        Some(Walked { ids: f.ids, data, debug, epoch: f.epoch, listener: f.listener, masks: f.masks })
    }

    /// Walk one job synchronously: dispatch, wait, read the bins back.
    /// None when the job exceeds the buffers (the caller's CPU walk
    /// takes the tick).
    pub fn walk(&mut self, job: &WalkJob) -> Option<Walked> {
        if self.flight.is_some() {
            self.poll(true); // drop a stale async walk
        }
        if !self.submit(job) {
            return None;
        }
        self.poll(true)
    }

    /// Parity hook: for each segment (a, b), the kernel's own
    /// World::transmission(a, b), World::raycast from a toward b, the
    /// earth predicates and the nearest usable edge along a→b, under
    /// `job`'s panels, pockets, grade and edges.
    pub fn probe(
        &mut self,
        job: &WalkJob,
        segs: &[(omg_core::vec3::Vec3, omg_core::vec3::Vec3)],
    ) -> Vec<ProbeResult> {
        let words = segs.len() * PROBE_WORDS;
        let mut w = vec![0u32; words];
        for (i, (a, b)) in segs.iter().enumerate() {
            for (k, x) in [a.x, a.y, a.z, b.x, b.y, b.z].iter().enumerate() {
                w[i * PROBE_WORDS + k] = x.to_bits();
            }
        }
        let mut header = job.header().to_vec();
        header[3] = segs.len() as u32;
        use wgpu::BufferUsages as U;
        let mk = |label: &str, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (words.max(16) * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let io = mk("v3-probe-io", U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let read = mk("v3-probe-read", U::MAP_READ | U::COPY_DST);
        self.queue.write_buffer(&io, 0, bytemuck::cast_slice(&w));
        self.queue.write_buffer(&self.job, 0, bytemuck::cast_slice(&header));
        if !job.scene().is_empty() {
            self.queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(job.scene()));
        }
        let bind = Self::bind(
            &self.device,
            &self.probe_pipe,
            &[(0, &self.job), (1, &self.nodes), (2, &self.prims), (3, &self.mats), (4, &self.scene), (7, &io), (8, &self.edges)],
        );
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("probe") });
        {
            let mut pass =
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("probe"), timestamp_writes: None });
            pass.set_pipeline(&self.probe_pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((segs.len() as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&io, 0, &read, 0, (words.max(16) * 4) as u64);
        self.queue.submit([enc.finish()]);
        read.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map probe"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let view = read.slice(..).get_mapped_range().expect("mapped probe");
        let r: &[u32] = bytemuck::cast_slice(&view);
        let f = |i: usize| f32::from_bits(r[i]);
        (0..segs.len())
            .map(|i| {
                let o = i * PROBE_WORDS;
                (
                    [f(o + 6), f(o + 7), f(o + 8)],
                    f(o + 9),
                    [f(o + 10), f(o + 11), f(o + 12)],
                    r[o + 13] != 0,
                    r[o + 14] != 0,
                    (r[o + 15] != 0).then(|| (f(o + 16), f(o + 17))),
                )
            })
            .collect()
    }
}

/// The v3 walker the app registers under OMG_GPU=1 (omg_scene::v3walk)
/// and the engine uses under `Compute::Gpu` (`omg_core::v3::walker`).
/// Live: a thread of its own drives the GPU — sliced walks of the early
/// rays (`WalkJob::live`: a few segments per dispatch; the late family is
/// the CPU's, `walks_late`), one pass at a time and
/// paced to `budget` of the GPU's time; each tick hands it the newest job
/// when it is free and takes the last finished walk (never blocking).
/// Synchronous (tests, offline renders): this tick's own walk, every ray
/// walked whole.
pub struct GpuV3Walker {
    /// The synchronous walker's tracer (the live one lives on the driver).
    pub tracer: Option<GpuV3Tracer>,
    pub sync: bool,
    driver: Option<Driver>,
    stats: Arc<std::sync::Mutex<(f32, f32)>>,
    /// The tracer's edge count (`GpuV3Tracer::n_edges`).
    n_edges: u32,
    /// How many meshes this walker was given after its first: a job is
    /// sent with the number of the mesh it was made on (`Driver`).
    mesh_gen: u64,
}

/// A mesh for the driver's tracer: its number, the mesh, its edge set
/// flattened and its edge count.
type MeshMsg = Box<(u64, Mesh, Vec<u32>, u32)>;

struct Driver {
    /// Jobs, each with the number of the mesh it was made on. The driver
    /// walks a job on that mesh: the newest one sent could be later than
    /// the job (sent while it waited), and a job walked on a mesh it was
    /// not made on reads its triangles and edges by the old numbers — on
    /// the GPU, a walk through a tree that isn't its own, that held the
    /// GPU up to a second (a game's frame waiting the whole of it).
    jobs: std::sync::mpsc::SyncSender<(u64, WalkJob)>,
    done: std::sync::mpsc::Receiver<Walked>,
    busy: Arc<std::sync::atomic::AtomicBool>,
    /// New meshes for the driver's tracer, in order.
    meshes: std::sync::mpsc::Sender<MeshMsg>,
}

impl GpuV3Walker {
    /// A synchronous walker.
    pub fn new(mesh: &Mesh) -> Option<Self> {
        let tracer = GpuV3Tracer::new(mesh)?;
        let n_edges = tracer.n_edges;
        Some(Self { tracer: Some(tracer), sync: true, driver: None, stats: Default::default(), n_edges, mesh_gen: 0 })
    }

    /// A live walker taking at most `budget` (0..1) of the GPU's time.
    pub fn live(mesh: &Mesh, budget: f32) -> Option<Self> {
        let mut tracer = GpuV3Tracer::new(mesh)?;
        let n_edges = tracer.n_edges;
        tracer.sliced = true;
        tracer.pace = budget.clamp(0.01, 1.0);
        let (jobs, job_rx) = std::sync::mpsc::sync_channel::<(u64, WalkJob)>(1);
        let (meshes, mesh_rx) = std::sync::mpsc::channel::<MeshMsg>();
        let (done_tx, done) = std::sync::mpsc::channel();
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stats: Arc<std::sync::Mutex<(f32, f32)>> = Default::default();
        let (b, st) = (busy.clone(), stats.clone());
        std::thread::Builder::new()
            .name("omg-gpu-walk".into())
            .spawn(move || {
                let (mut gen, mut pending) = (0u64, std::collections::VecDeque::<MeshMsg>::new());
                while let Ok((job_gen, job)) = job_rx.recv() {
                    // the meshes sent so far (the job's was sent before it)
                    pending.extend(mesh_rx.try_iter());
                    if job_gen < gen {
                        // made on a mesh already replaced: its walk would
                        // be dropped as stale anyway
                        b.store(false, Ordering::Release);
                        continue;
                    }
                    if job_gen > gen {
                        while pending.front().is_some_and(|m| m.0 < job_gen) {
                            pending.pop_front();
                        }
                        match pending.pop_front() {
                            Some(m) if m.0 == job_gen => {
                                tracer.set_mesh(&m.1, &m.2, m.3);
                                gen = job_gen;
                            }
                            _ => {
                                b.store(false, Ordering::Release);
                                continue;
                            }
                        }
                    }
                    let w = tracer.walk(&job);
                    *st.lock().unwrap() = tracer.time_stats();
                    b.store(false, Ordering::Release);
                    if let Some(w) = w {
                        if done_tx.send(w).is_err() {
                            break;
                        }
                    }
                }
            })
            .ok()?;
        Some(Self { tracer: None, sync: false, driver: Some(Driver { jobs, done, busy, meshes }), stats, n_edges, mesh_gen: 0 })
    }

    /// Walk a new mesh from the next job on (`GpuV3Tracer::set_mesh`; a
    /// live walker's tracer takes it on its own thread before that job).
    pub fn replace_mesh(&mut self, mesh: &Mesh, edges: &omg_core::v3::EdgeSet) {
        let (flat, n) = (edges.flat(), edges.edges.len() as u32);
        if let Some(t) = &mut self.tracer {
            t.set_mesh(mesh, &flat, n);
        }
        self.mesh_gen += 1;
        if let Some(d) = &self.driver {
            let _ = d.meshes.send(Box::new((self.mesh_gen, mesh.clone(), flat, n)));
        }
        self.n_edges = n;
    }
}

impl omg_core::v3::walker::V3Walker for GpuV3Walker {
    fn walk(&mut self, job: &WalkJob) -> Walk {
        if !GpuV3Tracer::fits(job, self.n_edges) {
            return Walk::Refused;
        }
        if let Some(d) = &self.driver {
            let done = d.done.try_iter().last();
            if !d.busy.load(Ordering::Acquire) {
                d.busy.store(true, Ordering::Release);
                if d.jobs.try_send((self.mesh_gen, job.clone())).is_err() {
                    d.busy.store(false, Ordering::Release);
                }
            }
            return match done {
                Some(w) => Walk::Fresh(w),
                None => Walk::Pending,
            };
        }
        let Some(t) = &mut self.tracer else { return Walk::Refused };
        t.sliced = false;
        let r = t.walk(job);
        *self.stats.lock().unwrap() = t.time_stats();
        match r {
            Some(w) => Walk::Fresh(w),
            None => Walk::Refused,
        }
    }

    /// The last walk's own GPU time (its dispatches' sum; GPU timestamps
    /// where they exist, else submit to read-back).
    fn last_ms(&self) -> f32 {
        self.stats.lock().unwrap().0
    }

    fn last_max_ms(&self) -> f32 {
        self.stats.lock().unwrap().1
    }

    fn walks_late(&self) -> bool {
        false
    }

    fn set_mesh(&mut self, mesh: &Mesh, edges: &omg_core::v3::EdgeSet) -> bool {
        self.replace_mesh(mesh, edges);
        true
    }
}
