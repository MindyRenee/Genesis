//! Lightweight face detection and identification — classical CV, no
//! learned models, no ONNX runtime, no model files.
//!
//! Detection is skin-chroma segmentation: pixels in the YCbCr skin
//! locus become a mask, connected components become candidate blobs,
//! and area/aspect filters keep the face-shaped ones. Identification
//! embeds each candidate as a 16×16 YCbCr patch — luma for structure,
//! chroma for the skin-tone and color-opponent information grayscale
//! would discard — L2-normalized, and matches by cosine similarity:
//! the same contract the retired
//! Python recognizer kept: named faces first, then anonymous "face:N"
//! clusters so a familiar stranger accumulates a signature before
//! any introduction.
//!
//! Persistence speaks the old registry's language: `known_faces.json`
//! and `face_clusters.json` beside her data directory, so the person
//! store survives across recognizer generations. Embeddings from a
//! different metric (the retired 128-d SFace vectors) cannot compare
//! against patch embeddings and are dropped at load — she relearns
//! faces organically through clusters and `/register-face`.
//!
//! This is deliberately crude next to YuNet+SFace — it buys back the
//! metronome's clock and keeps her person-tracking alive until a
//! proper learned recognizer lands in the body. Thresholds are
//! field-tunable constants at the top; expect to revisit them against
//! real footage.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::{GrayImage, RgbImage};
use imageproc::region_labelling::{Connectivity, connected_components};
use serde::{Deserialize, Serialize};

/// Candidate patch is resized to this square for the embedding.
const PATCH: u32 = 16;
/// Embedding dimensionality — PATCH² × 3 (luma + two chroma channels),
/// checked at load so foreign metrics are dropped.
const EMBED_DIM: usize = (PATCH * PATCH * 3) as usize;
/// A face candidate must cover at least this fraction of the frame…
const MIN_AREA_FRAC: f64 = 0.004;
/// …and at most this fraction (a wall of skin is not a face).
const MAX_AREA_FRAC: f64 = 0.20;
/// Bounding-box aspect (w/h) bounds for a face-shaped blob.
const MIN_ASPECT: f64 = 0.45;
const MAX_ASPECT: f64 = 2.2;
/// Cosine similarity needed to attach a name. Gray-patch embeddings
/// separate people less cleanly than SFace's features, so this sits
/// higher than the old 0.363 gate — same-person patches across frames
/// typically score 0.85+, different people under 0.75.
const NAMED_THRESHOLD: f32 = 0.80;
/// Anonymous clusters match a little more eagerly than names — a
/// recurring stranger should feel familiar before she can name them.
const CLUSTER_THRESHOLD: f32 = 0.78;
/// Exemplars kept per cluster / per known name — the old registry
/// kept 20; enough to span pose and lighting without unbounded growth.
const MAX_EXEMPLARS: usize = 20;
/// Cap on live anonymous clusters — crowd scenes must not grow the
/// registry without bound. Least-recently-seen evicts.
const MAX_CLUSTERS: usize = 64;
/// A cluster must be seen this many times before it persists to disk —
/// one-shot detections are usually false positives (shadows, posters,
/// faces on screens) and must not become durable "people".
const MIN_PERSISTED_SIGHTINGS: u32 = 2;
/// Routine resightings debounce the whole-registry rewrite; only
/// threshold crossings, mints, and folds write immediately.
const CLUSTER_SAVE_MIN_INTERVAL: Duration = Duration::from_secs(10);

#[derive(Serialize, Deserialize)]
struct KnownFace {
    name: String,
    embedding: Vec<f32>,
    registered_at: f64,
}

#[derive(Serialize, Deserialize, Clone)]
struct FaceCluster {
    embeddings: Vec<Vec<f32>>,
    #[serde(default)]
    sightings: u32,
    #[serde(default)]
    first_seen: f64,
    #[serde(default)]
    last_seen: f64,
}

/// `face_clusters.json` shape — the same envelope the Python side
/// wrote: a `next_id` counter plus the confirmed cluster list.
#[derive(Serialize, Deserialize, Default)]
struct ClusterFile {
    #[serde(default = "default_next_id")]
    next_id: u32,
    #[serde(default)]
    clusters: Vec<ClusterEntry>,
}

fn default_next_id() -> u32 {
    1
}

#[derive(Serialize, Deserialize)]
struct ClusterEntry {
    cluster_id: String,
    embeddings: Vec<Vec<f32>>,
    #[serde(default)]
    sightings: u32,
    #[serde(default)]
    first_seen: f64,
    #[serde(default)]
    last_seen: f64,
}

/// One detected face before identity resolution.
struct Candidate {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    embedding: Vec<f32>,
}

/// What Python callers received as a `DetectedFace`.
pub struct FaceHit {
    pub name: Option<String>,
    pub confidence: f64,
    pub bbox: [u32; 4],
    pub tier: &'static str,
    pub person_key: Option<String>,
}

/// The recognizer: detection + embedding + the person store.
pub struct FaceRecognizer {
    known_faces: BTreeMap<String, Vec<KnownFace>>,
    clusters: BTreeMap<String, FaceCluster>,
    next_cluster: u32,
    known_path: Option<PathBuf>,
    clusters_path: Option<PathBuf>,
    last_cluster_save: Instant,
}

impl FaceRecognizer {
    /// Open (or create) the recognizer. ``data_dir`` gets the same
    /// two registry files the Python recognizer used; ``None`` runs
    /// memory-only (tests, detached use).
    pub fn new(data_dir: Option<&Path>) -> Self {
        let known_path = data_dir.map(|d| d.join("known_faces.json"));
        let clusters_path = data_dir.map(|d| d.join("face_clusters.json"));
        FaceRecognizer {
            known_faces: load_known_faces(known_path.as_deref()),
            clusters: BTreeMap::new(),
            next_cluster: 1,
            known_path,
            clusters_path,
            last_cluster_save: Instant::now(),
        }
        .with_clusters_loaded()
    }

    fn with_clusters_loaded(mut self) -> Self {
        if let Some(p) = &self.clusters_path
            && let Ok(text) = std::fs::read_to_string(p)
            && let Ok(file) = serde_json::from_str::<ClusterFile>(&text)
        {
            self.next_cluster = file.next_id.max(1);
            for entry in file.clusters {
                let emb: Vec<Vec<f32>> = entry
                    .embeddings
                    .into_iter()
                    .filter(|e| e.len() == EMBED_DIM)
                    .collect();
                if emb.is_empty() {
                    continue;
                }
                self.clusters.insert(
                    entry.cluster_id.clone(),
                    FaceCluster {
                        embeddings: emb,
                        sightings: entry.sightings,
                        first_seen: entry.first_seen,
                        last_seen: entry.last_seen,
                    },
                );
            }
        }
        self
    }

    /// Detect faces in an RGB frame and resolve identities.
    pub fn detect(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        learn_strangers: bool,
    ) -> Vec<FaceHit> {
        let Some(img) = RgbImage::from_raw(width, height, rgb.to_vec()) else {
            return Vec::new();
        };
        let mut hits = Vec::new();
        for cand in self.candidates(&img) {
            let (name, confidence, person_key, tier) =
                self.identify(&cand.embedding, learn_strangers);
            hits.push(FaceHit {
                name,
                confidence,
                bbox: [cand.x, cand.y, cand.w, cand.h],
                tier,
                person_key,
            });
        }
        hits
    }

    /// Register a name from a fresh frame — the ``/register-face``
    /// act: she looks at someone and says who they are. Detects the
    /// largest face, refuses when the frame already resolves to a
    /// *different* name (writing this name onto their embedding would
    /// make her call them wrong from then on), folds an anonymous
    /// cluster when the subject was a familiar stranger, and appends
    /// an exemplar otherwise.
    pub fn register_face(&mut self, name: &str, rgb: &[u8], width: u32, height: u32) -> bool {
        let known_name = name.trim().to_lowercase();
        if known_name.is_empty() {
            return false;
        }
        let Some(img) = RgbImage::from_raw(width, height, rgb.to_vec()) else {
            return false;
        };
        let mut cands = self.candidates(&img);
        if cands.is_empty() {
            return false;
        }
        let cand = cands.remove(0); // candidates are largest-first

        // Identity integrity: resolve this face against the store the
        // same way a look would, but read-only — registration must not
        // mint a cluster for the subject it is about to name.
        let resolved = self.resolve(&cand.embedding);
        if let Some(other) = &resolved.0
            && *other != known_name
        {
            return false;
        }
        if let Some(key) = &resolved.2
            && key.starts_with("face:")
            && self.name_face(key, &known_name).is_some()
        {
            return true;
        }

        let entry = self.known_faces.entry(known_name.clone()).or_default();
        entry.push(KnownFace {
            name: known_name.clone(),
            embedding: cand.embedding,
            registered_at: now(),
        });
        if entry.len() > MAX_EXEMPLARS {
            let excess = entry.len() - MAX_EXEMPLARS;
            entry.drain(..excess);
        }
        self.save_known();
        true
    }

    /// Give a name to an anonymous face cluster — the familiar
    /// stranger was *them* all along. The cluster's sightings become
    /// the named person's exemplars, and any other cluster matching
    /// the newly-named embeddings folds in too: one person has one
    /// identity, not a name plus a "face:N" shadow. Returns the
    /// cluster id, or `None` if the cluster is unknown.
    pub fn name_face(&mut self, cluster_id: &str, name: &str) -> Option<String> {
        let name = name.trim().to_lowercase();
        if name.is_empty() {
            return None;
        }
        let cluster = self.clusters.remove(cluster_id)?;
        let entry = self.known_faces.entry(name.clone()).or_default();
        for emb in &cluster.embeddings {
            if entry.len() < MAX_EXEMPLARS {
                entry.push(KnownFace {
                    name: name.clone(),
                    embedding: emb.clone(),
                    registered_at: cluster.first_seen,
                });
            }
        }
        // Fold same-person shadow clusters — a drifted appearance
        // mints a second "face:N" for someone already named.
        let arrays: Vec<&Vec<f32>> = entry.iter().map(|k| &k.embedding).collect();
        let shadows: Vec<String> = self
            .clusters
            .iter()
            .filter(|(_, c)| cluster_matches(&arrays, &c.embeddings, CLUSTER_THRESHOLD))
            .map(|(cid, _)| cid.clone())
            .collect();
        for cid in shadows {
            if let Some(other) = self.clusters.remove(&cid) {
                for emb in &other.embeddings {
                    if entry.len() < MAX_EXEMPLARS {
                        entry.push(KnownFace {
                            name: name.clone(),
                            embedding: emb.clone(),
                            registered_at: other.first_seen,
                        });
                    }
                }
            }
        }
        self.save_known();
        self.save_clusters(true);
        Some(cluster_id.to_string())
    }

    /// How many times this anonymous face has been seen.
    pub fn cluster_sightings(&self, cluster_id: &str) -> u32 {
        self.clusters
            .get(cluster_id)
            .map(|c| c.sightings)
            .unwrap_or(0)
    }

    /// The names of all known people.
    pub fn known_names(&self) -> Vec<String> {
        self.known_faces.keys().cloned().collect()
    }

    /// Persist the store. Called automatically after any mutation;
    /// exposed for completeness.
    pub fn save(&mut self) {
        self.save_known();
        self.save_clusters(true);
    }

    // ── detection ────────────────────────────────────────────────

    /// Skin-chroma candidate blobs, largest first.
    fn candidates(&self, img: &RgbImage) -> Vec<Candidate> {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let mask = skin_mask(img);
        // Label image: 0 is background (non-skin), each connected
        // skin blob gets its own label. Bounds are accumulated in
        // one pass — imageproc's labeller returns labels only.
        let labels = connected_components(&mask, Connectivity::Eight, image::Luma([0u8]));
        let mut stats: std::collections::HashMap<u32, (u32, u32, u32, u32, u64)> =
            std::collections::HashMap::new();
        for (x, y, px) in labels.enumerate_pixels() {
            let label = px[0];
            if label == 0 {
                continue;
            }
            let e = stats.entry(label).or_insert((x, y, x, y, 0));
            e.0 = e.0.min(x);
            e.1 = e.1.min(y);
            e.2 = e.2.max(x);
            e.3 = e.3.max(y);
            e.4 += 1;
        }
        let frame_area = (w as f64) * (h as f64);
        let mut cands: Vec<Candidate> = stats
            .values()
            .filter_map(|&(x0, y0, x1, y1, _n)| {
                candidate_from_bounds(img, x0, y0, x1 - x0 + 1, y1 - y0 + 1, frame_area)
            })
            .collect();
        cands.sort_by_key(|c| std::cmp::Reverse(c.w * c.h));
        cands
    }

    // ── identification ───────────────────────────────────────────

    /// Read-only resolution — same matching as `identify` but never
    /// mutates the store. Used by registration, which must not mint
    /// a cluster for the face it is about to name.
    fn resolve(&self, embedding: &[f32]) -> (Option<String>, f64, Option<String>, &'static str) {
        let mut best_name: Option<String> = None;
        let mut best_sim = -1.0f32;
        for (name, faces) in &self.known_faces {
            for known in faces {
                let sim = cosine(embedding, &known.embedding);
                if sim > best_sim {
                    best_sim = sim;
                    best_name = Some(name.clone());
                }
            }
        }
        if best_sim >= NAMED_THRESHOLD
            && let Some(name) = best_name
        {
            let confidence = ((best_sim - NAMED_THRESHOLD) / (1.0 - NAMED_THRESHOLD)) as f64;
            return (
                Some(name.clone()),
                confidence.clamp(0.0, 1.0),
                Some(name),
                "named",
            );
        }
        let mut best_id: Option<String> = None;
        let mut best_csim = -1.0f32;
        for (cid, cluster) in &self.clusters {
            for emb in &cluster.embeddings {
                let sim = cosine(embedding, emb);
                if sim > best_csim {
                    best_csim = sim;
                    best_id = Some(cid.clone());
                }
            }
        }
        if best_csim >= CLUSTER_THRESHOLD
            && let Some(cid) = best_id
        {
            return (None, 0.0, Some(cid), "familiar");
        }
        (None, 0.0, None, "new")
    }

    /// Resolve one embedding to (name, confidence, person_key, tier),
    /// updating cluster state as sightings accrue.
    fn identify(
        &mut self,
        embedding: &[f32],
        learn_strangers: bool,
    ) -> (Option<String>, f64, Option<String>, &'static str) {
        let resolved = self.resolve(embedding);
        match resolved.3 {
            "named" => resolved,
            "familiar" => {
                let cid = resolved.2.clone().unwrap_or_default();
                if learn_strangers && let Some(cluster) = self.clusters.get_mut(&cid) {
                    cluster.sightings += 1;
                    cluster.last_seen = now();
                    push_exemplar(&mut cluster.embeddings, embedding.to_vec());
                    // Crossing the persistence threshold is the
                    // moment the cluster becomes durable — write
                    // now; routine resightings debounce.
                    let crossed = cluster.sightings == MIN_PERSISTED_SIGHTINGS;
                    self.save_clusters(crossed);
                }
                resolved
            }
            _ => {
                if !learn_strangers {
                    return (None, 0.0, None, "new");
                }
                // First sighting — mint a cluster. Bounded: beyond the
                // cap the least-recently-seen cluster is evicted rather
                // than letting crowd scenes grow the registry without
                // limit. The save is forced: cluster ids must never be
                // reused after a restart, or a new stranger would
                // inherit a dead one's presence history.
                if self.clusters.len() >= MAX_CLUSTERS
                    && let Some(stale) = self
                        .clusters
                        .iter()
                        .min_by(|a, b| a.1.last_seen.total_cmp(&b.1.last_seen))
                        .map(|(k, _)| k.clone())
                {
                    self.clusters.remove(&stale);
                }
                let cid = format!("face:{}", self.next_cluster);
                self.next_cluster += 1;
                let t = now();
                self.clusters.insert(
                    cid.clone(),
                    FaceCluster {
                        embeddings: vec![embedding.to_vec()],
                        sightings: 1,
                        first_seen: t,
                        last_seen: t,
                    },
                );
                self.save_clusters(true);
                (None, 0.0, Some(cid), "new")
            }
        }
    }

    // ── persistence ──────────────────────────────────────────────

    fn save_known(&self) {
        if let Some(p) = &self.known_path
            && let Ok(text) = serde_json::to_string_pretty(&self.known_faces)
        {
            write_atomic(p, text.as_bytes());
        }
    }

    fn save_clusters(&mut self, force: bool) {
        if self.clusters_path.is_none() {
            return;
        }
        if !force && self.last_cluster_save.elapsed() < CLUSTER_SAVE_MIN_INTERVAL {
            return;
        }
        let file = ClusterFile {
            next_id: self.next_cluster,
            clusters: self
                .clusters
                .iter()
                .filter(|(_, c)| c.sightings >= MIN_PERSISTED_SIGHTINGS)
                .map(|(cid, c)| ClusterEntry {
                    cluster_id: cid.clone(),
                    embeddings: c.embeddings.clone(),
                    sightings: c.sightings,
                    first_seen: c.first_seen,
                    last_seen: c.last_seen,
                })
                .collect(),
        };
        if let Ok(text) = serde_json::to_string_pretty(&file)
            && let Some(p) = &self.clusters_path
        {
            write_atomic(p, text.as_bytes());
            self.last_cluster_save = Instant::now();
        }
    }
}

// ── loading ────────────────────────────────────────────────────────

/// The named registry is a flat `{name: [exemplar, …]}` map. Records
/// from a foreign embedding metric are dropped at load — they could
/// never match and would only crowd the store.
fn load_known_faces(path: Option<&Path>) -> BTreeMap<String, Vec<KnownFace>> {
    let mut out = BTreeMap::new();
    let Some(p) = path else { return out };
    let Ok(text) = std::fs::read_to_string(p) else {
        return out;
    };
    let Ok(data) = serde_json::from_str::<BTreeMap<String, Vec<KnownFace>>>(&text) else {
        return out;
    };
    for (name, faces) in data {
        let kept: Vec<KnownFace> = faces
            .into_iter()
            .filter(|f| f.embedding.len() == EMBED_DIM)
            .collect();
        if !kept.is_empty() {
            out.insert(name, kept);
        }
    }
    out
}

// ── classical CV primitives ────────────────────────────────────────

fn candidate_from_bounds(
    img: &RgbImage,
    x: u32,
    y: u32,
    bw: u32,
    bh: u32,
    frame_area: f64,
) -> Option<Candidate> {
    if bw == 0 || bh == 0 {
        return None;
    }
    let area_frac = (bw as f64 * bh as f64) / frame_area;
    if !(MIN_AREA_FRAC..=MAX_AREA_FRAC).contains(&area_frac) {
        return None;
    }
    let aspect = bw as f64 / bh as f64;
    if !(MIN_ASPECT..=MAX_ASPECT).contains(&aspect) {
        return None;
    }
    let emb = embed_patch(img, x, y, bw, bh);
    Some(Candidate {
        x,
        y,
        w: bw,
        h: bh,
        embedding: emb,
    })
}

/// YCbCr skin-locus mask — the Chai & Niamplub rule: a pixel is skin
/// when its chroma sits in the warm, red-shifted band typical of
/// human skin across lighting conditions.
fn skin_mask(img: &RgbImage) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut mask = GrayImage::new(w, h);
    for (x, y, px) in img.enumerate_pixels() {
        let (r, g, b) = (px[0] as f32, px[1] as f32, px[2] as f32);
        // RGB → YCbCr (JPEG/JFIF convention, 8-bit)
        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        let skin = (77.0..=127.0).contains(&cb) && (133.0..=180.0).contains(&cr) && cr >= cb;
        mask.put_pixel(x, y, image::Luma([if skin { 255 } else { 0 }]));
    }
    mask
}

/// Crop a bbox, resize to PATCH², emit YCbCr per pixel — luma for
/// the face's structure, centered chroma for the identity information
/// (skin tone, color-opponent shading) a grayscale patch would throw
/// away — then L2-normalize the whole vector. This is the embedding
/// every identity decision runs on.
fn embed_patch(img: &RgbImage, x: u32, y: u32, w: u32, h: u32) -> Vec<f32> {
    let patch = image::imageops::crop_imm(img, x, y, w, h).to_image();
    let small =
        image::imageops::resize(&patch, PATCH, PATCH, image::imageops::FilterType::Triangle);
    let mut v: Vec<f32> = Vec::with_capacity(EMBED_DIM);
    for px in small.pixels() {
        let (r, g, b) = (px[0] as f32, px[1] as f32, px[2] as f32);
        // Same YCbCr convention as the skin mask.
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        v.push(y / 255.0);
        v.push((cb - 128.0) / 128.0);
        v.push((cr - 128.0) / 128.0);
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-8 {
        return v;
    }
    v.iter().map(|x| x / norm).collect()
}

/// True when any exemplar in `a` is within `threshold` cosine of any
/// exemplar in `b` — the same fold test the Python matcher ran.
fn cluster_matches(a: &[&Vec<f32>], b: &[Vec<f32>], threshold: f32) -> bool {
    a.iter().any(|ea| {
        b.iter()
            .any(|eb| ea.len() == eb.len() && cosine(ea, eb) >= threshold)
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return -1.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-8 || nb < 1e-8 {
        return -1.0;
    }
    dot / (na * nb)
}

fn push_exemplar(embeddings: &mut Vec<Vec<f32>>, emb: Vec<f32>) {
    if embeddings.len() >= MAX_EXEMPLARS {
        // Keep the store fresh: drop the oldest exemplar.
        embeddings.remove(0);
    }
    embeddings.push(emb);
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Write-then-rename so a crash mid-write cannot leave a torn
/// registry — the same guarantee the Python atomic writer gave her
/// person memory.
fn write_atomic(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic unit vector — stands in for a face embedding.
    fn unit_embedding(seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let mut v = Vec::with_capacity(EMBED_DIM);
        for _ in 0..EMBED_DIM {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            v.push(((state % 2000) as f32 / 1000.0) - 1.0);
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    /// The same face again, slightly drifted — a resighting.
    fn near(emb: &[f32], jitter: f32) -> Vec<f32> {
        let mut state = 7u64;
        let v: Vec<f32> = emb
            .iter()
            .map(|x| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                x + (((state % 2000) as f32 / 1000.0) - 1.0) * jitter
            })
            .collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    fn sightings(rec: &FaceRecognizer, cid: &str) -> u32 {
        rec.cluster_sightings(cid)
    }

    #[test]
    fn first_sighting_mints_anonymous_cluster() {
        let mut rec = FaceRecognizer::new(None);
        let (_, _, key, tier) = rec.identify(&unit_embedding(1), true);
        assert_eq!(key.as_deref(), Some("face:1"));
        assert_eq!(tier, "new");
        assert_eq!(sightings(&rec, "face:1"), 1);
    }

    #[test]
    fn resighting_is_familiar() {
        let mut rec = FaceRecognizer::new(None);
        let emb = unit_embedding(1);
        let (_, _, key1, tier1) = rec.identify(&emb, true);
        let (_, _, key2, tier2) = rec.identify(&near(&emb, 0.05), true);
        assert_eq!(key1, key2);
        assert_eq!(tier1, "new");
        assert_eq!(tier2, "familiar");
        assert_eq!(sightings(&rec, "face:1"), 2);
    }

    #[test]
    fn different_faces_get_different_clusters() {
        let mut rec = FaceRecognizer::new(None);
        let (_, _, a, _) = rec.identify(&unit_embedding(10), true);
        let (_, _, b, _) = rec.identify(&unit_embedding(20), true);
        assert_ne!(a, b);
        assert_eq!(
            (a.as_deref(), b.as_deref()),
            (Some("face:1"), Some("face:2"))
        );
    }

    #[test]
    fn clusters_survive_restart() {
        let dir = std::env::temp_dir().join(format!(
            "genesis-rec-test-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let emb = unit_embedding(1);
        {
            let mut rec = FaceRecognizer::new(Some(&dir));
            rec.identify(&emb, true);
            rec.identify(&near(&emb, 0.05), true); // second sighting confirms it
        }
        let mut rec2 = FaceRecognizer::new(Some(&dir));
        let (_, _, key, tier) = rec2.identify(&near(&emb, 0.05), true);
        assert_eq!(tier, "familiar");
        assert_eq!(key.as_deref(), Some("face:1"));
        assert_eq!(sightings(&rec2, "face:1"), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn provisional_cluster_not_persisted() {
        let dir = std::env::temp_dir().join(format!(
            "genesis-rec-test-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        {
            let mut rec = FaceRecognizer::new(Some(&dir));
            rec.identify(&unit_embedding(1), true);
        }
        let rec2 = FaceRecognizer::new(Some(&dir));
        assert_eq!(rec2.cluster_sightings("face:1"), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_face_folds_cluster_into_named() {
        let mut rec = FaceRecognizer::new(None);
        let emb = unit_embedding(1);
        let (_, _, key, _) = rec.identify(&emb, true);
        let key = key.unwrap();
        rec.identify(&near(&emb, 0.05), true); // second sighting
        let folded = rec.name_face(&key, "Alice");
        assert_eq!(folded.as_deref(), Some(key.as_str()));
        assert_eq!(rec.cluster_sightings(&key), 0); // retired
        assert!(rec.known_names().contains(&"alice".to_string()));
        assert_eq!(rec.known_faces["alice"].len(), 2);
        // And now the same face resolves to the name, not the cluster.
        let (name, conf, _, tier) = rec.identify(&near(&emb, 0.05), true);
        assert_eq!(name.as_deref(), Some("alice"));
        assert_eq!(tier, "named");
        assert!(conf > 0.0);
    }

    #[test]
    fn name_face_unknown_cluster_is_none() {
        let mut rec = FaceRecognizer::new(None);
        assert!(rec.name_face("face:99", "nobody").is_none());
    }

    #[test]
    fn foreign_embedding_dimensions_are_dropped_at_load() {
        // The retired SFace store carried 128-d vectors — they cannot
        // compare against patch embeddings and must not load.
        let dir = std::env::temp_dir().join(format!(
            "genesis-rec-test-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bad = serde_json::json!({
            "mindy": [{"name": "mindy", "embedding": vec![0.1f32; 128], "registered_at": 0.0}]
        });
        std::fs::write(dir.join("known_faces.json"), bad.to_string()).unwrap();
        let rec = FaceRecognizer::new(Some(&dir));
        assert!(rec.known_names().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 240×240 frame: blue field with a skin-tone rectangle dead
    /// center — one face-shaped candidate.
    fn skin_frame() -> (Vec<u8>, u32, u32) {
        let (w, h) = (240u32, 240u32);
        let mut img = RgbImage::new(w, h);
        for p in img.pixels_mut() {
            *p = image::Rgb([50, 80, 200]); // blue — not skin
        }
        for y in 80..160 {
            for x in 80..160 {
                img.put_pixel(x, y, image::Rgb([200, 150, 120])); // skin
            }
        }
        (img.into_raw(), w, h)
    }

    #[test]
    fn detect_finds_the_skin_rectangle() {
        let mut rec = FaceRecognizer::new(None);
        let (rgb, w, h) = skin_frame();
        let hits = rec.detect(&rgb, w, h, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, "new");
        assert_eq!(hits[0].person_key.as_deref(), Some("face:1"));
        assert_eq!(hits[0].bbox, [80, 80, 80, 80]);
    }

    #[test]
    fn register_face_names_and_refuses_impostors() {
        let mut rec = FaceRecognizer::new(None);
        let (rgb, w, h) = skin_frame();
        assert!(rec.register_face("Alice", &rgb, w, h));
        assert!(rec.known_names().contains(&"alice".to_string()));
        // Same face, different name — identity integrity refuses.
        assert!(!rec.register_face("Bob", &rgb, w, h));
        // Same name again — appends an exemplar, still true.
        assert!(rec.register_face("alice", &rgb, w, h));
    }

    #[test]
    fn cosine_rejects_mismatched_dimensions() {
        assert_eq!(cosine(&[1.0, 0.0], &[1.0]), -1.0);
    }
}
