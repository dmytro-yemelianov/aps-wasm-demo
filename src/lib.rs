//! APS WASM Demo - Heavy 3D Computations
//! 
//! Demonstrates WASM performance advantages over JavaScript for:
//! - Matrix operations (transformations)
//! - Mesh processing (vertex transformations, normal calculations)
//! - Spatial queries (bounding box tests, distance calculations)
//! - Point cloud processing
//! - JSON/Object processing (parsing, searching, filtering)

use wasm_bindgen::prelude::*;
use serde::{Serialize, Deserialize};
use std::collections::HashMap;

// Initialize panic hook for better error messages
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

// ============================================================================
// Matrix Operations (4x4 matrices for 3D transformations)
// ============================================================================

/// 4x4 Matrix stored as flat array (column-major like WebGL/glMatrix)
#[wasm_bindgen]
pub struct Mat4 {
    data: [f32; 16],
}

#[wasm_bindgen]
impl Mat4 {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Mat4 {
        Mat4 {
            data: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn from_values(values: &[f32]) -> Mat4 {
        let mut data = [0.0f32; 16];
        for (i, v) in values.iter().take(16).enumerate() {
            data[i] = *v;
        }
        Mat4 { data }
    }

    pub fn multiply(&self, other: &Mat4) -> Mat4 {
        let a = &self.data;
        let b = &other.data;
        let mut out = [0.0f32; 16];

        for i in 0..4 {
            for j in 0..4 {
                out[j * 4 + i] = 
                    a[0 * 4 + i] * b[j * 4 + 0] +
                    a[1 * 4 + i] * b[j * 4 + 1] +
                    a[2 * 4 + i] * b[j * 4 + 2] +
                    a[3 * 4 + i] * b[j * 4 + 3];
            }
        }

        Mat4 { data: out }
    }

    pub fn get_data(&self) -> Vec<f32> {
        self.data.to_vec()
    }
}

/// Multiply many matrices in sequence (benchmark function)
#[wasm_bindgen]
pub fn multiply_matrices_chain(count: u32) -> Vec<f32> {
    use rand::Rng;
    let mut rng = rand::rng();
    
    let mut result = Mat4::new();
    
    for _ in 0..count {
        let values: Vec<f32> = (0..16).map(|_| rng.random::<f32>()).collect();
        let m = Mat4::from_values(&values);
        result = result.multiply(&m);
    }
    
    result.get_data()
}

// ============================================================================
// Mesh Processing
// ============================================================================

/// Transform vertices by a 4x4 matrix
#[wasm_bindgen]
pub fn transform_vertices(vertices: &[f32], matrix: &[f32]) -> Vec<f32> {
    let m = matrix;
    let vertex_count = vertices.len() / 3;
    let mut result = Vec::with_capacity(vertices.len());

    for i in 0..vertex_count {
        let x = vertices[i * 3];
        let y = vertices[i * 3 + 1];
        let z = vertices[i * 3 + 2];

        // Apply 4x4 transformation matrix
        let w = m[3] * x + m[7] * y + m[11] * z + m[15];
        let inv_w = if w != 0.0 { 1.0 / w } else { 1.0 };

        result.push((m[0] * x + m[4] * y + m[8] * z + m[12]) * inv_w);
        result.push((m[1] * x + m[5] * y + m[9] * z + m[13]) * inv_w);
        result.push((m[2] * x + m[6] * y + m[10] * z + m[14]) * inv_w);
    }

    result
}

/// Calculate normals for a mesh given vertices and indices
#[wasm_bindgen]
pub fn calculate_normals(vertices: &[f32], indices: &[u32]) -> Vec<f32> {
    let vertex_count = vertices.len() / 3;
    let mut normals = vec![0.0f32; vertex_count * 3];

    // Calculate face normals and accumulate on vertices
    for i in (0..indices.len()).step_by(3) {
        let i0 = indices[i] as usize;
        let i1 = indices[i + 1] as usize;
        let i2 = indices[i + 2] as usize;

        // Get vertex positions
        let v0 = [vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]];
        let v1 = [vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]];
        let v2 = [vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]];

        // Calculate edges
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

        // Cross product for face normal
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];

        // Accumulate on each vertex
        for idx in [i0, i1, i2] {
            normals[idx * 3] += nx;
            normals[idx * 3 + 1] += ny;
            normals[idx * 3 + 2] += nz;
        }
    }

    // Normalize all normals
    for i in 0..vertex_count {
        let x = normals[i * 3];
        let y = normals[i * 3 + 1];
        let z = normals[i * 3 + 2];
        let len = (x * x + y * y + z * z).sqrt();
        
        if len > 0.0 {
            normals[i * 3] = x / len;
            normals[i * 3 + 1] = y / len;
            normals[i * 3 + 2] = z / len;
        }
    }

    normals
}

/// Calculate bounding box for vertices
#[wasm_bindgen]
pub fn calculate_bounding_box(vertices: &[f32]) -> Vec<f32> {
    if vertices.is_empty() {
        return vec![0.0; 6];
    }

    let mut min = [f32::MAX, f32::MAX, f32::MAX];
    let mut max = [f32::MIN, f32::MIN, f32::MIN];

    for i in (0..vertices.len()).step_by(3) {
        let x = vertices[i];
        let y = vertices[i + 1];
        let z = vertices[i + 2];

        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        min[2] = min[2].min(z);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
        max[2] = max[2].max(z);
    }

    vec![min[0], min[1], min[2], max[0], max[1], max[2]]
}

// ============================================================================
// Spatial Queries
// ============================================================================

/// Find all points within a radius of a target point
#[wasm_bindgen]
pub fn find_points_in_radius(
    points: &[f32],
    target_x: f32,
    target_y: f32,
    target_z: f32,
    radius: f32,
) -> Vec<u32> {
    let radius_sq = radius * radius;
    let mut result = Vec::new();

    for i in (0..points.len()).step_by(3) {
        let dx = points[i] - target_x;
        let dy = points[i + 1] - target_y;
        let dz = points[i + 2] - target_z;
        let dist_sq = dx * dx + dy * dy + dz * dz;

        if dist_sq <= radius_sq {
            result.push((i / 3) as u32);
        }
    }

    result
}

/// Find K nearest neighbors
#[wasm_bindgen]
pub fn find_k_nearest(
    points: &[f32],
    target_x: f32,
    target_y: f32,
    target_z: f32,
    k: u32,
) -> Vec<u32> {
    let mut distances: Vec<(u32, f32)> = Vec::with_capacity(points.len() / 3);

    for i in (0..points.len()).step_by(3) {
        let dx = points[i] - target_x;
        let dy = points[i + 1] - target_y;
        let dz = points[i + 2] - target_z;
        let dist_sq = dx * dx + dy * dy + dz * dz;
        distances.push(((i / 3) as u32, dist_sq));
    }

    // Partial sort for k elements
    distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    
    distances.iter().take(k as usize).map(|(idx, _)| *idx).collect()
}

/// Ray-triangle intersection test (Möller–Trumbore algorithm)
#[wasm_bindgen]
pub fn ray_triangle_intersect(
    ray_origin: &[f32],    // [ox, oy, oz]
    ray_dir: &[f32],       // [dx, dy, dz]
    v0: &[f32],            // [x, y, z]
    v1: &[f32],
    v2: &[f32],
) -> f32 {
    const EPSILON: f32 = 0.0000001;

    let edge1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let edge2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    // Cross product: ray_dir × edge2
    let h = [
        ray_dir[1] * edge2[2] - ray_dir[2] * edge2[1],
        ray_dir[2] * edge2[0] - ray_dir[0] * edge2[2],
        ray_dir[0] * edge2[1] - ray_dir[1] * edge2[0],
    ];

    // Dot product: edge1 · h
    let a = edge1[0] * h[0] + edge1[1] * h[1] + edge1[2] * h[2];

    if a > -EPSILON && a < EPSILON {
        return -1.0; // Ray parallel to triangle
    }

    let f = 1.0 / a;
    let s = [
        ray_origin[0] - v0[0],
        ray_origin[1] - v0[1],
        ray_origin[2] - v0[2],
    ];

    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if u < 0.0 || u > 1.0 {
        return -1.0;
    }

    // Cross product: s × edge1
    let q = [
        s[1] * edge1[2] - s[2] * edge1[1],
        s[2] * edge1[0] - s[0] * edge1[2],
        s[0] * edge1[1] - s[1] * edge1[0],
    ];

    let v = f * (ray_dir[0] * q[0] + ray_dir[1] * q[1] + ray_dir[2] * q[2]);
    if v < 0.0 || u + v > 1.0 {
        return -1.0;
    }

    // Distance along ray
    let t = f * (edge2[0] * q[0] + edge2[1] * q[1] + edge2[2] * q[2]);
    
    if t > EPSILON {
        t
    } else {
        -1.0
    }
}

/// Ray cast against all triangles in a mesh
#[wasm_bindgen]
pub fn raycast_mesh(
    vertices: &[f32],
    indices: &[u32],
    ray_origin: &[f32],
    ray_dir: &[f32],
) -> Vec<f32> {
    let mut hits = Vec::new();

    for i in (0..indices.len()).step_by(3) {
        let i0 = indices[i] as usize * 3;
        let i1 = indices[i + 1] as usize * 3;
        let i2 = indices[i + 2] as usize * 3;

        let v0 = &vertices[i0..i0 + 3];
        let v1 = &vertices[i1..i1 + 3];
        let v2 = &vertices[i2..i2 + 3];

        let t = ray_triangle_intersect(ray_origin, ray_dir, v0, v1, v2);
        if t > 0.0 {
            hits.push(t);
            hits.push((i / 3) as f32); // triangle index
        }
    }

    // Sort by distance
    let mut hit_pairs: Vec<(f32, f32)> = hits.chunks(2)
        .map(|c| (c[0], c[1]))
        .collect();
    hit_pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    hit_pairs.iter().flat_map(|(t, idx)| vec![*t, *idx]).collect()
}

// ============================================================================
// Point Cloud Processing
// ============================================================================

/// Decimate a point cloud by spatial voxelization
#[wasm_bindgen]
pub fn decimate_point_cloud(points: &[f32], voxel_size: f32) -> Vec<f32> {
    use std::collections::HashMap;

    let mut voxels: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();

    // Group points into voxels
    for i in (0..points.len()).step_by(3) {
        let vx = (points[i] / voxel_size).floor() as i32;
        let vy = (points[i + 1] / voxel_size).floor() as i32;
        let vz = (points[i + 2] / voxel_size).floor() as i32;

        voxels.entry((vx, vy, vz)).or_default().push(i);
    }

    // Take centroid of each voxel
    let mut result = Vec::new();
    for (_, indices) in voxels.iter() {
        let mut sum = [0.0f32; 3];
        for &idx in indices {
            sum[0] += points[idx];
            sum[1] += points[idx + 1];
            sum[2] += points[idx + 2];
        }
        let count = indices.len() as f32;
        result.push(sum[0] / count);
        result.push(sum[1] / count);
        result.push(sum[2] / count);
    }

    result
}

/// Statistical outlier removal
#[wasm_bindgen]
pub fn remove_outliers(points: &[f32], k: u32, std_ratio: f32) -> Vec<f32> {
    let point_count = points.len() / 3;
    if point_count < k as usize + 1 {
        return points.to_vec();
    }

    // Calculate mean distance to k nearest neighbors for each point
    let mut mean_distances = Vec::with_capacity(point_count);

    for i in 0..point_count {
        let px = points[i * 3];
        let py = points[i * 3 + 1];
        let pz = points[i * 3 + 2];

        // Find k nearest neighbors
        let nearest = find_k_nearest(points, px, py, pz, k + 1);
        
        // Calculate mean distance (skip self)
        let mut total_dist = 0.0f32;
        for &idx in nearest.iter().skip(1) {
            let ox = points[idx as usize * 3];
            let oy = points[idx as usize * 3 + 1];
            let oz = points[idx as usize * 3 + 2];
            total_dist += ((px - ox).powi(2) + (py - oy).powi(2) + (pz - oz).powi(2)).sqrt();
        }
        mean_distances.push(total_dist / k as f32);
    }

    // Calculate global mean and standard deviation
    let global_mean: f32 = mean_distances.iter().sum::<f32>() / point_count as f32;
    let variance: f32 = mean_distances.iter()
        .map(|d| (d - global_mean).powi(2))
        .sum::<f32>() / point_count as f32;
    let std_dev = variance.sqrt();
    let threshold = global_mean + std_ratio * std_dev;

    // Filter points
    let mut result = Vec::new();
    for i in 0..point_count {
        if mean_distances[i] < threshold {
            result.push(points[i * 3]);
            result.push(points[i * 3 + 1]);
            result.push(points[i * 3 + 2]);
        }
    }

    result
}

// ============================================================================
// Benchmark Helpers
// ============================================================================

/// Generate random point cloud for testing
#[wasm_bindgen]
pub fn generate_random_points(count: u32, scale: f32) -> Vec<f32> {
    use rand::Rng;
    let mut rng = rand::rng();
    
    (0..count * 3)
        .map(|_| (rng.random::<f32>() - 0.5) * scale)
        .collect()
}

/// Generate random mesh (random vertices + indexed triangles)
#[wasm_bindgen]
pub fn generate_random_mesh(vertex_count: u32, triangle_count: u32, scale: f32) -> Vec<f32> {
    use rand::Rng;
    let mut rng = rand::rng();
    
    // First part: vertices
    let mut data: Vec<f32> = (0..vertex_count * 3)
        .map(|_| (rng.random::<f32>() - 0.5) * scale)
        .collect();
    
    // Second part: indices (as floats for simplicity)
    for _ in 0..triangle_count * 3 {
        data.push((rng.random::<f32>() * vertex_count as f32).floor());
    }
    
    data
}

// ============================================================================
// JSON / Object Processing
// ============================================================================

/// Model element structure (like APS model metadata)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelElement {
    pub id: u32,
    pub name: String,
    pub category: String,
    pub level: String,
    pub area: f64,
    pub volume: f64,
    pub material: String,
    pub visible: bool,
    pub properties: HashMap<String, String>,
}

/// Parse JSON string containing array of model elements
#[wasm_bindgen]
pub fn parse_model_json(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    serde_wasm_bindgen::to_value(&elements).unwrap()
}

/// Filter elements by category (returns matching IDs)
#[wasm_bindgen]
pub fn filter_by_category(json_str: &str, category: &str) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    elements.iter()
        .filter(|e| e.category == category)
        .map(|e| e.id)
        .collect()
}

/// Search elements where name contains search term (case-insensitive)
#[wasm_bindgen]
pub fn search_by_name(json_str: &str, search_term: &str) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let search_lower = search_term.to_lowercase();
    elements.iter()
        .filter(|e| e.name.to_lowercase().contains(&search_lower))
        .map(|e| e.id)
        .collect()
}

/// Filter elements by numeric range (area between min and max)
#[wasm_bindgen]
pub fn filter_by_area_range(json_str: &str, min_area: f64, max_area: f64) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    elements.iter()
        .filter(|e| e.area >= min_area && e.area <= max_area)
        .map(|e| e.id)
        .collect()
}

/// Count elements grouped by category
#[wasm_bindgen]
pub fn count_by_category(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let mut counts: HashMap<String, u32> = HashMap::new();
    
    for element in elements {
        *counts.entry(element.category).or_insert(0) += 1;
    }
    
    serde_wasm_bindgen::to_value(&counts).unwrap()
}

/// Sum area grouped by level
#[wasm_bindgen]
pub fn sum_area_by_level(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let mut sums: HashMap<String, f64> = HashMap::new();
    
    for element in elements {
        *sums.entry(element.level).or_insert(0.0) += element.area;
    }
    
    serde_wasm_bindgen::to_value(&sums).unwrap()
}

/// Find elements with specific property value
#[wasm_bindgen]
pub fn find_by_property(json_str: &str, prop_name: &str, prop_value: &str) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    elements.iter()
        .filter(|e| e.properties.get(prop_name).map(|v| v == prop_value).unwrap_or(false))
        .map(|e| e.id)
        .collect()
}

/// Complex query: visible elements in category with area > threshold
#[wasm_bindgen]
pub fn complex_filter(json_str: &str, category: &str, min_area: f64) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    elements.iter()
        .filter(|e| e.visible && e.category == category && e.area > min_area)
        .map(|e| e.id)
        .collect()
}

/// Get unique values for a field (categories)
#[wasm_bindgen]
pub fn get_unique_categories(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let unique: Vec<String> = elements.iter()
        .map(|e| e.category.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    
    serde_wasm_bindgen::to_value(&unique).unwrap()
}

/// Sort elements by area and return top N IDs
#[wasm_bindgen]
pub fn top_n_by_area(json_str: &str, n: u32) -> Vec<u32> {
    let mut elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    elements.sort_by(|a, b| b.area.partial_cmp(&a.area).unwrap());
    elements.iter().take(n as usize).map(|e| e.id).collect()
}

// ============================================================================
// Advanced JSON Processing - Multi-layer operations
// ============================================================================

/// Multi-layer sort: sort by category (asc), then level (asc), then area (desc)
#[wasm_bindgen]
pub fn multi_layer_sort(json_str: &str) -> Vec<u32> {
    let mut elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    
    elements.sort_by(|a, b| {
        // Primary: category ascending
        match a.category.cmp(&b.category) {
            std::cmp::Ordering::Equal => {
                // Secondary: level ascending
                match a.level.cmp(&b.level) {
                    std::cmp::Ordering::Equal => {
                        // Tertiary: area descending
                        b.area.partial_cmp(&a.area).unwrap_or(std::cmp::Ordering::Equal)
                    }
                    other => other
                }
            }
            other => other
        }
    });
    
    elements.iter().map(|e| e.id).collect()
}

/// Multi-layer filter with AND conditions
#[wasm_bindgen]
pub fn multi_layer_filter(
    json_str: &str,
    categories: &str,      // comma-separated list
    levels: &str,          // comma-separated list
    min_area: f64,
    max_area: f64,
    visible_only: bool,
) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    
    let cat_set: std::collections::HashSet<&str> = categories.split(',').map(|s| s.trim()).collect();
    let level_set: std::collections::HashSet<&str> = levels.split(',').map(|s| s.trim()).collect();
    
    elements.iter()
        .filter(|e| {
            (cat_set.is_empty() || cat_set.contains(e.category.as_str())) &&
            (level_set.is_empty() || level_set.contains(e.level.as_str())) &&
            e.area >= min_area &&
            e.area <= max_area &&
            (!visible_only || e.visible)
        })
        .map(|e| e.id)
        .collect()
}

/// Compare two element sets and find differences (set A - set B)
#[wasm_bindgen]
pub fn compare_element_sets(json_str_a: &str, json_str_b: &str) -> Vec<u32> {
    let elements_a: Vec<ModelElement> = serde_json::from_str(json_str_a).unwrap_or_default();
    let elements_b: Vec<ModelElement> = serde_json::from_str(json_str_b).unwrap_or_default();
    
    let ids_b: std::collections::HashSet<u32> = elements_b.iter().map(|e| e.id).collect();
    
    elements_a.iter()
        .filter(|e| !ids_b.contains(&e.id))
        .map(|e| e.id)
        .collect()
}

/// Find elements with changed properties between two sets
#[wasm_bindgen]
pub fn find_changed_elements(json_str_old: &str, json_str_new: &str) -> Vec<u32> {
    let old_elements: Vec<ModelElement> = serde_json::from_str(json_str_old).unwrap_or_default();
    let new_elements: Vec<ModelElement> = serde_json::from_str(json_str_new).unwrap_or_default();
    
    let old_map: HashMap<u32, &ModelElement> = old_elements.iter().map(|e| (e.id, e)).collect();
    
    new_elements.iter()
        .filter(|new_e| {
            if let Some(old_e) = old_map.get(&new_e.id) {
                // Check if any property changed
                old_e.category != new_e.category ||
                old_e.level != new_e.level ||
                (old_e.area - new_e.area).abs() > 0.001 ||
                old_e.material != new_e.material ||
                old_e.visible != new_e.visible
            } else {
                true // New element
            }
        })
        .map(|e| e.id)
        .collect()
}

/// Levenshtein distance for fuzzy matching
fn levenshtein_distance(s1: &str, s2: &str) -> usize {
    let s1_chars: Vec<char> = s1.chars().collect();
    let s2_chars: Vec<char> = s2.chars().collect();
    let len1 = s1_chars.len();
    let len2 = s2_chars.len();
    
    if len1 == 0 { return len2; }
    if len2 == 0 { return len1; }
    
    let mut matrix = vec![vec![0usize; len2 + 1]; len1 + 1];
    
    for i in 0..=len1 { matrix[i][0] = i; }
    for j in 0..=len2 { matrix[0][j] = j; }
    
    for i in 1..=len1 {
        for j in 1..=len2 {
            let cost = if s1_chars[i-1] == s2_chars[j-1] { 0 } else { 1 };
            matrix[i][j] = std::cmp::min(
                std::cmp::min(
                    matrix[i-1][j] + 1,      // deletion
                    matrix[i][j-1] + 1       // insertion
                ),
                matrix[i-1][j-1] + cost      // substitution
            );
        }
    }
    
    matrix[len1][len2]
}

/// Fuzzy search by name with Levenshtein distance
#[wasm_bindgen]
pub fn fuzzy_search_by_name(json_str: &str, search_term: &str, max_distance: u32) -> Vec<u32> {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let search_lower = search_term.to_lowercase();
    
    elements.iter()
        .filter(|e| {
            let name_lower = e.name.to_lowercase();
            // Check if any substring matches within distance
            if name_lower.len() >= search_lower.len() {
                for i in 0..=(name_lower.len() - search_lower.len()) {
                    let substr = &name_lower[i..i + search_lower.len()];
                    if levenshtein_distance(substr, &search_lower) <= max_distance as usize {
                        return true;
                    }
                }
            }
            // Also check full string distance
            levenshtein_distance(&name_lower, &search_lower) <= max_distance as usize
        })
        .map(|e| e.id)
        .collect()
}

/// Fuzzy match elements between two sets based on name similarity
#[wasm_bindgen]
pub fn fuzzy_align_elements(json_str_a: &str, json_str_b: &str, max_distance: u32) -> JsValue {
    let elements_a: Vec<ModelElement> = serde_json::from_str(json_str_a).unwrap_or_default();
    let elements_b: Vec<ModelElement> = serde_json::from_str(json_str_b).unwrap_or_default();
    
    let mut matches: Vec<(u32, u32, usize)> = Vec::new(); // (id_a, id_b, distance)
    
    for elem_a in &elements_a {
        let name_a = elem_a.name.to_lowercase();
        let mut best_match: Option<(u32, usize)> = None;
        
        for elem_b in &elements_b {
            let name_b = elem_b.name.to_lowercase();
            let dist = levenshtein_distance(&name_a, &name_b);
            
            if dist <= max_distance as usize {
                if best_match.is_none() || dist < best_match.unwrap().1 {
                    best_match = Some((elem_b.id, dist));
                }
            }
        }
        
        if let Some((id_b, dist)) = best_match {
            matches.push((elem_a.id, id_b, dist));
        }
    }
    
    serde_wasm_bindgen::to_value(&matches).unwrap()
}

/// Group and aggregate: sum area by category and level (pivot table style)
#[wasm_bindgen]
pub fn pivot_aggregate(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    let mut pivot: HashMap<String, HashMap<String, f64>> = HashMap::new();
    
    for elem in elements {
        let cat_entry = pivot.entry(elem.category.clone()).or_insert_with(HashMap::new);
        *cat_entry.entry(elem.level.clone()).or_insert(0.0) += elem.area;
    }
    
    serde_wasm_bindgen::to_value(&pivot).unwrap()
}

/// Multi-field grouping with count and sum
#[wasm_bindgen]
pub fn multi_group_aggregate(json_str: &str) -> JsValue {
    let elements: Vec<ModelElement> = serde_json::from_str(json_str).unwrap_or_default();
    
    #[derive(Serialize)]
    struct GroupResult {
        category: String,
        level: String,
        material: String,
        count: u32,
        total_area: f64,
        total_volume: f64,
    }
    
    let mut groups: HashMap<(String, String, String), (u32, f64, f64)> = HashMap::new();
    
    for elem in elements {
        let key = (elem.category.clone(), elem.level.clone(), elem.material.clone());
        let entry = groups.entry(key).or_insert((0, 0.0, 0.0));
        entry.0 += 1;
        entry.1 += elem.area;
        entry.2 += elem.volume;
    }
    
    let results: Vec<GroupResult> = groups.into_iter()
        .map(|((cat, lvl, mat), (count, area, volume))| {
            GroupResult {
                category: cat,
                level: lvl,
                material: mat,
                count,
                total_area: area,
                total_volume: volume,
            }
        })
        .collect();
    
    serde_wasm_bindgen::to_value(&results).unwrap()
}

/// Generate random model elements for testing
#[wasm_bindgen]
pub fn generate_model_elements(count: u32) -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    
    let categories = ["Walls", "Doors", "Windows", "Floors", "Ceilings", "Columns", "Beams", "Furniture", "Equipment", "Pipes"];
    let levels = ["Level 1", "Level 2", "Level 3", "Level 4", "Roof"];
    let materials = ["Concrete", "Steel", "Wood", "Glass", "Aluminum", "Brick", "Gypsum", "Plastic"];
    
    let elements: Vec<ModelElement> = (0..count).map(|i| {
        let mut properties = HashMap::new();
        properties.insert("Mark".to_string(), format!("M{}", i));
        properties.insert("Phase".to_string(), if rng.random::<bool>() { "New" } else { "Existing" }.to_string());
        properties.insert("Manufacturer".to_string(), format!("Manufacturer{}", rng.random::<u32>() % 20));
        
        let cat_idx = (rng.random::<u32>() % categories.len() as u32) as usize;
        let lvl_idx = (rng.random::<u32>() % levels.len() as u32) as usize;
        let mat_idx = (rng.random::<u32>() % materials.len() as u32) as usize;
        
        ModelElement {
            id: i,
            name: format!("Element_{}", i),
            category: categories[cat_idx].to_string(),
            level: levels[lvl_idx].to_string(),
            area: rng.random::<f64>() * 100.0,
            volume: rng.random::<f64>() * 50.0,
            material: materials[mat_idx].to_string(),
            visible: rng.random::<bool>(),
            properties,
        }
    }).collect();
    
    serde_json::to_string(&elements).unwrap_or_default()
}

