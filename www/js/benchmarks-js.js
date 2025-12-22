/**
 * JavaScript implementations of the same algorithms as WASM
 * for performance comparison
 */

// ============================================================================
// Matrix Operations
// ============================================================================

class Mat4JS {
    constructor() {
        this.data = new Float32Array([
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        ]);
    }

    static fromValues(values) {
        const m = new Mat4JS();
        for (let i = 0; i < 16 && i < values.length; i++) {
            m.data[i] = values[i];
        }
        return m;
    }

    multiply(other) {
        const a = this.data;
        const b = other.data;
        const out = new Mat4JS();
        const o = out.data;

        for (let i = 0; i < 4; i++) {
            for (let j = 0; j < 4; j++) {
                o[j * 4 + i] = 
                    a[0 * 4 + i] * b[j * 4 + 0] +
                    a[1 * 4 + i] * b[j * 4 + 1] +
                    a[2 * 4 + i] * b[j * 4 + 2] +
                    a[3 * 4 + i] * b[j * 4 + 3];
            }
        }

        return out;
    }
}

function multiplyMatricesChainJS(count) {
    let result = new Mat4JS();
    
    for (let i = 0; i < count; i++) {
        const values = new Float32Array(16);
        for (let j = 0; j < 16; j++) {
            values[j] = Math.random();
        }
        const m = Mat4JS.fromValues(values);
        result = result.multiply(m);
    }
    
    return result.data;
}

// ============================================================================
// Mesh Processing
// ============================================================================

function transformVerticesJS(vertices, matrix) {
    const m = matrix;
    const vertexCount = Math.floor(vertices.length / 3);
    const result = new Float32Array(vertices.length);

    for (let i = 0; i < vertexCount; i++) {
        const x = vertices[i * 3];
        const y = vertices[i * 3 + 1];
        const z = vertices[i * 3 + 2];

        const w = m[3] * x + m[7] * y + m[11] * z + m[15];
        const invW = w !== 0 ? 1.0 / w : 1.0;

        result[i * 3] = (m[0] * x + m[4] * y + m[8] * z + m[12]) * invW;
        result[i * 3 + 1] = (m[1] * x + m[5] * y + m[9] * z + m[13]) * invW;
        result[i * 3 + 2] = (m[2] * x + m[6] * y + m[10] * z + m[14]) * invW;
    }

    return result;
}

function calculateNormalsJS(vertices, indices) {
    const vertexCount = Math.floor(vertices.length / 3);
    const normals = new Float32Array(vertexCount * 3);

    // Calculate face normals and accumulate on vertices
    for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i];
        const i1 = indices[i + 1];
        const i2 = indices[i + 2];

        // Get vertex positions
        const v0 = [vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]];
        const v1 = [vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]];
        const v2 = [vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]];

        // Calculate edges
        const e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        const e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

        // Cross product for face normal
        const nx = e1[1] * e2[2] - e1[2] * e2[1];
        const ny = e1[2] * e2[0] - e1[0] * e2[2];
        const nz = e1[0] * e2[1] - e1[1] * e2[0];

        // Accumulate on each vertex
        for (const idx of [i0, i1, i2]) {
            normals[idx * 3] += nx;
            normals[idx * 3 + 1] += ny;
            normals[idx * 3 + 2] += nz;
        }
    }

    // Normalize all normals
    for (let i = 0; i < vertexCount; i++) {
        const x = normals[i * 3];
        const y = normals[i * 3 + 1];
        const z = normals[i * 3 + 2];
        const len = Math.sqrt(x * x + y * y + z * z);
        
        if (len > 0) {
            normals[i * 3] = x / len;
            normals[i * 3 + 1] = y / len;
            normals[i * 3 + 2] = z / len;
        }
    }

    return normals;
}

function calculateBoundingBoxJS(vertices) {
    if (vertices.length === 0) {
        return new Float32Array(6);
    }

    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < vertices.length; i += 3) {
        const x = vertices[i];
        const y = vertices[i + 1];
        const z = vertices[i + 2];

        min[0] = Math.min(min[0], x);
        min[1] = Math.min(min[1], y);
        min[2] = Math.min(min[2], z);
        max[0] = Math.max(max[0], x);
        max[1] = Math.max(max[1], y);
        max[2] = Math.max(max[2], z);
    }

    return new Float32Array([...min, ...max]);
}

// ============================================================================
// Spatial Queries
// ============================================================================

function findPointsInRadiusJS(points, targetX, targetY, targetZ, radius) {
    const radiusSq = radius * radius;
    const result = [];

    for (let i = 0; i < points.length; i += 3) {
        const dx = points[i] - targetX;
        const dy = points[i + 1] - targetY;
        const dz = points[i + 2] - targetZ;
        const distSq = dx * dx + dy * dy + dz * dz;

        if (distSq <= radiusSq) {
            result.push(Math.floor(i / 3));
        }
    }

    return new Uint32Array(result);
}

function findKNearestJS(points, targetX, targetY, targetZ, k) {
    const distances = [];

    for (let i = 0; i < points.length; i += 3) {
        const dx = points[i] - targetX;
        const dy = points[i + 1] - targetY;
        const dz = points[i + 2] - targetZ;
        const distSq = dx * dx + dy * dy + dz * dz;
        distances.push({ idx: Math.floor(i / 3), dist: distSq });
    }

    distances.sort((a, b) => a.dist - b.dist);
    
    return new Uint32Array(distances.slice(0, k).map(d => d.idx));
}

function rayTriangleIntersectJS(rayOrigin, rayDir, v0, v1, v2) {
    const EPSILON = 0.0000001;

    const edge1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    const edge2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    const h = [
        rayDir[1] * edge2[2] - rayDir[2] * edge2[1],
        rayDir[2] * edge2[0] - rayDir[0] * edge2[2],
        rayDir[0] * edge2[1] - rayDir[1] * edge2[0],
    ];

    const a = edge1[0] * h[0] + edge1[1] * h[1] + edge1[2] * h[2];

    if (a > -EPSILON && a < EPSILON) {
        return -1.0;
    }

    const f = 1.0 / a;
    const s = [
        rayOrigin[0] - v0[0],
        rayOrigin[1] - v0[1],
        rayOrigin[2] - v0[2],
    ];

    const u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if (u < 0.0 || u > 1.0) {
        return -1.0;
    }

    const q = [
        s[1] * edge1[2] - s[2] * edge1[1],
        s[2] * edge1[0] - s[0] * edge1[2],
        s[0] * edge1[1] - s[1] * edge1[0],
    ];

    const v = f * (rayDir[0] * q[0] + rayDir[1] * q[1] + rayDir[2] * q[2]);
    if (v < 0.0 || u + v > 1.0) {
        return -1.0;
    }

    const t = f * (edge2[0] * q[0] + edge2[1] * q[1] + edge2[2] * q[2]);
    
    return t > EPSILON ? t : -1.0;
}

function raycastMeshJS(vertices, indices, rayOrigin, rayDir) {
    const hits = [];

    for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i] * 3;
        const i1 = indices[i + 1] * 3;
        const i2 = indices[i + 2] * 3;

        const v0 = [vertices[i0], vertices[i0 + 1], vertices[i0 + 2]];
        const v1 = [vertices[i1], vertices[i1 + 1], vertices[i1 + 2]];
        const v2 = [vertices[i2], vertices[i2 + 1], vertices[i2 + 2]];

        const t = rayTriangleIntersectJS(rayOrigin, rayDir, v0, v1, v2);
        if (t > 0) {
            hits.push({ t, triangleIdx: Math.floor(i / 3) });
        }
    }

    hits.sort((a, b) => a.t - b.t);
    
    const result = new Float32Array(hits.length * 2);
    for (let i = 0; i < hits.length; i++) {
        result[i * 2] = hits[i].t;
        result[i * 2 + 1] = hits[i].triangleIdx;
    }
    return result;
}

// ============================================================================
// Point Cloud Processing
// ============================================================================

function decimatePointCloudJS(points, voxelSize) {
    const voxels = new Map();

    for (let i = 0; i < points.length; i += 3) {
        const vx = Math.floor(points[i] / voxelSize);
        const vy = Math.floor(points[i + 1] / voxelSize);
        const vz = Math.floor(points[i + 2] / voxelSize);
        const key = `${vx},${vy},${vz}`;

        if (!voxels.has(key)) {
            voxels.set(key, []);
        }
        voxels.get(key).push(i);
    }

    const result = [];
    for (const [, indices] of voxels) {
        let sum = [0, 0, 0];
        for (const idx of indices) {
            sum[0] += points[idx];
            sum[1] += points[idx + 1];
            sum[2] += points[idx + 2];
        }
        const count = indices.length;
        result.push(sum[0] / count, sum[1] / count, sum[2] / count);
    }

    return new Float32Array(result);
}

// ============================================================================
// Test Data Generation
// ============================================================================

function generateRandomPointsJS(count, scale) {
    const points = new Float32Array(count * 3);
    for (let i = 0; i < points.length; i++) {
        points[i] = (Math.random() - 0.5) * scale;
    }
    return points;
}

function generateRandomMeshJS(vertexCount, triangleCount, scale) {
    const vertices = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertices.length; i++) {
        vertices[i] = (Math.random() - 0.5) * scale;
    }
    
    const indices = new Uint32Array(triangleCount * 3);
    for (let i = 0; i < indices.length; i++) {
        indices[i] = Math.floor(Math.random() * vertexCount);
    }
    
    return { vertices, indices };
}

// ============================================================================
// JSON / Object Processing
// ============================================================================

/**
 * Parse JSON string to objects
 */
function parseModelJsonJS(jsonStr) {
    return JSON.parse(jsonStr);
}

/**
 * Filter elements by category
 */
function filterByCategoryJS(elements, category) {
    return elements.filter(e => e.category === category).map(e => e.id);
}

/**
 * Search elements by name (case-insensitive)
 */
function searchByNameJS(elements, searchTerm) {
    const searchLower = searchTerm.toLowerCase();
    return elements.filter(e => e.name.toLowerCase().includes(searchLower)).map(e => e.id);
}

/**
 * Filter elements by area range
 */
function filterByAreaRangeJS(elements, minArea, maxArea) {
    return elements.filter(e => e.area >= minArea && e.area <= maxArea).map(e => e.id);
}

/**
 * Count elements by category
 */
function countByCategoryJS(elements) {
    const counts = {};
    for (const element of elements) {
        counts[element.category] = (counts[element.category] || 0) + 1;
    }
    return counts;
}

/**
 * Sum area by level
 */
function sumAreaByLevelJS(elements) {
    const sums = {};
    for (const element of elements) {
        sums[element.level] = (sums[element.level] || 0) + element.area;
    }
    return sums;
}

/**
 * Find elements by property value
 */
function findByPropertyJS(elements, propName, propValue) {
    return elements.filter(e => e.properties && e.properties[propName] === propValue).map(e => e.id);
}

/**
 * Complex filter: visible elements in category with area > threshold
 */
function complexFilterJS(elements, category, minArea) {
    return elements.filter(e => e.visible && e.category === category && e.area > minArea).map(e => e.id);
}

/**
 * Get unique categories
 */
function getUniqueCategoriesJS(elements) {
    return [...new Set(elements.map(e => e.category))];
}

/**
 * Get top N elements by area
 */
function topNByAreaJS(elements, n) {
    return elements.slice().sort((a, b) => b.area - a.area).slice(0, n).map(e => e.id);
}

/**
 * Generate random model elements for testing
 */
function generateModelElementsJS(count) {
    const categories = ["Walls", "Doors", "Windows", "Floors", "Ceilings", "Columns", "Beams", "Furniture", "Equipment", "Pipes"];
    const levels = ["Level 1", "Level 2", "Level 3", "Level 4", "Roof"];
    const materials = ["Concrete", "Steel", "Wood", "Glass", "Aluminum", "Brick", "Gypsum", "Plastic"];
    
    const elements = [];
    for (let i = 0; i < count; i++) {
        elements.push({
            id: i,
            name: `Element_${i}`,
            category: categories[Math.floor(Math.random() * categories.length)],
            level: levels[Math.floor(Math.random() * levels.length)],
            area: Math.random() * 100,
            volume: Math.random() * 50,
            material: materials[Math.floor(Math.random() * materials.length)],
            visible: Math.random() > 0.5,
            properties: {
                Mark: `M${i}`,
                Phase: Math.random() > 0.5 ? "New" : "Existing",
                Manufacturer: `Manufacturer${Math.floor(Math.random() * 20)}`
            }
        });
    }
    return elements;
}

// Export for module use
if (typeof module !== 'undefined') {
    module.exports = {
        Mat4JS,
        multiplyMatricesChainJS,
        transformVerticesJS,
        calculateNormalsJS,
        calculateBoundingBoxJS,
        findPointsInRadiusJS,
        findKNearestJS,
        rayTriangleIntersectJS,
        raycastMeshJS,
        decimatePointCloudJS,
        generateRandomPointsJS,
        generateRandomMeshJS,
        parseModelJsonJS,
        filterByCategoryJS,
        searchByNameJS,
        filterByAreaRangeJS,
        countByCategoryJS,
        sumAreaByLevelJS,
        findByPropertyJS,
        complexFilterJS,
        getUniqueCategoriesJS,
        topNByAreaJS,
        generateModelElementsJS,
    };
}

