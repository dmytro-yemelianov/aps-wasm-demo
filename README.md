# 🌼 APS WASM Demo - Performance Comparison

Part of the [RAPS](https://rapscli.xyz) (rapeseed — **R**ust **A**utodesk **P**latform **S**ervices) ecosystem.

Interactive benchmark comparing **Rust/WASM** vs **JavaScript** for heavy 3D computations commonly used in CAD/BIM viewers.

## 🚀 What's Demonstrated

| Category | Benchmark | Description |
|----------|-----------|-------------|
| **Matrix Ops** | Chain Multiplication | N×N 4x4 matrix multiplications (scene graphs) |
| **Mesh Processing** | Vertex Transform | Transform vertices by MVP matrix |
| | Normal Calculation | Compute smooth vertex normals from faces |
| | Bounding Box | Axis-aligned bounding box calculation |
| **Spatial Queries** | Radius Search | Find points within radius |
| | K-Nearest Neighbors | Find K closest points |
| | Mesh Raycast | Ray-triangle intersection (picking) |
| **Point Cloud** | Voxel Decimation | Downsample via voxel grid |

## 📊 Expected Results

Typical performance gains with WASM:

| Operation | WASM Speedup |
|-----------|--------------|
| Matrix chain (10K) | 2-5× faster |
| Vertex transform (100K) | 3-8× faster |
| Normal calculation | 2-4× faster |
| Bounding box (500K) | 2-3× faster |
| K-nearest (10K, k=50) | 5-15× faster |
| Mesh raycast (50K tris) | 3-6× faster |
| Point cloud decimate | 3-10× faster |

> Results vary by browser, CPU, and data size. WASM advantages grow with larger datasets.

## 🛠️ Building

### Prerequisites

1. **Rust** (rustup.rs)
2. **wasm-pack**: `cargo install wasm-pack`

### Build Steps

```powershell
# Build WASM package
wasm-pack build --target web --out-dir www/pkg

# Serve locally (any static file server)
cd www
python -m http.server 8000
# or: npx serve .
```

### Open in Browser

Navigate to http://localhost:8000

## 🏗️ Project Structure

```
aps-wasm-demo/
├── Cargo.toml          # Rust dependencies
├── src/
│   └── lib.rs          # Rust WASM implementations
└── www/
    ├── index.html      # Benchmark UI
    ├── css/style.css   # Modern dark theme
    ├── js/
    │   └── benchmarks-js.js  # JavaScript implementations
    └── pkg/            # Built WASM (generated)
```

## 🔧 Why WASM is Faster

### 1. Type System & Memory Layout
- **Rust**: Fixed-size types (`f32`), contiguous memory
- **JS**: Boxed Numbers, sparse arrays, GC overhead

### 2. Compilation
- **WASM**: AOT compiled to native-like code, SIMD support
- **JS**: JIT compiled, optimization can be unpredictable

### 3. No Garbage Collection
- **WASM**: Deterministic memory management
- **JS**: GC pauses can cause frame drops

### 4. Low-Level Control
- **Rust**: Direct memory access, SIMD intrinsics
- **JS**: Limited control over memory layout

## 🎯 Use Cases in APS Viewers

WASM excels for:
- **Large model loading** - Parsing binary formats (IFC, RVT, OBJ)
- **Point cloud rendering** - Processing millions of points
- **Spatial indexing** - Building octrees/BVH trees
- **Mesh operations** - Decimation, boolean ops
- **Physics/collision** - Real-time collision detection
- **Image processing** - Texture compression

## 📝 Adding to Your Project

```javascript
// Import the WASM module
import init, { transform_vertices, calculate_normals } from './pkg/aps_wasm_demo.js';

// Initialize once
await init();

// Use from your viewer code
const transformed = transform_vertices(myVertices, myMatrix);
const normals = calculate_normals(vertices, indices);
```

## 📖 Further Reading

- [WebAssembly Concepts](https://developer.mozilla.org/en-US/docs/WebAssembly/Concepts)
- [wasm-bindgen Guide](https://rustwasm.github.io/docs/wasm-bindgen/)
- [Rust WASM Book](https://rustwasm.github.io/docs/book/)

## License

MIT

