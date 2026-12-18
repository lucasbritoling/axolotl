# Axolotl 🦎

> **Full Transparency & Disclaimer:** I am a self-taught hobbyist learning type theory, distributed systems, and compiler engineering by building from scratch. **I used AI coding assistants extensively throughout this project** to help design and implement the compiler (see [AI_POLICY.md](AI_POLICY.md)). Axolotl is an open learning experiment—not a production language—and I am sharing it openly to invite feedback, soundness audits, mentorship, and contributions from the community.

**Axolotl** is an experimental programming language written in Rust designed to explore a unified vision: **a language for verified distributed protocols and critical plugins**—where you write multi-node network logic in a single program and compile each endpoint into capability-sandboxed WebAssembly.

---

## Core Vision & Architecture

Axolotl brings four foundational ideas together into one small pipeline:

1. **Deadlock-Free Choreographic Programming (`choreo`):** Write global multi-party protocols (`role`, `~>`, `choice`, `select`) in a single file with static role checking, designed to project down to individual node endpoints (EPP).
2. **Formal Verification via Strict Linear QTT (`0`, `1`, `ω`):** Dependent types for compile-time proofs (`===`, `refl`, `calc`, erased at zero runtime cost) combined with strict linearity (`1`) to manage linear memory buffers (`Bytes`, `MutArray`) and side effects (`%World`) without a garbage collector or borrow-checker lifetimes.
3. **Content-Addressed Code & P2P Distribution (CAS):** Inspired by Unison, every type-checked definition is hashed with BLAKE3 into an immutable `Cid32` and stored in an embedded database (`redb`), eliminating dependency conflicts and enabling zero-trust P2P node synchronization over QUIC (`iroh` / `iroh-blobs`).
4. **Capability-Sandboxed WebAssembly Runtime:** Lowers through ANF into WebAssembly bytecode (`wasmi`) with deterministic fuel metering and cryptographic capability allowlists (`CapabilityPolicy`) for host/FFI calls.

```text
Source (.axo)
  │
  ▼
src/lexer.rs & src/parser.rs     ──► Hybrid layout & Pratt parser (dependent types + choreo syntax)
  │
  ▼
src/elaborator.rs                ──► Bidirectional type inference, implicit metas & inherent linearity
  │
  ▼
src/kernel.rs & src/nbe.rs       ──► Trusted Computing Base: QTT typechecker, NbE & strict positivity
  │
  ▼
src/cas.rs & src/dag_sync.rs     ──► BLAKE3 Content-Addressed Store (redb) & P2P sync (src/p2p.rs)
  │
  ▼
src/ir.rs                        ──► QTT zero-erasure, lambda lifting & ANF validation
  │
  ▼
src/wasm_backend.rs              ──► WebAssembly bytecode emission & fuel-metered wasmi runtime
```

---

## Quickstart (Try It Yourself)

### 1. Run the test suite (124 unit, property, differential, and adversarial tests)

```bash
cargo test
```

### 2. Run the built-in end-to-end demo

```bash
cargo run -- demo
```

### 3. Hello, World! (Capability-gated `%World` I/O in Wasm)

Run `examples/hello.axo`:

```axolotl
extern fn print_line (msg : String) (w : %World) : %World = "axolotl_print"

fn main (w : %World) : %World = do {
  let w1 = print_line "Hello, World!" w;
  w1
}
```

Compile it into a local content-addressed store and run its `CID` in the WebAssembly sandbox:

```bash
cargo run -- build /tmp/axolotl.redb examples/hello.axo
cargo run -- run /tmp/axolotl.redb <CID_OF_MAIN>
# Output: Hello, World!
```

### 4. In-place Linear Buffer Mutation (`Bytes`)

Run `examples/bytes.axo`:

```axolotl
fn roundtrip : U8 = do {
  let b0 = bytes_new 4;
  let b1 = bytes_set_u8 b0 2 77;
  let (v, b2) = bytes_get_u8 b1 2;
  bytes_drop b2;
  v
}
```

```bash
cargo run -- eval examples/bytes.axo
cargo run -- build /tmp/axolotl.redb examples/bytes.axo
cargo run -- run /tmp/axolotl.redb <CID_OF_ROUNDTRIP>
# Output: Type: PrimTy(U8) | Wasm Result: 77
```

---

## Honest Project Status

### What Works Today

- [x] **Formal QTT Kernel & NbE:** Stratified universes, dependent `Pi`/`Sigma`, propositional equality (`===`, `refl`, `calc`), and strict positivity checks (`src/kernel.rs`, `src/nbe.rs`).
- [x] **Bidirectional Elaborator:** Implicit metavariable unification and automatic linear multiplicity (`1`) inference for `%World`, `Bytes`, and `MutArray` (`src/elaborator.rs`).
- [x] **Content-Addressed Storage, Zero-Trust P2P Sync & CLI:** Domain-separated BLAKE3 `Cid32` hashing, `redb` persistence (`src/cas.rs`), `iroh-blobs` `HashSeq` DAG sync with 3-color DFS verification (`src/dag_sync.rs`, `src/p2p.rs`), and `eval` / `build` / `verify` / `run` / `serve` / `fetch` commands (`src/main.rs`).
- [x] **Sandboxed WebAssembly Backend:** Native scalars (`U8`, `I32`, `I64`, `U64`, `F64`), linear memory buffers, deterministic fuel metering, and `CapabilityPolicy` FFI (`src/wasm_backend.rs`).

### What Is Missing (Where I Need Help!)

- [ ] **End-Point Projection (EPP) & Distributed Channels:** Projecting global `choreo` blocks into per-role Wasm endpoints connected over `iroh`.
- [ ] **Imperative Control Flow in `do`:** `while` / `loop`, multi-variable `let mut`, and `?` early-return desugaring.
- [ ] **Full ADTs & Typeclasses:** Multi-clause pattern matching on user-defined `data` types and `class` / `instance` dictionary resolution.
- [ ] **Developer Tooling & Stdlib:** Single-command `axolotl exec <file.axo>` and foundational standard library modules.

---

## How You Can Help

Because I am still learning and leaned heavily on AI to build the initial codebase, **constructive criticism and audits are just as valuable as pull requests**:

- **Audit the Kernel (`src/kernel.rs` & `src/nbe.rs`):** If you know dependent types or QTT and spot a soundness hole, non-termination bug, or linearity bypass, please open an issue—I would love to learn from it!
- **Help Design EPP & P2P Networking:** If you have experience with Choreographic Programming, Session Types, or `iroh`, help shape how `choreo` blocks project to distributed nodes.
- **Pick up an Elaborator or CLI Task:** Help implement `while`/`loop` desugaring, multi-clause pattern matching, or `axolotl exec`.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AI_POLICY.md](AI_POLICY.md) for guidelines on running tests, AI-assisted contributions, and keeping the Trusted Computing Base clean.


---

## License

Axolotl is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE) for the full text.
