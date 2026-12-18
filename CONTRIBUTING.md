# Contributing to Axolotl 🦎

Thank you for your interest in **Axolotl**! Because this is an open learning and research project exploring dependent types, Quantitative Type Theory (QTT), WebAssembly sandboxing, and content-addressed P2P distribution, **bug reports, soundness counterexamples, design feedback, and pull requests are all welcome.**

---

## Architecture & Trusted Computing Base (TCB)

Axolotl enforces a strict separation between **untrusted frontends/transports** and the **Trusted Computing Base**:

- **Untrusted / Surface Layers:** `src/lexer.rs`, `src/parser.rs`, `src/elaborator.rs`, `src/dag_sync.rs`, and `src/p2p.rs`.
- **Trusted Computing Base (TCB):** `src/kernel.rs` and `src/nbe.rs` (kept private inside `src/main.rs` so external callers must verify terms through `CasStore` and `dag_sync`).
- **Backend & Sandbox:** `src/ir.rs` (post-lowering translation validation) and `src/wasm_backend.rs` (fuel-metered `wasmi` execution with `CapabilityPolicy`).

### Core Invariants to Preserve

1. **Zero-Trust Verification:** Nothing received from the elaborator, disk, or P2P network may enter `VERIFIED_NODES` without passing `kernel::infer_with_cas` / `kernel::validate_inductive_block`.
2. **Heap-Iterative Traversals:** Avoid deep native recursion in `kernel.rs`, `nbe.rs`, `term.rs`, and `ir.rs` so deeply nested terms up to `MAX_TERM_DEPTH` (`512`) never overflow the call stack.
3. **Strict Linearity (`1`) & Erasure (`0`):** Linear resources (`%World`, `Bytes`, `MutArray`) must be consumed exactly once across all control-flow branches, while `Zero`-multiplicity proofs/types must be erased prior to Wasm emission.
4. **English Code & Diagnostics:** Keep all identifiers, doc-comments, CLI output, and compiler error messages in English.

---

## Development Workflow

### Prerequisites
- Rust toolchain supporting **Edition 2024** (`rustup update stable`)

### Running Checks Locally

```bash
# Format code
cargo fmt --check

# Type-check with zero warnings
cargo check --all-targets

# Run the full test suite (unit, property, differential, adversarial, and P2P tests)
cargo test
```

---

## Submitting a Pull Request

1. **Open an Issue First (for large changes):** If you are proposing changes to the QTT rules, inductive positivity checker, canonical binary encoding, or EPP design, please open an issue to discuss the approach first.
2. **Add Regression / Property Tests:**
   - Soundness fixes in `kernel.rs` or `nbe.rs` should include an adversarial test in `src/tests.rs` demonstrating that the ill-typed or non-terminating term is rejected.
   - Codegen changes in `ir.rs` or `wasm_backend.rs` should preserve strict parity with NbE evaluation (`prop_differential_nbe_vs_wasm_strict_parity`).
3. **Follow AI & Licensing Policies:** Please read [AI_POLICY.md](AI_POLICY.md) before submitting AI-assisted code. All contributions are licensed under **GNU AGPL-3.0** ([LICENSE](LICENSE)).

