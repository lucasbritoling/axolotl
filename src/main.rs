//! Axolotl compiler, QTT type checker, WebAssembly runtime, and content-addressed P2P CLI.
//!
//! The `kernel` and `nbe` modules remain private to preserve the Trusted Computing Base (TCB)
//! boundary: external callers certify terms through [`cas::CasStore`] and [`dag_sync`].

pub mod ast;
pub mod cas;
pub mod dag_sync;
pub mod elaborator;
pub mod ir;
mod kernel;
pub mod lexer;
mod nbe;
pub mod p2p;
pub mod parser;
pub mod term;
pub mod wasm_backend;

#[cfg(test)]
mod tests;

use std::env;
use std::net::SocketAddr;
use std::process;

use iroh::{Endpoint, EndpointAddr, PublicKey, TransportAddr, endpoint::presets};
use iroh_blobs::{Hash, store::mem::MemStore};

use crate::cas::{CasStore, Cid32, WriteBatch};

use crate::dag_sync::{DagTraversalLimits, verify_dag_closure};
use crate::elaborator::Elaborator;
use crate::ir::IrBuilder;
use crate::kernel::KernelError;
use crate::lexer::Lexer;
use crate::nbe::normalize_nbe_with_cas;
use crate::p2p::{fetch_and_verify_dag_from_peer, publish_dag_to_iroh, spawn_blobs_provider};
use crate::parser::Parser;
use crate::term::{Multiplicity, Term, TermRef};
use crate::wasm_backend::{
    CapabilityPolicy, ExternalHost, HostCallResult, compile_and_run_string_with_fuel,
    compile_and_run_term_with_fuel, compile_program_to_wasm_with_policy,
    execute_wasm_with_fuel_and_host,
};

fn axolotl_print_cid() -> Cid32 {
    let marker = Term::StringLit("extern:axolotl_print".to_string())
        .to_checked_canonical_bytes()
        .expect("valid extern marker");
    Cid32::from_node_bytes(&marker)
}

/// Default `%World` host implementation authorizing `extern:axolotl_print` to write UTF-8 strings to stdout.
struct StdoutHost;

impl ExternalHost for StdoutHost {
    fn allow_heap_read(&self, term_ref: TermRef) -> bool {
        term_ref == TermRef(axolotl_print_cid())
    }

    fn call_external(
        &mut self,
        term_ref: TermRef,
        args: &[i64],
        linear_memory: &mut [u8],
    ) -> Result<HostCallResult, KernelError> {
        if term_ref == TermRef(axolotl_print_cid()) {
            let packed = args.first().copied().unwrap_or(0) as u64;
            let ptr = (packed >> 32) as usize;
            let len = (packed & 0xFFFF_FFFF) as usize;
            let end = ptr.checked_add(len).ok_or(KernelError::TypeMismatch)?;
            let slice = linear_memory
                .get(ptr..end)
                .ok_or(KernelError::TypeMismatch)?;
            let msg = std::str::from_utf8(slice).map_err(|_| KernelError::TypeMismatch)?;
            println!("{msg}");
            return Ok(HostCallResult {
                value: 0,
                io_fuel_cost: 10,
            });
        }
        Err(KernelError::ExternalLookupFailed(
            "unauthorized external capability".into(),
        ))
    }
}

fn encode_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if !trimmed.is_ascii() || trimmed.len() != 64 {
        return Err(format!(
            "expected 64-character ASCII hex hash, got {} bytes",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&trimmed[i * 2..i * 2 + 2], 16)
            .map_err(|e| format!("invalid hex at position {}: {e}", i * 2))?;
    }
    Ok(out)
}

fn nat_lit(n: usize) -> Term {
    let mut t = Term::NatZero;
    for _ in 0..n {
        t = Term::NatSucc(Box::new(t));
    }
    t
}

fn sample_addition_term() -> Term {
    let add_step = Term::Lam {
        mult: Multiplicity::Omega,
        domain: Box::new(Term::NatTy),
        body: Box::new(Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
        }),
    };
    Term::NatElim {
        motive: Box::new(Term::NatTy),
        on_zero: Box::new(nat_lit(3)),
        on_succ: Box::new(add_step),
        scrutinee: Box::new(nat_lit(2)),
    }
}

fn format_nat_or_term(term: &Term) -> String {
    if let Term::StringLit(s) = term {
        return format!("{s}");
    }
    let mut cur = term;
    let mut n = 0u64;
    while let Term::NatSucc(inner) = cur {
        n += 1;
        cur = inner;
    }
    if matches!(cur, Term::NatZero) {
        return format!("{n} (Nat)");
    }
    format!("{term:?}")
}

/// Runs the full frontend pipeline (lex -> parse -> elaborate -> TCB certify) and commits
/// all top-level definitions into `store`.
fn compile_source_to_cas(
    store: &CasStore,
    source: &str,
) -> Result<Vec<(String, Cid32, Term)>, String> {
    let tokens = Lexer::new(source)
        .tokenize()
        .map_err(|e| format!("Lex error [{}:{}]: {}", e.span.line, e.span.col, e.message))?;
    let program = Parser::new(tokens).parse_program().map_err(|e| {
        format!(
            "Syntax error [{}:{}]: {}",
            e.span.line, e.span.col, e.message
        )
    })?;

    let mut elaborator = Elaborator::new(Some(store));
    let defs = elaborator
        .elaborate_program(&program)
        .map_err(|e| format!("Type/QTT error: {e:?}"))?;

    Ok(defs.into_iter().map(|d| (d.name, d.cid, d.term)).collect())
}

fn print_usage() {
    eprintln!(
        "Axolotl CLI — Formal Dependent Kernel (QTT), WebAssembly, and Merkle P2P Network\n\n\
         USAGE:\n\
         \x20 axolotl demo\n\
         \x20 axolotl eval <file.axo>\n\
         \x20 axolotl build <db_path> <file.axo>\n\
         \x20 axolotl seed <db_path> <symbol>\n\
         \x20 axolotl verify <db_path> <cid_hex>\n\
         \x20 axolotl run <db_path> <cid_hex> [fuel]\n\
         \x20 axolotl serve <db_path> <cid_hex>\n\
         \x20 axolotl fetch <db_path> <peer_id> <ip:port> <seq_hash_hex>"
    );
}

#[tokio::main]
async fn main() {
    if let Err(err) = run_cli().await {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}

async fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    run_cli_with_args(&args).await
}

/// Dispatches CLI subcommands (`eval`, `build`, `demo`, `seed`, `verify`, `run`, `serve`, `fetch`).
async fn run_cli_with_args(args: &[String]) -> Result<(), String> {
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    match cmd {
        "eval" => {
            let file_path = args.get(2).ok_or("missing <file.axo>")?;
            let source = std::fs::read_to_string(file_path)
                .map_err(|e| format!("could not read '{file_path}': {e}"))?;

            let db_path = std::env::temp_dir()
                .join(format!("axolotl_eval_{}.redb", std::process::id()))
                .to_string_lossy()
                .into_owned();
            let _ = std::fs::remove_file(&db_path);

            let store = CasStore::open(&db_path).map_err(|e| format!("{e:?}"))?;
            let items = compile_source_to_cas(&store, &source)?;

            for (name, cid, term) in &items {
                let ty = verify_dag_closure(&store, *cid, DagTraversalLimits::default())
                    .map_err(|e| format!("DAG verification failed in '{name}': {e:?}"))?;
                let norm = normalize_nbe_with_cas(term, 100_000, Some(&store))
                    .map_err(|e| format!("NbE normalization failed in '{name}': {e:?}"))?;
                println!(
                    "✓ {name} [CID: {}..]\n  Type : {ty:?}\n  Value: {}",
                    &encode_hex(&cid.0)[..12],
                    format_nat_or_term(&norm)
                );
            }

            let _ = std::fs::remove_file(&db_path);
            Ok(())
        }

        "build" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let file_path = args.get(3).ok_or("missing <file.axo>")?;
            let source = std::fs::read_to_string(file_path)
                .map_err(|e| format!("could not read '{file_path}': {e}"))?;

            let store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;
            let items = compile_source_to_cas(&store, &source)?;

            for (name, cid, _) in items {
                let ty = verify_dag_closure(&store, cid, DagTraversalLimits::default())
                    .map_err(|e| format!("DAG verification failed in '{name}': {e:?}"))?;
                println!(
                    "Compiled '{name}' -> CID: {} (Type: {ty:?})",
                    encode_hex(&cid.0)
                );
            }
            Ok(())
        }

        "demo" => {
            let db_path = std::env::temp_dir()
                .join(format!("axolotl_cli_demo_{}.redb", std::process::id()))
                .to_string_lossy()
                .into_owned();
            let _ = std::fs::remove_file(&db_path);

            let store = CasStore::open(&db_path).map_err(|e| format!("{e:?}"))?;
            let term = sample_addition_term();

            let mut batch = WriteBatch::new();
            let cid = batch
                .push_canonical_node(&term)
                .map_err(|e| format!("{e:?}"))?;
            store.commit_batch(batch).map_err(|e| format!("{e:?}"))?;
            store
                .set_symbol("demo/add_2_3", cid)
                .map_err(|e| format!("{e:?}"))?;

            println!("[1/3] Term stored in redb CAS ({db_path})");
            println!("      CID32: {}", encode_hex(&cid.0));

            let inferred_ty = verify_dag_closure(&store, cid, DagTraversalLimits::default())
                .map_err(|e| format!("{e:?}"))?;
            println!("[2/3] QTT verification + VERIFIED_NODES complete");
            println!("      Inferred type: {inferred_ty:?}");

            let output =
                compile_and_run_term_with_fuel(&term, 50_000).map_err(|e| format!("{e:?}"))?;
            println!("[3/3] WebAssembly execution (wasmi + fuel metering)");
            println!("      Result (2 + 3): {output}");

            let _ = std::fs::remove_file(&db_path);
            Ok(())
        }

        "seed" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let symbol = args.get(3).ok_or("missing <symbol>")?;

            let store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;
            let term = sample_addition_term();
            let mut batch = WriteBatch::new();
            let cid = batch
                .push_canonical_node(&term)
                .map_err(|e| format!("{e:?}"))?;
            store.commit_batch(batch).map_err(|e| format!("{e:?}"))?;
            store
                .set_symbol(symbol, cid)
                .map_err(|e| format!("{e:?}"))?;

            println!("Symbol '{symbol}' stored with CID: {}", encode_hex(&cid.0));
            Ok(())
        }

        "verify" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let cid_hex = args.get(3).ok_or("missing <cid_hex>")?;
            let cid = Cid32(decode_hex_32(cid_hex)?);

            let store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;
            let ty = verify_dag_closure(&store, cid, DagTraversalLimits::default())
                .map_err(|e| format!("{e:?}"))?;
            println!("DAG verified successfully! Inferred type: {ty:?}");
            Ok(())
        }

        "run" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let cid_hex = args.get(3).ok_or("missing <cid_hex>")?;
            let fuel: u64 = args
                .get(4)
                .map(|s| s.parse().map_err(|e| format!("invalid fuel: {e}")))
                .transpose()?
                .unwrap_or(50_000);

            let cid = Cid32(decode_hex_32(cid_hex)?);
            let store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;

            let ty = verify_dag_closure(&store, cid, DagTraversalLimits::default())
                .map_err(|e| format!("{e:?}"))?;
            let term: Term = store.get_node(cid).map_err(|e| format!("{e:?}"))?;

            if ty == Term::StringTy {
                let text =
                    compile_and_run_string_with_fuel(&term, fuel).map_err(|e| format!("{e:?}"))?;
                println!("{text}");
            } else {
                let is_io_unit = matches!(
                    ty,
                    Term::Pi {
                        mult: Multiplicity::One,
                        ref domain,
                        ..
                    } if **domain == Term::WorldTy
                );
                let exec_term = if is_io_unit {
                    Term::App {
                        mult: Multiplicity::One,
                        func: Box::new(term),
                        arg: Box::new(Term::WorldTy),
                    }
                } else {
                    term
                };

                let mut builder = IrBuilder::new();
                let program = builder
                    .lower_term(&exec_term)
                    .map_err(|e| format!("{e:?}"))?;
                let mut allowed = std::collections::HashSet::new();
                allowed.insert(TermRef(axolotl_print_cid()));
                let policy = CapabilityPolicy::AllowSet(allowed);
                let wasm_bytes = compile_program_to_wasm_with_policy(&program, &policy)
                    .map_err(|e| format!("{e:?}"))?;
                let mut host = StdoutHost;
                let result =
                    execute_wasm_with_fuel_and_host(&wasm_bytes, &program, fuel, &mut host)
                        .map_err(|e| format!("{e:?}"))?;
                if !is_io_unit {
                    println!("Type: {ty:?} | Wasm Result: {result}");
                }
            }
            Ok(())
        }

        "serve" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let cid_hex = args.get(3).ok_or("missing <cid_hex>")?;
            let cid = Cid32(decode_hex_32(cid_hex)?);

            let cas_store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;
            let _ = verify_dag_closure(&cas_store, cid, DagTraversalLimits::default())
                .map_err(|e| format!("{e:?}"))?;

            let endpoint = Endpoint::builder(presets::Minimal)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")
                .map_err(|e| format!("bind addr: {e}"))?
                .bind()
                .await
                .map_err(|e| format!("bind endpoint: {e}"))?;

            let mem_store = MemStore::new();
            let router = spawn_blobs_provider(endpoint.clone(), &mem_store);

            let published =
                publish_dag_to_iroh(&cas_store, &mem_store, cid, DagTraversalLimits::default())
                    .await
                    .map_err(|e| format!("{e:?}"))?;

            let addr = endpoint.addr();
            let sock = addr
                .ip_addrs()
                .next()
                .map(|s| s.to_string())
                .unwrap_or_else(|| "127.0.0.1:0".into());

            println!("iroh-blobs provider active (Ctrl+C to stop):");
            println!("  Peer ID : {}", addr.id);
            println!("  Socket  : {sock}");
            println!("  HashSeq : {}", encode_hex(published.hash.as_bytes()));

            tokio::signal::ctrl_c()
                .await
                .map_err(|e| format!("ctrl_c: {e}"))?;
            router
                .shutdown()
                .await
                .map_err(|e| format!("shutdown: {e}"))?;
            Ok(())
        }

        "fetch" => {
            let db_path = args.get(2).ok_or("missing <db_path>")?;
            let peer_id_str = args.get(3).ok_or("missing <peer_id>")?;
            let sock_str = args.get(4).ok_or("missing <ip:port>")?;
            let seq_hex = args.get(5).ok_or("missing <seq_hash_hex>")?;

            let peer_id: PublicKey = peer_id_str
                .parse()
                .map_err(|e| format!("invalid peer_id: {e}"))?;
            let sock_addr: SocketAddr = sock_str
                .parse()
                .map_err(|e| format!("invalid ip:port address: {e}"))?;
            let seq_hash = Hash::from_bytes(decode_hex_32(seq_hex)?);

            let provider_addr = EndpointAddr::from_parts(peer_id, [TransportAddr::Ip(sock_addr)]);
            let cas_store = CasStore::open(db_path).map_err(|e| format!("{e:?}"))?;

            let endpoint = Endpoint::builder(presets::Minimal)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")
                .map_err(|e| format!("bind addr: {e}"))?
                .bind()
                .await
                .map_err(|e| format!("bind endpoint: {e}"))?;
            let mem_store = MemStore::new();

            let inferred_ty = fetch_and_verify_dag_from_peer(
                &cas_store,
                &mem_store,
                &endpoint,
                provider_addr,
                seq_hash,
                DagTraversalLimits::default(),
            )
            .await
            .map_err(|e| format!("{e:?}"))?;

            endpoint.close().await;
            println!("DAG synced, verified, and stored in VERIFIED_NODES! Type: {inferred_ty:?}");
            Ok(())
        }
        _ => {
            print_usage();
            Ok(())
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_cli_db(label: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("axolotl_cli_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned()
    }

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    #[tokio::test]
    async fn test_cli_seed_verify_and_run_end_to_end() {
        let db = unique_cli_db("e2e");

        run_cli_with_args(&argv(&["axolotl", "seed", &db, "math/add_2_3"]))
            .await
            .expect("seed deve ter sucesso");

        let store = CasStore::open(&db).unwrap();
        let cid = store.get_symbol("math/add_2_3").unwrap();
        let cid_hex = encode_hex(&cid.0);
        drop(store);

        run_cli_with_args(&argv(&["axolotl", "verify", &db, &cid_hex]))
            .await
            .expect("verify deve ter sucesso");

        run_cli_with_args(&argv(&["axolotl", "run", &db, &cid_hex, "50000"]))
            .await
            .expect("run deve ter sucesso");

        let oom = run_cli_with_args(&argv(&["axolotl", "run", &db, &cid_hex, "2"]))
            .await
            .unwrap_err();
        assert!(oom.contains("StepLimitExceeded"), "erro inesperado: {oom}");

        let _ = std::fs::remove_file(db);
    }
    #[tokio::test]
    async fn test_cli_demo_help_and_hex_validation_edges() {
        run_cli_with_args(&argv(&["axolotl", "demo"]))
            .await
            .expect("demo deve executar de ponta a ponta");
        run_cli_with_args(&argv(&["axolotl"]))
            .await
            .expect("help padrão deve retornar Ok");
        run_cli_with_args(&argv(&["axolotl", "comando_inexistente"]))
            .await
            .expect("fallback usage deve retornar Ok");

        let sample = [0xABu8; 32];
        let hex_lower = encode_hex(&sample);
        assert_eq!(decode_hex_32(&hex_lower).unwrap(), sample);
        assert_eq!(
            decode_hex_32(&format!("  {}  ", hex_lower.to_uppercase())).unwrap(),
            sample
        );

        assert!(decode_hex_32("abcd").is_err());
        assert!(decode_hex_32(&"zz".repeat(32)).is_err());
        let utf8_64_bytes = "🦎".repeat(16);
        assert_eq!(utf8_64_bytes.len(), 64);
        assert!(decode_hex_32(&utf8_64_bytes).is_err());
    }

    #[tokio::test]
    async fn test_cli_missing_args_invalid_inputs_and_fetch_command() {
        assert!(
            run_cli_with_args(&argv(&["axolotl", "seed"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "seed", "db"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "verify"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "verify", "db"]))
                .await
                .is_err()
        );
        assert!(run_cli_with_args(&argv(&["axolotl", "run"])).await.is_err());
        assert!(
            run_cli_with_args(&argv(&["axolotl", "run", "db"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "serve"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "serve", "db"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "fetch"]))
                .await
                .is_err()
        );
        assert!(
            run_cli_with_args(&argv(&["axolotl", "fetch", "db", "peer", "127.0.0.1:1"]))
                .await
                .is_err()
        );

        let valid_hex = "00".repeat(32);
        let bad_fuel =
            run_cli_with_args(&argv(&["axolotl", "run", "db", &valid_hex, "not_a_number"]))
                .await
                .unwrap_err();
        assert!(bad_fuel.contains("invalid fuel"));

        let bad_peer = run_cli_with_args(&argv(&[
            "axolotl",
            "fetch",
            "db",
            "invalid_peer",
            "127.0.0.1:8080",
            &valid_hex,
        ]))
        .await
        .unwrap_err();
        assert!(bad_peer.contains("invalid peer_id"));

        let src_db = unique_cli_db("fetch_src");
        let dst_db = unique_cli_db("fetch_dst");

        run_cli_with_args(&argv(&["axolotl", "seed", &src_db, "net/add"]))
            .await
            .unwrap();
        let src_store = CasStore::open(&src_db).unwrap();
        let cid = src_store.get_symbol("net/add").unwrap();
        let cid_hex = encode_hex(&cid.0);

        let ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let mem = MemStore::new();
        let router = spawn_blobs_provider(ep.clone(), &mem);
        let published = publish_dag_to_iroh(&src_store, &mem, cid, DagTraversalLimits::default())
            .await
            .unwrap();

        let addr = ep.addr();
        let peer_id_str = addr.id.to_string();
        let sock_str = addr.ip_addrs().next().unwrap().to_string();
        let seq_hex = encode_hex(published.hash.as_bytes());

        run_cli_with_args(&argv(&[
            "axolotl",
            "fetch",
            &dst_db,
            &peer_id_str,
            &sock_str,
            &seq_hex,
        ]))
        .await
        .expect("CLI fetch deve sincronizar e verificar o DAG remoto");

        run_cli_with_args(&argv(&["axolotl", "run", &dst_db, &cid_hex]))
            .await
            .expect("CLI run deve executar o termo sincronizado");

        router.shutdown().await.unwrap();
        let _ = std::fs::remove_file(src_db);
        let _ = std::fs::remove_file(dst_db);
    }
}
